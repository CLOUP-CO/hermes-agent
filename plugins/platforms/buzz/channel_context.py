"""Recent top-level channel posts for a Buzz inbound message that likely refers to them.

The adapter records every top-level post it sees; :func:`select_posts` picks the few that belong in
``MessageEvent.channel_context`` and :func:`format_block` renders them. Everything compares event
``created_at`` (never wall clock), so replayed history behaves like live traffic.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Optional

SHORT_TEXT_MAX = 40
BOT_POST_WINDOW = 10 * 60
CONTEXT_WINDOW = 2 * 60 * 60
CONTEXT_MAX_POSTS = 5
RECORD_CAP = 50
_STATE_KEY = "recent_posts"
HEADER = "[Recent channel messages]"


@dataclass
class Post:
    event_id: str
    pubkey: str
    created_at: int
    content: str
    dispatched: bool = False


def record_post(state: dict, event_id: str, pubkey: str, created_at: int, content: str) -> None:
    """Remember one top-level post (bounded; oldest insertion evicted first)."""
    posts = state.setdefault(_STATE_KEY, OrderedDict())
    posts[event_id] = Post(event_id, pubkey, created_at, content)
    while len(posts) > RECORD_CAP:
        posts.popitem(last=False)


def mark_dispatched(state: dict, event_id: str) -> None:
    """An event that became an agent turn already lives in a session, so it never joins a block."""
    if post := state.get(_STATE_KEY, {}).get(event_id):
        post.dispatched = True


def should_attach(state: dict, text: str, self_pubkey: str, created_at: int) -> bool:
    """Short text, or the bot itself posted at top level within the last 10 minutes."""
    if len(text.strip()) <= SHORT_TEXT_MAX:
        return True
    return any(
        p.pubkey == self_pubkey and 0 <= created_at - p.created_at <= BOT_POST_WINDOW
        for p in state.get(_STATE_KEY, {}).values()
    )


def select_posts(state: dict, inbound_id: str, created_at: int, author_allowed: Callable[[str], bool]) -> list[Post]:
    """Newest ``CONTEXT_MAX_POSTS`` eligible posts within the window, oldest first."""
    eligible = [
        p for p in state.get(_STATE_KEY, {}).values()
        if p.event_id != inbound_id and not p.dispatched
        and 0 <= created_at - p.created_at <= CONTEXT_WINDOW and author_allowed(p.pubkey)
    ]
    eligible.sort(key=lambda p: p.created_at)
    return eligible[-CONTEXT_MAX_POSTS:]


def format_block(lines: list[tuple[str, str]]) -> Optional[str]:
    """``[name] content`` per post under the header; None when empty."""
    if not lines:
        return None
    return "\n".join([HEADER, *(f"[{name}] {' '.join(content.split())}" for name, content in lines)])

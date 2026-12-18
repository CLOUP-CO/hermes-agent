"""Buzz: a top-level inbound message that likely refers to recent channel posts carries them."""

from unittest.mock import AsyncMock

import pytest

from tests.gateway.test_buzz_adapter import CHANNEL, OTHER_PUBKEY, SELF_PUBKEY, _event, _make_adapter

OUTSIDER = "b" * 64
NOW = 100_000
LONG = "please look at the numbers from the quarterly review and summarize them"


def _root(event, root_id="root1"):
    event["tags"] = [*event["tags"], ["e", root_id, "", "root"]]
    return event


@pytest.fixture
def adapter():
    a = _make_adapter({"require_mention": False, "allowed_users": [OTHER_PUBKEY]})
    a._user_names[OTHER_PUBKEY] = "Ana"
    a._channel_state[CHANNEL] = a._new_channel_state("group")
    a.send_reaction = AsyncMock()
    a.sent = []

    async def capture(event):
        a.sent.append(event)

    a.handle_message = capture
    return a


async def _inbound(adapter, event):
    await adapter._handle_event(CHANNEL, adapter._channel_state[CHANNEL], event)
    return adapter.sent[-1]


def _history(adapter, *events):
    for event in events:
        adapter._remember_event(adapter._channel_state[CHANNEL], event)


@pytest.mark.asyncio
async def test_long_message_without_recent_bot_post_has_no_context(adapter):
    _history(adapter, _event("h1", content="older note", created_at=NOW - 600))
    got = await _inbound(adapter, _event("in", content=LONG, created_at=NOW))
    assert got.channel_context is None


@pytest.mark.asyncio
async def test_short_message_gets_at_most_five_posts_oldest_first(adapter):
    _history(adapter, *[_event(f"h{i}", content=f"post {i}", created_at=NOW - 1000 + i) for i in range(8)])
    got = await _inbound(adapter, _event("in", content="dale", created_at=NOW))
    lines = got.channel_context.splitlines()
    assert lines[0] == "[Recent channel messages]"
    assert lines[1:] == [f"[Ana] post {i}" for i in range(3, 8)]
    assert got.text == "dale"


@pytest.mark.asyncio
async def test_long_message_right_after_bot_post_includes_it_as_assistant(adapter):
    _history(adapter, _event("b1", pubkey=SELF_PUBKEY, content="here is the report", created_at=NOW - 600))
    got = await _inbound(adapter, _event("in", content=LONG, created_at=NOW))
    assert "[assistant] here is the report" in got.channel_context


@pytest.mark.asyncio
async def test_long_message_after_bot_window_has_no_context(adapter):
    _history(adapter, _event("b1", pubkey=SELF_PUBKEY, content="here is the report", created_at=NOW - 601))
    got = await _inbound(adapter, _event("in", content=LONG, created_at=NOW))
    assert got.channel_context is None


@pytest.mark.asyncio
async def test_old_thread_dispatched_and_unauthorized_posts_are_left_out(adapter):
    await _inbound(adapter, _event("turn", content=LONG, created_at=NOW - 300))
    _history(
        adapter,
        _event("old", content="too old", created_at=NOW - 7201),
        _root(_event("rep", content="thread reply", created_at=NOW - 200)),
        _event("out", pubkey=OUTSIDER, content="stranger", created_at=NOW - 100),
        _event("ok", content="kept", created_at=NOW - 50),
    )
    got = await _inbound(adapter, _event("in", content="ok?", created_at=NOW))
    assert got.channel_context == "[Recent channel messages]\n[Ana] kept"


@pytest.mark.asyncio
async def test_nothing_eligible_leaves_context_none(adapter):
    got = await _inbound(adapter, _event("in", content="dale", created_at=NOW))
    assert got.channel_context is None


@pytest.mark.asyncio
async def test_thread_reply_never_gets_context(adapter):
    _history(adapter, _event("h1", content="a post", created_at=NOW - 60))
    got = await _inbound(adapter, _root(_event("in", content="dale", created_at=NOW)))
    assert got.channel_context is None


@pytest.mark.asyncio
async def test_topical_27_char_message_pulls_bounded_block(adapter):
    text = "acme tiene antivirus nuevo"
    assert len(text) <= 40
    _history(adapter, *[_event(f"h{i}", content=f"p{i}", created_at=NOW - 500 + i) for i in range(12)])
    got = await _inbound(adapter, _event("in", content=text, created_at=NOW))
    assert len(got.channel_context.splitlines()) == 1 + 5

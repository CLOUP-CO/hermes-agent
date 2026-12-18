"""History backfill (``channel_context``) never feeds the session title.

The title input of a turn must be the same with or without backfill attached to the event.
"""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent import title_generator
from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionEntry, SessionSource
from gateway.turn_context import TurnContext
from run_agent import AIAgent

BACKFILL = "[Recent channel messages]\nalice: notes about the quarterly invoice export"


class _TurnObserved(BaseException):
    """Stop after the real prologue, before any main-model network request."""


async def _title_inputs(home, monkeypatch, *, text, channel_context, source=None, media=None, timestamps=False, group_per_user=True):
    monkeypatch.setattr("gateway.run._load_gateway_config",
                        lambda: {"gateway": {"message_timestamps": {"enabled": timestamps}}})
    # The Discord routing note is only prepended when the agent will have Discord tools.
    monkeypatch.setattr("gateway.session._discord_tools_loaded", lambda: True)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)
    source = source or SessionSource(platform=Platform.DISCORD, chat_id="channel", user_id="user")
    kwargs = {}
    if media:
        name, mime = media
        (home / name).write_bytes(b"x")
        kwargs = dict(media_urls=[str(home / name)], media_types=[mime])
    event = MessageEvent(text=text, source=source, channel_context=channel_context, message_id="1234567890", **kwargs)
    entry = SessionEntry(session_id="title-test", session_key="discord:title-test",
                         created_at=datetime(2026, 1, 1), updated_at=datetime(2026, 1, 1))
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(group_sessions_per_user=group_per_user)
    runner.adapters = {}
    runner._get_proxy_url = lambda: None
    runner.hooks = SimpleNamespace(emit=AsyncMock())
    runner._hmwa_resolve_session = AsyncMock(return_value=(source, entry, entry.session_key))
    runner._hmwa_open_session = AsyncMock(return_value=(False, True))
    runner._set_session_env = lambda context: {}
    runner._clear_session_env = lambda tokens: None
    runner._pinned_session_context_prompt = lambda *args, **kwargs: ""
    runner._hmwa_acquire_turn_lease = AsyncMock()
    runner._mark_durable_active_turn = AsyncMock()
    runner.session_store = object()
    runner._async_session_store = SimpleNamespace(_store=runner.session_store, load_transcript=AsyncMock(return_value=[]))
    runner._hmwa_run_session_hygiene = AsyncMock(return_value=[])
    runner._hmwa_first_contact_notes = AsyncMock()
    runner._voice_channel_sidecar_note = lambda *args: None
    runner._consume_pending_native_image_paths = lambda key: []
    runner._adapter_for_source = lambda source: None
    runner._bind_adapter_run_generation = lambda *args: None
    # Vision/STT are the boundary being faked; the backfill join and the title path stay real.
    runner._enrich_inbound_images = AsyncMock(
        side_effect=lambda src, key, msg, paths: f"[image: a red bicycle]\n\n{msg}")
    runner._enrich_inbound_voice = AsyncMock(
        side_effect=lambda ev, src, msg, paths: f"[voice: ship the release notes]\n\n{msg}")

    async def propagate_error(exc, *args):
        raise exc
    runner._hmwa_agent_error_reply = propagate_error

    from persistence_assembly import open_persistence, profile_scope
    db = open_persistence(profile_scope(home=home))
    agent = AIAgent(persistence=db, model="test-model", api_key="test-key", base_url="http://127.0.0.1:1/v1",
                    platform="discord", session_id=entry.session_id, enabled_toolsets=[],
                    quiet_mode=True, skip_memory=True, skip_context_files=True)
    agent.compression_enabled = False
    title_inputs = []

    def title_at_turn_start(db, sid, text, **kwargs):
        title_inputs.append(text)

    monkeypatch.setattr(title_generator, "maybe_auto_title", title_at_turn_start)

    def observe_model(agent, messages):
        raise _TurnObserved

    monkeypatch.setattr("agent.conversation_loop.begin_iteration", observe_model)

    defaults = TurnContext()
    display = SimpleNamespace(**{name: getattr(defaults, name) for name in runner._DISPLAY_TO_TURN_CTX})
    display.platform_key = "discord"
    display.resolve_display_setting = lambda *args: False
    runner._run_agent_display_settings = lambda source: display

    def run_without_delivery(ctx, worker, *args):
        worker._native_image_run_message = lambda: ctx.message
        worker._run_conversation_with_approval(agent, [], None, ctx.persist_user_message, ctx.persist_user_timestamp)

    runner._run_agent_bind_turn_wiring = run_without_delivery
    runner._run_agent = runner._run_agent_inner
    try:
        with pytest.raises(_TurnObserved):
            await runner._handle_message_with_agent(event, source, entry.session_key, 1)
    finally:
        agent.close()
        db.close()
    return title_inputs


def _shared_thread():
    return SessionSource(platform=Platform.DISCORD, chat_id="channel", thread_id="thread-1", chat_type="thread",
                         user_id="user", user_name="Example")


CASES = {
    "text": lambda: dict(text="Why does my connection pool exhaust?"),
    "image_only": lambda: dict(text="", media=("pic.png", "image/png")),
    "voice_only": lambda: dict(text="", media=("note.ogg", "audio/ogg")),
    "image_only_shared_thread": lambda: dict(text="", media=("pic.png", "image/png"), source=_shared_thread()),
    "voice_only_shared_thread": lambda: dict(text="", media=("note.ogg", "audio/ogg"), source=_shared_thread()),
    "bare_mention_shared_thread": lambda: dict(text="", source=_shared_thread()),
    "backfill_and_nothing_else": lambda: dict(text=""),
    "bare_mention_group_shared_channel": lambda: dict(
        text="", group_per_user=False,
        source=SessionSource(platform=Platform.DISCORD, chat_id="channel", chat_type="group", user_id="user", user_name="Alice")),
    "bare_mention_with_timestamps": lambda: dict(text="", timestamps=True),
    "text_with_timestamps": lambda: dict(text="Why does my connection pool exhaust?", timestamps=True),
}

NO_TITLE_CASES = ("bare_mention_shared_thread", "bare_mention_group_shared_channel", "backfill_and_nothing_else", "bare_mention_with_timestamps")


@pytest.mark.asyncio
@pytest.mark.parametrize("case", CASES)
async def test_backfill_never_reaches_the_title_input(tmp_path, monkeypatch, case):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    plain = await _title_inputs(tmp_path / "a", monkeypatch, channel_context=None, **CASES[case]())
    with_backfill = await _title_inputs(tmp_path / "b", monkeypatch, channel_context=BACKFILL, **CASES[case]())
    assert with_backfill == plain
    assert all("invoice" not in text and "[Example]" not in text for text in with_backfill)
    for case_name, content in (("image_only", "bicycle"), ("voice_only", "release notes")):
        if case.startswith(case_name):
            assert any(content in text for text in with_backfill)



@pytest.mark.asyncio
@pytest.mark.parametrize("case", NO_TITLE_CASES)
async def test_bare_mention_has_no_title_input(tmp_path, monkeypatch, case):
    """Routing notes, sender labels and timestamps are not what the user said: nothing to title from."""
    inputs = await _title_inputs(tmp_path, monkeypatch, channel_context=BACKFILL, **CASES[case]())
    assert [text.strip() for text in inputs] == []

"""Offline wake checks. No transport, model or live services."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from loguru import logger
from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState
from pipecat.frames.frames import (
    BotSpeakingFrame,
    InterruptionFrame,
    STTMetadataFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_controller import UserTurnController
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.asyncio.task_manager import TaskManager

from test_bridge import Call, Worker, spoken, voiced
from voice_relay import desktop
from voice_relay.bridge import Bridge
from voice_relay.gate import State


def strategy(bridge=None):
    from voice_relay.wake import Wake, WakeWord

    if bridge is None:
        bridge = Bridge(interval=0)
        bridge.gate.reset(1)
    if bridge.wake is None:
        bridge.wake = Wake()
        bridge.wake.enabled = True
    wake = bridge.wake
    wake.strategy = WakeWord(wake=wake, bridge=bridge, epoch=bridge.gate.epoch,
                             phrases=["hey dispatcher"], timeout=wake.seconds)
    return bridge, wake.strategy


def transcript(text):
    return TranscriptionFrame(text, "user", "")


def strategies(word):
    analyzer = Mock(params=None, cleanup=AsyncMock(), analyze_end_of_turn=AsyncMock(
        return_value=(EndOfTurnState.COMPLETE, None)))
    turns = UserTurnStrategies(stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=analyzer)])
    turns.start.insert(0, word)
    return turns


async def pipeline(bridge, word, *frames):
    from voice_relay.run import watch_operator

    context = LLMContext()
    params = LLMUserAggregatorParams(user_turn_strategies=strategies(word))
    user, _ = LLMContextAggregatorPair(context, user_params=params)
    worker = Worker()
    worker.rtvi = AsyncMock()
    watch_operator(user, worker, bridge, bridge.gate.epoch, word)
    down, up = await run_test(user, frames_to_send=[*frames, SleepFrame(0.03)])
    return down + up, context.get_messages(), worker.rtvi.send_server_message


def test_pattern_accepts_the_usual_spellings():
    from voice_relay.wake import WAKE_PATTERN

    for text in ("Hey Dispatcher", "hey, dispatcher!", "OK dispatch her", "hi dispatcha"):
        assert WAKE_PATTERN.search(text)


def test_pattern_rejects_a_bare_mention():
    from voice_relay.wake import WAKE_PATTERN

    for text in ("the dispatcher said no", "dispatch the order"):
        assert not WAKE_PATTERN.search(text)


async def test_asleep_room_talk_starts_no_turn_and_no_interruption():
    bridge, word = strategy()
    word.trigger_reset_aggregation = AsyncMock(wraps=word.trigger_reset_aggregation)
    frames, _, _ = await pipeline(bridge, word, VADUserStartedSpeakingFrame(),
                                  transcript("we need milk"), VADUserStoppedSpeakingFrame())
    assert not any(isinstance(f, (UserStartedSpeakingFrame, InterruptionFrame)) for f in frames)
    word.trigger_reset_aggregation.assert_awaited_once()
    assert bridge.wake.dropped == 1


async def test_phrase_starts_the_turn_and_strips_itself():
    bridge, word = strategy()
    task = "ask Handsfree where we are"
    frame = transcript("Hey Dispatcher, " + task)
    frames, messages, _ = await pipeline(bridge, word, frame)
    assert any(isinstance(f, UserStartedSpeakingFrame) for f in frames)
    assert frame.text == bridge._utterance == messages[-1]["content"] == task


async def test_phrase_alone_is_passed_through():
    bridge, word = strategy()
    frame = transcript("Hey Dispatcher.")
    await pipeline(bridge, word, frame)
    assert bridge.wake.awake and bridge._utterance == frame.text == "Hey Dispatcher."


async def flush():
    for _ in range(10):
        await asyncio.sleep(0)


@pytest.mark.parametrize("finalized", [False, True])
async def test_late_phrase_turn_closes_within_three_seconds(monkeypatch, finalized):
    _, word = strategy()
    loop = asyncio.get_running_loop()
    now = [0.0]
    monkeypatch.setattr(loop, "time", lambda: now[0])
    controller = UserTurnController(user_turn_strategies=strategies(word))
    stopped = []

    @controller.event_handler("on_user_turn_stopped")
    async def on_stop(controller, strategy, params):
        stopped.append(loop.time())

    await controller.setup(SimpleNamespace(task_manager=TaskManager(), audio_in_sample_rate=16000))
    await controller.start()
    try:
        phrase = transcript("Hey Dispatcher")
        phrase.finalized = finalized
        for frame in (STTMetadataFrame("stub", 2.01), VADUserStartedSpeakingFrame(),
                      VADUserStoppedSpeakingFrame(stop_secs=0.2), phrase):
            await controller.process_frame(frame)
        for tick in range(301):
            now[0] = tick / 100
            await flush()
            if stopped:
                break
        assert len(stopped) == 1 and stopped[0] <= 3
        print(f"F4 {stopped[0]:.2f}s {finalized=}")
    finally:
        await controller.cleanup()


async def test_awake_refreshes_only_on_accepted_transcripts(monkeypatch):
    bridge, word = strategy()
    now = [0]
    monkeypatch.setattr(asyncio.get_running_loop(), "time", lambda: now[0])
    expired = AsyncMock()
    word.add_event_handler("on_wake_phrase_timeout", expired)
    await word.setup(SimpleNamespace(task_manager=TaskManager()))
    try:
        bridge.wake.wake_up("tap")
        await flush()
        now[0] = 15
        await word.process_frame(transcript("more"))
        await flush()
        now[0] = 34
        await word.process_frame(BotSpeakingFrame())
        await word.process_frame(VADUserStartedSpeakingFrame())
        await flush()
        assert bridge.wake.awake
        now[0] = 35
        await flush()
        assert not bridge.wake.awake
        expired.assert_awaited_once()
    finally:
        await word.cleanup()


async def test_disabled_strategy_is_transparent():
    bridge, word = strategy()
    bridge.wake.enabled = False
    initial = word.state
    for frame in (VADUserStartedSpeakingFrame(), transcript("Hey Dispatcher"), BotSpeakingFrame()):
        assert await word.process_frame(frame) is ProcessFrameResult.CONTINUE
    assert word.state is initial
    frames, _, heard = await pipeline(bridge, word, VADUserStartedSpeakingFrame())
    assert any(isinstance(f, UserStartedSpeakingFrame) for f in frames)
    heard.assert_not_awaited()


def test_wake_up_and_sleep_are_idempotent():
    bridge, word = strategy()
    for _ in range(2):
        bridge.wake.wake_up("tap")
        assert bridge.wake.awake
    for _ in range(2):
        bridge.wake.sleep()
        assert not bridge.wake.awake
    bridge.wake.seconds = 12
    assert word._timeout == 12


def test_new_connection_starts_asleep_when_enabled():
    bridge, first = strategy()
    bridge.wake.wake_up("tap")
    _, second = strategy(bridge)
    assert second is not first and not bridge.wake.awake


async def test_room_talk_feeds_the_gate_only_while_asleep():
    bridge = Bridge(interval=0)
    bridge.gate.reset(1)
    bridge.room_talking(True, 2)
    assert bridge.gate.state is State.IDLE and 2 in bridge._talking_pages
    _, word = strategy(bridge)
    for mode in ("asleep", "awake", "disabled"):
        bridge.gate.reset(1)
        if mode == "awake":
            bridge.wake.wake_up("tap")
        elif mode == "disabled":
            bridge.wake.enabled = False
        await word.process_frame(VADUserStartedSpeakingFrame())
        assert bridge.gate.state is (State.OPERATOR if mode == "asleep" else State.IDLE)
        await word.process_frame(VADUserStoppedSpeakingFrame())
        assert bridge.gate.state is (State.REPLY_WINDOW if mode == "asleep" else State.IDLE)


async def test_dropped_segment_never_reaches_operator_said():
    bridge, word = strategy()
    bridge.operator_said = Mock()
    frame = transcript("we need milk")
    _, messages, heard = await pipeline(bridge, word, frame)
    assert not messages and not frame.text and not word._accumulated_text
    bridge.operator_said.assert_not_called()
    heard.assert_not_awaited()


async def test_dropped_segment_log_has_no_words():
    _, word = strategy()
    logs = []
    sink = logger.add(logs.append, format="{message}")
    try:
        await word.process_frame(transcript("we need milk"))
    finally:
        logger.remove(sink)
    assert any("dropped" in line and "3" in line for line in logs)
    assert all("milk" not in line and "need" not in line for line in logs)


def test_log_filter_drops_transcript_lines_only_when_enabled():
    bridge, _ = strategy()
    check = desktop._no_transcripts(bridge)
    record = dict(name="pipecat.services.whisper.base_stt", message="Transcription: []")
    assert not check(record)
    assert check(dict(record, name="other")) and check(dict(record, message="other"))
    bridge.wake.enabled = False
    assert check(record) and desktop._no_transcripts(None)(record)


async def test_heard_message_is_sent_only_for_accepted_turns():
    bridge, word = strategy()
    _, _, heard = await pipeline(bridge, word, transcript("we need milk"),
                                 transcript("Hey Dispatcher, go"))
    heard.assert_awaited_once_with({"type": "heard", "text": "go"})
    from pipecat.processors.frameworks.rtvi import RTVIObserver

    observer = RTVIObserver(params=word.rtvi)
    observer.send_rtvi_message = AsyncMock()
    await observer._handle_user_transcriptions(transcript("private"))
    observer.send_rtvi_message.assert_not_awaited()
    bridge.wake.enabled = False
    await observer._handle_user_transcriptions(transcript("public"))
    assert observer.send_rtvi_message.await_count == 2


async def listening():
    bridge, worker = await voiced("shop")
    assert bridge.wake is None
    bridge.wake = Mock()
    return bridge, worker


async def test_typed_text_wakes():
    bridge, _ = await listening()
    await bridge.operator_text("hello")
    bridge.wake.wake_up.assert_called_once_with("typed")


async def test_dispatcher_reply_wakes():
    bridge, _ = await listening()
    for cut in (False, True):
        bridge.dispatcher_said("Yes?", cut=cut)
        bridge.wake.wake_up.assert_called_once_with("reply")
        bridge.wake.reset_mock()


async def test_voice_task_answer_wakes():
    bridge, _ = await listening()
    session = bridge.sessions["shop"]
    for door in ("keyboard", "voice page option", "telegram", "", "voice"):
        session.asked_door = door
        await bridge.answer(session, "done")
        await spoken(bridge)
        if door in ("", "voice"):
            bridge.wake.wake_up.assert_called_once_with("answer")
        else:
            bridge.wake.wake_up.assert_not_called()
        bridge.wake.reset_mock()


async def test_unprompted_update_does_not_wake():
    bridge, _ = await listening()
    await bridge.update(bridge.sessions["shop"], "milestone", "ready", None, False)
    await spoken(bridge)
    bridge.wake.wake_up.assert_not_called()


async def test_catchup_does_not_wake():
    bridge, _ = await listening()
    await bridge.hold(None)
    await bridge.answer(bridge.sessions["shop"], "done")
    await bridge.release()
    await spoken(bridge)
    bridge.wake.wake_up.assert_not_called()


async def test_sleep_tool_sleeps_and_says_nothing():
    bridge, worker = await listening()
    call = Call()
    await bridge._sleep(call)
    bridge.wake.sleep.assert_called_once()
    assert len(worker.frames) == 1 and bridge.gagged() and call.result.endswith("Say nothing.")


async def test_set_wake_tool_sets_by_voice():
    bridge, worker = await listening()
    for enabled in (True, False):
        call = Call(enabled=enabled)
        await bridge._set_wake(call)
        assert bridge.wake.enabled is enabled and bridge.wake.set_by_voice is True
        assert worker.frames[-1].text == ("Wake phrase on." if enabled else "Wake phrase off.")
        assert bridge.gagged() and call.result.endswith("Say nothing.")


async def test_dispatcher_reply_does_not_wake_while_gagged():
    bridge, _ = await listening()
    bridge._gag = True
    bridge.dispatcher_said("Going to sleep.")
    bridge.wake.wake_up.assert_not_called()

    bridge._gag = False
    bridge.dispatcher_said("Yes?")
    bridge.wake.wake_up.assert_called_once_with("reply")


async def test_sleep_survives_the_reply_in_both_orders():
    from unittest.mock import call

    bridge, _ = await listening()
    await bridge._sleep(Call())
    bridge.dispatcher_said("Going to sleep.")
    bridge.wake.sleep.assert_called_once()
    bridge.wake.wake_up.assert_not_called()

    bridge.wake.reset_mock()
    bridge._gag = False
    bridge.dispatcher_said("Going to sleep.")
    await bridge._sleep(Call())
    bridge.wake.wake_up.assert_called_once_with("reply")
    bridge.wake.sleep.assert_called_once()
    calls = bridge.wake.mock_calls
    assert calls.index(call.sleep()) > calls.index(call.wake_up("reply"))


def test_talk_bar_is_the_base_layout_until_wake_is_supported():
    from pathlib import Path

    page = Path("src/voice_relay/web/voice.html").read_text()
    bar = page.split("\n.talk-bar {", 1)[1].split("}", 1)[0]
    assert "max-height: 56px" in bar and "flex-wrap" not in bar
    end = page.split("\n.talk-end {", 1)[1].split("}", 1)[0]
    assert "margin-left: auto; flex: none;" in end
    assert ".prefs { display: flex; gap: 6px; }" in page.splitlines()
    assert ".talk-bar.wrap {" in page
    assert '<button class="chip hidden" id="listen"' in page
    prefs = page.split("function renderPrefs()", 1)[1].split("\n}", 1)[0]
    assert 'classList.toggle("hidden", !wakeSupported)' in prefs
    assert 'classList.toggle("wrap", wakeSupported)' in prefs


@pytest.fixture
def wake_config(monkeypatch):
    from voice_relay import run

    monkeypatch.setattr(run.WAKE, "set_by_voice", False)
    monkeypatch.setattr(run.WAKE, "enabled", run.WAKE.enabled)
    monkeypatch.setattr(run.WAKE, "seconds", run.WAKE.seconds)
    monkeypatch.setattr(run.BRIDGE, "wake", run.BRIDGE.wake)
    return run


def test_flag_off_leaves_the_bridge_without_a_wake_object(wake_config):
    run = wake_config
    run.configure_wake(SimpleNamespace(wake=False, wake_seconds=20.0))
    assert run.BRIDGE.wake is None
    assert run.WAKE.enabled is False

    current = SimpleNamespace(wake=True, wake_seconds=30.0)
    run.configure_wake(current)
    assert run.BRIDGE.wake is run.WAKE
    assert run.WAKE.enabled is True
    assert run.WAKE.seconds == 30.0

    run.WAKE.set_by_voice = True
    run.WAKE.enabled = False
    run.configure_wake(current)
    assert run.BRIDGE.wake is run.WAKE
    assert run.WAKE.enabled is False


def test_flag_off_clears_voice_override(wake_config):
    run = wake_config
    run.WAKE.set_by_voice = True
    run.WAKE.enabled = True
    run.configure_wake(SimpleNamespace(wake=False, wake_seconds=20.0))
    assert run.BRIDGE.wake is None
    assert not run.WAKE.enabled
    assert not run.WAKE.set_by_voice

    run.configure_wake(SimpleNamespace(wake=True, wake_seconds=20.0))
    assert run.BRIDGE.wake is run.WAKE
    assert run.WAKE.enabled


async def test_stderr_filters_room_speech_after_flag_flip(monkeypatch):
    from fastapi import FastAPI

    from voice_relay import telegram

    bridge = Bridge(interval=0)
    assert bridge.wake is None
    app = FastAPI()
    monkeypatch.setattr(desktop, "_tray", lambda port: None)
    monkeypatch.setattr(telegram, "Door", lambda bridge: None)
    monkeypatch.setattr(desktop, "logging", Mock())
    sinks = {desktop.sys.stderr: lambda record: True}  # Runner's initial sink
    monkeypatch.setattr(desktop, "logger", Mock(
        remove=sinks.clear,
        add=lambda sink, **kwargs: sinks.update({sink: kwargs["filter"]}),
    ))
    desktop.lifespan(app, port=0, active=lambda: True, bridge=bridge)
    record = dict(name="pipecat.services.whisper.base_stt", message="Transcription: room")
    async with app.router.lifespan_context(app):
        assert sinks[desktop.sys.stderr](record)
        strategy(bridge)
        assert bridge.wake.enabled and not bridge.wake.awake
        assert not sinks[desktop.sys.stderr](record)


async def test_state_with_the_flag_off_matches_the_rc_page_state(wake_config, monkeypatch):
    from pathlib import Path

    import httpx
    from fastapi import FastAPI

    from voice_relay import routes, settings
    from voice_relay.processors import Microphone

    run = wake_config
    run.configure_wake(SimpleNamespace(wake=False, wake_seconds=20.0))
    assert run.BRIDGE.wake is None

    monkeypatch.setattr(settings, "environment", lambda: {})
    monkeypatch.setattr(settings, "problems", lambda: [])
    monkeypatch.setattr(settings, "version", lambda: "test")
    b = Bridge(interval=0)
    b.wake = None
    app = FastAPI()
    routes.mount(app, bridge=b, microphone=Microphone(), token="test-token", port=7860, poll=0)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost:7860",
        headers={"authorization": "Bearer test-token"},
    ) as client:
        state = (await client.get("/desktop/state")).json()
    rc_keys = {
        "voice", "muted", "held", "held_until", "prefs", "sessions", "aimed",
        "feed_last", "feed_version", "problems", "config", "boot", "telegram",
    }
    assert state["wake"] is None
    assert set(state) - {"wake", "ears"} == rc_keys  # combined trial: the ears pick adds its own flag key
    assert "wakeSupported = !!now.wake" in Path("src/voice_relay/web/voice.html").read_text()


async def test_watch_operator_survives_a_bridge_without_wake():
    from voice_relay.run import watch_operator

    bridge, word = strategy()
    bridge.wake = None
    bridge.operator_heard = Mock(return_value=True)
    params = LLMUserAggregatorParams(user_turn_strategies=strategies(word))
    user, _ = LLMContextAggregatorPair(LLMContext(), user_params=params)
    worker = Worker()
    worker.rtvi = AsyncMock()
    watch_operator(user, worker, bridge, bridge.gate.epoch, word)
    handler = user._event_handlers["on_user_turn_message_added"].handlers[-1]
    await handler(user, SimpleNamespace(content="hello"))
    bridge.operator_heard.assert_called_once_with("hello", bridge.gate.epoch)
    worker.rtvi.send_server_message.assert_not_awaited()

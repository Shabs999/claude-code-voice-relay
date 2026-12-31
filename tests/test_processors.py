from __future__ import annotations

from pipecat.frames.frames import (
    FunctionCallFromLLM,
    FunctionCallsStartedFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.tests.utils import run_test

from voice_relay.processors import Preamble

CALL = FunctionCallFromLLM(function_name="send_task", tool_call_id="1", arguments={}, context=None)


async def spoken(*frames) -> str:
    down, _ = await run_test(Preamble(), frames_to_send=list(frames))
    return "".join(frame.text for frame in down if isinstance(frame, LLMTextFrame))


async def test_text_before_a_tool_call_is_dropped() -> None:
    text = await spoken(
        LLMFullResponseStartFrame(),
        LLMTextFrame("I'll send both "),
        LLMTextFrame("parts as one task."),
        FunctionCallsStartedFrame(function_calls=[CALL]),
        LLMFullResponseEndFrame(),
    )
    assert text == ""


async def test_a_reply_without_a_tool_call_is_spoken_whole() -> None:
    text = await spoken(
        LLMFullResponseStartFrame(),
        LLMTextFrame("Yes. "),
        LLMTextFrame("It runs the tests."),
        LLMFullResponseEndFrame(),
        LLMFullResponseStartFrame(),
        LLMTextFrame("Sent."),
        LLMFullResponseEndFrame(),
    )
    assert text == "Yes. It runs the tests.Sent."


async def test_a_long_answer_streams_before_its_end() -> None:
    long = "Here is the full text. " * 20
    down, _ = await run_test(
        Preamble(),
        frames_to_send=[LLMFullResponseStartFrame(), LLMTextFrame(long), LLMTextFrame("End.")],
    )
    assert [frame.text for frame in down if isinstance(frame, LLMTextFrame)] == [long, "End."]


async def test_spoken_reply_capture() -> None:
    from unittest.mock import AsyncMock, Mock, call

    from pipecat.frames.frames import InterruptionFrame
    from pipecat.processors.frame_processor import FrameDirection

    from voice_relay.processors import SpokenReply

    bridge = Mock()
    bridge.gagged.return_value = False
    processor = SpokenReply(bridge)
    processor.push_frame = AsyncMock()
    processor._start_interruption = AsyncMock()
    # Process in wire order: run_test's system-frame queue lets interruptions overtake text.
    for frame in [
        LLMFullResponseStartFrame(), LLMTextFrame("Which "), LLMTextFrame("file?"),
        LLMFullResponseEndFrame(), LLMFullResponseStartFrame(), LLMTextFrame("First. Partial"),
        InterruptionFrame(), LLMFullResponseEndFrame(), LLMFullResponseStartFrame(),
        FunctionCallsStartedFrame(function_calls=[CALL]), LLMFullResponseEndFrame(),
    ]:
        await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
    assert bridge.dispatcher_said.call_args_list == [
        call("Which file?", cut=False), call("First.", cut=True),
    ]
    bridge.dispatcher_silent.assert_not_called()


async def test_interrupted_empty_reply_records_said_nothing() -> None:
    from test_bridge import voiced

    bridge, worker = await voiced("s")
    session = bridge.sessions["s"]
    bridge.operator_said("hello")
    bridge.dispatcher_silent(cut=True)
    assert session.record.lines[-1].text == "(said nothing)"
    bridge.detach(worker)


async def test_spoken_reply_never_touches_the_gate() -> None:
    from unittest.mock import AsyncMock, Mock

    from pipecat.frames.frames import UserStartedSpeakingFrame
    from pipecat.processors.frame_processor import FrameDirection

    from voice_relay.processors import SpokenReply

    bridge = Mock()
    bridge.gagged.return_value = False
    processor = SpokenReply(bridge)
    processor.push_frame = AsyncMock()
    processor._start_interruption = AsyncMock()
    await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
    await processor.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
    bridge.dispatcher_silent.assert_called_once_with(cut=False)
    await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
    await processor.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    assert bridge.dispatcher_silent.call_args_list[-1] == ((), {"cut": True})
    bridge.gate.on.assert_not_called()


async def test_spoken_reply_filters_fragmented_filler_and_passes_server_speech() -> None:
    from unittest.mock import AsyncMock, Mock

    from pipecat.frames.frames import TTSSpeakFrame
    from pipecat.processors.frame_processor import FrameDirection

    from voice_relay.processors import SpokenReply

    bridge = Mock()
    bridge.gagged.return_value = False
    processor = SpokenReply(bridge)
    processor.push_frame = AsyncMock()

    async def send(frame):
        await processor.process_frame(frame, FrameDirection.DOWNSTREAM)

    await send(LLMFullResponseStartFrame())
    await send(LLMTextFrame("It's 10 pm. There is no ques"))
    assert [c.args[0].text for c in processor.push_frame.call_args_list
            if isinstance(c.args[0], LLMTextFrame)] == ["It's 10 pm. "]
    await send(LLMTextFrame("tion waiting."))
    await send(LLMFullResponseEndFrame())
    bridge.dispatcher_said.assert_called_once_with("It's 10 pm.", cut=False)

    for text in [
        "No question is waiting.", "There is no question open.",
        "No action is needed from you right now.", "You don't need to do anything.",
        "Do not need to do anything.", "Nothing else is new yet.",
        "Let me know when you want to continue.",
    ]:
        await send(LLMFullResponseStartFrame())
        await send(LLMTextFrame(text))
        await send(LLMFullResponseEndFrame())
    assert bridge.dispatcher_said.call_count == 1
    spoken = [c.args[0].text for c in processor.push_frame.call_args_list
              if isinstance(c.args[0], LLMTextFrame)]
    assert spoken == ["It's 10 pm. "]
    server = TTSSpeakFrame("No action is needed.")
    await send(server)
    assert processor.push_frame.call_args.args[0] is server


async def test_tap_forwards_playback_completion_and_interruption_to_replay_once():
    from unittest.mock import AsyncMock, Mock, call

    from pipecat.frames.frames import InterruptionFrame, TTSStoppedFrame
    from pipecat.processors.frame_processor import FrameDirection

    from voice_relay.processors import Tap

    bridge = Mock()
    bridge.live.return_value = True
    tap = Tap(bridge, 1)
    tap.push_frame = AsyncMock()
    tap._start_interruption = AsyncMock()
    frames = [TTSStoppedFrame(context_id="c1"), InterruptionFrame()]
    for frame in frames:
        await tap.process_frame(frame, FrameDirection.DOWNSTREAM)
    bridge.audio_written.assert_called_once_with("c1", 0.0)
    bridge.speech_completed.assert_called_once_with("c1", epoch=1)
    bridge.speech_interrupted.assert_called_once_with(epoch=1)
    assert tap.push_frame.await_args_list == [call(f, FrameDirection.DOWNSTREAM) for f in frames]


async def test_tap_maps_every_frame_and_passes_it_through():
    from unittest.mock import AsyncMock, Mock, call

    from pipecat.frames.frames import (
        BotSpeakingFrame,
        BotStartedSpeakingFrame,
        BotStoppedSpeakingFrame,
        InterruptionFrame,
        TTSAudioRawFrame,
        TTSStartedFrame,
        TTSStoppedFrame,
        UserStartedSpeakingFrame,
        UserStoppedSpeakingFrame,
    )
    from pipecat.processors.frame_processor import FrameDirection

    from voice_relay.gate import Event
    from voice_relay.processors import Tap

    bridge = Mock()
    bridge.live.return_value = True
    tap = Tap(bridge, 1)
    tap.push_frame = AsyncMock()
    tap._start_interruption = AsyncMock()
    frames = [
        UserStartedSpeakingFrame(), UserStoppedSpeakingFrame(), LLMFullResponseStartFrame(),
        FunctionCallsStartedFrame(function_calls=[]), TTSStartedFrame(context_id="c"),
        BotStartedSpeakingFrame(), BotSpeakingFrame(), BotStoppedSpeakingFrame(),
        TTSStoppedFrame(context_id="c"), LLMFullResponseEndFrame(), InterruptionFrame(),
        TTSAudioRawFrame(bytes(2), 16000, 1),
    ]
    for frame in frames:
        await tap.process_frame(frame, FrameDirection.DOWNSTREAM)
    bridge.operator_started.assert_called_once_with(1)
    bridge.operator_stopped.assert_called_once_with(1)
    assert bridge.gate.on.call_args_list == [
        call(Event.RESPONSE_STARTED, 1, None), call(Event.TOOL_CALLED, 1, None),
        call(Event.TTS_STARTED, 1, "c"), call(Event.BOT_SPEAKING, 1, None),
        call(Event.BOT_SPEAKING, 1, None), call(Event.BOT_STOPPED, 1, None),
        call(Event.TTS_STOPPED, 1, "c"), call(Event.RESPONSE_ENDED, 1, None),
        call(Event.INTERRUPTED, 1, None),
    ]
    assert tap.push_frame.await_args_list == [call(f, FrameDirection.DOWNSTREAM) for f in frames]
    bridge.speech_completed.assert_called_once_with("c", epoch=1)
    bridge.speech_interrupted.assert_called_once_with(epoch=1)


def test_run_wires_one_epoch_per_connection():
    from pathlib import Path

    source = (Path(__file__).parents[1] / "src/voice_relay/run.py").read_text()
    assert "BRIDGE.speed = current.speed" in source
    assert "epoch = BRIDGE.gate.new_epoch()" in source
    assert "Tap(BRIDGE, epoch)" in source
    assert "BRIDGE.register(llm, epoch)" in source
    assert "SpokenReply(BRIDGE, epoch)" in source
    assert "Synth(BRIDGE, epoch)" in source.split("watch_speech(", 1)[1].split(
        "transport.output()", 1
    )[0]
    assert "BRIDGE, epoch)" in source.split("watch_speech(", 1)[1].split("transport.output()", 1)[0]
    assert "BRIDGE.attach(worker, epoch)" in source
    assert "operator_started(" not in source and "operator_stopped(" not in source
    ready = source.split("on_client_ready", 1)[1].split("on_client_disconnected", 1)[0]
    assert "BRIDGE.live(epoch)" in ready
    assert "Preamble(BRIDGE, epoch)" in source
    assert "operator_heard(message.content, epoch)" in source


async def test_preamble_reports_streamed_text_to_the_gate():
    from test_bridge import voiced

    bridge, _ = await voiced("s")
    calls = []

    def record(epoch):
        calls.append(epoch)
        return True

    bridge.gate.activity = record
    frames = [
        LLMFullResponseStartFrame(),
        LLMTextFrame("one "),
        LLMTextFrame("two "),
        LLMFullResponseEndFrame(),
    ]
    down, _ = await run_test(Preamble(bridge, bridge.gate.epoch), frames_to_send=frames)
    assert calls == [bridge.gate.epoch] * 2
    assert [frame for frame in down if isinstance(frame, LLMTextFrame)] == frames[1:3]


def test_run_never_disconnects_a_page():
    from pathlib import Path

    source = (Path(__file__).parents[1] / "src/voice_relay/run.py").read_text()
    before = source.split("await runner.run()", 1)[0]
    assert "disconnect(" not in before
    assert "cancel()" not in before.split("on_client_disconnected", 1)[0]
    assert "Reload this page to take it over" in source
    assert "BRIDGE.register(llm, epoch)" in source
    assert "SpokenReply(BRIDGE, epoch)" in source
    assert "Synth(BRIDGE, epoch)" in source


async def test_spoken_reply_from_a_page_that_is_not_live_records_nothing():
    from test_bridge import voiced
    from voice_relay.processors import SpokenReply

    b, _ = await voiced("s")
    processor = SpokenReply(b, 999)
    b.operator_said("Pending live turn")
    before = list(b._exchange)
    down, _ = await run_test(processor, frames_to_send=[
        LLMFullResponseStartFrame(), LLMTextFrame("Other page."), LLMFullResponseEndFrame(),
    ])
    assert list(b._exchange) == before
    assert [f.text for f in down if isinstance(f, LLMTextFrame)] == ["Other page."]


async def test_stale_token_after_a_barge_in_does_not_reopen():
    from unittest.mock import AsyncMock

    from pipecat.frames.frames import InterruptionFrame
    from pipecat.processors.frame_processor import FrameDirection

    from test_bridge import voiced

    b, _ = await voiced("s")
    calls = []
    b.gate.activity = calls.append
    p = Preamble(b, b.gate.epoch)
    p.push_frame = AsyncMock()
    p._start_interruption = AsyncMock()
    for f in (LLMFullResponseStartFrame(), LLMTextFrame("a"), InterruptionFrame(),
              LLMTextFrame("stale")):
        await p.process_frame(f, FrameDirection.DOWNSTREAM)
    assert calls == [b.gate.epoch]


async def test_written_seconds_are_attributed_to_the_next_stop():
    from unittest.mock import Mock, call

    from pipecat.frames.frames import InterruptionFrame, TTSAudioRawFrame, TTSStoppedFrame

    from test_bridge import playback, voiced

    b, _ = await voiced("s")
    b.audio_written = Mock()
    await playback(b)(
        TTSAudioRawFrame(bytes(6400), 16000, 1),
        TTSAudioRawFrame(bytes(28800), 24000, 2),
        TTSStoppedFrame(context_id="x"),
        TTSAudioRawFrame(bytes(6400), 16000, 1),
        InterruptionFrame(),
        TTSAudioRawFrame(bytes(3200), 16000, 1),
        TTSStoppedFrame(context_id="y"),
    )
    assert b.audio_written.call_args_list == [call("x", 0.5), call("y", 0.1)]


async def test_synth_sums_produced_seconds_per_context():
    from unittest.mock import Mock

    from pipecat.frames.frames import TTSAudioRawFrame, TTSStoppedFrame

    from test_bridge import voiced
    from voice_relay.processors import Synth

    b, _ = await voiced("s")
    b.audio_produced = Mock()
    frames = [
        TTSAudioRawFrame(bytes(16000), 16000, 1, context_id="x"),
        TTSAudioRawFrame(bytes(24000), 24000, 1, context_id="x"),
        TTSStoppedFrame(context_id="x"),
    ]
    down, _ = await run_test(Synth(b, b.gate.epoch), frames_to_send=frames)
    assert down == frames
    b.audio_produced.assert_called_once_with("x", 1.0)


async def synth_trace(*events):
    from unittest.mock import Mock

    from pipecat.frames.frames import TTSAudioRawFrame, TTSStoppedFrame

    from voice_relay.processors import Synth

    b = Mock()
    frames = [
        TTSAudioRawFrame(bytes(size), 24000, 1, context_id=ctx)
        if size else TTSStoppedFrame(context_id=ctx)
        for ctx, size in events
    ]
    down, _ = await run_test(Synth(b, 1), frames_to_send=frames)
    return ([c.args for c in b.audio_produced.call_args_list],
            [c.args for c in b.synthesis_failed.call_args_list],
            [f"{type(f).__name__}:{f.context_id}" for f in down])


async def test_missing_stop_closes_the_context_unheard():
    assert await synth_trace(("x", 48000), ("y", 0)) == (
        [("x", 1.0), ("y", 0.0)], [("x", "no stop frame")],
        ["TTSAudioRawFrame:x", "TTSStoppedFrame:x", "TTSStoppedFrame:y"],
    )


async def test_new_context_audio_closes_the_open_one():
    assert await synth_trace(("x", 24000), ("y", 24000), ("y", 0)) == (
        [("x", 0.5), ("y", 0.5)], [("x", "no stop frame")],
        ["TTSAudioRawFrame:x", "TTSStoppedFrame:x", "TTSAudioRawFrame:y", "TTSStoppedFrame:y"],
    )


async def test_late_stop_for_a_closed_context_is_swallowed():
    events = (("x", 24000), ("y", 24000), ("y", 0))
    assert await synth_trace(*events, ("x", 0)) == await synth_trace(*events)


async def test_audio_without_context_joins_the_open_one():
    produced, failed, _ = await synth_trace(("x", 24000), (None, 24000), ("x", 0))
    assert produced == [("x", 1.0)] and not failed


async def test_stale_tap_confirms_its_own_delivery_but_feeds_no_gate_event():
    from unittest.mock import Mock

    from pipecat.frames.frames import TTSStoppedFrame

    from test_bridge import Worker, playback, voiced

    b, _ = await voiced("s")
    old = b.gate.epoch
    send = playback(b)
    b.attach(Worker())
    b.gate.on = Mock()
    b.speech_completed = Mock()
    await send(TTSStoppedFrame(context_id="c"))
    b.gate.on.assert_not_called()
    b.speech_completed.assert_called_once_with("c", epoch=old)


async def test_operator_speech_on_a_stale_page_is_recorded():
    from pipecat.frames.frames import UserStartedSpeakingFrame, UserStoppedSpeakingFrame

    from test_bridge import Worker, playback, voiced
    from voice_relay.gate import State

    b, _ = await voiced("s")
    old = b.gate.epoch
    send = playback(b)
    b.attach(Worker())
    await send(UserStartedSpeakingFrame())
    assert old in b._talking_pages and b.gate.state is State.IDLE
    await send(UserStoppedSpeakingFrame())
    assert old not in b._talking_pages and b.gate.state is State.IDLE


async def test_tap_marks_the_started_context_on_its_first_sample():
    from unittest.mock import Mock, call

    from pipecat.frames.frames import (
        InterruptionFrame,
        TTSAudioRawFrame,
        TTSStartedFrame,
        TTSStoppedFrame,
    )

    from test_bridge import playback
    from test_bridge import spoken as drain
    from test_replay_once import sent_answer

    def audio():
        return TTSAudioRawFrame(bytes(1280), 16000, 1)

    b, w = await sent_answer()
    d, = b._ledger.values()
    b.speech_requested(d.id, "c1")
    b.audio_began = Mock(wraps=b.audio_began)
    send = playback(b)
    await send(TTSStartedFrame(context_id="c1"))
    assert d.began is False
    await send(audio())
    assert d.began is True
    await send(audio())
    b.audio_began.assert_called_once_with("c1", b.gate.epoch)

    for empty in (False, True):
        b, w = await sent_answer()
        b.speech_requested(w.frames[-1].delivery, "c1")
        await b.answer(b.sessions["s"], "B")
        await drain(b)
        b.speech_requested(w.frames[-1].delivery, "c2")
        first, second = b._ledger.values()
        b.audio_began = Mock(wraps=b.audio_began)
        send = playback(b)
        await send(TTSStartedFrame(context_id="c1"))
        if not empty:
            await send(audio())
        await send(TTSStoppedFrame(context_id="c1"), TTSStartedFrame(context_id="c2"), audio())
        assert first.began is not empty and second.began
        contexts = ["c2"] if empty else ["c1", "c2"]
        assert b.audio_began.call_args_list == [call(ctx, b.gate.epoch) for ctx in contexts]

    b, w = await sent_answer()
    b.speech_requested(w.frames[-1].delivery, "c1")
    b.audio_began = Mock(wraps=b.audio_began)
    await playback(b)(TTSStartedFrame(context_id="c1"), InterruptionFrame(), audio())
    b.audio_began.assert_not_called()
    await drain(b)

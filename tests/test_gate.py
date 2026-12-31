import asyncio
import random
from inspect import getsource

import pytest
from loguru import logger
from pipecat.services.tts_service import TTSService
from pipecat.transports.base_output import BaseOutputTransport

from voice_relay import gate as gate_module
from voice_relay.gate import Event, SpeechGate, State


@pytest.fixture
def clock(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(gate_module.time, "monotonic", lambda: clock[0])
    return clock


def gate():
    g = SpeechGate()
    g.reset(1)
    return g


def test_cough_while_idle_releases_after_reply_window(clock):
    for pause in (6, 0):
        clock[0] = 0
        g = gate()
        g.pause = pause
        g.on(Event.OPERATOR_STARTED)
        clock[0] = 1
        g.on(Event.OPERATOR_STOPPED)
        assert g.state is State.REPLY_WINDOW and not g.may_speak()
        clock[0] += gate_module.REPLY_SECONDS
        assert g.may_speak() is (pause == 0)
        assert g.state is State.IDLE
        clock[0] = 7
        assert g.may_speak()


def test_chained_deadlines_resolve_in_one_call(clock):
    g = gate()
    g.on(Event.OPERATOR_STARTED)
    clock[0] = gate_module.OPERATOR_CAP_SECONDS + gate_module.REPLY_SECONDS + 4
    assert g.may_speak() and g.state is State.IDLE
    assert g._operator_stopped_at == gate_module.OPERATOR_CAP_SECONDS


def test_empty_reply_settles_then_opens(clock):
    g = gate()
    g.pause = 0
    g.on(Event.OPERATOR_STOPPED)
    clock[0] = 0.5
    g.on(Event.RESPONSE_STARTED)
    assert g.state is State.DISPATCHER
    clock[0] = 0.6
    g.on(Event.RESPONSE_ENDED)
    assert g.state is State.SETTLING and not g.may_speak()
    clock[0] += gate_module.SETTLE_SECONDS
    assert g.may_speak() and g.state is State.IDLE


def test_cap_never_opens_while_audio_plays(clock):
    g = gate()
    g.on(Event.RESPONSE_STARTED)
    g.on(Event.TTS_REQUESTED, context_id="c")
    for step in range(1, 301):
        clock[0] = step * 0.2
        g.on(Event.BOT_SPEAKING)
        assert not g.may_speak() and g.state is State.DISPATCHER
    g.on(Event.TTS_STOPPED, context_id="c")
    g.on(Event.RESPONSE_ENDED)
    assert g.state is State.SETTLING


def test_cap_releases_a_stuck_response_and_logs(clock):
    g = gate()
    g.pause = 0
    lines = []
    sink = logger.add(lines.append, level="INFO")
    try:
        g.on(Event.RESPONSE_STARTED)
        clock[0] = gate_module.CAP_SECONDS - 0.01
        assert not g.may_speak()
        clock[0] = gate_module.CAP_SECONDS
        assert g.may_speak() and g.state is State.IDLE
        assert len(lines) == 1 and "speech gate: no voice activity" in lines[0]
        assert lines[0].record["level"].name == "INFO"
    finally:
        logger.remove(sink)


def test_audio_after_cap_closes_the_gate_again(clock):
    g = gate()
    g.on(Event.RESPONSE_STARTED)
    clock[0] = gate_module.CAP_SECONDS
    assert g.may_speak()
    g.on(Event.TTS_REQUESTED, context_id="d")
    assert g.state is State.DISPATCHER and not g.may_speak()
    g.on(Event.TTS_STOPPED, context_id="d")
    assert g.state is State.SETTLING and not g.may_speak()
    clock[0] += gate_module.SETTLE_SECONDS
    assert g.may_speak()


def test_second_empty_response_while_audio_plays_keeps_gate_closed():
    g = gate()
    g.on(Event.TTS_REQUESTED, context_id="c")
    g.on(Event.RESPONSE_STARTED)
    g.on(Event.RESPONSE_ENDED)
    assert g.state is State.DISPATCHER
    g.on(Event.TTS_STOPPED, context_id="c")
    assert g.state is State.SETTLING


def test_stale_epoch_events_are_dropped():
    g = gate()
    g.reset(2)
    for event in Event:
        assert not g.on(event, 1, "c")
        assert g.state is State.IDLE and g._open_responses == 0
        assert not g._contexts and not g._talking
    assert g.on(Event.OPERATOR_STARTED, 2)
    assert g.state is State.OPERATOR
    assert g.on(Event.OPERATOR_STOPPED, None)


def test_reset_on_new_connection_clears_everything():
    g = gate()
    g.on(Event.OPERATOR_STOPPED)
    g.on(Event.RESPONSE_STARTED)
    g.on(Event.TTS_REQUESTED, context_id="c")
    g.on(Event.OPERATOR_STARTED)
    g.reset(2)
    assert g.state is State.IDLE and g.epoch == 2
    assert not g._contexts and not g._talking and g._open_responses == 0
    assert g.may_speak()


def test_operator_turn_has_no_short_deadline(clock):
    g = gate()
    g.on(Event.OPERATOR_STARTED)
    for clock[0] in (30, 60, gate_module.OPERATOR_CAP_SECONDS - 0.01):
        assert not g.may_speak() and g.state is State.OPERATOR
    lines = []
    sink = logger.add(lines.append, level="WARNING")
    try:
        clock[0] = gate_module.OPERATOR_CAP_SECONDS
        assert not g.may_speak() and g.state is State.REPLY_WINDOW
        assert g._operator_stopped_at == clock[0]
        assert len(lines) == 1 and lines[0].record["level"].name == "WARNING"
    finally:
        logger.remove(sink)


def test_interruption_clears_pending_output():
    for pair in [(Event.OPERATOR_STARTED, Event.INTERRUPTED),
                 (Event.INTERRUPTED, Event.OPERATOR_STARTED)]:
        g = gate()
        g.on(Event.RESPONSE_STARTED)
        g.on(Event.TTS_REQUESTED, context_id="c")
        for event in pair:
            g.on(event)
        assert g.state is State.OPERATOR
        assert not g._contexts and g._open_responses == 0
        g.on(Event.OPERATOR_STOPPED)
        assert g.state is State.REPLY_WINDOW


def test_tool_call_gap_keeps_the_window_open(clock):
    g = gate()
    g.on(Event.RESPONSE_STARTED)
    g.on(Event.TOOL_CALLED)
    g.on(Event.RESPONSE_ENDED)
    assert g.state is State.REPLY_WINDOW
    g.on(Event.TTS_REQUESTED, context_id="tool-line")
    assert g.state is State.DISPATCHER
    g.on(Event.TTS_STOPPED, context_id="tool-line")
    assert g.state is State.SETTLING
    g.on(Event.RESPONSE_STARTED)
    g.on(Event.RESPONSE_ENDED)
    assert g.state is State.SETTLING
    clock[0] += gate_module.SETTLE_SECONDS
    assert g.may_speak() and g.state is State.IDLE


def test_tool_call_frame_before_start_still_counts():
    g = gate()
    g.on(Event.TOOL_CALLED)
    g.on(Event.RESPONSE_STARTED)
    g.on(Event.RESPONSE_ENDED)
    assert g.state is State.REPLY_WINDOW


def test_asked_opens_a_reply_window(clock):
    g = gate()
    g.pause = 0
    g.on(Event.ASKED)
    assert not g.may_speak()
    silent = gate()
    silent.on(Event.ASKED)
    clock[0] = 0.3
    g.on(Event.RESPONSE_STARTED)
    g.on(Event.ASKED)
    assert g.state is State.DISPATCHER
    g.on(Event.OPERATOR_STARTED)
    g.on(Event.ASKED)
    assert g.state is State.OPERATOR
    clock[0] = gate_module.REPLY_SECONDS
    assert silent.may_speak()


def test_pause_counts_from_the_last_operator_stop(clock):
    g = gate()
    for stop in (1, 10):
        g.on(Event.OPERATOR_STARTED)
        clock[0] = stop
        g.on(Event.OPERATOR_STOPPED)
        # Finish a short reply so only the pause remains at stop + 2.
        g.on(Event.RESPONSE_STARTED)
        g.on(Event.RESPONSE_ENDED)
        clock[0] += 2
        assert not g.may_speak()
        if stop == 1:
            clock[0] = 5
            assert g.may_speak()
    g.pause = 2
    assert g.may_speak()
    g.pause = 4
    clock[0] = 13.99
    assert not g.may_speak()
    clock[0] = 14
    assert g.may_speak()


async def test_wait_wakes_on_event_and_on_deadline(monkeypatch):
    monkeypatch.setattr(gate_module, "REPLY_SECONDS", 0.02)
    monkeypatch.setattr(gate_module, "SETTLE_SECONDS", 0.02)
    g = gate()
    g.pause = 0
    for start, end in [(Event.OPERATOR_STARTED, Event.OPERATOR_STOPPED),
                       (Event.RESPONSE_STARTED, Event.RESPONSE_ENDED)]:
        g.on(start)
        task = asyncio.create_task(g.wait())
        await asyncio.sleep(0.01)
        assert not task.done()
        g.on(end)
        await asyncio.wait_for(task, 0.5)
        assert g.state is State.IDLE


def test_bot_speaking_without_known_context_closes_and_releases():
    g = gate()
    g.on(Event.BOT_SPEAKING)
    assert g.state is State.DISPATCHER
    g.on(Event.BOT_STOPPED)
    assert g.state is State.SETTLING


def test_late_request_after_stop_is_ignored(clock):
    g = gate()
    g.pause = 0
    g.on(Event.TTS_STARTED, context_id="c")
    g.on(Event.TTS_STOPPED, context_id="c")
    assert g.state is State.SETTLING
    g.on(Event.TTS_REQUESTED, context_id="c")
    assert g.state is State.SETTLING and "c" not in g._contexts
    clock[0] += gate_module.SETTLE_SECONDS
    assert g.may_speak()
    g.on(Event.TTS_REQUESTED, context_id="d")
    g.on(Event.INTERRUPTED)
    g.on(Event.TTS_REQUESTED, context_id="d")
    assert g.state is State.SETTLING and not g._contexts
    g.on(Event.TTS_REQUESTED, context_id="e")
    assert g.state is State.DISPATCHER


def test_real_transport_order_bot_stopped_before_tts_stopped():
    stops = [(Event.BOT_STOPPED, None), (Event.TTS_STOPPED, "c")]
    for order in (stops, stops[::-1]):
        g = gate()
        g.on(Event.RESPONSE_STARTED)
        g.on(Event.TTS_REQUESTED, context_id="c")
        g.on(Event.BOT_SPEAKING)
        for event, ctx in order:
            g.on(event, context_id=ctx)
            assert g.state is State.DISPATCHER
        g.on(Event.RESPONSE_ENDED)
        assert g.state is State.SETTLING
    g = gate()
    g.on(Event.TTS_REQUESTED, context_id="s")
    g.on(Event.BOT_SPEAKING)
    g.on(Event.BOT_STOPPED)
    assert g.state is State.DISPATCHER
    g.on(Event.TTS_STOPPED, context_id="s")
    assert g.state is State.SETTLING


def test_pipecat_wake_facts_still_hold():
    from pipecat.processors.frameworks.rtvi.processor import RTVIProcessor
    from pipecat.turns.user_start import WakePhraseUserTurnStartStrategy as Strategy
    from pipecat.turns.user_turn_strategies import UserTurnStrategies

    assert "trigger_reset_aggregation" in getsource(Strategy._process_idle)
    assert "timeout=self._timeout" in getsource(Strategy._timeout_task_handler)
    assert "start" in UserTurnStrategies.__dataclass_fields__
    assert callable(RTVIProcessor.send_server_message)


def test_pipecat_facts_still_hold():
    src = getsource(BaseOutputTransport.MediaSender._audio_task_handler)
    assert src.index("self._handle_frame(frame)") < src.index("self._transport.push_frame(frame)")
    src = getsource(BaseOutputTransport.MediaSender._handle_frame)
    assert "TTSStoppedFrame" in src and "_bot_stopped_speaking" in src
    src = getsource(BaseOutputTransport.process_frame)
    assert src.index("InterruptionFrame") < src.index("self._handle_frame(frame)")
    src = getsource(TTSService._handle_llm_response_end)
    assert src.index("flush()") < src.index("_audio_context_manager.put_frame(frame)")
    src = getsource(TTSService._handle_llm_response_start)
    assert "_audio_context_manager.put_frame(frame)" in src


def test_on_quiet_fires_when_dispatcher_output_ends():
    calls = []
    g = SpeechGate(on_quiet=lambda: calls.append(g.state))
    g.on(Event.RESPONSE_STARTED)
    g.on(Event.RESPONSE_ENDED)
    assert calls == [State.SETTLING]
    g.on(Event.TTS_REQUESTED, context_id="c")
    g.on(Event.TTS_STOPPED, context_id="c")
    assert calls == [State.SETTLING] * 2
    g.on(Event.RESPONSE_STARTED)
    g.on(Event.OPERATOR_STARTED)
    assert calls == [State.SETTLING, State.SETTLING, State.OPERATOR]


def test_random_sequences_never_stick(clock):
    rng = random.Random(7)
    for _ in range(200):
        g = gate()
        for _ in range(40):
            clock[0] += rng.uniform(0, 3)
            event = rng.choice([*Event, None])
            epoch = rng.choice((1, 2, None))
            if event is None:
                g.activity(epoch)
            else:
                g.on(event, epoch, rng.choice("abc"))
            assert g._open_responses >= 0
        clock[0] += (gate_module.OPERATOR_CAP_SECONDS + gate_module.CAP_SECONDS
                     + gate_module.REPLY_SECONDS + gate_module.SETTLE_SECONDS + 4 + 1)
        assert g.may_speak(), g.describe()


def test_text_activity_extends_the_cap(clock):
    g = gate()
    g.on(Event.RESPONSE_STARTED)
    for t in range(5, 61, 5):
        clock[0] = t
        assert g.activity(1) is True
        assert not g.may_speak() and g.state is State.DISPATCHER
    clock[0] = 60 + gate_module.CAP_SECONDS - 0.1
    assert not g.may_speak()
    clock[0] += 0.2
    assert g.may_speak()
    assert g.state is State.IDLE


def test_stale_text_activity_does_not_extend_the_cap(clock):
    g = gate()
    g.on(Event.RESPONSE_STARTED)
    clock[0] = gate_module.CAP_SECONDS - 1
    assert g.activity(99) is False
    clock[0] += 2
    assert g.may_speak()


def test_pipecat_output_rechunks_without_context_and_flushes_before_stop():
    sender = BaseOutputTransport.MediaSender
    chunks = getsource(sender.handle_audio_frame)
    assert "cls(audio, sample_rate=" in chunks and "context_id" not in chunks
    stop = getsource(sender.handle_tts_stopped)
    assert stop.index("_enqueue_flushed_audio_buffer") < stop.index("_audio_queue.put(frame)")
    assert "if push_downstream:" in getsource(sender._audio_task_handler)


def test_text_after_cap_release_recloses_even_with_a_context_pending(clock):
    g = gate()
    g.on(Event.RESPONSE_STARTED)
    clock[0] = 20.1
    g.on(Event.TTS_REQUESTED, context_id="p")
    clock[0] = 21
    g.activity(1)
    count = g._open_responses
    clock[0] = 22
    g.on(Event.TTS_STOPPED, context_id="p")
    clock[0] = 23.6
    assert not g.may_speak() and g.state is State.DISPATCHER and count == 1
    g.on(Event.RESPONSE_ENDED)
    assert g.state is State.SETTLING


def test_text_before_the_start_reaches_the_tap_counts_once(clock):
    g = gate()
    g.on(Event.INTERRUPTED)
    assert g.state is State.SETTLING
    g.activity(1)
    assert g.state is State.DISPATCHER and g._open_responses == 1
    g.on(Event.RESPONSE_STARTED)
    assert g._open_responses == 1
    g.on(Event.RESPONSE_ENDED)
    assert g.state is State.SETTLING


def test_pipecat_output_chunk_is_forty_ms():
    from pipecat.transports.base_transport import TransportParams

    assert TransportParams().audio_out_10ms_chunks == 4


def test_pipecat_audio_context_items_carry_errors_and_stops():
    assert "isinstance(item, ErrorFrame)" in getsource(TTSService._push_audio_context_item)
    assert "TTSStoppedFrame(context_id=context_id)" in getsource(TTSService._end_audio_context)


def test_pipecat_quiet_context_ends_by_timeout_sentinel():
    source = getsource(TTSService._next_audio_context_item)
    assert "TimeoutError" in source and "self._stop_frame_timeout_s" in source
    assert "append_to_audio_context(context_id, None)" in getsource(TTSService.remove_audio_context)


def test_pipecat_tts_audio_carries_context_and_transport_takes_any_stop():
    from pipecat.frames.frames import TTSAudioRawFrame

    assert "context_id" in TTSAudioRawFrame.__dataclass_fields__
    assert "await self.push_frame(item)" in getsource(TTSService._push_audio_context_item)
    assert "await self._handle_frame(frame)" in getsource(BaseOutputTransport.process_frame)
    route = getsource(BaseOutputTransport._handle_frame)
    assert ("elif isinstance(frame, TTSStoppedFrame):\n"
            "            await sender.handle_tts_stopped(frame)") in route


def test_pipecat_tts_started_travels_in_order_with_the_audio():
    from pipecat.frames.frames import ControlFrame, TTSStartedFrame

    start = "append_to_audio_context(context_id, TTSStartedFrame(context_id=context_id))"
    assert start in getsource(TTSService)
    assert issubclass(TTSStartedFrame, ControlFrame)
    assert TTSStartedFrame(context_id="x").pts is None
    route = getsource(BaseOutputTransport._handle_frame)
    assert "TTSStartedFrame" not in route
    timed = route.index("elif frame.pts:")
    assert timed < route.index("await sender.handle_sync_frame(frame)", timed)
    sync = getsource(BaseOutputTransport.MediaSender.handle_sync_frame)
    assert "await self._audio_queue.put(frame)" in sync


def test_pipecat_interruption_worker_frame_becomes_an_interruption():
    import pipecat.pipeline.worker as worker_module
    from pipecat.frames.frames import InterruptionWorkerFrame, WorkerSystemFrame

    source = getsource(worker_module)
    assert "elif isinstance(frame, InterruptionWorkerFrame):" in source
    assert "await self._pipeline.queue_frame(InterruptionFrame())" in source
    assert issubclass(InterruptionWorkerFrame, WorkerSystemFrame)

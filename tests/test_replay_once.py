from __future__ import annotations

import asyncio
from collections import deque
from unittest.mock import AsyncMock, Mock, call

import pytest
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.utils.frame_queue import FrameQueue

from test_bridge import Worker, confirm, playback, reconnect, spoken, voiced
from voice_relay import bridge as module
from voice_relay import gate as gate_module
from voice_relay.bridge import Speech
from voice_relay.gate import Event, State
from voice_relay.services import watch_speech


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setattr(gate_module, "SETTLE_SECONDS", 0)
    monkeypatch.setattr(gate_module, "REPLY_SECONDS", 0)


def texts(worker):
    return [frame.text for frame in worker.frames if isinstance(frame, TTSSpeakFrame)]


async def test_barge_in_replays_answer_once():
    bridge, worker = await voiced("shop")
    bridge.operator_pause = 0
    bridge.gate.on(Event.RESPONSE_STARTED)
    await bridge.answer(bridge.sessions["shop"], "done")
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    text = texts(worker)[0]
    feed_id = bridge.feed.last_id()
    assert feed_id is not None
    d, = bridge._ledger.values()
    assert (d.state, d.text, d.feed_id, d.replayed) == ("sent", text, feed_id, False)
    bridge.speech_requested(worker.frames[-1].delivery, "c1")
    assert d.state == "playing" and d.context_id == "c1"
    bridge.audio_began("c1")
    bridge.speech_interrupted("c1")
    assert len(bridge._queue) == 1
    item = bridge._queue[0]
    assert isinstance(item, Speech) and item.kind == "replay" and item.replayed
    assert item.text == text and item.feed_id == feed_id
    worker.frames.clear()
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    assert texts(worker) == [text]
    bridge.detach(worker)


async def test_second_barge_in_drops_replay():
    bridge, worker = await voiced("shop")
    bridge.operator_pause = 0
    bridge.gate.on(Event.RESPONSE_STARTED)
    await bridge.answer(bridge.sessions["shop"], "done")
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    bridge.speech_requested(worker.frames[-1].delivery, "c1")
    bridge.audio_began("c1")
    bridge.speech_interrupted("c1")
    worker.frames.clear()
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    bridge.speech_requested(worker.frames[-1].delivery, "c2")
    bridge.audio_began("c2")
    bridge.speech_interrupted("c2")
    assert bridge._queue == []
    worker.frames.clear()
    await asyncio.sleep(0)
    assert texts(worker) == []
    bridge.detach(worker)


async def test_speech_completed_clears_context():
    bridge, worker = await voiced("shop")
    bridge.gate.on(Event.RESPONSE_STARTED)
    await bridge.answer(bridge.sessions["shop"], "done")
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    await confirm(bridge, worker, "c1")
    assert not bridge._ledger
    bridge.speech_interrupted("c1")
    assert bridge._queue == []
    bridge.detach(worker)


async def test_dispatcher_tts_ignored():
    bridge, worker = await voiced("shop")
    stops = await synthesize_offline(bridge, [
        LLMFullResponseStartFrame(), LLMTextFrame("Dispatcher."), LLMFullResponseEndFrame(),
    ])
    assert len(stops) == 1 and not bridge._ledger
    bridge.speech_interrupted("c3")
    assert bridge._queue == []
    bridge.detach(worker)


async def test_watch_speech_forwards_interruption():
    bridge = module.Bridge(interval=0, linked_delay=3600)
    seen: list[str] = []
    bridge.speech_interrupted = lambda context_id=None, epoch=None: seen.append(context_id)
    settings = OpenAITTSService.Settings(model="gpt-4o-mini-tts", voice="alloy")
    tts = OpenAITTSService(api_key="none", settings=settings)
    watch_speech(tts, bridge, bridge.gate.epoch)
    await tts.on_audio_context_interrupted("x")
    assert seen == ["x"]
    assert not bridge._ledger

async def test_three_cut_contexts_keep_their_order():
    bridge, worker = await voiced("s")
    answers = ["first answer", "second answer", "third answer"]
    for answer in answers:
        await bridge.answer(bridge.sessions["s"], answer)
    await spoken(bridge)
    for i, frame in enumerate((f for f in worker.frames if isinstance(f, TTSSpeakFrame)), 1):
        bridge.speech_requested(frame.delivery, f"c{i}")
        bridge.audio_began(f"c{i}")
    for context in ("c1", "c2", "c3"):
        bridge.speech_interrupted(context)
    assert [item.text for item in bridge._queue] == answers
    assert all(item.replayed for item in bridge._queue)
    await spoken(bridge)
    bridge.detach(worker)


async def test_unrequested_item_stays_sent_through_a_cut():
    bridge, worker = await voiced("s")
    for answer in ("A", "B"):
        await bridge.answer(bridge.sessions["s"], answer)
    await spoken(bridge)
    first = next(f for f in worker.frames if isinstance(f, TTSSpeakFrame))
    bridge.speech_requested(first.delivery, "a")
    bridge.audio_began("a")
    bridge.speech_interrupted("a")
    assert [item.text for item in bridge._queue] == ["A"]
    assert bridge._queue[0].replayed
    sent, = bridge._ledger.values()
    assert sent.text == "B" and sent.state == "sent"
    await spoken(bridge)
    bridge.detach(worker)


def offline_tts(bridge):
    tts = watch_speech(OpenAITTSService(api_key="offline"), bridge, bridge.gate.epoch)
    queue = FrameQueue()
    tts.get_clock = SystemClock
    tts.push_frame = queue.put
    return tts, queue


async def test_sweep_from_tts_hooks_keeps_order():
    bridge, worker = await voiced("s")
    tts, _ = offline_tts(bridge)
    for context in "AB":
        await bridge.deliver(Speech("answer", context, feed_id=1))
        bridge.speech_requested(worker.frames[-1].delivery, context)
    await tts.create_audio_context("A")
    await tts.create_audio_context("B")
    await tts._interrupt_audio_contexts()
    assert [item.text for item in bridge._queue] == ["A", "B"]
    await spoken(bridge)
    bridge.detach(worker)


async def test_replay_is_still_once():
    bridge, worker = await voiced("s")
    await bridge.deliver(Speech("answer", "A", feed_id=1))
    bridge.speech_requested(worker.frames.pop().delivery, "c")
    bridge.audio_began("c")
    bridge.speech_interrupted("c")
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    assert texts(worker) == ["A"]
    bridge.speech_requested(worker.frames[-1].delivery, "c9")
    bridge.audio_began("c9")
    bridge.speech_interrupted()
    assert bridge._queue == []
    await spoken(bridge)
    assert texts(worker) == ["A"]
    bridge.detach(worker)


async def test_completed_synthesis_is_not_completed_playback():
    bridge, worker = await voiced("s")
    tts, queue = offline_tts(bridge)
    await bridge.deliver(Speech("answer", "A", feed_id=1))
    bridge.speech_requested(worker.frames.pop().delivery, "c")
    await tts.create_audio_context("c")
    audio = TTSAudioRawFrame(bytes(48000), 24000, 1, context_id="c")
    await tts.append_to_audio_context("c", audio)
    await tts.remove_audio_context("c")
    await tts._handle_audio_context("c")
    assert queue.qsize() == 1
    assert [d.context_id for d in bridge._ledger.values()] == ["c"]

    from voice_relay.processors import Tap

    played = Tap(bridge, bridge.gate.epoch)
    played.push_frame = AsyncMock()
    played._start_interruption = AsyncMock()
    await played.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
    assert [item.text for item in bridge._queue] == ["A"]
    await spoken(bridge)
    bridge.detach(worker)

    bridge, worker = await voiced("s")
    await bridge.deliver(Speech("answer", "A", feed_id=1))
    bridge.speech_requested(worker.frames.pop().delivery, "c")
    bridge.audio_produced("c", 1.0)
    await playback(bridge)(TTSAudioRawFrame(bytes(32000), 16000, 1),
                           TTSStoppedFrame(context_id="c"))
    assert not bridge._ledger
    assert bridge._queue == []
    bridge.detach(worker)


async def test_watch_speech_no_longer_wraps_completed():
    bridge = Mock()
    tts, _ = offline_tts(bridge)
    assert tts.on_audio_context_completed.__func__ is type(tts).on_audio_context_completed
    await tts.on_audio_context_interrupted("x")
    bridge.speech_interrupted.assert_called_once_with("x", bridge.gate.epoch)


async def test_tts_request_hook_runs_before_dispatch_returns():
    tts = OpenAITTSService(api_key="offline")
    bridge = Mock()
    bridge.live.return_value = True
    watch_speech(tts, bridge, 1)
    await tts._call_event_handler("on_tts_request", "ctx1", "hello")
    bridge.speech_requested.assert_not_called()
    bridge.gate.on.assert_called_once_with(Event.TTS_REQUESTED, 1, "ctx1")
    assert tts._event_handlers["on_tts_request"].is_sync is True
    from voice_relay.processors import ProjectSpeakFrame

    stops = await synthesize_offline(bridge, [ProjectSpeakFrame("hello", delivery=17)])
    bridge.speech_requested.assert_called_once_with(17, stops[0], bridge.gate.epoch)


async def test_real_tts_request_reaches_the_gate():
    bridge, worker = await voiced("s")
    tts = watch_speech(OpenAITTSService(api_key="offline"), bridge, bridge.gate.epoch)
    await tts._call_event_handler("on_tts_request", "ctx1", "hello")
    assert bridge.gate.state is State.DISPATCHER
    assert bridge.gate._contexts == {"ctx1"}
    stale = watch_speech(OpenAITTSService(api_key="offline"), bridge, 999)
    await stale._call_event_handler("on_tts_request", "ctx2", "hello")
    assert bridge.gate._contexts == {"ctx1"}
    assert not bridge._ledger
    bridge.detach(worker)


async def test_end_to_end_tts_turn_through_a_real_pipeline():
    from pipecat.tests.utils import run_test

    bridge, worker = await voiced("s")
    tts = watch_speech(OpenAITTSService(api_key="offline"), bridge, bridge.gate.epoch)

    async def synthesize(text, context_id):
        yield TTSAudioRawFrame(bytes(3200), 24000, 1, context_id=context_id)

    tts.run_tts = synthesize
    down, _ = await run_test(tts, frames_to_send=[
        LLMFullResponseStartFrame(), LLMTextFrame("Hello there."), LLMFullResponseEndFrame(),
    ])
    assert [type(frame).__name__ for frame in down] == [
        "LLMFullResponseStartFrame", "AggregatedTextFrame", "TTSStartedFrame",
        "TTSAudioRawFrame", "TTSTextFrame", "TTSStoppedFrame", "LLMFullResponseEndFrame",
    ]
    assert down[-2].context_id in bridge.gate._contexts
    assert not bridge._ledger
    bridge.detach(worker)


async def test_interrupted_answer_replays_once_after_recovery_turn(monkeypatch):
    monkeypatch.setattr(gate_module, "REPLY_SECONDS", 0.02)
    monkeypatch.setattr(gate_module, "SETTLE_SECONDS", 0.02)
    bridge, worker = await voiced("s")
    bridge.operator_pause = 0
    await bridge.answer(bridge.sessions["s"], "done")
    await spoken(bridge)
    bridge.speech_requested(worker.frames[-1].delivery, "c1")
    bridge.gate.on(Event.TTS_REQUESTED, context_id="c1")  # Old bridge has no gate.
    send = playback(bridge)
    bridge.audio_began("c1")
    await send(UserStartedSpeakingFrame(), InterruptionFrame())
    assert [item.text for item in bridge._queue] == ["done"]
    assert bridge.gate.state is State.OPERATOR
    await asyncio.sleep(0)
    assert texts(worker) == ["done"]
    await send(UserStoppedSpeakingFrame(), LLMFullResponseStartFrame(),
               TTSStartedFrame(context_id="r"), TTSStoppedFrame(context_id="r"),
               LLMFullResponseEndFrame())
    await asyncio.wait_for(spoken(bridge), 0.5)
    assert texts(worker) == ["done", "done"]
    bridge.speech_requested(worker.frames[-1].delivery, "c2")
    bridge.audio_began("c2")
    bridge.speech_interrupted("c2")
    assert bridge._queue == []
    bridge.detach(worker)


async def test_disconnect_mid_playback_returns_answer_to_catchup():
    b, w = await voiced("s")
    await b.answer(b.sessions["s"], "A")
    await spoken(b)
    b.speech_requested(w.frames[-1].delivery, "c")
    b.detach(w)
    assert [i[1:4] for i in b._missed] == [("answer", "s", "A")]
    n = Worker()
    b.attach(n)
    await b.replay()
    assert len(texts(n)) == 1 and "A" in texts(n)[0]


async def test_new_page_during_playback_leaves_the_answer_to_its_page():
    b, w = await sent_answer()
    old = b.gate.epoch
    b.speech_requested(w.frames[-1].delivery, "c")
    b.attach(Worker())
    d, = b._ledger.values()
    assert d.epoch == old and not b._missed
    b.detach(w)
    assert missed(b) == ["A"]
    await b.drain_background()
    await spoken(b)


async def test_played_item_is_not_returned_to_catchup():
    b, w = await voiced("s")
    await b.answer(b.sessions["s"], "A")
    await spoken(b)
    await confirm(b, w, "c")
    b.detach(w)
    assert list(b._missed) == []

    # The same answer must survive a disconnect without the completion signal.
    n = Worker()
    b.attach(n)
    await b.answer(b.sessions["s"], "A")
    await spoken(b)
    b.speech_requested(n.frames[-1].delivery, "next")
    b.detach(n)
    assert [i[1:4] for i in b._missed] == [("answer", "s", "A")]


async def test_update_batch_in_flight_at_disconnect_is_remembered():
    b, w = await voiced("s")
    await b.update(b.sessions["s"], "done", "finished", None, False)
    await spoken(b)
    b.speech_requested(w.frames[-1].delivery, "c")
    b.detach(w)
    assert [i[1:3] for i in b._missed] == [("update-done", "s")]


async def test_catchup_briefing_in_flight_at_disconnect_keeps_its_items():
    b, w = await voiced("s")
    b._remember("answer", "s", "done")
    items, b._missed = b._missed, deque(maxlen=500)
    await b._deliver_catchup(items)
    await spoken(b)
    b.speech_requested(w.frames[-1].delivery, "c")
    b.detach(w)
    assert list(b._missed) == list(items)


async def test_twenty_one_interrupted_answers_all_replay():
    b, w = await voiced("s")
    for i in range(21):
        await b.answer(b.sessions["s"], str(i))
    await spoken(b)
    assert len(texts(w)) == 21
    for i, f in enumerate(f for f in w.frames if isinstance(f, TTSSpeakFrame)):
        b.speech_requested(f.delivery, f"c{i}")
    b.speech_interrupted()
    assert len(b._queue) == 21
    assert any(item.text == "0" for item in b._queue)


async def synthesize_offline(bridge, frames, after=None):
    from pipecat.tests.utils import run_test

    tts = watch_speech(OpenAITTSService(api_key="offline"), bridge, bridge.gate.epoch)

    async def synthesize(text, context_id):
        yield TTSAudioRawFrame(bytes(3200), 24000, 1, context_id=context_id)

    tts.run_tts = synthesize
    process = tts.process_frame

    async def observe(frame, direction):
        await process(frame, direction)
        if after and isinstance(frame, TTSSpeakFrame):
            after(frame)

    tts.process_frame = observe
    down, _ = await run_test(tts, frames_to_send=frames)
    return [f.context_id for f in down if isinstance(f, TTSStoppedFrame)]


async def test_project_frame_is_claimed_by_identity():
    b, w = await voiced("s")
    await b.answer(b.sessions["s"], "x")
    await spoken(b)
    snapshots = []

    def snapshot(frame):
        d = b._ledger[frame.delivery]
        snapshots.append((d.state, d.context_id))

    stops = await synthesize_offline(b, [w.frames[-1]], snapshot)
    assert len(stops) == 1
    assert snapshots[0][1] == stops[0]
    assert snapshots == [("playing", stops[0])]


async def test_dispatcher_sentence_never_claims_project_speech():
    b, w = await voiced("s", "t")
    await b.answer(b.sessions["s"], "First.")
    await b.answer(b.sessions["t"], "Done.")
    await spoken(b)
    await synthesize_offline(b, [
        LLMFullResponseStartFrame(), LLMTextFrame("Done."), LLMFullResponseEndFrame(),
    ])
    # With two linked sessions the actual queued text includes the project name.
    await synthesize_offline(b, [
        LLMFullResponseStartFrame(), LLMTextFrame("t: Done."), LLMFullResponseEndFrame(),
    ])
    assert [d.state for d in b._ledger.values()] == ["sent", "sent"]
    await synthesize_offline(b, [f for f in w.frames if isinstance(f, TTSSpeakFrame)])
    assert [d.state for d in b._ledger.values()] == ["playing", "playing"]
    assert len({d.context_id for d in b._ledger.values()}) == 2
    b.detach(w)
    assert [i[3] for i in b._missed] == ["First.", "Done."]


async def sent_answer():
    b, w = await voiced("s")
    await b.answer(b.sessions["s"], "A")
    await spoken(b)
    return b, w


async def test_restored_old_answer_does_not_replace_newer_held_answer():
    b, w = await voiced("s")
    await b.answer(b.sessions["s"], "old")
    await spoken(b)
    await b.hold(None)
    await b.answer(b.sessions["s"], "new")
    b.detach(w)
    assert [i[3] for i in b._missed] == ["new"]


async def test_cut_answer_survives_a_disconnect_before_its_replay():
    b, w = await sent_answer()
    b.speech_requested(w.frames[-1].delivery, "c")
    b.speech_interrupted("c")
    b.detach(w)
    await spoken(b)
    assert [i[3] for i in b._missed] == ["A"] and not b._ledger
    briefing = texts(await reconnect(b))
    assert len(briefing) == 1 and "A" in briefing[0]


async def test_two_hundred_and_one_cut_answers_all_replay():
    b, w = await voiced("s")
    for i in range(201):
        await b.answer(b.sessions["s"], str(i))
    await spoken(b)
    for i, f in enumerate(f for f in w.frames if isinstance(f, TTSSpeakFrame)):
        b.speech_requested(f.delivery, f"c{i}")
    b.speech_interrupted()
    assert len(b._queue) == 201 and b._queue[0].text == "0"
    await spoken(b)


async def test_nothing_is_tracked_while_the_drain_waits_without_a_worker():
    b, w = await voiced("s")
    b.gate.on(Event.RESPONSE_STARTED)
    await b.answer(b.sessions["s"], "A")
    await asyncio.sleep(0)
    b.detach(w)
    await spoken(b)
    assert [i[3] for i in b._missed] == ["A"]
    assert not b._ledger


async def test_skipped_sent_delivery_is_restored_not_lost():
    b, w = await voiced("s", "t")
    await b.answer(b.sessions["s"], "First.")
    await b.answer(b.sessions["t"], "Done.")
    await spoken(b)
    b.speech_requested(w.frames[-1].delivery, "c")
    assert [i[3] for i in b._missed] == ["First."]
    assert list(b._ledger) == [w.frames[-1].delivery]


async def test_stop_without_audio_restores_the_item():
    b, w = await sent_answer()
    await confirm(b, w, "c", produced=0.0, written=0)
    assert [i[3] for i in b._missed] == ["A"] and not b._ledger


async def test_short_written_audio_restores_the_item():
    for written, expected in ((0.5, ["A"]), (1.995, []), (2.02, [])):
        b, w = await sent_answer()
        await confirm(b, w, "c", produced=2.0, written=written)
        assert [i[3] for i in b._missed] == expected
        assert not b._ledger


async def test_ledger_states_and_release():
    b, w = await sent_answer()
    d, = b._ledger.values()
    assert d.state == "sent" and d.epoch == b.gate.epoch
    b.speech_requested(w.frames[-1].delivery, "c")
    assert d.state == "playing" and d.context_id == "c"
    await confirm(b, w, "c")
    assert not b._ledger
    item = Speech("answer", "B", missed=("answer", "s", "B"))
    assert await b.deliver(item)
    b.attach(Worker())
    assert len(b._ledger) == 1 and not b._missed
    b.detach(w)
    assert not b._ledger
    assert list(b._missed) == [(item.at, "answer", "s", "B", item.wall)]
    await b.drain_background()
    await spoken(b)


def missed(b):
    return [i[3] for i in b._missed]


async def test_short_answer_with_nothing_written_is_restored():
    b, w = await sent_answer()
    await confirm(b, w, "c", produced=0.24, written=0)
    assert missed(b) == ["A"] and not b._ledger


async def test_more_than_one_lost_chunk_is_restored():
    for produced, written, expected in ((0.601, 0.52, ["A"]), (0.601, 0.60, []), (0.6, 0.64, [])):
        b, w = await sent_answer()
        await confirm(b, w, "c", produced=produced, written=written)
        assert missed(b) == expected and not b._ledger


async def test_straddling_chunk_does_not_confirm_a_short_answer():
    b, w = await sent_answer()
    await confirm(b, w, "c", produced=0.31, written=0.04)
    assert missed(b) == ["A"]


async def two_requests():
    b, w = await voiced("s", "t")
    for session, text, ctx in (("s", "First", "x"), ("t", "Second", "y")):
        await b.answer(b.sessions[session], text)
        await spoken(b)
        b.context_requested(ctx, b.gate.epoch)
        b.speech_requested(w.frames[-1].delivery, ctx)
    return b, w


async def test_missing_stop_restores_both_answers():
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.tests.utils import run_test

    from voice_relay.processors import Synth, Tap

    b, _ = await two_requests()
    ep = b.gate.epoch
    await run_test(Pipeline([Synth(b, ep), Tap(b, ep)]), frames_to_send=[
        TTSAudioRawFrame(bytes(48000), 24000, 1, context_id="x"), TTSStoppedFrame(context_id="y"),
    ])
    assert not b._ledger and missed(b) == ["First", "Second"]


async def test_synthesis_error_restores_the_answer():
    from pipecat.frames.frames import ErrorFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.tests.utils import run_test
    from pipecat.transports.base_output import BaseOutputTransport
    from pipecat.transports.base_transport import TransportParams

    from voice_relay.processors import Synth, Tap

    class Out(BaseOutputTransport):
        start = BaseOutputTransport.set_transport_ready

        async def write_audio_frame(self, frame):
            return True

    async def synthesize(text, context_id):
        yield TTSAudioRawFrame(bytes(24000), 24000, 1, context_id=context_id)
        yield ErrorFrame("truncated")

    b, w = await sent_answer()
    ep = b.gate.epoch
    b.synthesis_failed = Mock(wraps=b.synthesis_failed)
    tts = watch_speech(OpenAITTSService(api_key="offline"), b, ep)
    tts.run_tts = synthesize
    out = Out(TransportParams(audio_out_enabled=True, audio_out_sample_rate=24000,
                              audio_out_end_silence_secs=0))
    await run_test(Pipeline([tts, Synth(b, ep), out, Tap(b, ep)]), frames_to_send=[w.frames[-1]])
    assert missed(b) == ["A"] and not b._ledger
    assert any(c.args[1] == "tts error" for c in b.synthesis_failed.call_args_list)


async def test_short_synthesis_for_a_long_text_is_restored():
    b, w = await voiced("s")
    text = "x" * 300
    for seconds, expected in ((1.0, [text]), (9.0, [])):
        await b.answer(b.sessions["s"], text)
        await spoken(b)
        d, = b._ledger.values()
        await confirm(b, w, str(seconds), produced=seconds)
        assert missed(b) == expected
        assert d.failed == ("short synthesis" if expected else None)


async def test_floor_follows_the_speed():
    b, w = await voiced("s")
    assert b.speed == 1.0
    await b.update_prefs(2.0, "alloy")
    assert b.speed == 2.0
    await b.answer(b.sessions["s"], "x" * 300)
    await spoken(b)
    await confirm(b, w, "c", produced=4.5)
    assert not b._missed and not b._ledger


async def test_tts_push_error_marks_the_playing_delivery():
    b, w = await sent_answer()
    tts = watch_speech(OpenAITTSService(api_key="offline"), b, b.gate.epoch)
    tts.push_frame = AsyncMock()
    b.speech_requested(w.frames[-1].delivery, "c")
    await tts.push_error("boom")
    assert b._ledger[w.frames[-1].delivery].failed == "tts error"


async def test_older_playing_delivery_is_restored_at_the_next_stop():
    b, w = await two_requests()
    await confirm(b, w, "y")
    assert not b._ledger and missed(b) == ["First"]


async def test_dispatcher_stop_sweeps_an_older_dead_delivery():
    b, w = await voiced("s")
    await b.answer(b.sessions["s"], "First")
    await spoken(b)
    b.speech_requested(w.frames[-1].delivery, "x")
    b.context_requested("d", b.gate.epoch)
    await playback(b)(TTSStoppedFrame(context_id="d"))
    assert missed(b) == ["First"] and not b._ledger


async def test_sweep_follows_request_order_not_dict_order():
    b, w = await two_requests()
    first, second = b._ledger.values()
    b._ledger = dict(reversed(b._ledger.items()))
    frame = next(f for f in w.frames if getattr(f, "delivery", None) == first.id)
    await confirm(b, w, "x", frame=frame)
    assert list(b._ledger.values()) == [second] and second.state == "playing"
    assert not b._missed and first.seq < second.seq


async def test_in_flight_answer_finishes_on_the_page_it_was_sent_to():
    b, w = await sent_answer()
    ep = b.gate.epoch
    n = Worker()
    b.attach(n)
    assert not b._missed and len(b._ledger) == 1
    await confirm(b, w, "c", epoch=ep)
    assert not b._ledger and not b._missed
    b.detach(n)
    await b.drain_background()
    await spoken(b)
    assert not any("While you were away" in text for text in texts(w))


async def test_in_flight_answer_returns_when_its_page_drops():
    b, w = await sent_answer()
    b.attach(Worker())
    b.detach(w)
    assert missed(b) == ["A"] and not b._ledger
    await b.drain_background()
    await spoken(b)


async def two_pages():
    b, w = await voiced("t", "s")
    await b.answer(b.sessions["t"], "A")
    await spoken(b)
    old = b.gate.epoch
    b.speech_requested(w.frames[-1].delivery, "x")
    n = Worker()
    b.attach(n)
    await b.answer(b.sessions["s"], "B")
    await spoken(b)
    b.speech_requested(n.frames[-1].delivery, "y")
    await b.answer(b.sessions["s"], "C")
    await spoken(b)
    return b, old


async def test_barge_in_cuts_only_playing_items_of_the_live_page():
    b, old = await two_pages()
    b.speech_interrupted(epoch=b.gate.epoch)
    assert [i.text for i in b._queue] == ["s: B"]
    x, sent = b._ledger.values()
    assert x.epoch == old and x.context_id == "x"
    assert sent.state == "sent" and sent.text == "s: C"
    await spoken(b)


async def test_barge_in_on_a_stale_page_restores_its_playing_items():
    b, old = await two_pages()
    b.speech_interrupted(epoch=old)
    assert missed(b) == ["A"] and not b._queue
    y, sent = b._ledger.values()
    assert y.context_id == "y" and sent.state == "sent" and sent.text == "s: C"


async def test_sent_frame_after_a_cut_is_claimed_normally():
    b, w = await sent_answer()
    frame = w.frames[-1]
    b.speech_interrupted()
    assert frame.delivery in b._ledger and not b._queue
    b.speech_requested(frame.delivery, "c")
    assert b._ledger[frame.delivery].state == "playing"
    await confirm(b, w, "c", frame=frame)
    assert not b._ledger and not b._missed and texts(w).count("A") == 1


async def test_cut_replay_on_a_stale_page_is_dropped_not_restored():
    b, w = await sent_answer()
    old = b.gate.epoch
    b.speech_requested(w.frames[-1].delivery, "x")
    b.audio_began("x")
    b.speech_interrupted()
    await spoken(b)
    b.speech_requested(w.frames[-1].delivery, "r")
    b.attach(Worker())
    b.audio_began("r")
    b.speech_interrupted(epoch=old)
    assert not b._missed and not b._ledger and not b._queue


async def test_context_that_went_quiet_is_restored():
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.tests.utils import run_test
    from pipecat.transports.base_output import BaseOutputTransport
    from pipecat.transports.base_transport import TransportParams

    from voice_relay.processors import Synth, Tap

    class Out(BaseOutputTransport):
        start = BaseOutputTransport.set_transport_ready

        async def write_audio_frame(self, frame):
            return True

    async def synthesize(text, context_id):
        yield TTSAudioRawFrame(bytes(48000), 24000, 1, context_id=context_id)
        await asyncio.sleep(0.05)
        yield TTSAudioRawFrame(bytes(9600), 24000, 1, context_id=context_id)

    b, w = await sent_answer()
    ep = b.gate.epoch
    b.synthesis_failed = Mock(wraps=b.synthesis_failed)
    tts = watch_speech(OpenAITTSService(api_key="offline"), b, ep)
    tts._stop_frame_timeout_s = 0.02
    tts.run_tts = synthesize
    out = Out(TransportParams(audio_out_enabled=True, audio_out_sample_rate=24000,
                              audio_out_end_silence_secs=0))
    await run_test(Pipeline([tts, Synth(b, ep), out, Tap(b, ep)]), frames_to_send=[w.frames[-1]])
    assert missed(b) == ["A"] and not b._ledger
    assert any(c.args[1] == "went quiet" for c in b.synthesis_failed.call_args_list)


async def test_unheard_answer_on_a_stale_page_is_briefed_on_the_live_page():
    b, w = await sent_answer()
    ep = b.gate.epoch
    n = Worker()
    b.attach(n)
    await b.replay()
    await spoken(b)
    assert not texts(n)
    await confirm(b, w, "c", epoch=ep, written=0)
    await b.drain_background()
    await spoken(b)
    assert len(texts(n)) == 1
    assert "While you were away" in texts(n)[0] and "A" in texts(n)[0]
    assert missed(b) == []


async def test_stop_with_an_unknown_stamp_sweeps_nothing():
    b, _ = await two_requests()
    for i in range(600):
        b.context_requested(f"k{i}", b.gate.epoch)
    await playback(b)(TTSStoppedFrame(context_id="zz"))
    assert [d.state for d in b._ledger.values()] == ["playing", "playing"]
    assert missed(b) == []
    assert len(b._ctx_seq) <= 512


async def test_floor_uses_the_speed_of_the_page_that_spoke():
    b, w = await voiced("s")
    text = "x" * 300
    await b.answer(b.sessions["s"], text)
    await spoken(b)
    ep = b.gate.epoch
    b.attach(Worker())
    await b.update_prefs(2.0, "alloy")
    await confirm(b, w, "c", epoch=ep, produced=4.5)
    assert missed(b) == [text]
    await b.drain_background()
    await spoken(b)


async def test_cut_before_the_first_sample_keeps_the_replay():
    b, w = await sent_answer()
    b.speech_requested(w.frames[-1].delivery, "c1")
    b.speech_interrupted("c1")
    assert [i.replayed for i in b._queue] == [False]
    assert b._queue[0].unheard_cuts == 1
    assert b._queue[0].restore is not None
    await spoken(b)
    b.speech_requested(w.frames[-1].delivery, "c2")
    b.audio_began("c2")
    b.speech_interrupted("c2")
    assert [i.replayed for i in b._queue] == [True]
    await spoken(b)
    b.speech_requested(w.frames[-1].delivery, "c3")
    b.audio_began("c3")
    b.speech_interrupted("c3")
    assert b._queue == []


async def test_three_unheard_cuts_then_the_fourth_counts():
    b, w = await sent_answer()
    for n in range(1, 6):
        ctx = f"c{n}"
        b.speech_requested(w.frames[-1].delivery, ctx)
        b.speech_interrupted(ctx)
        if n <= 3:
            assert b._queue[0].unheard_cuts == n
            assert not b._queue[0].replayed
        elif n == 4:
            assert b._queue[0].replayed
        else:
            assert b._queue == []
        await spoken(b)


async def test_unheard_cut_on_a_stale_page_restores_even_a_replay():
    b, w = await sent_answer()
    old = b.gate.epoch
    b.speech_requested(w.frames[-1].delivery, "x")
    b.speech_interrupted()
    await spoken(b)
    b.speech_requested(w.frames[-1].delivery, "r")
    b.attach(Worker())
    b.speech_interrupted(epoch=old)
    assert missed(b) == ["A"]
    assert not b._ledger and not b._queue


async def test_real_pipeline_marks_began_before_the_stop():
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.tests.utils import run_test
    from pipecat.transports.base_output import BaseOutputTransport
    from pipecat.transports.base_transport import TransportParams

    from voice_relay.processors import Synth, Tap

    class Out(BaseOutputTransport):
        start = BaseOutputTransport.set_transport_ready

        async def write_audio_frame(self, frame):
            return True

    async def synthesize(text, context_id):
        yield TTSAudioRawFrame(bytes(24000), 24000, 1, context_id=context_id)

    b, w = await sent_answer()
    d, = b._ledger.values()
    ep = b.gate.epoch
    events = Mock()
    events.began = Mock(wraps=b.audio_began)
    events.completed = Mock(wraps=b.speech_completed)
    b.audio_began = events.began
    b.speech_completed = events.completed
    tts = watch_speech(OpenAITTSService(api_key="offline"), b, ep)
    tts.run_tts = synthesize
    out = Out(TransportParams(audio_out_enabled=True, audio_out_sample_rate=24000,
                              audio_out_end_silence_secs=0))
    await run_test(Pipeline([tts, Synth(b, ep), out, Tap(b, ep)]), frames_to_send=[w.frames[-1]])
    assert d.context_id is not None
    assert events.mock_calls == [
        call.began(d.context_id, ep), call.completed(d.context_id, epoch=ep),
    ]
    assert missed(b) == [] and not b._ledger

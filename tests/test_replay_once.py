from __future__ import annotations

import asyncio
from collections import deque
from unittest.mock import AsyncMock, Mock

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
    bridge.speech_interrupted("c1")
    worker.frames.clear()
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    bridge.speech_requested(worker.frames[-1].delivery, "c2")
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
    bridge.speech_interrupted = lambda context_id: seen.append(context_id)  # type: ignore[method-assign]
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
    for context in ("c1", "c2", "c3"):
        bridge.speech_interrupted(context)
    assert [item.text for item in bridge._queue] == answers
    assert all(item.replayed for item in bridge._queue)
    await spoken(bridge)
    bridge.detach(worker)


async def test_unrequested_item_is_replayed_too():
    bridge, worker = await voiced("s")
    for answer in ("A", "B"):
        await bridge.answer(bridge.sessions["s"], answer)
    await spoken(bridge)
    first = next(f for f in worker.frames if isinstance(f, TTSSpeakFrame))
    bridge.speech_requested(first.delivery, "a")
    bridge.speech_interrupted("a")
    assert [item.text for item in bridge._queue] == ["A", "B"]
    assert all(item.replayed for item in bridge._queue)
    assert not bridge._ledger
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
    bridge.speech_interrupted("c")
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    assert texts(worker) == ["A"]
    bridge.speech_requested(worker.frames[-1].delivery, "c9")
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
    bridge.speech_interrupted.assert_called_once_with("x")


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
    bridge.speech_requested.assert_called_once_with(17, stops[0])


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


async def test_new_page_during_playback_returns_answer_to_catchup():
    b, w = await voiced("s")
    await b.answer(b.sessions["s"], "A")
    await spoken(b)
    b.speech_requested(w.frames[-1].delivery, "c")
    n = Worker()
    b.attach(n)
    await b.replay()
    b.detach(w)
    assert len(texts(n)) == 1 and "A" in texts(n)[0]
    assert not b._missed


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
    first = next(f for f in w.frames if isinstance(f, TTSSpeakFrame))
    b.speech_requested(first.delivery, "c")
    b.speech_interrupted("c")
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
    first = next(f for f in w.frames if isinstance(f, TTSSpeakFrame))
    b.speech_requested(first.delivery, "c")
    b.speech_interrupted("c")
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
    for written, expected in ((0.5, ["A"]), (1.8, []), (2.02, [])):
        b, w = await sent_answer()
        await confirm(b, w, "c", produced=2.0, written=written)
        assert [i[3] for i in b._missed] == expected
        assert not b._ledger


async def test_request_after_interruption_pulls_the_replay_back():
    b, w = await sent_answer()
    b.speech_interrupted()
    b.speech_requested(w.frames[-1].delivery, "c")
    assert not b._queue
    d, = b._ledger.values()
    assert d.state == "playing" and d.context_id == "c"
    await confirm(b, w, "c")
    await spoken(b)
    assert not b._ledger and not b._missed and texts(w) == ["A"]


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
    b.detach(w)
    assert not b._ledger
    assert list(b._missed) == [(item.at, "answer", "s", "B", item.wall)]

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

from test_bridge import Worker, playback, spoken, voiced
from voice_relay import bridge as module
from voice_relay import gate as gate_module
from voice_relay.bridge import Speech, Tracked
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
    assert [(t.key, t.text, t.feed_id, t.replayed) for t in bridge._announced] == [
        (bridge._replay_once_key(text), text, feed_id, False)
    ]
    bridge.tts_requested("c1", text)
    assert {k: (t.text, t.feed_id, t.replayed) for k, t in bridge._contexts.items()} == {
        "c1": (text, feed_id, False)
    }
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
    text = texts(worker)[0]
    bridge.tts_requested("c1", text)
    bridge.speech_interrupted("c1")
    worker.frames.clear()
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    bridge.tts_requested("c2", text)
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
    text = texts(worker)[0]
    bridge.tts_requested("c1", text)
    bridge.speech_completed("c1")
    assert bridge._contexts == {}
    bridge.speech_interrupted("c1")
    assert bridge._queue == []
    bridge.detach(worker)


async def test_dispatcher_tts_ignored():
    bridge, worker = await voiced("shop")
    bridge.tts_requested("c3", "some Dispatcher sentence")
    assert bridge._contexts == {}
    bridge.speech_interrupted("c3")
    assert bridge._queue == []
    bridge.detach(worker)


async def test_detach_clears_maps():
    bridge, worker = await voiced("shop")
    bridge._announced.append(Tracked("x", "x", 1, False, restore=None))
    bridge._contexts["c1"] = Tracked("x", "x", 1, False, restore=None)
    bridge.detach(worker)
    assert bridge._announced == []
    assert bridge._contexts == {}
    assert list(bridge._missed) == []
    bridge.speech_interrupted("c1")
    assert bridge._queue == []
    bridge.detach(worker)


async def test_tts_prepared_text_still_matches_announced():
    bridge, worker = await voiced("shop")
    bridge.operator_pause = 0
    bridge.gate.on(Event.RESPONSE_STARTED)
    await bridge.answer(bridge.sessions["shop"], "done")
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    text = texts(worker)[0]
    feed_id = bridge.feed.last_id()
    prepared = f"  **{text}**  "
    bridge.tts_requested("c1", prepared)
    assert {k: (t.text, t.feed_id, t.replayed) for k, t in bridge._contexts.items()} == {
        "c1": (text, feed_id, False)
    }
    bridge.speech_interrupted("c1")
    assert len(bridge._queue) == 1
    assert bridge._queue[0].replayed
    worker.frames.clear()
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    bridge.tts_requested("c2", text)
    bridge.speech_interrupted("c2")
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

async def test_dispatcher_sentence_cannot_claim_a_replay():
    bridge, worker = await voiced("s")
    bridge.operator_pause = 0
    await bridge.answer(bridge.sessions["s"], "Deployment approved.")
    await spoken(bridge)
    bridge.tts_requested("dispatcher", "Approved.")
    assert bridge._contexts == {}
    assert bridge._queue == []
    assert len(bridge._announced) == 1
    # The interruption then sweeps even unrequested announcements.
    bridge.speech_interrupted("dispatcher")
    assert [item.text for item in bridge._queue] == ["Deployment approved."]
    await spoken(bridge)
    bridge.detach(worker)


async def test_short_dispatcher_word_never_matches():
    bridge, worker = await voiced("s")
    bridge._track_speech("Workspace: the build is done.", 7)
    bridge.tts_requested("llm-turn-9", "Done.")
    assert bridge._contexts == {}
    bridge.detach(worker)


async def test_fallback_still_covers_a_rewritten_long_text():
    bridge, worker = await voiced("s")
    text = "a" * 39 + "."
    bridge._track_speech(text, 3)
    bridge._track_speech(text + " More.", 4)
    bridge.tts_requested("c", text[:-1])
    assert bridge._contexts["c"].feed_id == 3
    bridge.detach(worker)


async def test_repeated_wording_tracks_both():
    bridge, worker = await voiced("s")
    await bridge.answer(bridge.sessions["s"], "Done")
    await bridge.answer(bridge.sessions["s"], "DONE")
    await spoken(bridge)
    assert len(bridge._announced) == 2
    bridge.tts_requested("1", "Done")
    bridge.tts_requested("2", "DONE")
    assert bridge._contexts["1"].text == "Done"
    assert bridge._contexts["2"].text == "DONE"
    assert bridge._contexts["1"].feed_id != bridge._contexts["2"].feed_id
    bridge.detach(worker)


async def test_three_cut_contexts_keep_their_order():
    bridge, worker = await voiced("s")
    answers = ["first answer", "second answer", "third answer"]
    for answer in answers:
        await bridge.answer(bridge.sessions["s"], answer)
    await spoken(bridge)
    for i, answer in enumerate(answers, 1):
        bridge.tts_requested(f"c{i}", answer)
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
    bridge.tts_requested("a", "A")
    bridge.speech_interrupted("a")
    assert [item.text for item in bridge._queue] == ["A", "B"]
    assert all(item.replayed for item in bridge._queue)
    assert bridge._announced == []
    assert bridge._contexts == {}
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
    bridge._contexts.update(
        {
            x: Tracked(bridge._replay_once_key(x), x, i, False, restore=None)
            for i, x in enumerate("AB")
        }
    )
    await tts.create_audio_context("A")
    await tts.create_audio_context("B")
    await tts._interrupt_audio_contexts()
    assert [item.text for item in bridge._queue] == ["A", "B"]
    await spoken(bridge)
    bridge.detach(worker)


async def test_replay_is_still_once():
    bridge, worker = await voiced("s")
    bridge._contexts["c"] = Tracked("a", "A", 1, False, restore=None)
    bridge.speech_interrupted("c")
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    assert texts(worker) == ["A"]
    bridge.tts_requested("c9", "A")
    bridge.speech_interrupted()
    assert bridge._queue == []
    await spoken(bridge)
    assert texts(worker) == ["A"]
    bridge.detach(worker)


async def test_completed_synthesis_is_not_completed_playback():
    bridge, worker = await voiced("s")
    tts, queue = offline_tts(bridge)
    bridge._contexts["c"] = Tracked("a", "A", 1, False, restore=None)
    await tts.create_audio_context("c")
    audio = TTSAudioRawFrame(bytes(48000), 24000, 1, context_id="c")
    await tts.append_to_audio_context("c", audio)
    await tts.remove_audio_context("c")
    await tts._handle_audio_context("c")
    assert queue.qsize() == 1
    assert bridge._contexts == {"c": Tracked("a", "A", 1, False, restore=None)}

    from voice_relay.processors import Tap

    played = Tap(bridge, bridge.gate.epoch)
    played.push_frame = AsyncMock()
    played._start_interruption = AsyncMock()
    await played.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
    assert [item.text for item in bridge._queue] == ["A"]
    await spoken(bridge)
    bridge.detach(worker)

    bridge, worker = await voiced("s")
    bridge._contexts["c"] = Tracked("a", "A", 1, False, restore=None)
    played = Tap(bridge, bridge.gate.epoch)
    played.push_frame = AsyncMock()
    await played.process_frame(TTSStoppedFrame(context_id="c"), FrameDirection.DOWNSTREAM)
    assert bridge._contexts == {}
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
    bridge.tts_requested.assert_called_once_with("ctx1", "hello")
    bridge.gate.on.assert_called_once_with(Event.TTS_REQUESTED, 1, "ctx1")
    assert tts._event_handlers["on_tts_request"].is_sync is True


async def test_real_tts_request_reaches_the_gate():
    bridge, worker = await voiced("s")
    tts = watch_speech(OpenAITTSService(api_key="offline"), bridge, bridge.gate.epoch)
    await tts._call_event_handler("on_tts_request", "ctx1", "hello")
    assert bridge.gate.state is State.DISPATCHER
    assert bridge.gate._contexts == {"ctx1"}
    stale = watch_speech(OpenAITTSService(api_key="offline"), bridge, 999)
    await stale._call_event_handler("on_tts_request", "ctx2", "hello")
    assert bridge.gate._contexts == {"ctx1"}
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
    bridge.detach(worker)


async def test_interrupted_answer_replays_once_after_recovery_turn(monkeypatch):
    monkeypatch.setattr(gate_module, "REPLY_SECONDS", 0.02)
    monkeypatch.setattr(gate_module, "SETTLE_SECONDS", 0.02)
    bridge, worker = await voiced("s")
    bridge.operator_pause = 0
    await bridge.answer(bridge.sessions["s"], "done")
    await spoken(bridge)
    bridge.tts_requested("c1", "done")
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
    bridge.tts_requested("c2", "done")
    bridge.speech_interrupted("c2")
    assert bridge._queue == []
    bridge.detach(worker)


async def test_disconnect_mid_playback_returns_answer_to_catchup():
    b, w = await voiced("s")
    await b.answer(b.sessions["s"], "A")
    await spoken(b)
    b.tts_requested("c", "A")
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
    b.tts_requested("c", "A")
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
    b.tts_requested("c", "A")
    b.speech_completed("c")
    b.detach(w)
    assert list(b._missed) == []

    # The same answer must survive a disconnect without the completion signal.
    n = Worker()
    b.attach(n)
    await b.answer(b.sessions["s"], "A")
    await spoken(b)
    b.tts_requested("next", "A")
    b.detach(n)
    assert [i[1:4] for i in b._missed] == [("answer", "s", "A")]


async def test_update_batch_in_flight_at_disconnect_is_remembered():
    b, w = await voiced("s")
    await b.update(b.sessions["s"], "done", "finished", None, False)
    await spoken(b)
    b.tts_requested("c", texts(w)[0])
    b.detach(w)
    assert [i[1:3] for i in b._missed] == [("update-done", "s")]


async def test_catchup_briefing_in_flight_at_disconnect_keeps_its_items():
    b, w = await voiced("s")
    b._remember("answer", "s", "done")
    items, b._missed = b._missed, deque(maxlen=500)
    await b._deliver_catchup(items)
    await spoken(b)
    b.tts_requested("c", texts(w)[0])
    b.detach(w)
    assert list(b._missed) == list(items)


async def test_twenty_one_interrupted_answers_all_replay():
    b, w = await voiced("s")
    for i in range(21):
        await b.answer(b.sessions["s"], str(i))
    await spoken(b)
    assert len(texts(w)) == 21
    b.tts_requested("c", "0")
    b.speech_interrupted("c")
    assert len(b._queue) == 21
    assert any(item.text == "0" for item in b._queue)


async def test_skipped_announcements_are_dropped_on_the_next_match():
    b, _ = await voiced("s")
    b._track_speech("alpha one two", 1)
    b._track_speech("bravo three four", 2)
    b._track_speech("charlie five six", 3)
    b.tts_requested("x", "bravo three four")
    assert len(b._announced) == 1
    assert b._contexts["x"].text == "bravo three four"
    assert [t.text for t in b._announced] == ["charlie five six"]

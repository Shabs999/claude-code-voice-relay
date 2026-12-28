from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    InterruptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.utils.frame_queue import FrameQueue

from test_bridge import spoken, voiced
from voice_relay import bridge as module
from voice_relay.bridge import Speech
from voice_relay.services import watch_speech


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setattr(module, "QUIET_SECONDS", 0)
    monkeypatch.setattr(module, "REPLY_SECONDS", 0)


def texts(worker):
    return [frame.text for frame in worker.frames if isinstance(frame, TTSSpeakFrame)]


async def test_barge_in_replays_answer_once():
    bridge, worker = await voiced("shop")
    bridge.operator_pause = 0
    bridge._quiet.clear()
    await bridge.answer(bridge.sessions["shop"], "done")
    bridge._quiet.set()
    await spoken(bridge)
    text = texts(worker)[0]
    feed_id = bridge.feed.last_id()
    assert feed_id is not None
    assert bridge._announced == [(bridge._replay_once_key(text), text, feed_id, False)]
    bridge.tts_requested("c1", text)
    assert bridge._contexts == {"c1": (text, feed_id, False)}
    bridge.speech_interrupted("c1")
    assert len(bridge._queue) == 1
    item = bridge._queue[0]
    assert isinstance(item, Speech) and item.kind == "replay" and item.replayed
    assert item.text == text and item.feed_id == feed_id
    worker.frames.clear()
    bridge._quiet.set()
    await spoken(bridge)
    assert texts(worker) == [text]
    bridge.detach(worker)


async def test_second_barge_in_drops_replay():
    bridge, worker = await voiced("shop")
    bridge.operator_pause = 0
    bridge._quiet.clear()
    await bridge.answer(bridge.sessions["shop"], "done")
    bridge._quiet.set()
    await spoken(bridge)
    text = texts(worker)[0]
    bridge.tts_requested("c1", text)
    bridge.speech_interrupted("c1")
    worker.frames.clear()
    bridge._quiet.set()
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
    bridge._quiet.clear()
    await bridge.answer(bridge.sessions["shop"], "done")
    bridge._quiet.set()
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
    bridge._announced.append(("x", "x", 1, False))
    bridge._contexts["c1"] = ("x", 1, False)
    bridge.detach(worker)
    assert bridge._announced == []
    assert bridge._contexts == {}
    bridge.speech_interrupted("c1")
    assert bridge._queue == []
    bridge.detach(worker)


async def test_tts_prepared_text_still_matches_announced():
    bridge, worker = await voiced("shop")
    bridge.operator_pause = 0
    bridge._quiet.clear()
    await bridge.answer(bridge.sessions["shop"], "done")
    bridge._quiet.set()
    await spoken(bridge)
    text = texts(worker)[0]
    feed_id = bridge.feed.last_id()
    prepared = f"  **{text}**  "
    bridge.tts_requested("c1", prepared)
    assert bridge._contexts == {"c1": (text, feed_id, False)}
    bridge.speech_interrupted("c1")
    assert len(bridge._queue) == 1
    assert bridge._queue[0].replayed
    worker.frames.clear()
    bridge._quiet.set()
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
    tts = watch_speech(OpenAITTSService(api_key="none", settings=settings), bridge)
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
    assert bridge._contexts["c"][1] == 3
    bridge.detach(worker)


async def test_repeated_wording_tracks_both():
    bridge, worker = await voiced("s")
    await bridge.answer(bridge.sessions["s"], "Done")
    await bridge.answer(bridge.sessions["s"], "DONE")
    await spoken(bridge)
    assert len(bridge._announced) == 2
    bridge.tts_requested("1", "Done")
    bridge.tts_requested("2", "DONE")
    assert bridge._contexts["1"][0] == "Done"
    assert bridge._contexts["2"][0] == "DONE"
    assert bridge._contexts["1"][1] != bridge._contexts["2"][1]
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
    tts = watch_speech(OpenAITTSService(api_key="offline"), bridge)
    queue = FrameQueue()
    tts.get_clock = SystemClock
    tts.push_frame = queue.put
    return tts, queue


async def test_sweep_from_tts_hooks_keeps_order():
    bridge, worker = await voiced("s")
    tts, _ = offline_tts(bridge)
    bridge._contexts.update({x: (x, i, False) for i, x in enumerate("AB")})
    await tts.create_audio_context("A")
    await tts.create_audio_context("B")
    await tts._interrupt_audio_contexts()
    assert [item.text for item in bridge._queue] == ["A", "B"]
    await spoken(bridge)
    bridge.detach(worker)


async def test_replay_is_still_once():
    bridge, worker = await voiced("s")
    bridge._contexts["c"] = ("A", 1, False)
    bridge.speech_interrupted("c")
    bridge._quiet.set()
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
    bridge._contexts["c"] = ("A", 1, False)
    await tts.create_audio_context("c")
    audio = TTSAudioRawFrame(bytes(48000), 24000, 1, context_id="c")
    await tts.append_to_audio_context("c", audio)
    await tts.remove_audio_context("c")
    await tts._handle_audio_context("c")
    assert queue.qsize() == 1
    assert bridge._contexts == {"c": ("A", 1, False)}

    from voice_relay.processors import Played

    played = Played(bridge)
    played.push_frame = AsyncMock()
    played._start_interruption = AsyncMock()
    await played.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
    assert [item.text for item in bridge._queue] == ["A"]
    await spoken(bridge)
    bridge.detach(worker)

    bridge, worker = await voiced("s")
    bridge._contexts["c"] = ("A", 1, False)
    played = Played(bridge)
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

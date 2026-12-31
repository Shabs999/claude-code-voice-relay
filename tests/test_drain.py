from __future__ import annotations

import asyncio
from collections import deque

import pytest
from pipecat.frames.frames import TTSSpeakFrame

from test_bridge import Worker, spoken, voiced
from voice_relay import gate as gate_module
from voice_relay.bridge import Speech
from voice_relay.gate import Event


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setattr(gate_module, "SETTLE_SECONDS", 0)
    monkeypatch.setattr(gate_module, "REPLY_SECONDS", 0)


def texts(worker):
    return [frame.text for frame in worker.frames if isinstance(frame, TTSSpeakFrame)]


async def test_answer_waits_for_dispatcher():
    bridge, worker = await voiced("shop", "api")
    bridge.gate.on(Event.RESPONSE_STARTED)
    assert await bridge.answer(bridge.sessions["shop"], "done")
    await asyncio.sleep(0)
    assert texts(worker) == []
    assert bridge.state()[0]["queued_updates"] == 0
    assert isinstance(bridge._queue[0], Speech)
    assert bridge._queue[0].feed_id == bridge.feed.last_id()
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    assert texts(worker) == ["shop: done"]
    bridge.detach(worker)


async def test_arrival_order_and_update_feed_ids():
    bridge, worker = await voiced("shop", "api")
    shop, api = bridge.sessions["shop"], bridge.sessions["api"]
    bridge.gate.on(Event.RESPONSE_STARTED)
    await bridge.update(shop, "needs-you", "question", None, False)
    assert bridge._queue[0].feed_id == bridge.feed.last_id()
    await bridge.answer(api, "answer")
    await bridge.update(shop, "done", "finished", None, False)
    await bridge.waiting(api, "approve")
    assert bridge.state()[0]["queued_updates"] == 2
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    assert texts(worker) == [
        "shop: question", "api: answer", "shop: finished",
        "api waits for your OK at the screen to approve.",
    ]
    bridge.detach(worker)


async def test_detach_queued_answer_replayed_once():
    bridge, worker = await voiced("shop")
    bridge.gate.on(Event.RESPONSE_STARTED)
    await bridge.answer(bridge.sessions["shop"], "done")
    bridge.detach(worker)
    await spoken(bridge)
    assert texts(worker) == []
    assert [item[1:4] for item in bridge._missed] == [("answer", "shop", "done")]
    second = Worker()
    bridge.attach(second)
    await bridge.replay()
    await bridge.replay()
    assert len(texts(second)) == 1 and "done" in texts(second)[0]
    bridge.detach(second)


async def test_hold_preserves_answer_and_pending_catchup():
    bridge, worker = await voiced("shop")
    bridge.gate.on(Event.RESPONSE_STARTED)
    await bridge.answer(bridge.sessions["shop"], "new answer")
    bridge._remember("waiting", "shop", "approve")
    items, bridge._missed = bridge._missed, deque(maxlen=500)
    assert await bridge._deliver_catchup(items)
    await bridge.hold(None)
    assert {item[3] for item in bridge._missed} == {"new answer", "approve"}
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    assert texts(worker) == []
    await bridge.release()
    await spoken(bridge)
    assert len(texts(worker)) == 1
    assert all(word in texts(worker)[0] for word in ("new answer", "approve"))
    bridge.detach(worker)


async def test_replay_enqueued_before_quiet_and_pending_window():
    bridge, worker = await voiced("shop")
    event = bridge.feed.record_answer(bridge.sessions["shop"], "replay me")
    assert await bridge.replay_feed(event.id) is None
    bridge.gate.on(Event.RESPONSE_STARTED)
    await asyncio.sleep(0)
    assert texts(worker) == []
    assert await bridge.replay_feed(event.id) == "busy"
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    assert texts(worker) == ["replay me"]
    # The preceding reply ended, so the replay's own playback now keeps it busy.
    assert bridge._pending_replay_until == 0
    bridge.gate.on(Event.TTS_REQUESTED, context_id="replay")
    assert await bridge.replay_feed(event.id) == "busy"
    bridge.gate.on(Event.TTS_STOPPED, context_id="replay")
    assert await bridge.replay_feed(event.id) is None
    await spoken(bridge)
    bridge.detach(worker)


async def test_replay_spoken_while_held():
    bridge, worker = await voiced("shop")
    event = bridge.feed.record_answer(bridge.sessions["shop"], "held replay")
    await bridge.hold(60)
    assert await bridge.replay_feed(event.id) is None
    bridge.gate.on(Event.RESPONSE_STARTED)
    await asyncio.sleep(0)
    assert texts(worker) == []
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    assert texts(worker) == ["held replay"]
    await bridge.release()
    bridge.detach(worker)


async def test_replay_survives_hold_and_plays():
    bridge, worker = await voiced("shop")
    event = bridge.feed.record_answer(bridge.sessions["shop"], "queued replay")
    assert await bridge.replay_feed(event.id) is None
    await bridge.hold(60)
    assert isinstance(bridge._queue[0], Speech)
    assert bridge._queue[0].kind == "replay"
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    assert texts(worker) == ["queued replay"]
    await bridge.release()
    bridge.detach(worker)


async def test_held_update_still_held_after_replay():
    bridge, worker = await voiced("shop")
    shop = bridge.sessions["shop"]
    replay_event = bridge.feed.record_answer(shop, "only replay")
    await bridge.hold(60)
    await bridge.update(shop, "done", "held update", None, False)
    assert await bridge.replay_feed(replay_event.id) is None
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    assert texts(worker) == ["only replay"]
    await bridge.release()
    await spoken(bridge)
    assert any("held update" in t for t in texts(worker))
    bridge.detach(worker)


async def test_catchup_detach_restores_items():
    bridge, worker = await voiced("shop")
    bridge._remember("answer", "shop", "done")
    items, bridge._missed = bridge._missed, deque(maxlen=500)
    assert await bridge._deliver_catchup(items)
    bridge.detach(worker)
    await spoken(bridge)
    assert list(bridge._missed) == list(items)
    assert texts(worker) == []


async def test_automatic_replay_is_dropped_by_hold():
    bridge, worker = await voiced("s")
    await bridge.answer(bridge.sessions["s"], "answer")
    await spoken(bridge)
    bridge.speech_requested(worker.frames[-1].delivery, "c8")
    bridge.audio_began("c8")
    bridge.speech_interrupted("c8")
    worker.frames.clear()
    await bridge.hold(60)
    await spoken(bridge)
    assert [i[3] for i in bridge._missed] == ["answer"]
    assert bridge._queue == []
    assert texts(worker) == []
    assert bridge.held()
    await bridge.release()
    bridge.detach(worker)


async def test_automatic_replay_queued_while_held_stays_silent():
    bridge, worker = await voiced("s")
    await bridge.hold(None)
    await bridge.deliver(Speech("answer", "auto", feed_id=1))
    bridge.speech_requested(worker.frames.pop().delivery, "c")
    bridge.audio_began("c")
    bridge.speech_interrupted("c")
    await spoken(bridge)
    assert texts(worker) == []
    assert bridge._queue == []
    bridge.detach(worker)


async def test_tapped_replay_during_hold_is_tracked():
    bridge, worker = await voiced("s")
    await bridge.hold(None)
    event = bridge.feed.record_answer(bridge.sessions["s"], "tap")
    await bridge.replay_feed(event.id)
    await spoken(bridge)
    assert texts(worker) == ["tap"]
    assert len(bridge._ledger) == 1
    bridge.speech_requested(worker.frames[-1].delivery, "d")
    bridge.audio_began("d")
    bridge.speech_interrupted("d")
    await spoken(bridge)
    assert bridge._queue == []
    assert texts(worker) == ["tap"]
    assert bridge.held()
    bridge.detach(worker)


async def test_tapped_replay_during_hold_waits_for_dispatcher(monkeypatch):
    monkeypatch.setattr(gate_module, "SETTLE_SECONDS", 0.02)
    bridge, worker = await voiced("s")
    await bridge.hold(None)
    event = bridge.feed.record_answer(bridge.sessions["s"], "tap")
    bridge.gate.on(Event.RESPONSE_STARTED)  # Old bridge has no gate.
    assert await bridge.replay_feed(event.id) == "busy"
    bridge.gate.on(Event.RESPONSE_ENDED)
    await asyncio.sleep(0.03)
    assert await bridge.replay_feed(event.id) is None
    await spoken(bridge)
    assert texts(worker) == ["tap"] and bridge.held()
    bridge.detach(worker)


async def test_failing_queue_frame_restores_and_keeps_draining():
    class FailingOnce(Worker):
        failed = False

        async def queue_frame(self, frame):
            if isinstance(frame, TTSSpeakFrame) and not self.failed:
                self.failed = True
                raise RuntimeError("offline")
            await super().queue_frame(frame)

    b, _ = await voiced("s")
    w = FailingOnce()
    b.attach(w)
    for text in ("first", "second"):
        await b.answer(b.sessions["s"], text)
    await spoken(b)
    assert [i[3] for i in b._missed] == ["first"]
    assert texts(w) == ["second"] and b._speaker.done()


async def test_hold_keeps_a_cut_item_for_the_catchup():
    b, w = await voiced("s")
    await b.answer(b.sessions["s"], "A")
    await spoken(b)
    b.speech_requested(w.frames[-1].delivery, "c")
    b.audio_began("c")
    b.speech_interrupted("c")
    await b.hold(60)
    assert not b._queue and [i[3] for i in b._missed] == ["A"]
    await b.release()
    await spoken(b)
    assert len(texts(w)) == 2 and "A" in texts(w)[-1]


async def test_untracked_speech_never_enters_the_ledger():
    b, w = await voiced("s")
    assert await b.deliver(Speech("note", "hello"))
    assert type(w.frames[-1]) is TTSSpeakFrame and not b._ledger


async def test_promotion_note_is_spoken_under_hold():
    b, w = await voiced("s")
    await b.hold(None)
    n = Worker()
    b.attach(n)
    b.detach(n)
    await b.drain_background()
    await spoken(b)
    assert texts(w) == ["This page has the voice link now."] and not b._queue


async def test_identical_answer_survives_a_broken_queue_under_hold(monkeypatch):
    b, w = await voiced("s")
    await b.hold(None)
    await b.answer(b.sessions["s"], "A")

    original = w.queue_frame

    async def fail_once(frame):
        monkeypatch.setattr(w, "queue_frame", original)
        raise OSError("offline")

    monkeypatch.setattr(w, "queue_frame", fail_once)
    with pytest.raises(OSError):
        await b.answer(b.sessions["s"], "A")
    assert [i[3] for i in b._missed] == ["A"]


async def test_unheard_cut_under_hold_is_restored_not_spoken():
    from test_replay_once import sent_answer

    b, w = await sent_answer()
    b.speech_requested(w.frames[-1].delivery, "c")
    b.speech_interrupted("c")
    assert b._queue[0].replayed is False
    await b.hold(60)
    assert b._queue == []
    assert [i[3] for i in b._missed] == ["A"]
    await spoken(b)
    assert texts(w) == ["A"]
    await b.release()
    await spoken(b)
    _, catchup = texts(w)
    assert catchup.startswith("While you were away") and "A" in catchup


async def test_tapped_replay_still_speaks_under_hold():
    b, w = await voiced("s")
    await b.answer(b.sessions["s"], "A")
    await spoken(b)
    fid = b.feed.last_id()
    await b.hold(60)
    assert await b.replay_feed(fid) is None
    await spoken(b)
    assert len(texts(w)) == 2 and "A" in texts(w)[-1]
    await b.release()

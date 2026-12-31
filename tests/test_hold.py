from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from pipecat.frames.frames import TTSSpeakFrame

from test_bridge import spoken, voiced
from voice_relay import bridge as module
from voice_relay import gate as gate_module
from voice_relay import routes, settings
from voice_relay.bridge import Bridge
from voice_relay.gate import Event
from voice_relay.processors import Microphone


def texts(worker):
    return [frame.text for frame in worker.frames if isinstance(frame, TTSSpeakFrame)]


class Worker:
    turn_tracking_observer = None

    def __init__(self):
        self.frames = []

    async def queue_frame(self, frame):
        self.frames.append(frame)


@pytest.fixture
def bridge(monkeypatch):
    monkeypatch.setattr(gate_module, "SETTLE_SECONDS", 0)
    monkeypatch.setattr(gate_module, "REPLY_SECONDS", 0)
    result = Bridge(interval=0)
    result.sessions.link("one", "one", "")
    return result


async def test_new_answer_does_not_overtake_expired_hold_catchup(monkeypatch):
    monkeypatch.setattr(gate_module, "SETTLE_SECONDS", 0)
    monkeypatch.setattr(gate_module, "REPLY_SECONDS", 0)
    bridge, worker = await voiced("s")
    s = bridge.sessions["s"]
    await bridge.hold(None)
    await bridge.answer(s, "first")
    bridge._hold_until = 0
    await bridge.answer(s, "second")
    await asyncio.sleep(0)
    await spoken(bridge)
    assert texts(worker)[0].startswith("While you were away")
    assert "first" in texts(worker)[0]
    assert texts(worker)[1] == "second"
    bridge.detach(worker)


@pytest.mark.parametrize("timer", [False, True])
async def test_full_hold_one_briefing(bridge, monkeypatch, timer):
    worker = Worker()
    bridge._worker = worker
    now = [100.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    await bridge.hold(60)
    session = bridge.sessions["one"]
    assert await bridge.update(session, "milestone", "building", None, False) == "held"
    assert await bridge.update(session, "done", "build completed", None, False) == "held"
    assert await bridge.update(session, "done", "build completed", None, False) == "held"
    await bridge.waiting(session, "approve command")
    await bridge.update(session, "needs-you", "choose branch", ["a", "b"], False)
    await bridge.answer(session, "brief answer\n---\nprivate detail")
    assert len(worker.frames) == 1 and not worker.frames[0].run_llm
    worker.frames.clear()
    if timer:
        now[0] += 3600
        await bridge._hold_timer
    else:
        assert await bridge.release()
    assert not bridge.held()
    await spoken(bridge)
    assert len(worker.frames) == 1
    text = worker.frames[0].text
    words = ["choose branch", "brief answer"]
    assert [text.index(word) for word in words] == sorted(text.index(word) for word in words)
    assert all(text.count(word) == 1 for word in words)
    assert all(word not in text for word in ("approve command", "building", "build completed"))
    assert "private detail" not in text
    assert not await bridge.release()
    await bridge.replay()
    assert len(worker.frames) == 1


async def test_pending_no_worker_and_link_notice(bridge, monkeypatch):
    monkeypatch.setattr(gate_module, "SETTLE_SECONDS", 0)
    bridge = Bridge(interval=0, linked_delay=0)
    bridge.sessions.link("one", "one", "")
    worker = Worker()
    bridge._worker = worker
    bridge.gate.on(Event.RESPONSE_STARTED)
    session = bridge.sessions["one"]
    await bridge.update(session, "milestone", "pending work", None, False)
    await bridge.hold(None)
    await bridge.link("two", "two", "")
    await bridge._linked_task
    assert len(worker.frames) == 1
    assert "sessions linked now" in worker.frames[0].text
    bridge._worker = None
    await bridge.release()
    assert len(bridge._missed) == 1
    bridge._worker = worker
    await bridge.replay()
    await asyncio.sleep(0)
    assert len(worker.frames) == 1  # the briefing waits while the Dispatcher's response is open
    assert any(item.kind == "catchup" for item in bridge._queue)
    bridge.gate.on(Event.RESPONSE_ENDED)
    await spoken(bridge)
    assert len(worker.frames) == 2
    assert "pending work" in worker.frames[1].text


@pytest.mark.parametrize("minutes", [-1, 0.5, 721, "x", True, float("nan"), float("inf")])
async def test_invalid_minutes(bridge, minutes):
    with pytest.raises(ValueError, match="minutes: expected 1 to 720"):
        await bridge.hold(minutes)
    assert not bridge.held()


async def test_tools(bridge):
    callback = AsyncMock()
    params = SimpleNamespace(arguments={"minutes": "x"}, result_callback=callback)
    await bridge._hold_updates(params)
    callback.assert_awaited_with("not held: minutes must be a number")
    params.arguments = {}
    await bridge._hold_updates(params)
    callback.assert_awaited_with("holding until you say stop Say nothing.")
    await bridge._resume_updates(params)
    callback.assert_awaited_with("released, catch-up coming Say nothing.")
    await bridge._resume_updates(params)
    callback.assert_awaited_with("nothing was held Say nothing.")


async def test_hold_route(bridge, monkeypatch):
    monkeypatch.setattr(settings, "environment", lambda: {})
    monkeypatch.setattr(settings, "problems", lambda: [])
    monkeypatch.setattr(settings, "version", lambda: "test")
    app = FastAPI()
    routes.mount(app, bridge=bridge, microphone=Microphone(), token="test-token",
                 port=7860, poll=0)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                base_url="http://localhost:7860") as client:
        denied = await client.post("/desktop/hold", json={})
        mute = await client.post("/desktop/mute", json={})
        assert denied.status_code == mute.status_code == 401
        assert denied.json() == mute.json()
        headers = {"authorization": "Bearer test-token"}
        for value in (1000, "x", True):
            response = await client.post("/desktop/hold", headers=headers, json={"minutes": value})
            assert response.status_code == 400
        for body in ({"minutes": 60}, {"minutes": 0}, {}, {"minutes": None}):
            response = await client.post("/desktop/hold", headers=headers, json=body)
            assert response.status_code == 200 and response.json()["held"]
            state = (await client.get("/desktop/state", headers=headers)).json()
            assert state["held"]
            assert (state["held_until"] is None) == (body.get("minutes") != 60)
        response = await client.post("/desktop/hold", headers=headers, json={"off": True})
        assert response.status_code == 200 and not response.json()["held"]


async def test_expiry_and_replacement_timer(bridge, monkeypatch):
    worker = Worker()
    bridge._worker = worker
    now = [100.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    await bridge.hold(1)
    old_timer = bridge._hold_timer
    await bridge.hold(60)
    await asyncio.sleep(0)
    assert old_timer.cancelled()
    await bridge.waiting(bridge.sessions["one"], "expired approval")
    now[0] += 3600
    assert not bridge.held()
    assert not bridge.held()
    await asyncio.sleep(0)
    await spoken(bridge)
    assert len(worker.frames) == 1
    assert not await bridge.release()


async def test_hold_blocks_pending_speaker_and_fallback(bridge, monkeypatch):
    worker = Worker()
    bridge._worker = worker
    session = bridge.sessions["one"]
    bridge.gate.on(Event.RESPONSE_STARTED)
    await bridge.update(session, "done", "pending result", None, False)
    await asyncio.sleep(0)
    await bridge.hold(0)
    bridge.gate.on(Event.RESPONSE_ENDED)
    await bridge._speaker
    session.asked_at = module.time.monotonic() - 100
    session.reminded = False
    bridge.quiet_seconds = 1
    monkeypatch.setattr(module, "FALLBACK_SECONDS", 0)
    fallback = asyncio.create_task(bridge._remind())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not worker.frames and not session.reminded
    fallback.cancel()
    await bridge.release()
    await spoken(bridge)
    assert len(worker.frames) == 1


async def test_overflow_keeps_order_and_nothing_is_lost(bridge):
    worker = Worker()
    bridge._worker = worker
    sessions = [bridge.sessions.link(f"s{i}", f"s{i}", "")[0] for i in range(12)]
    answers = [f"result {i:02}" for i in range(12)]
    await bridge.hold(None)
    for session, answer in zip(sessions, answers, strict=True):
        await bridge.answer(session, answer)
    await bridge.waiting(sessions[0], "approve it")
    await bridge.release()
    await spoken(bridge)
    first, = texts(worker)
    assert len(bridge._missed) == 3
    assert first.endswith("and 3 more next time.")
    assert first.count("result ") == 9
    assert first.index("approve it") < first.index("result ")
    params = SimpleNamespace(result_callback=AsyncMock())
    await bridge._resume_updates(params)
    params.result_callback.assert_awaited_once_with("catch-up coming Say nothing.")
    await spoken(bridge)
    _, second = texts(worker)
    assert second.count("result ") == 3
    assert not bridge._missed
    for text, expected in ((first, answers[:9]), (second, answers[9:])):
        positions = [text.index(answer) for answer in expected]
        assert positions == sorted(positions)
    assert all((first + second).count(item) == 1 for item in ["approve it", *answers])


async def test_resume_tool_briefs_pending_items_when_nothing_is_held(bridge):
    worker = Worker()
    bridge._worker = worker
    bridge._remember("answer", "one", "x")
    params = SimpleNamespace(result_callback=AsyncMock())
    await bridge._resume_updates(params)
    params.result_callback.assert_awaited_once_with("catch-up coming Say nothing.")
    await spoken(bridge)
    first, = texts(worker)
    assert first.startswith("While you were away") and "one: x." in first
    await bridge._resume_updates(params)
    params.result_callback.assert_awaited_with("nothing was held Say nothing.")
    await spoken(bridge)
    assert texts(worker) == [first, "nothing was held"]


async def release_with_overflow(bridge, monkeypatch, old_indices):
    worker = Worker()
    bridge._worker = worker
    now = [1000.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    bridge._catchup_seconds = 100
    await bridge.hold(None)
    for i in range(12):
        at = now[0] - (500 if i in old_indices else 1)
        bridge._remember("answer", f"p{i}", f"r{i:02d}", at=at, wall=100 + i)
    await bridge.release()
    await spoken(bridge)
    return worker


async def test_overflow_older_than_the_window_is_not_promised(bridge, monkeypatch):
    worker = await release_with_overflow(bridge, monkeypatch, {10, 11})
    first, = texts(worker)
    assert first.endswith("and 2 older ones are in the transcript.")
    assert "next time" not in first
    assert [i[3] for i in bridge._missed] == []
    params = SimpleNamespace(result_callback=AsyncMock())
    await bridge._resume_updates(params)
    params.result_callback.assert_awaited_once_with("nothing was held Say nothing.")


async def test_overflow_inside_the_window_is_promised_and_comes_next_time(bridge, monkeypatch):
    worker = await release_with_overflow(bridge, monkeypatch, set())
    first, = texts(worker)
    assert first.endswith("and 2 more next time.")
    assert [i[3] for i in bridge._missed] == ["r10", "r11"]
    params = SimpleNamespace(result_callback=AsyncMock())
    await bridge._resume_updates(params)
    params.result_callback.assert_awaited_once_with("catch-up coming Say nothing.")
    await spoken(bridge)
    _, second = texts(worker)
    assert "r10" in second and "r11" in second and "more" not in second


async def test_overflow_mixed_ages_say_both(bridge, monkeypatch):
    worker = await release_with_overflow(bridge, monkeypatch, {11})
    first, = texts(worker)
    assert first.endswith("and 1 more next time; 1 older one is in the transcript.")
    assert [i[3] for i in bridge._missed] == ["r10"]


async def test_resume_with_nothing_pending_is_spoken(bridge):
    worker = Worker()
    bridge._worker = worker
    params = SimpleNamespace(result_callback=AsyncMock())
    await bridge._resume_updates(params)
    params.result_callback.assert_awaited_once_with("nothing was held Say nothing.")
    await spoken(bridge)
    assert texts(worker) == ["nothing was held"]
    assert bridge.gagged()

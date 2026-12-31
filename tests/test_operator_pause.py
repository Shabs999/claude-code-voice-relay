from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from pipecat.frames.frames import TTSSpeakFrame

from test_bridge import Call, Worker, spoken, voiced
from voice_relay import gate as gate_module
from voice_relay import routes, settings
from voice_relay.bridge import Bridge
from voice_relay.gate import Event, State
from voice_relay.processors import Microphone


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setattr(gate_module, "SETTLE_SECONDS", 0)
    monkeypatch.setattr(gate_module, "REPLY_SECONDS", 0)


def texts(worker):
    return [frame.text for frame in worker.frames if isinstance(frame, TTSSpeakFrame)]


async def test_stale_connection_cannot_open_the_gate():
    bridge, _old = await voiced("s")
    stale = bridge.gate.epoch  # Old bridge has no gate.
    new = Worker()
    bridge.attach(new)
    bridge.operator_pause = 0
    bridge.operator_started()
    assert bridge.gate.state is State.OPERATOR
    bridge.operator_stopped(stale)
    s = bridge.sessions["s"]
    await bridge.answer(s, "A")
    await asyncio.sleep(0.02)
    assert texts(new) == []
    assert bridge.gate.state is State.OPERATOR
    bridge.operator_stopped()
    await spoken(bridge)
    assert texts(new) == ["A"]
    bridge.detach(new)


async def test_stale_connection_cannot_close_the_gate():
    bridge, _old = await voiced("s")
    stale = bridge.gate.epoch  # Old bridge has no gate.
    new = Worker()
    bridge.attach(new)
    assert bridge.gate.state is State.IDLE
    bridge.operator_started(stale)
    assert bridge.gate.may_speak()
    assert bridge.gate.state is State.IDLE
    bridge.detach(new)


async def test_answer_waits_while_operator_speaks():
    bridge, worker = await voiced("shop")
    bridge.operator_pause = 0.05
    bridge.gate.on(Event.RESPONSE_STARTED)
    bridge.operator_started()
    assert await bridge.answer(bridge.sessions["shop"], "done")
    bridge.gate.on(Event.RESPONSE_ENDED)
    await asyncio.sleep(0)
    assert texts(worker) == []
    stopped = time.monotonic()
    bridge.operator_stopped()
    await spoken(bridge)
    assert time.monotonic() - stopped >= 0.04
    assert texts(worker) == ["done"]
    bridge.detach(worker)


async def test_fresh_bridge_not_delayed_by_pause():
    bridge, worker = await voiced("shop")
    bridge.gate.on(Event.RESPONSE_ENDED)
    bridge.operator_pause = 4.0
    before = time.monotonic()
    await bridge.answer(bridge.sessions["shop"], "hi")
    await spoken(bridge)
    assert time.monotonic() - before < 0.2
    bridge.detach(worker)


async def test_detach_clears_stuck_operator_speaking():
    bridge, worker = await voiced("shop")
    bridge.operator_pause = 0.0
    bridge.operator_started()
    bridge.detach(worker)
    second = Worker()
    bridge.attach(second)
    bridge.gate.on(Event.RESPONSE_ENDED)
    before = time.monotonic()
    assert await bridge.answer(bridge.sessions["shop"], "after reconnect")
    await spoken(bridge)
    assert time.monotonic() - before < 0.5
    assert texts(second) == ["after reconnect"]
    bridge.detach(second)


async def test_hold_during_operator_pause():
    bridge, worker = await voiced("shop")
    bridge.operator_pause = 0.2
    bridge.gate.on(Event.RESPONSE_ENDED)
    bridge.operator_started()
    bridge.operator_stopped()
    task = asyncio.create_task(bridge.answer(bridge.sessions["shop"], "late"))
    await asyncio.sleep(0.01)
    await bridge.hold(None)
    await task
    await spoken(bridge)
    assert texts(worker) == []
    assert ("answer", "shop", "late") in [item[1:4] for item in bridge._missed]
    bridge.detach(worker)


async def test_set_pause_tool():
    bridge, worker = await voiced("shop")
    callback = AsyncMock()
    params = SimpleNamespace(arguments={"seconds": 2}, result_callback=callback)
    await bridge._set_pause(params)
    assert bridge.operator_pause == 2.0
    assert bridge._operator_pause_set
    assert texts(worker) == ["I'll wait 2 seconds after you stop."]
    assert bridge.gagged()
    callback.assert_awaited_with("I'll wait 2 seconds after you stop. Say nothing.")
    worker.frames.clear()
    params.arguments = {"seconds": "x"}
    await bridge._set_pause(params)
    assert texts(worker) == []
    callback.assert_awaited_with("not set: seconds must be a number from 0 to 15")
    bridge.detach(worker)


async def test_prefs_pause_route(monkeypatch) -> None:
    monkeypatch.setattr(settings, "problems", lambda: [])
    monkeypatch.setattr(settings, "version", lambda: "test")
    monkeypatch.setattr(settings, "environment", lambda: {})
    app, bridge, prefs = FastAPI(), Bridge(interval=0), routes.Prefs()

    class Worker:
        turn_tracking_observer = None

        async def queue_frame(self, frame):
            pass

    bridge.attach(Worker())
    bridge.tts_provider = "openai"
    routes.mount(app, bridge=bridge, microphone=Microphone(), prefs=prefs,
                 token="test-token", port=7860, poll=0)
    headers = {"authorization": "Bearer test-token"}
    body = {"speed": 1.5, "voice": "coral"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                base_url="http://localhost:7860") as client:
        assert (await client.post("/desktop/prefs", headers=headers,
                                  json={**body, "pause": 2})).status_code == 204
        state = (await client.get("/desktop/state", headers=headers)).json()
        assert state["prefs"]["pause"] == 2.0
        assert bridge.operator_pause == 2.0
        assert (await client.post("/desktop/prefs", headers=headers,
                                  json={**body, "pause": 99})).status_code == 400
        bridge.operator_pause = 4.0
        assert (await client.post("/desktop/prefs", headers=headers, json=body)).status_code == 204
        assert (await client.get("/desktop/state", headers=headers)).json()["prefs"]["pause"] == 4.0


async def test_voice_set_pause_survives_a_reconnect_prefs_post(monkeypatch) -> None:
    monkeypatch.setattr(settings, "problems", lambda: [])
    monkeypatch.setattr(settings, "version", lambda: "test")
    monkeypatch.setattr(settings, "environment", lambda: {})
    app, bridge, prefs = FastAPI(), Bridge(interval=0), routes.Prefs()

    class Worker:
        turn_tracking_observer = None

        async def queue_frame(self, frame):
            pass

    bridge.attach(Worker())
    bridge.tts_provider = "openai"
    routes.mount(app, bridge=bridge, microphone=Microphone(), prefs=prefs,
                 token="test-token", port=7860, poll=0)
    headers = {"authorization": "Bearer test-token"}
    body = {"speed": 1.5, "voice": "ash"}
    await bridge._set_pause(Call(seconds=9))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://localhost:7860") as client:
        assert (await client.post("/desktop/prefs", headers=headers, json=body)).status_code == 204
        assert bridge.operator_pause == 9.0
        state = (await client.get("/desktop/state", headers=headers)).json()
        assert state["prefs"]["pause"] == 9.0


def test_settings_operator_pause() -> None:
    assert "VOICE_RELAY_OPERATOR_PAUSE" in settings.FIELDS
    assert settings.load({}).operator_pause == 4.0
    assert settings.load({"VOICE_RELAY_OPERATOR_PAUSE": "6"}).operator_pause == 6.0
    with pytest.raises(settings.SettingsError):
        settings.load({"VOICE_RELAY_OPERATOR_PAUSE": "abc"})


async def test_older_connection_finishing_setup_late_does_not_take_over():
    b, w0 = await voiced("s")
    g = b.gate
    e0 = g.epoch
    i, j = g.new_epoch(), g.new_epoch()
    wj, wi = Worker(), Worker()
    b.attach(wj, j)
    g.on(Event.OPERATOR_STARTED, j)
    accepted = b.attach(wi, i)
    assert not g.may_speak()
    assert g.state is State.OPERATOR
    assert g.epoch == j and b._worker is wj
    assert g.on(Event.OPERATOR_STARTED, j) is True
    assert g.on(Event.OPERATOR_STARTED, i) is False
    assert accepted is False
    b.detach(wj)
    await b.drain_background()
    assert b._worker is wi and g.epoch == i and g.state is State.IDLE
    assert g.on(Event.OPERATOR_STARTED, i) is True
    b.detach(wi)
    await b.drain_background()
    assert b._worker is w0 and g.epoch == e0
    b.detach(w0)
    assert b._worker is None and g.epoch is None


async def test_transcript_without_vad_opens_a_reply_window(monkeypatch):
    monkeypatch.setattr(gate_module, "REPLY_SECONDS", 4.0)  # Undo quiet for this window.
    bridge, _ = await voiced("s")
    bridge.operator_pause = 0
    assert bridge.gate.may_speak()
    assert bridge.operator_heard("probe", bridge.gate.epoch)
    assert bridge.gate.state is State.REPLY_WINDOW
    assert not bridge.gate.may_speak()
    assert bridge._exchange[-1].text == "probe"


async def test_transcript_from_a_stale_connection_is_ignored():
    bridge, _ = await voiced("s")
    before = list(bridge._exchange)
    state = bridge.gate.state
    assert bridge.operator_heard("x", 999) is False
    assert bridge._exchange == before and bridge.gate.state is state


async def test_tools_from_a_page_that_is_not_live_are_refused():
    b = Bridge(interval=0)
    _, j, k = [b.gate.new_epoch() for _ in range(3)]
    n = Worker()
    b.attach(n, k)
    assert b.attach(Worker(), j) is False
    handlers = {}
    llm = SimpleNamespace(register_function=handlers.__setitem__)
    b.register(llm, j)
    c = Call(seconds=9)
    await handlers["set_pause"](c)
    assert b.operator_pause == 4.0 and not texts(n) and "voice link" in c.result
    b.register(llm, k)
    await handlers["set_pause"](c)
    assert b.operator_pause == 9.0 and len(texts(n)) == 1


async def test_live_page_leaving_promotes_the_newest_remaining_page():
    b = Bridge(interval=0)
    i, j, k = [b.gate.new_epoch() for _ in range(3)]
    n, old = Worker(), Worker()
    b.attach(n, k)
    assert not b.attach(old, j)
    assert not b.attach(Worker(), i)
    b._remember("answer", "s", "promoted")
    b.detach(n)
    assert b._worker is old and b.gate.epoch == j and b.live(j)
    await b.drain_background()
    await spoken(b)
    note, briefing = texts(old)
    assert note == "This page has the voice link now." and "promoted" in briefing


async def test_only_remaining_page_becomes_live():
    b = Bridge(interval=0)
    i, j = b.gate.new_epoch(), b.gate.new_epoch()
    n = Worker()
    b.attach(n, j)
    b.detach(n)
    assert b.attach(Worker(), i) is True and b.gate.epoch == i


async def test_promotion_keeps_the_operator_turn(monkeypatch):
    monkeypatch.setattr(gate_module, "REPLY_SECONDS", 0.02)
    b, w = await voiced("s")
    b.operator_pause = 0
    old = b.gate.epoch
    n = Worker()
    b.attach(n)
    b.operator_started(old)
    b._remember("answer", "s", "A")
    b.detach(n)
    assert b.gate.epoch == old and not b.gate.may_speak()
    await b.drain_background()
    await asyncio.sleep(0)
    assert texts(w) == []
    b.operator_stopped(old)
    await asyncio.wait_for(spoken(b), 0.5)
    assert "While you were away" in texts(w)[-1] and "A" in texts(w)[-1]


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(gate_module, "REPLY_SECONDS", 4.0)
    return now


async def test_promotion_starts_in_the_reply_window(clock):
    b, _ = await voiced("s")
    old = b.gate.epoch
    n = Worker()
    b.attach(n)
    b.operator_started(old)
    b.operator_stopped(old)
    b.detach(n)
    assert b.gate.state is State.REPLY_WINDOW and not b.gate.may_speak()
    clock[0] += b.operator_pause + gate_module.REPLY_SECONDS
    assert b.gate.may_speak()
    await b.drain_background()
    await spoken(b)


async def test_promotion_note_speaks_before_a_queued_briefing():
    b, _ = await voiced("s")
    n = Worker()
    b.attach(n)
    b.gate.on(Event.RESPONSE_STARTED)
    b._remember("answer", "s", "A")
    await b.replay()
    b.detach(n)
    assert b._queue[0].kind == "note"
    await b.drain_background()
    await spoken(b)

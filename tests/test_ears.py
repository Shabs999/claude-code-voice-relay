import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from pipecat.frames.frames import InterruptionWorkerFrame

from test_bridge import Worker, spoken, voiced
from test_hold import texts
from voice_relay import bridge as module
from voice_relay import gate, routes, settings
from voice_relay.bridge import Bridge, Speech
from voice_relay.gate import Event
from voice_relay.processors import Microphone


@pytest.fixture
async def voice(monkeypatch):
    monkeypatch.setattr(gate, "SETTLE_SECONDS", 0)
    monkeypatch.setattr(gate, "REPLY_SECONDS", 0)
    b, w = await voiced("s")
    b.ears_enabled = True
    yield b, w
    b.detach(w)


def missed(b):
    return [item[3] for item in b._missed]


async def test_ears_out_holds_cuts_once_and_remembers_the_next_answer(voice):
    b, w = voice
    for _ in range(2):
        assert await b.ears_out()
        assert b.ears and b.held()
        assert b._hold_until == float("inf") and b._hold_timer is None
        assert sum(isinstance(f, InterruptionWorkerFrame) for f in w.frames) == 1
    assert await b.answer(b.sessions["s"], "late") is False
    assert missed(b) == ["late"]
    assert not texts(w)


async def test_ears_in_catchup_carries_the_cut_answer_after_the_gate_opens(voice):
    b, w = voice
    await b.answer(b.sessions["s"], "A")
    await spoken(b)
    b.speech_requested(w.frames[-1].delivery, "c1")
    await b.ears_out()
    b.speech_interrupted("c1", b.gate.epoch)
    b.speech_interrupted(epoch=b.gate.epoch)
    await spoken(b)
    assert missed(b) == ["A"] and b._queue == [] and not b._ledger
    b.gate.on(Event.RESPONSE_STARTED)
    assert b.ears_in("off")
    await asyncio.sleep(0)
    assert texts(w) == ["A"]
    b.gate.on(Event.RESPONSE_ENDED)
    await spoken(b)
    _, briefing = texts(w)
    assert briefing.startswith("While you were away") and "s: A." in briefing
    assert not b.held()


async def test_a_timed_hold_timer_never_ends_an_ears_hold(voice, monkeypatch):
    b, _ = voice
    now = [100.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    await b.hold(1)
    timer = b._hold_timer
    await b.ears_out()
    await asyncio.sleep(0)
    assert timer.cancelled() and b._hold_timer is None
    assert b._hold_until == float("inf")
    now[0] += 3600
    assert b.held() and b.ears
    await b.hold(60)
    assert b.ears is False and b._hold_timer is not None
    await b.release()


async def test_his_words_release_but_typed_text_does_not(voice):
    b, w = voice
    await b.ears_out()
    await b.answer(b.sessions["s"], "late")
    b.operator_said("x", typed=True)
    b.operator_said(" ")
    assert b.held() and b.ears
    b.operator_said("I am back")
    assert not b.held() and not b.ears
    await spoken(b)
    assert texts(w)[0].startswith("While you were away") and "late" in texts(w)[0]


async def test_resume_tool_says_catchup_coming_after_words_released_the_ears_hold(voice):
    b, _ = voice
    await b.ears_out()
    await b.answer(b.sessions["s"], "late")
    b.operator_said("I'm back")
    params = SimpleNamespace(arguments={}, result_callback=AsyncMock())
    await b._resume_updates(params)
    params.result_callback.assert_awaited_once_with("released, catch-up coming Say nothing.")
    await spoken(b)


async def test_new_page_clears_the_ears_flag_and_briefs_at_client_ready(voice):
    b, _ = voice
    await b.ears_out()
    await b.answer(b.sessions["s"], "late")
    n = Worker()
    b.attach(n)
    assert not b.ears and not b.held()
    await b.replay()
    await spoken(b)
    assert len(texts(n)) == 1 and "late" in texts(n)[0]
    b.detach(n)


async def test_live_page_leaving_clears_the_ears_hold(voice):
    b, w = voice
    await b.ears_out()
    await b.answer(b.sessions["s"], "late")
    b.detach(w)
    assert not b.held() and not b.ears
    assert missed(b) == ["late"]


async def test_a_hold_arriving_mid_batch_stops_the_batch(voice, monkeypatch):
    b, w = voice
    b._queue = [Speech("answer", text, missed=("answer", "s", text)) for text in ("A", "B")]
    say = b.say

    async def hold_on_first(*args, **kwargs):
        if not w.frames:
            b._hold_until = float("inf")
        return await say(*args, **kwargs)

    monkeypatch.setattr(b, "say", hold_on_first)
    b._speaker = asyncio.create_task(b._drain())
    await spoken(b)
    assert texts(w) == ["A"]
    assert missed(b) == ["B"]


async def test_ears_route_flag_and_state(monkeypatch):
    monkeypatch.setattr(settings, "environment", lambda: {})
    monkeypatch.setattr(settings, "problems", lambda: [])
    monkeypatch.setattr(settings, "version", lambda: "test")
    b = Bridge(interval=0)
    app = FastAPI()
    routes.mount(app, bridge=b, microphone=Microphone(), token="test-token", port=7860, poll=0)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost:7860",
        headers={"authorization": "Bearer test-token"},
    ) as client:
        async def ears():
            return (await client.get("/desktop/state")).json()["ears"]

        out = {"ears": "out"}
        response = await client.post("/desktop/hold", json=out)
        assert await ears() == {"enabled": False, "out": False}
        assert response.status_code == 400 and "not enabled" in response.text
        b.ears_enabled = True
        assert (await client.post("/desktop/hold", json=out)).json() == {
            "held": False, "message": "no voice page",
        }
        b._worker = Worker()
        response = await client.post("/desktop/hold", json=out)
        assert response.status_code == 200 and response.json()["held"]
        assert await ears() == {"enabled": True, "out": True}
        response = await client.post("/desktop/hold", json={"off": True})
        assert not response.json()["held"] and not (await ears())["out"]
        await client.post("/desktop/hold", json=out)
        assert (await ears())["out"]
        response = await client.post("/desktop/mute", json={"muted": False})
        assert response.status_code == 204 and not (await ears())["out"]


async def test_bad_hold_minutes_leave_the_ears_hold_untouched(voice):
    b, _ = voice

    def check_and_release():
        assert b.ears is True
        assert b.held()
        assert b._hold_until == float("inf")
        assert b._hold_timer is None
        assert b.ears_in("unmute") is True
        assert b.held() is False

    for minutes in (999, "ten"):
        await b.ears_out()
        with pytest.raises(ValueError):
            await b.hold(minutes)
        check_and_release()

    await b.ears_out()
    await b._hold_updates(SimpleNamespace(arguments={"minutes": 999}, result_callback=AsyncMock()))
    check_and_release()


def test_pause_handler_marks_ears_out_at_once():
    from pathlib import Path

    page = Path("src/voice_relay/web/voice.html").read_text()
    setup = page.split("function earsSetup()", 1)[1].split("\nfunction ", 1)[0]
    assert setup.count("audio.pause()") == 1
    assert 'for (const action of ["pause", "play", "stop"])' in setup
    assert setup.count(".setActionHandler(") == 1
    assert ".setActionHandler(action," in setup
    assert '{ ears: "out" }' in setup
    post = next(line for line in setup.splitlines() if '{ ears: "out" }' in line)
    assert "earsOut = true" in post
    assert "show()" in post

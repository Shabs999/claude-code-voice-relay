from __future__ import annotations

import httpx
from fastapi import FastAPI

from voice_relay import routes, settings
from voice_relay.bridge import Bridge
from voice_relay.processors import Microphone


async def test_prefs_authorization_validation_state_and_live_frame(monkeypatch) -> None:
    monkeypatch.setattr(settings, "problems", lambda: [])
    monkeypatch.setattr(settings, "version", lambda: "test")
    monkeypatch.setattr(settings, "environment", lambda: {})
    app, bridge, prefs = FastAPI(), Bridge(interval=0), routes.Prefs()
    frames = []

    class Worker:
        turn_tracking_observer = None

        async def queue_frame(self, frame):
            frames.append(frame)

    bridge.attach(Worker())
    bridge.tts_provider = "openai"
    routes.mount(app, bridge=bridge, microphone=Microphone(), prefs=prefs,
                 token="test-token", port=7860, poll=0)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                base_url="http://localhost:7860") as client:
        body = {"speed": 1.5, "voice": "coral"}
        assert (await client.post("/desktop/prefs", json=body)).status_code == 401
        headers = {"authorization": "Bearer test-token"}
        for invalid in ({"speed": 2.5, "voice": "coral"}, {"speed": 1.5, "voice": "nova2"},
                        {"speed": True, "voice": "ash"}, {}, {"speed": 1.5, "voice": []}):
            assert (await client.post("/desktop/prefs", headers=headers, json=invalid)).status_code == 400
        assert (await client.post("/desktop/prefs", headers=headers, json=body)).status_code == 204
        assert (await client.get("/desktop/state", headers=headers)).json()["prefs"] == {
            **body, "pause": 4.0,
        }
        assert len(frames) == 1 and frames[0].settings == body
        bridge.tts_provider = "kokoro"
        await client.post("/desktop/prefs", headers=headers, json=body)
        assert len(frames) == 1


async def test_installed_openai_service_applies_live_voice_and_speed() -> None:
    from pipecat.frames.frames import TTSUpdateSettingsFrame
    from pipecat.processors.frame_processor import FrameDirection
    from pipecat.services.openai.tts import OpenAITTSService

    service = OpenAITTSService(api_key="unused-test-key",
                              settings=OpenAITTSService.Settings(voice="ash", speed=1.0))
    await service._handle_update_settings(
        TTSUpdateSettingsFrame(settings={"voice": "coral", "speed": 1.75}),
        FrameDirection.DOWNSTREAM,
    )
    assert service._settings.voice == "coral"
    assert service._settings.speed == 1.75
    await service._client.close()


def wake_client(monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr(settings, "problems", lambda: [])
    monkeypatch.setattr(settings, "version", lambda: "test")
    monkeypatch.setattr(settings, "environment", lambda: {})
    app, bridge = FastAPI(), Bridge(interval=0)
    bridge.wake = Mock(enabled=False, awake=True, seconds=20, dropped=3, set_by_voice=False)
    routes.mount(app, bridge=bridge, microphone=Microphone(), prefs=routes.Prefs(),
                 token="test-token", port=8001, poll=0)
    return bridge, httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost:8001",
        headers={"authorization": "Bearer test-token"},
    )


async def test_state_reports_wake(monkeypatch):
    _, client = wake_client(monkeypatch)
    async with client:
        assert (await client.get("/desktop/state")).json()["wake"] == {
            "enabled": False, "awake": True, "seconds": 20, "dropped": 3,
        }


async def test_prefs_wake_sets_by_voice(monkeypatch):
    bridge, client = wake_client(monkeypatch)
    body = {"speed": 1.5, "voice": "ash"}
    async with client:
        for invalid in ("yes", 1, None):
            response = await client.post("/desktop/prefs", json=dict(body, wake=invalid))
            assert response.status_code == 400
        assert (await client.post("/desktop/prefs", json=dict(body, wake=True))).status_code == 204
        assert bridge.wake.enabled and bridge.wake.set_by_voice


async def test_reconnect_does_not_overwrite_a_voice_set_wake(monkeypatch):
    bridge, client = wake_client(monkeypatch)
    bridge.wake.enabled = bridge.wake.set_by_voice = True
    async with client:
        body = {"speed": 1.5, "voice": "ash"}
        assert (await client.post("/desktop/prefs", json=body)).status_code == 204
        assert (await client.get("/desktop/state")).json()["wake"]["enabled"]
        assert bridge.wake.set_by_voice


async def test_unmute_wakes(monkeypatch):
    bridge, client = wake_client(monkeypatch)
    async with client:
        for muted in (True, False):
            assert (await client.post("/desktop/mute", json={"muted": muted})).status_code == 204
        bridge.wake.wake_up.assert_called_once_with("tap")


async def test_target_wakes(monkeypatch):
    bridge, client = wake_client(monkeypatch)
    await bridge.link("s", "shop", "")
    async with client:
        for session in (None, "shop"):
            response = await client.post("/desktop/target", json={"session": session})
            assert response.status_code == 204
        bridge.wake.wake_up.assert_called_once_with("tap")

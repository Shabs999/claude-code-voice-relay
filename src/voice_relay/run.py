"""The voice server: one pipecat bot per voice client on the stock runner, with the routes of
the mod, the tray and the settings page."""

from __future__ import annotations

import sys
from contextlib import suppress
from dataclasses import replace

from loguru import logger
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.runner.run import app, main
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.transports.base_transport import TransportParams
from pipecat.workers.runner import WorkerRunner

from . import desktop, routes, services, settings, web
from .bridge import TOOLS, Bridge
from .processors import Microphone, MuteGate, Preamble, SpokenReply, Synth, Tap
from .wake import Wake, without_phrase

IDLE_SECONDS = 3600.0  # a Claude Code turn can run for minutes in silence
POLL_SECONDS = 25.0  # under the 30 s limit of a mod's HTTP call

BRIDGE = Bridge(interval=30.0)
WAKE = Wake()
MICROPHONE = Microphone()
PREFS = routes.Prefs()


def configure_wake(current: settings.Settings) -> None:
    WAKE.seconds = current.wake_seconds
    if not current.wake:
        WAKE.set_by_voice = False
    if not WAKE.set_by_voice:
        WAKE.enabled = current.wake
    BRIDGE.wake = WAKE if current.wake else None


# Keep the settings page available to report and correct invalid values.
with suppress(settings.SettingsError):
    configure_wake(settings.load())


async def bot(runner_args: RunnerArguments) -> None:
    """Runs one voice session with the settings saved now. The runner calls it per client."""
    current = settings.load()
    configure_wake(current)
    epoch = BRIDGE.gate.new_epoch()
    if current.tts.provider == "openai":
        current = replace(current, speed=PREFS.speed if PREFS.speed is not None else current.speed,
                          tts=replace(current.tts, voice=PREFS.voice or current.tts.voice))
    else:
        current = replace(current, speed=min(current.speed, 1.2))
    BRIDGE.speed = current.speed
    BRIDGE.tts_provider = current.tts.provider
    BRIDGE.quiet_seconds = current.quiet_minutes * 60
    BRIDGE.ears_enabled = current.ears
    if not BRIDGE._operator_pause_set:
        BRIDGE.operator_pause = current.operator_pause
    params = {"webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True)}
    transport = await create_transport(runner_args, params)
    llm = services.llm(current.llm, prompt=current.prompt)
    BRIDGE.register(llm, epoch)

    context = LLMContext(tools=ToolsSchema(standard_tools=list(TOOLS)))
    window = await services.window(current.llm)
    user_params = services.turn(wake=WAKE, bridge=BRIDGE, epoch=epoch)
    BRIDGE.attach_turn(epoch, user_params.empty_user_turn)
    strategy = user_params.user_turn_strategies.start[0]
    user, assistant = LLMContextAggregatorPair(
        context,
        user_params=user_params,
        assistant_params=services.context(current.llm, window=window),
    )
    pipeline = Pipeline(
        [
            transport.input(),
            MuteGate(MICROPHONE),
            services.stt(current.stt),
            user,
            llm,
            Preamble(BRIDGE, epoch),
            SpokenReply(BRIDGE, epoch),
            services.watch_speech(services.tts(current.tts, speed=current.speed), BRIDGE, epoch),
            Synth(BRIDGE, epoch),
            transport.output(),
            Tap(BRIDGE, epoch),
            assistant,
        ]
    )
    worker = PipelineWorker(
        pipeline, rtvi_observer_params=strategy.rtvi,
        idle_timeout_secs=IDLE_SECONDS, params=PipelineParams(enable_metrics=True)
    )

    watch_operator(user, worker, BRIDGE, epoch, strategy)

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @worker.rtvi.event_handler("on_client_ready")
    async def _on_client_ready(rtvi: object) -> None:
        if not BRIDGE.live(epoch):
            await worker.queue_frame(TTSSpeakFrame(
                "Another page already holds the voice link. Reload this page to take it over."
            ))
            return
        await BRIDGE.say(f"{current.greeting} {BRIDGE.linked_line()}")
        if BRIDGE.live(epoch):
            await BRIDGE.replay()

    @transport.event_handler("on_client_disconnected")
    async def _on_client_disconnected(transport: object, client: object) -> None:
        await runner.cancel()

    if BRIDGE.gate.epoch is None or epoch > BRIDGE.gate.epoch:
        WAKE.strategy = strategy
    BRIDGE.attach(worker, epoch)
    try:
        await runner.run()
    finally:
        BRIDGE.detach(worker)
        WAKE.pages.pop(epoch, None)
        if WAKE.strategy is strategy:
            WAKE.strategy = WAKE.pages.get(BRIDGE.gate.epoch)


def watch_operator(user, worker, bridge, epoch, strategy):
    user.add_event_handler("on_before_process_frame", strategy.before_aggregation)

    @user.event_handler("on_user_turn_message_added")
    async def _operator_said(aggregator, message) -> None:
        if (bridge.operator_heard(message.content, epoch)
                and bridge.wake is not None and bridge.wake.enabled):
            await worker.rtvi.send_server_message({
                "type": "heard", "text": without_phrase(message.content),
            })


def serve() -> None:
    """Serves on this computer only. Missing keys do not stop the server: the settings page
    names them."""
    port, token = settings.port(), settings.token()
    routes.mount(
        app, bridge=BRIDGE, microphone=MICROPHONE, token=token, port=port, poll=POLL_SECONDS, prefs=PREFS
    )
    web.mount(app, token=token)
    desktop.lifespan(app, port=port, active=BRIDGE.active, bridge=BRIDGE)
    for problem in settings.problems():
        logger.warning("voice-relay: {}", problem)
    sys.modules["__main__"].bot = bot  # type: ignore[attr-defined]  # the runner looks there
    sys.argv = [sys.argv[0], "-t", "webrtc", "--host", settings.HOST, "--port", str(port)]
    main()


if __name__ == "__main__":
    serve()

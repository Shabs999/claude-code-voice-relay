"""The speech gate: the one owner of "may project speech start now".

Pipecat owns speaking; this module owns the decision. A small state machine fed by the
playback-ordered frames seen after the output transport (the Tap), by the TTS request hook
and by the bridge when it runs the LLM itself. Every event carries the connection epoch it
came from; an event from a connection that is not live is dropped at the door.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from enum import Enum, auto

from loguru import logger
from pipecat.frames.frames import (
    BotSpeakingFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)

REPLY_SECONDS = 4.0  # time for a reply to start after he stops or the bridge asks
SETTLE_SECONDS = 1.5  # after the voice finished, a breath before project speech
# Dispatcher output pending but not one frame and not one LLM text for this long:
# release, and say so
CAP_SECONDS = 20.0
OPERATOR_CAP_SECONDS = 120.0  # a user turn with no stop for this long: treat it as stopped


class State(Enum):
    IDLE = auto()
    OPERATOR = auto()  # he is talking: a user turn is open
    REPLY_WINDOW = auto()  # he stopped, the bridge asked, or a tool ran: a reply may begin
    DISPATCHER = auto()  # output pending: a response is open or audio is requested or playing
    SETTLING = auto()  # the voice just finished


class Event(Enum):
    OPERATOR_STARTED = auto()
    OPERATOR_STOPPED = auto()
    ASKED = auto()
    RESPONSE_STARTED = auto()
    RESPONSE_ENDED = auto()
    TOOL_CALLED = auto()
    TTS_REQUESTED = auto()
    TTS_STARTED = auto()
    TTS_STOPPED = auto()
    BOT_SPEAKING = auto()
    BOT_STOPPED = auto()
    INTERRUPTED = auto()


def event_for(frame: Frame) -> tuple[Event, str | None] | None:
    """The gate event a downstream frame stands for, with its TTS context id when it has one."""
    if isinstance(frame, UserStartedSpeakingFrame):
        return Event.OPERATOR_STARTED, None
    if isinstance(frame, UserStoppedSpeakingFrame):
        return Event.OPERATOR_STOPPED, None
    if isinstance(frame, InterruptionFrame):
        return Event.INTERRUPTED, None
    if isinstance(frame, LLMFullResponseStartFrame):
        return Event.RESPONSE_STARTED, None
    if isinstance(frame, LLMFullResponseEndFrame):
        return Event.RESPONSE_ENDED, None
    if isinstance(frame, FunctionCallsStartedFrame):
        return Event.TOOL_CALLED, None
    if isinstance(frame, TTSStartedFrame):
        return Event.TTS_STARTED, frame.context_id
    if isinstance(frame, TTSStoppedFrame):
        return Event.TTS_STOPPED, frame.context_id
    if isinstance(frame, (BotStartedSpeakingFrame, BotSpeakingFrame)):
        return Event.BOT_SPEAKING, None
    if isinstance(frame, BotStoppedSpeakingFrame):
        return Event.BOT_STOPPED, None
    return None


class SpeechGate:
    def __init__(self, *, on_quiet: Callable[[], None] | None = None) -> None:
        self.epoch: int | None = None
        self._minted = 0
        self.pause = 4.0
        self.state = State.IDLE
        self._talking = False
        self._open_responses = 0
        self._reopened = False
        self._tool_seen = False
        self._contexts: set[str] = set()
        self._stopped: deque[str] = deque(maxlen=32)  # ignore late requests for finished contexts
        now = time.monotonic()
        self._entered_at = now
        self._last_activity = now
        self._operator_stopped_at = float("-inf")
        self._changed = asyncio.Event()
        self._on_quiet = on_quiet

    # connections

    def new_epoch(self) -> int:
        self._minted += 1
        return self._minted

    def live(self, epoch: int | None) -> bool:
        return epoch is None or epoch == self.epoch

    def reset(self, epoch: int | None) -> None:
        self.epoch = epoch
        self._talking = False
        self._open_responses = 0
        self._reopened = False
        self._tool_seen = False
        self._contexts.clear()
        self._stopped.clear()
        self._operator_stopped_at = float("-inf")
        self._enter(State.IDLE, time.monotonic())
        self._changed.set()

    # events

    def activity(self, epoch: int | None = None) -> bool:
        if not self.live(epoch):
            logger.debug("speech gate: dropped activity from connection {} (live: {})",
                         epoch, self.epoch)
            return False
        now = time.monotonic()
        self._tick(now)
        self._last_activity = now
        if self._open_responses == 0 and not self._talking:
            self._open_responses = 1
            self._reopened = True
            if self.state is not State.DISPATCHER:
                self._enter(State.DISPATCHER, now)
            self._changed.set()
            logger.debug("LLM text with no response counted: re-opened")
        return True

    def on(self, event: Event, epoch: int | None = None, context_id: str | None = None) -> bool:
        if not self.live(epoch):
            logger.debug("speech gate: dropped {} from connection {} (live: {})",
                         event.name, epoch, self.epoch)
            return False
        now = time.monotonic()
        self._tick(now)
        self._last_activity = now
        match event:
            case Event.OPERATOR_STARTED:
                self._talking = True
            case Event.OPERATOR_STOPPED:
                self._talking = False
                self._operator_stopped_at = now
                if not self._pending():
                    self._enter(State.REPLY_WINDOW, now)
            case Event.ASKED:
                if self.state in (State.IDLE, State.SETTLING, State.REPLY_WINDOW):
                    self._enter(State.REPLY_WINDOW, now)
            case Event.RESPONSE_STARTED:
                if self._reopened:
                    self._reopened = False
                else:
                    self._open_responses += 1
            case Event.RESPONSE_ENDED:
                self._reopened = False
                self._open_responses = max(0, self._open_responses - 1)
                tool, self._tool_seen = self._tool_seen, False
                if not self._pending():
                    self._enter(State.REPLY_WINDOW if tool else State.SETTLING, now)
            case Event.TOOL_CALLED:
                self._tool_seen = True
            case Event.TTS_REQUESTED | Event.TTS_STARTED:
                if context_id is not None and context_id not in self._stopped:
                    self._contexts.add(context_id)
            case Event.TTS_STOPPED | Event.BOT_STOPPED:
                if context_id is not None:
                    self._contexts.discard(context_id)
                    self._stopped.append(context_id)
                if not self._pending() and self.state is State.DISPATCHER:
                    self._enter(State.SETTLING, now)
            case Event.BOT_SPEAKING:
                if not self._talking and self.state is not State.DISPATCHER:
                    self._enter(State.DISPATCHER, now)
            case Event.INTERRUPTED:
                self._reopened = False
                self._open_responses, self._tool_seen = 0, False
                self._stopped.extend(self._contexts)
                self._contexts.clear()
                if not self._talking:
                    self._enter(State.SETTLING, now)
        if self._talking:
            target = State.OPERATOR
        elif self._pending():
            target = State.DISPATCHER
        else:
            target = self.state
        if target is not self.state:
            self._enter(target, now)
        self._changed.set()
        return True

    # the decision

    def may_speak(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        self._tick(now)
        return self.state is State.IDLE and now - self._operator_stopped_at >= self.pause

    async def wait(self) -> None:
        while True:
            now = time.monotonic()
            if self.may_speak(now):
                return
            self._changed.clear()
            wake = self._wake_at(now)
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    self._changed.wait(), None if wake is None else max(0.0, wake - now)
                )

    def describe(self) -> str:
        return (f"{self.state.name} epoch={self.epoch} open={self._open_responses} "
                f"contexts={len(self._contexts)} talking={self._talking}")

    # internals

    def _pending(self) -> bool:
        return self._open_responses > 0 or bool(self._contexts)

    def _deadline(self) -> float | None:
        match self.state:
            case State.REPLY_WINDOW:
                return self._entered_at + REPLY_SECONDS
            case State.SETTLING:
                return self._entered_at + SETTLE_SECONDS
            case State.DISPATCHER:
                return self._last_activity + CAP_SECONDS
            case State.OPERATOR:
                return self._last_activity + OPERATOR_CAP_SECONDS
        return None

    def _wake_at(self, now: float) -> float | None:
        if self.state is State.IDLE:
            due = self._operator_stopped_at + self.pause
            return due if due > now else None
        return self._deadline()

    def _tick(self, now: float) -> None:
        # Apply every deadline that has passed, in order, each successor stamped at the
        # moment it was due (so a chain such as OPERATOR -> REPLY_WINDOW -> IDLE resolves
        # in one call when the clock has moved far enough).
        while True:
            deadline = self._deadline()
            if deadline is None or now < deadline:
                return
            match self.state:
                case State.REPLY_WINDOW | State.SETTLING:
                    self._enter(State.IDLE, deadline)
                case State.DISPATCHER:
                    logger.info(
                        "speech gate: no voice activity for {:g} s with {} response(s) open "
                        "and {} audio context(s); releasing",
                        CAP_SECONDS, self._open_responses, len(self._contexts),
                    )
                    self._reopened = False
                    self._open_responses, self._tool_seen = 0, False
                    self._contexts.clear()
                    self._enter(State.IDLE, deadline)
                case State.OPERATOR:
                    logger.warning(
                        "speech gate: a user turn has been open for {:g} s with no stop; "
                        "treating it as stopped", OPERATOR_CAP_SECONDS,
                    )
                    self._talking = False
                    self._operator_stopped_at = deadline
                    self._last_activity = deadline
                    self._enter(State.REPLY_WINDOW, deadline)

    def _enter(self, state: State, now: float) -> None:
        was = self.state
        self.state, self._entered_at = state, now
        if was is not state:
            logger.debug("speech gate: {} -> {}", was.name, state.name)
            if was is State.DISPATCHER and self._on_quiet is not None:
                self._on_quiet()

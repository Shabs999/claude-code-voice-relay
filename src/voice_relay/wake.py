"""Gate turns after transcription. Every speech segment still reaches the STT provider."""
from __future__ import annotations

import re
from weakref import WeakValueDictionary

from loguru import logger
from pipecat.frames.frames import (
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frameworks.rtvi import RTVIObserverParams
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_start import WakePhraseUserTurnStartStrategy
from pipecat.turns.user_start.wake_phrase_user_turn_start_strategy import _WakeState

ROOM_GATES_SPEECH = True
WAKE_PATTERN = re.compile(r"\b(?:hey|hi|ok|okay|yo)[,.!]?\s+dis\s?patch(?:er|ers|a)?\b", re.I)


def without_phrase(text: str) -> str:
    match = WAKE_PATTERN.match(text.lstrip())
    if match:
        rest = text.lstrip()[match.end():].lstrip(" ,.!?:;-")
        if rest:
            return rest
    return text


class Wake:
    def __init__(self):
        self._enabled = False
        self._seconds = 20.0
        self.set_by_voice = False
        self.dropped = 0
        self.strategy: WakeWord | None = None
        # A connected background page can be promoted when the newest page leaves.
        self.pages: WeakValueDictionary[int, WakeWord] = WeakValueDictionary()

    @property
    def enabled(self):
        return self._enabled

    @enabled.setter
    def enabled(self, value):
        if self._enabled != value:
            self._enabled = value
            for page in self.pages.values():
                page.sleep()
                page.rtvi.user_transcription_enabled = page.rtvi.user_input_enabled = not value

    @property
    def seconds(self):
        return self._seconds

    @seconds.setter
    def seconds(self, value):
        self._seconds = value
        for page in self.pages.values():
            page._timeout = value

    @property
    def awake(self):
        return not self.enabled or self.strategy is None or self.strategy.state is _WakeState.AWAKE

    def wake_up(self, reason: str):
        if self.enabled and self.strategy is not None:
            self.strategy.wake_up(reason)

    def sleep(self):
        if self.strategy is not None:
            self.strategy.sleep()


class WakeWord(WakePhraseUserTurnStartStrategy):
    def __init__(self, *, wake, bridge, epoch, **kwargs):
        super().__init__(**kwargs)
        self.wake, self.bridge, self.epoch = wake, bridge, epoch
        self._stripped_id = None
        self.rtvi = RTVIObserverParams()
        self.rtvi.user_transcription_enabled = self.rtvi.user_input_enabled = not wake.enabled
        wake.pages[epoch] = self

        @self.event_handler("on_wake_phrase_detected")
        async def detected(strategy, reason):
            logger.info("Wake: awake ({})", reason)

        @self.event_handler("on_wake_phrase_timeout")
        async def expired(strategy):
            logger.info("Wake: asleep")

    def wake_up(self, reason: str):
        if self.state is _WakeState.AWAKE:
            self._refresh_timeout()
        elif self._timeout_task is None:
            self._state = _WakeState.AWAKE
            self._accumulated_text = ""
        else:
            self._transition_to_awake(reason)

    def sleep(self):
        self._accumulated_text = ""
        if self.state is _WakeState.AWAKE:
            if self._timeout_task is None:
                self._state = _WakeState.IDLE
            else:
                self._transition_to_idle()

    async def process_frame(self, frame):
        if not self.wake.enabled:
            return ProcessFrameResult.CONTINUE
        return await super().process_frame(frame)

    def _check_wake_phrase(self, text):
        candidate = (self._accumulated_text + " " + self._strip_punctuation(text))[-250:]
        if WAKE_PATTERN.search(candidate):
            self.wake_up("phrase")
            return True
        # Only a greeting or greeting + "dis" can span the segment boundary.
        # Keep a canonical prefix, never the room's transcript.
        prefix = re.search(r"\b(?:hey|hi|ok|okay|yo)(\sdis)?\s*$", candidate, re.I)
        self._accumulated_text = ("hey dis" if prefix[1] else "hey") if prefix else ""
        return False

    async def before_aggregation(self, aggregator, frame):
        # The aggregator copies frame.text before it calls the turn controller.
        # Remember only the frame ID so the strategy can still start that turn.
        if (self.wake.enabled and self.state is _WakeState.IDLE
                and isinstance(frame, TranscriptionFrame)):
            stripped = without_phrase(frame.text)
            if stripped != frame.text:
                self._stripped_id = frame.id
                frame.text = stripped

    async def _process_idle(self, frame):
        if ROOM_GATES_SPEECH and isinstance(
            frame, (VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame)
        ):
            self.bridge.room_talking(isinstance(frame, VADUserStartedSpeakingFrame), self.epoch)
        elif isinstance(frame, TranscriptionFrame):
            if frame.id == self._stripped_id:
                self._stripped_id = None
                self.wake_up("phrase")
                await self.trigger_user_turn_started()
            elif self._check_wake_phrase(frame.text):
                frame.text = without_phrase(frame.text)
                await self.trigger_user_turn_started()
            else:
                logger.debug("Wake: dropped segment ({} words)", len(frame.text.split()))
                frame.text = ""
                self.wake.dropped += 1
                await self.trigger_reset_aggregation()
        return ProcessFrameResult.STOP

    async def _process_awake(self, frame):
        if isinstance(frame, TranscriptionFrame):
            self._refresh_timeout()
        return ProcessFrameResult.CONTINUE

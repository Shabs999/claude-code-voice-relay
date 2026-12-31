"""Pipeline processors: the preamble filter after the model, the mute gate after the input."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    FunctionCallsStartedFrame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    LLMThoughtTextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from .gate import Event, event_for
from .record import FILLER_PATTERN

LONG_CHARS = 300  # a preamble is shorter, a long answer streams after this


class Microphone:
    def __init__(self) -> None:
        self.muted = False


class MuteGate(FrameProcessor):
    def __init__(self, microphone: Microphone) -> None:
        super().__init__()
        self._microphone = microphone

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if not (self._microphone.muted and isinstance(frame, InputAudioRawFrame)):
            await self.push_frame(frame, direction)


@dataclass
class ProjectSpeakFrame(TTSSpeakFrame):
    delivery: int = 0


class _Bucket(FrameProcessor):
    def __init__(self, bridge, epoch: int | None = None) -> None:
        super().__init__()
        self._bridge = bridge
        self._epoch = epoch
        self._seconds = 0.0

    def _count(self, frame: TTSAudioRawFrame) -> None:
        self._seconds += len(frame.audio) / (2 * frame.num_channels * frame.sample_rate)


class Synth(_Bucket):
    """Keep context boundaries intact before the transport strips audio IDs."""

    def __init__(self, bridge, epoch: int | None = None) -> None:
        super().__init__(bridge, epoch)
        self._open: str | None = None
        self._closed: deque[str] = deque(maxlen=8)

    def _reset(self) -> None:
        self._open = None
        self._seconds = 0.0

    async def _close(self) -> None:
        assert self._open is not None
        logger.warning("tts context {} ended without a stop frame; closing it unheard", self._open)
        self._bridge.audio_produced(self._open, self._seconds)
        self._bridge.synthesis_failed(self._open, "no stop frame")
        self._closed.append(self._open)
        await self.push_frame(TTSStoppedFrame(context_id=self._open))
        self._reset()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction is FrameDirection.DOWNSTREAM:
            if isinstance(frame, TTSAudioRawFrame):
                if frame.context_id is not None:
                    if self._open is not None and self._open != frame.context_id:
                        await self._close()
                    self._open = frame.context_id
                self._count(frame)
            elif isinstance(frame, TTSStoppedFrame):
                ctx = frame.context_id
                if ctx in self._closed:
                    logger.debug("ignoring late stop for closed tts context {}", ctx)
                    return
                if self._open is not None and self._open != ctx:
                    await self._close()
                self._bridge.audio_produced(ctx, self._seconds if self._open == ctx else 0.0)
                self._reset()
            elif isinstance(frame, InterruptionFrame):
                self._reset()
        await self.push_frame(frame, direction)


class Tap(_Bucket):
    """After re-chunking, only successful writes arrive. Audio has no context ID."""

    def __init__(self, bridge, epoch: int | None = None) -> None:
        super().__init__(bridge, epoch)
        self._context: str | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction is FrameDirection.DOWNSTREAM:
            # Starts and audio share the transport's ordered audio queue.
            if isinstance(frame, TTSStartedFrame):
                self._context = frame.context_id
            elif isinstance(frame, TTSAudioRawFrame):
                if self._context is not None:
                    self._bridge.audio_began(self._context, self._epoch)
                    self._context = None
                self._count(frame)
            elif isinstance(frame, (InterruptionFrame, TTSStoppedFrame)):
                self._context = None
            self._observe(frame)
            if isinstance(frame, (InterruptionFrame, TTSStoppedFrame)):
                self._seconds = 0.0
        await self.push_frame(frame, direction)

    def _observe(self, frame: Frame) -> None:
        found = event_for(frame)
        if found is not None:
            event, ctx = found
            if event is Event.OPERATOR_STARTED:
                self._bridge.operator_started(self._epoch)
            elif event is Event.OPERATOR_STOPPED:
                self._bridge.operator_stopped(self._epoch)
            elif self._bridge.live(self._epoch):
                self._bridge.gate.on(event, self._epoch, ctx)
        if isinstance(frame, TTSStoppedFrame):
            self._bridge.audio_written(frame.context_id, self._seconds)
            self._bridge.speech_completed(frame.context_id, epoch=self._epoch)
        elif isinstance(frame, InterruptionFrame):
            self._bridge.speech_interrupted(epoch=self._epoch)


class Preamble(FrameProcessor):
    """Holds each response's text until its end and drops it if the response calls a tool, so
    no words before a tool call are spoken. The tool call frame can overtake the response."""

    def __init__(self, bridge=None, epoch: int | None = None) -> None:
        super().__init__()
        self._bridge = bridge
        self._epoch = epoch
        self._in_response = False
        self._held: list[LLMTextFrame] = []
        self._chars = 0
        self._holding = False
        self._tool = False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if (self._in_response and self._bridge is not None
                and direction is FrameDirection.DOWNSTREAM
                and isinstance(frame, (LLMTextFrame, LLMThoughtTextFrame))):
            self._bridge.gate.activity(self._epoch)
        if direction is not FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._in_response = True
            self._held, self._chars, self._holding = [], 0, True
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMTextFrame) and self._holding:
            self._held.append(frame)
            self._chars += len(frame.text)
            if self._chars > LONG_CHARS and not self._tool:
                await self._release()
        elif isinstance(frame, FunctionCallsStartedFrame):
            self._tool = True
            await self.push_frame(frame, direction)
        elif isinstance(frame, InterruptionFrame):
            self._in_response = False
            self._reset()
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMFullResponseEndFrame):
            self._in_response = False
            if self._tool:
                self._reset()
            await self._release()
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)

    def _reset(self) -> None:
        self._held, self._chars, self._holding, self._tool = [], 0, False, False

    async def _release(self) -> None:
        held, self._held, self._chars, self._holding = self._held, [], 0, False
        for frame in held:
            await self.push_frame(frame)


class SpokenReply(FrameProcessor):
    """Filters filler sentences and records replies immediately before synthesis."""

    def __init__(self, bridge, epoch: int | None = None) -> None:
        super().__init__()
        self._bridge = bridge
        self._epoch = epoch
        self._dropped = False
        self._pending = ""
        self._parts: list[str] = []
        self._active = False
        self._tool = False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction is FrameDirection.DOWNSTREAM:
            if isinstance(frame, LLMTextFrame) and self._gagged():
                if not self._dropped:
                    logger.debug("Dropped gagged Dispatcher response")
                    self._dropped = True
                return
            if isinstance(frame, LLMFullResponseStartFrame):
                self._dropped = False
                self._pending = ""
                self._parts, self._active, self._tool = [], True, False
            elif isinstance(frame, LLMTextFrame) and self._active:
                self._pending += frame.text
                await self._flush_sentences()
                return
            elif isinstance(frame, FunctionCallsStartedFrame):
                self._tool = True
                if self._bridge.live(self._epoch):
                    self._bridge.tool_called()
            elif isinstance(frame, (InterruptionFrame, UserStartedSpeakingFrame)):
                self._pending = ""
                self._finish(cut=True)
            elif isinstance(frame, LLMFullResponseEndFrame):
                await self._flush_sentences(final=True)
                self._finish()
        await self.push_frame(frame, direction)

    def _gagged(self) -> bool:
        return self._bridge.live(self._epoch) and self._bridge.gagged()

    async def _flush_sentences(self, final: bool = False) -> None:
        while self._pending:
            boundary = re.search(r"[.?!]\s+", self._pending)
            if boundary is None and not final:
                return
            end = boundary.end() if boundary else len(self._pending)
            sentence, self._pending = self._pending[:end], self._pending[end:]
            if not self._gagged() and not FILLER_PATTERN.fullmatch(sentence.strip()):
                self._parts.append(sentence)
                await self.push_frame(LLMTextFrame(sentence))

    def _finish(self, cut: bool = False) -> None:
        if not self._active:
            return
        text = "".join(self._parts).strip()
        self._parts, self._active = [], False
        if not self._bridge.live(self._epoch):
            return
        if text:
            self._bridge.dispatcher_said(text, cut=cut)
        elif not self._tool and not self._dropped:
            self._bridge.dispatcher_silent(cut=cut)

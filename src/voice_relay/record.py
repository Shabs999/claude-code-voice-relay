"""Voice context, retained until a session acknowledges submission."""

from __future__ import annotations

import re
import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

SPOKE_OVER = "The operator spoke over you, and the speech recognition got no words."

# Deterministic filler deny-list. Keep substantive replies verbatim.
FILLERS = (
    r"sent[.!…]*", r"sent to\b.*", r"done[.!…]*", r"okay[.!…]*",
    r"ready\b.*", r"i['\u2019]m ready\b.*", r"nothing is waiting on you[.!…]*",
    r"no question is (?:waiting|open)[.!…]*", r"yes,?.*i can hear you[.!…]*",
    r"sorry,? i missed that[.!…]*",
    r"there is no question (?:waiting|open)[.!…]*",
    r"no action is needed\b.*",
    r"(?:you )?(?:don['\u2019]t|do not) need to do anything\b.*",
    r"nothing else is new(?: yet)?[.!…]*",
    r"let me know when you want\b.*",
)


FILLER_PATTERN = re.compile("(?:" + "|".join(FILLERS) + ")", re.I)


def filler(text: str) -> bool:
    return FILLER_PATTERN.fullmatch(text.strip()) is not None


@dataclass
class Line:
    wall_time: float
    speaker: str
    text: str
    typed: bool = False


def clock(wall: float, suffix: bool = True) -> str:
    return datetime.fromtimestamp(wall, ZoneInfo("America/Toronto")).strftime(
        "%-I:%M %p" if suffix else "%-I:%M").lower()


def span(lines: list[Line]) -> str:
    return f"{clock(lines[0].wall_time, False)}–{clock(lines[-1].wall_time)}"  # noqa: RUF001


def render(name: str, lines: list[Line]) -> str:
    kept: list[str] = []
    words = 0
    omitted: list[Line] = []
    for line in reversed(lines):
        label = ("Dispatcher: no action" if line.speaker == "no-action" else
                 f"{line.speaker} ({'voice, ' if line.speaker == 'Shahab' else ''}"
                 f"{clock(line.wall_time)})")
        text = f"{label}{' — ' if line.speaker == 'no-action' else ': '}{line.text}"
        remaining = 2000 - words
        if remaining <= 0:
            omitted.append(line)
            continue
        parts = text.split()
        if len(parts) > remaining:
            text = " ".join(parts[-remaining:])
            omitted.append(line)
        kept.append(text)
        words += min(len(parts), remaining)
    header = f"Voice since the last message — {name}, {span(lines)}"
    result = [header]
    if omitted:
        result.append(
            f"({len(omitted)} earlier lines, {span(list(reversed(omitted)))}, "
            "in the voice-log mirror)"
        )
    return "\n".join([*result, *reversed(kept)])


@dataclass
class Block:
    lines: list[Line]
    text: str
    id: str = field(default_factory=lambda: secrets.token_hex(4))
    delivered_at: float | None = None
    in_flight: float | None = None


class Record:
    def __init__(self) -> None:
        self.lines: list[Line] = []
        self.blocks: list[Block] = []

    @property
    def pending_lines(self) -> int:
        return len(self.lines) + sum(len(block.lines) for block in self.blocks)

    def deliver(self, name: str) -> dict[str, str] | None:
        now = time.monotonic()
        for block in self.blocks:
            if block.in_flight is None or now - block.in_flight >= 60:
                block.in_flight = now
                return {"id": block.id, "text": block.text}
        if not self.lines:
            return None
        lines, self.lines = self.lines, []
        block = Block(lines, render(name, lines), in_flight=now)
        self.blocks.append(block)
        return {"id": block.id, "text": block.text}

    def ack(self, context_id: str) -> None:
        for block in self.blocks:
            if block.id == context_id:
                block.delivered_at = time.time()
        self.blocks = [block for block in self.blocks if block.id != context_id]


def task_message(lines: list[Line]) -> str:
    lines = sorted((line for line in lines if line.speaker != "no-action"),
                   key=lambda line: line.wall_time)
    if not any(line.speaker == "Shahab" for line in lines):
        return ""
    medium = "voice and typing" if any(line.typed for line in lines) else "voice"
    body = [(("(typed) " if line.typed else "") + line.text
             if line.speaker == "Shahab" else "Dispatcher: " + line.text) for line in lines]
    return "\n".join([f"Shahab, by {medium} ({span(lines)}):", *body])

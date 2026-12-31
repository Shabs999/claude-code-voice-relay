from inspect import getsource
from unittest.mock import AsyncMock

from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.turns.empty_user_turn import EmptyUserTurnConfig
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy

from test_bridge import Worker, spoken, voiced
from test_replay_once import texts
from voice_relay import bridge as module
from voice_relay import gate as gate_module
from voice_relay import record, services, settings
from voice_relay.gate import State
from voice_relay.services import SPOKE_OVER


def cfg():
    return EmptyUserTurnConfig(interrupted_prompt=SPOKE_OVER)


async def playing_answer(heard: bool = True):
    b, w = await voiced("s")
    ep = b.gate.epoch
    c = cfg()
    b.attach_turn(ep, c)
    await b.answer(b.sessions["s"], "A")
    await spoken(b)
    b.speech_requested(w.frames[-1].delivery, "c1")
    if heard:
        b.audio_began("c1")  # a1: a cut counts against the one replay only once audio was heard
    w.frames.clear()
    return b, w, ep, c


def test_pipecat_wordless_turn_facts_still_hold():
    assert LLMUserAggregatorParams().user_turn_stop_timeout == 5.0
    stop = getsource(TurnAnalyzerUserTurnStopStrategy._maybe_trigger_user_turn_stopped)
    assert "if not self._text" in stop
    start = getsource(LLMUserAggregator._on_user_turn_started)
    assert start.index("broadcast_frame(UserStartedSpeakingFrame)") < start.index(
        "broadcast_interruption()"
    )
    recovery = getsource(LLMUserAggregator._maybe_recover_empty_user_turn)
    assert "config.interrupted_prompt if interrupted_bot" in recovery


def test_recovery_prompt_is_on_by_default_and_shared():
    assert record.SPOKE_OVER == services.SPOKE_OVER
    assert record.SPOKE_OVER.startswith("The operator spoke over you")


async def test_bargein_over_project_speech_turns_recovery_off_and_the_taps_second_call_leaves_it():
    b, w, ep, c = await playing_answer()
    b.operator_started(ep)
    assert c.interrupted_prompt == SPOKE_OVER
    b.speech_interrupted("c1", ep)
    assert c.interrupted_prompt is None
    replay, = b._queue
    assert replay.replayed and replay.text == "A"
    b.speech_interrupted(epoch=ep)
    assert c.interrupted_prompt is None
    assert b._queue == [replay]
    b.detach(w)


async def test_unheard_cut_still_turns_recovery_off_and_keeps_the_replay():
    # GO-L2 x a1: the quiet switch keys off "a project item was cut", not off whether
    # the cut counted; the unheard item comes back by itself, so the brain stays asleep.
    b, w, ep, c = await playing_answer(heard=False)
    b.operator_started(ep)
    b.speech_interrupted("c1", ep)
    b.speech_interrupted(epoch=ep)
    assert c.interrupted_prompt is None
    replay, = b._queue
    assert replay.text == "A" and not replay.replayed and replay.unheard_cuts == 1
    b.detach(w)


async def test_bargein_over_dispatcher_speech_keeps_recovery():
    b, w = await voiced("s")
    ep = b.gate.epoch
    c = cfg()
    b.attach_turn(ep, c)
    b.operator_started(ep)
    b.speech_interrupted("dispatcher", ep)
    assert c.interrupted_prompt == SPOKE_OVER
    b.speech_interrupted(epoch=ep)
    assert c.interrupted_prompt == SPOKE_OVER
    b.detach(w)


async def test_next_turn_start_and_attach_reset_the_prompt():
    b, w, ep, c = await playing_answer()
    b.operator_started(ep)
    b.speech_interrupted("c1", ep)
    b.speech_interrupted(epoch=ep)
    assert c.interrupted_prompt is None
    b.operator_started(ep)
    assert c.interrupted_prompt == SPOKE_OVER
    c.interrupted_prompt = None
    n = Worker()
    e2 = b.gate.new_epoch()
    c2 = cfg()
    c2.interrupted_prompt = None
    b.attach_turn(e2, c2)
    assert c2.interrupted_prompt == SPOKE_OVER
    c2.interrupted_prompt = None
    b.attach(n, e2)
    assert c2.interrupted_prompt == SPOKE_OVER
    assert c.interrupted_prompt is None
    b.detach(w)
    b.detach(n)


async def test_worker_interruption_without_a_turn_is_reset_by_the_next_start():
    b, w, ep, c = await playing_answer()
    b.speech_interrupted(epoch=ep)
    assert c.interrupted_prompt is None
    b.operator_started(ep)
    assert c.interrupted_prompt == SPOKE_OVER
    b.detach(w)


async def test_stale_page_cut_touches_only_its_own_config():
    b, w, old, c = await playing_answer()
    n = Worker()
    ep = b.gate.new_epoch()
    live = cfg()
    b.attach_turn(ep, live)
    b.attach(n, ep)
    b.speech_interrupted(epoch=old)
    assert c.interrupted_prompt is None
    assert live.interrupted_prompt == SPOKE_OVER
    b.detach(w)
    b.detach(n)


async def test_detach_drops_the_config():
    b, w = await voiced("s")
    ep = b.gate.epoch
    b.attach_turn(ep, cfg())
    b.detach(w)
    assert ep not in b._recovery


async def test_recovery_switch_is_read_at_turn_stop():
    c = cfg()
    context = LLMContext()
    user, _ = LLMContextAggregatorPair(
        context, user_params=LLMUserAggregatorParams(empty_user_turn=c)
    )
    user.push_context_frame = AsyncMock()
    c.interrupted_prompt = None
    assert await user._maybe_recover_empty_user_turn(True) is False
    user.push_context_frame.assert_not_called()

    b, w = await voiced("s")
    ep = b.gate.epoch
    b.attach_turn(ep, c)
    await b.answer(b.sessions["s"], "A")
    await spoken(b)
    b.speech_requested(w.frames[-1].delivery, "c1")
    b.operator_started(ep)
    b.speech_interrupted("c1", ep)
    b.speech_interrupted(epoch=ep)
    assert await user._maybe_recover_empty_user_turn(True) is False
    user.push_context_frame.assert_not_called()

    c.interrupted_prompt = SPOKE_OVER
    assert await user._maybe_recover_empty_user_turn(True) is True
    assert context.get_messages()[-1] == {"role": "developer", "content": SPOKE_OVER}
    assert await user._maybe_recover_empty_user_turn(True) is False
    user.push_context_frame.assert_awaited_once()
    b.detach(w)


def test_prompt_file_has_no_apology_instruction():
    prompt = settings.builtin()
    assert "spoke over you" in prompt
    assert "Sorry, I missed that" not in prompt


async def test_wordless_bargein_replays_once_four_seconds_after_the_turn_stop(monkeypatch):
    now = 0.0
    monkeypatch.setattr(gate_module.time, "monotonic", lambda: now)
    monkeypatch.setattr(module.time, "monotonic", lambda: now)
    b, w, ep, c = await playing_answer()
    now += 1
    b.operator_started(ep)
    assert b.gate.state is State.OPERATOR
    b.speech_interrupted("c1", ep)
    b.speech_interrupted(epoch=ep)
    assert len(b._queue) == 1 and b._queue[0].replayed
    assert c.interrupted_prompt is None
    now += 5.0
    b.operator_stopped(ep)
    assert b.gate.state is State.REPLY_WINDOW
    assert not b.gate.may_speak(now + 3.9)
    assert b.gate.may_speak(now + 4.0)
    now += 4.0
    b.gate._changed.set()
    await spoken(b)
    assert texts(w) == ["A"]
    b.detach(w)

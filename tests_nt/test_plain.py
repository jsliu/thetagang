"""The Telegram alert's plain-English text (pm/core/plain.py)."""

from datetime import date

import pytest

from thetagang_nt.pm.core.classify import LONG, SHORT
from thetagang_nt.pm.core.plain import bot_text, headline, position_text, review_text
from thetagang_nt.pm.core.review import P0, P1, Signal, ShortLeg, StrategyState
from thetagang_nt.pm.long_options import signals as long_options
from thetagang_nt.pm.long_options import vix
from thetagang_nt.pm.short_options import signals as short_options
from thetagang_nt.rules import Leg, Structure

FEB, MAR = date(2027, 2, 19), date(2027, 3, 19)


def leg(right, strike, qty, expiry=FEB, symbol="MS"):
    return Leg("x", symbol, right, strike, expiry, qty, 1.0, 1.0)


def test_a_review_reads_like_a_person_wrote_it():
    state = StrategyState(
        cls=SHORT,
        net_debit=-100.0,
        value_exec=-995.0,
        worst_case_loss=2197.0,
        loss_budget=1624.0,
    )
    text = review_text(
        Structure("short call", (leg("C", 185, -2),)),
        list(reversed(short_options.signals(state))),
        "Keep",
    )
    assert text == (
        "You're short 2 MS 185 calls expiring 19 Feb 2027.\n\n"
        "Why:\n"
        "• In the modelled worst case it could lose another $2,197, more than the"
        " $1,624 left in your loss limit.\n"  # P0 first
        "• You're down 8.9 times the premium you collected.\n\n"
        "The bot's own rules would keep it, so this one is your call."
    )


@pytest.mark.parametrize(
    "budget, want",
    [(0.0, "already used up"), (-485.0, "it's already $485 past your loss limit")],
)
def test_a_spent_loss_limit_is_said_as_such(budget, want):
    s = StrategyState(cls=None, worst_case_loss=300.0, loss_budget=budget)
    assert want in short_options.signals(s)[0].plain


def test_positions_name_every_leg_and_expiry():
    spread = Structure("debit spread", (leg("C", 75, -3), leg("C", 74, 3)))
    calendar = Structure("calendar", (leg("P", 50, 1, MAR), leg("P", 50, -1)))
    vix_call = Structure("long call", (leg("C", 20, 1, symbol="^VIX"),))
    assert position_text(spread) == (
        "You're long 3 MS 74 calls and short 3 MS 75 calls expiring 19 Feb 2027."
    )
    assert position_text(calendar) == (
        "You're short 1 MS 50 put expiring 19 Feb 2027 and"
        " long 1 MS 50 put expiring 19 Mar 2027."
    )
    assert position_text(vix_call) == "You're long 1 VIX 20 call expiring 19 Feb 2027."


def test_headline_and_bot_text():
    assert headline("MS", "CLOSE review").endswith("consider closing it")
    assert headline("MS", "REVIEW") == "MS is due for a review"
    assert bot_text("Roll (24 days left)") == (
        "The bot's own rules suggest: roll (24 days left)."
    )
    assert "leaves this position to you" in bot_text("By hand (calendar/diagonal)")
    assert bot_text("-") == ""


def test_every_signal_has_a_plain_sentence():
    common = dict(
        data_flags=("MS 20270219 185C: stale quote",),
        spot=100.0,
        thesis_valid=False,
        invalidation=("below", 110.0),
        worst_case_loss=900.0,
        stress_loss=900.0,
        loss_budget=500.0,
        sigma_f=0.3,
        wide_legs=(("MS 20270219 185C", 0.45, 225.0),),
        dte_front=5,
        initial_dte=90,
        short_legs=(
            ShortLeg(5, 99.0, "C", dividend=1.0, ex_days=1, extrinsic=0.2),
            ShortLeg(5, 99.5, "P"),
        ),
    )
    debit = dict(
        common,
        cls=LONG,
        prev_cls=SHORT,
        net_debit=100.0,
        max_profit=100.0,
        single_long_delta=0.9,
        net_delta=90.0,
        entry_delta=10.0,
        entry_gross_delta=10.0,
        gt_h={5: 0.4},
    )
    credit = dict(common, cls=SHORT, prev_cls=LONG, net_debit=-100.0)
    lim = long_options.SignalLimits(delta_drift=0.1)
    found = []
    for value, rr in ((190.0, 0.1), (350.0, -4.0)):
        s = StrategyState(**debit, value_exec=value, remaining_reward_risk=rr)
        found += long_options.signals(s, lim) + vix.vix_signals(s)
    found += vix.vix_signals(StrategyState(**debit, value_exec=60.0))
    for value in (-40.0, -350.0):
        s = StrategyState(**credit, value_exec=value)
        found += short_options.signals(s) + long_options.signals(s)
    assert {x.name for x in found} == {
        "data unreliable",
        "thesis invalidated",
        "risk budget breached",
        "assignment exposure",
        "wide spread",
        "class change",
        "profit level",
        "DTE window",
        "near expiry",
        "delta",
        "delta drift",
        "efficiency",
        "low remaining reward",
        "VIX profit level",
        "VIX loss review",
        "VIX time review",
        "premium captured",
        "DTE band",
        "loss multiple",
        "short strike tested",
    }
    for x in found:
        assert x.plain.endswith(".") and x.plain[0].isupper(), x
    print("\n".join(sorted({f"{x.name}: {x.plain}" for x in found})))


def test_a_signal_without_a_sentence_still_shows():
    s = Structure("short call", (leg("C", 185, -1),))
    text = review_text(s, [Signal(P1, "new", "x 1"), Signal(P0, "a", "b")], "-")
    assert text.endswith("Why:\n• a: b\n• new: x 1")

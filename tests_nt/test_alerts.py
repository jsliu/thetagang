"""When a position review becomes a Telegram message (pm/core/alerts.py)."""

import json
from datetime import UTC, datetime, timedelta

from thetagang_nt.pm.core.alerts import Review, ReviewAlerts
from thetagang_nt.pm.core.review import P0, P1, P2, Signal

OPEN = datetime(2026, 12, 21, 14, 30, tzinfo=UTC)  # Monday 09:30 New York


class Run:
    """One cycle a minute; `sent` gets the text each time it changes."""

    def __init__(self, at=OPEN):
        self.alerts, self.at, self.sent, self.n = ReviewAlerts(), at, [], 0

    def go(self, minutes, *found, reliable=True):
        for _ in range(minutes):
            self.n += 1  # the numbers in the text move every cycle
            r = Review(list(found), reliable, "H", f"text {self.n}")
            before = self.alerts.messages().get("AA")
            self.alerts.update(self.at, {"AA": r})
            after = self.alerts.messages().get("AA")
            if after != before:
                self.sent.append(after)
            self.at += timedelta(minutes=1)
        return len(self.sent)


def loss(level=1):
    return Signal(P1, "loss multiple", "", level=level)


BUDGET = Signal(P0, "risk budget breached", "")


def test_moving_numbers_send_one_message():
    run = Run()
    assert run.go(15, loss()) == 0  # not yet 15 minutes old
    assert run.go(300, loss()) == 1
    assert run.sent[0][1].endswith(
        "Open since 21 Dec. Numbers as of Mon 21 Dec 09:45 New York."
    )


def test_a_new_or_worse_reason_is_told_but_not_a_better_or_minor_one():
    run = Run()
    assert run.go(30, loss(2)) == 1
    assert run.go(30, loss(1), Signal(P2, "wide spread", "")) == 1
    assert run.go(30, loss(2)) == 1  # back where it was: told already
    assert run.go(30, loss(3)) == 2
    assert run.go(30, loss(3), BUDGET) == 3


def test_blips_are_ignored_both_ways():
    run = Run()
    for _ in range(5):
        assert run.go(10, loss()) == 0
        run.go(2)
    assert run.go(20, loss()) == 1
    for _ in range(5):
        run.go(20)
        assert run.go(2, loss()) == 1
    run.go(31)
    assert [x[0] for x in run.sent[1:]] == ["✅ AA: all clear"]
    run.go(31)
    assert run.sent[2:] == [None]  # shown for a while, then dropped
    assert run.alerts.state["reviews"] == {}


def test_unreliable_data_changes_nothing():
    run = Run()
    run.go(20, loss())
    data = Signal(P0, "data unreliable", "")
    assert run.go(120, data, reliable=False) == 1
    assert run.go(5) == 1  # the 30 minutes start only now
    assert Run().go(60, data, reliable=False) == 0


def test_one_reminder_each_day_after_the_opening_quotes():
    run = Run()
    run.go(385, loss())
    run.at = OPEN + timedelta(days=1)
    assert run.go(15, loss()) == 1  # and overnight didn't count as "gone"
    assert run.go(300, loss()) == 2
    assert "Open since 21 Dec. Numbers as of Tue 22 Dec 09:45" in run.sent[1][1]


def test_a_restart_remembers_what_was_told():
    run = Run()
    run.go(20, loss())
    again = ReviewAlerts()
    again.state = json.loads(json.dumps(run.alerts.state))
    run.alerts = again
    assert run.go(60, loss()) == 1


def test_a_closed_position_clears():
    run = Run()
    run.go(20, loss())
    for _ in range(32):
        run.alerts.update(run.at, {})
        run.at += timedelta(minutes=1)
    assert run.alerts.messages()["AA"][0] == "✅ AA: all clear"


def test_a_reason_that_returns_after_the_all_clear_is_told_again():
    run = Run()
    run.go(20, loss())
    run.go(35)
    run.go(20, loss())
    assert [x[0] for x in run.sent] == ["🔴 H", "✅ AA: all clear", "🔴 H"]

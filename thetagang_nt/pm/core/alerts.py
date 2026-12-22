"""Which position reviews are worth a Telegram message. The monitor passes
every cycle's reviews in; a position's message changes, and so is sent again,
only when an urgent reason (P0 or P1) is new or reaches a higher level, and once
each trading day as a reminder with fresh numbers.

A reason must last WAIT before it is told and be gone for CLEAR before it is
forgotten, both in market time: the clock stops while the market is closed.
A strategy whose data is unreliable keeps its state until the data is back.

The all-clear is a message of its own, shown for CLEAR: Grafana's resolve
notices are off for reviews, since every change of text resolves the old one."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time
from typing import Any
from zoneinfo import ZoneInfo

from thetagang_nt.pm.core.review import P2, Signal

NEW_YORK = ZoneInfo("America/New_York")
WAIT = 15 * 60.0
CLEAR = 30 * 60.0
MAX_STEP = 120.0  # a longer gap between cycles (a restart) counts as this
REMIND_AT = time(9, 45)  # not on the opening quotes


@dataclass(frozen=True)
class Review:
    found: list[Signal]
    reliable: bool  # False: the outcome is "REVIEW - data unreliable"
    headline: str
    message: str


def urgent(found: list[Signal]) -> list[Signal]:
    return [x for x in found if x.priority != P2]


def _levels(found: list[Signal]) -> dict[str, int]:
    """Per reason, how far it has gone: levels add up, so a second leg or a
    second breached limit counts as worse."""
    out: dict[str, int] = {}
    for x in urgent(found):
        if x.name != "data unreliable":
            out[x.name] = out.get(x.name, 0) + x.level
    return out


class ReviewAlerts:
    """`state` is plain JSON, so the journal can keep it over a restart. Per
    strategy: told {reason: level}, seen {reason: clock}, since {reason: clock}
    (new or worse, not told yet), the message with its dates, and once it is
    over, cleared: clock."""

    def __init__(self) -> None:
        self.state: dict[str, Any] = {"clock": 0.0, "reviews": {}}
        self._last: datetime | None = None

    def update(self, now: datetime, reviews: dict[str, Review]) -> None:
        """One cycle in market hours; don't call it when the market is closed."""
        if self._last is not None:
            step = (now - self._last).total_seconds()
            self.state["clock"] += min(max(step, 0.0), MAX_STEP)
        self._last = now
        clock, states = self.state["clock"], self.state["reviews"]
        for sid in sorted(reviews.keys() | states.keys()):
            s = states.setdefault(sid, {"told": {}, "seen": {}, "since": {}})
            was_told = bool(s["told"])
            self._one(s, reviews.get(sid), clock, now.astimezone(NEW_YORK))
            if s["told"]:
                s.pop("cleared", None)
            elif was_told:
                s["cleared"] = clock
                s["headline"] = f"✅ {sid}: all clear"
                s["message"] = (
                    "What I told you about has been gone for at least 30 minutes,"
                    " so there's nothing you need to do."
                )
            elif clock - s.get("cleared", clock) >= CLEAR:
                del s["cleared"]
            if not s["told"] and not s["since"] and "cleared" not in s:
                del states[sid]

    @staticmethod
    def _one(s: dict[str, Any], r: Review | None, clock: float, at: datetime) -> None:
        told, seen, since = s["told"], s["seen"], s["since"]
        if r is not None and not r.reliable:
            seen.update(dict.fromkeys(told, clock))  # unknown is not gone
            return
        levels = _levels(r.found) if r else {}
        for name, level in levels.items():
            seen[name] = clock
            if level > told.get(name, 0):
                since.setdefault(name, clock)
            else:
                since.pop(name, None)
        for name in [x for x in since if x not in levels]:
            del since[name]
        for name in [x for x in told if clock - seen[x] >= CLEAR]:
            del told[name]
        if not levels:
            return
        today = f"{at:%Y-%m-%d}"
        due = any(clock - t >= WAIT for t in since.values())
        remind = bool(told) and s["day"] != today and at.time() >= REMIND_AT
        if not (due or remind):
            return
        if not told:
            s["opened"] = f"{at.day} {at:%b}"
        if due:
            for name, level in levels.items():
                told[name] = max(level, told.get(name, 0))
            since.clear()
        s["day"] = today
        s["headline"] = f"🔴 {r.headline}"
        s["message"] = (
            f"{r.message}\n\nOpen since {s['opened']}. Numbers as of"
            f" {at:%a} {at.day} {at:%b %H:%M} New York."
        )

    def messages(self) -> dict[str, tuple[str, str]]:
        """{strategy: (headline, message)} of every open or just cleared alert."""
        return {
            sid: (s["headline"], s["message"])
            for sid, s in self.state["reviews"].items()
            if s["told"] or "cleared" in s
        }

"""A Portfolio Manager review in plain English, for the Telegram alert. The
dashboard keeps the compact text (Signal.name and .detail)."""

from __future__ import annotations

from datetime import date

from thetagang_nt.pm.core.review import Signal
from thetagang_nt.rules import Leg, Structure


def _and(parts: list[str]) -> str:
    return ", ".join(parts[:-1]) + " and " + parts[-1] if parts[1:] else parts[0]


def position_text(s: Structure) -> str:
    """ "You're short 2 MS 185 calls expiring 19 Feb 2027."; legs at several
    expiries carry their own."""
    legs = sorted(s.legs, key=lambda p: (p.expiry or date.min, p.strike, p.right))
    expiries = {p.expiry for p in legs}

    def leg(p: Leg) -> str:
        side = "long" if p.qty > 0 else "short"
        n, symbol = abs(p.qty), p.symbol.lstrip("^")
        if not p.is_option:
            return f"{side} {n:g} {symbol} share{'' if n == 1 else 's'}"
        kind = ("call" if p.right == "C" else "put") + ("" if n == 1 else "s")
        return f"{side} {n:g} {symbol} {p.strike:g} {kind}"

    def expiring(d: date | None) -> str:
        return f" expiring {d.day} {d:%b %Y}" if d else ""

    if len(expiries) == 1:
        text = _and([leg(p) for p in legs]) + expiring(legs[0].expiry)
    else:
        text = _and([leg(p) + expiring(p.expiry) for p in legs])
    return f"You're {text}."


def bot_text(action: str) -> str:
    """What the bot's own rules say, from the dashboard's action text."""
    if action == "-":
        return ""
    if action == "Keep":
        return "The bot's own rules would keep it, so this one is your call."
    if action.startswith("By hand"):
        return "The bot leaves this position to you."
    if action.startswith("None"):
        return "Trading is turned off for this symbol, so the bot won't act on it."
    return f"The bot's own rules suggest: {action[:1].lower() + action[1:]}."


def headline(symbol: str, outcome: str) -> str:
    if outcome == "CLOSE review":
        return f"{symbol} needs your attention: consider closing it"
    return f"{symbol} is due for a review"


def review_text(s: Structure, found: list[Signal], action: str) -> str:
    """The alert's body: what you hold, why it came up (most urgent first) and
    what the bot's rules say."""
    why = [
        f"• {x.plain or f'{x.name}: {x.detail}'}"
        for x in sorted(found, key=lambda x: x.priority)
    ]
    blocks = [position_text(s), "\n".join(["Why:"] + why) if why else ""]
    return "\n\n".join(b for b in blocks + [bot_text(action)] if b)

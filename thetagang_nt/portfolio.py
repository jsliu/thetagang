"""Nautilus cache -> thetagang view: prices, net legs, greeks and the SPX book.

Shared by the monitor (metrics) and the strategy (sizing). Every instrument lives
on one SMART venue (symbol_to_mic_venue={"": "SMART"}) so an option's underlying
resolves as "<symbol>.SMART" for Nautilus' GreeksCalculator."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING, Any

from nautilus_trader.cache.cache import Cache
from nautilus_trader.core.nautilus_pyo3 import (
    black_scholes_greeks,
    imply_vol_and_greeks,
)
from nautilus_trader.model.currencies import USD
from nautilus_trader.model.enums import OptionKind, PriceType
from nautilus_trader.model.greeks import GreeksCalculator
from nautilus_trader.model.identifiers import (
    InstrumentId,
    Venue,
    generic_spread_id_to_list,
    is_generic_spread_id,
)
from nautilus_trader.model.instruments import Equity, OptionContract

from thetagang_nt.rules import Leg, Unit, option_label, target_resizes, volga

if TYPE_CHECKING:
    from thetagang_nt.pm.core.surface import Smile

Smiles = dict[tuple[str, date], "Smile"]  # (underlying symbol, expiry) -> its smile

# ------------------------------------------------------------ the trade plan

ComboLegs = list[tuple[InstrumentId, int]]  # (leg, +1 buy / -1 sell per unit)


@dataclass
class Planned:
    """One order of the trade plan: `qty` units of `combo` at `price` (net mid
    per unit, negative = credit; None = not priced), adding `add` to the
    portfolio greeks (SPX beta-weighted, as Book)."""

    name: str
    symbol: str
    combo: ComboLegs
    qty: int
    price: float | None
    note: str = ""
    spx_per_unit: float | None = None
    add: dict[str, float] = field(default_factory=dict)
    want: int = 0  # units before the guards (shown when qty is 0: place by hand)


def order_text(cache: Cache, combo: ComboLegs, qty: int) -> str:
    """The order to enter, leg by leg in the old bot's names:
    'BUY 10 AA 20270115 40P / SELL 10 AA 20270115 35P' (no quantity when 0)."""
    parts = []
    for iid, ratio in combo:
        leg = leg_of(cache, iid, 1, 0.0)
        name = option_label(leg) if leg is not None else iid.symbol.value
        side = "BUY" if ratio > 0 else "SELL"
        parts.append(f"{side} {qty} {name}" if qty else f"{side} {name}")
    return " / ".join(parts)


def order_cost(cache: Cache, combo: ComboLegs, qty: int, price: float) -> float:
    """qty x net price x multiplier: + pays (debit), - receives (credit)."""
    ins = cache.instrument(combo[0][0]) if combo else None
    return qty * price * (float(ins.multiplier) if ins is not None else 1.0)


def legs_of(instrument_id: InstrumentId) -> list[tuple[InstrumentId, int]]:
    if is_generic_spread_id(instrument_id):
        return list(generic_spread_id_to_list(instrument_id))
    return [(instrument_id, 1)]


VENUE = Venue("SMART")
SPX = InstrumentId.from_str("^SPX.SMART")
VIX = InstrumentId.from_str("^VIX.SMART")
VIXMO = InstrumentId.from_str("^VIXMO.SMART")
INDEX_CONTRACTS = [
    {"secType": "IND", "symbol": s, "exchange": "CBOE"} for s in ("SPX", "VIX", "VIXMO")
]
VIX_ROOT = "^VIX"  # the underlying Nautilus gives VIX options
RATE = 0.0425  # GreeksCalculator's default flat rate
# An implied vol this low means the solver failed (e.g. IB's -1 "no quote"
# price): those greeks come back as zeros and must count as missing.
MIN_VOL = 1e-4


def is_index(symbol: str) -> bool:
    """Nautilus names index underlyings with a caret: ^SPX, ^VIX, ^NDX."""
    return symbol.startswith("^")


def underlying_id(symbol: str) -> InstrumentId:
    return InstrumentId.from_str(f"{symbol}.SMART")


def stock_contract(symbol: str) -> dict[str, str]:
    return {"secType": "STK", "symbol": symbol, "exchange": "SMART", "currency": "USD"}


def net_liquidation(cache: Cache) -> float | None:
    """The first account's USD net liquidation."""
    for acc in cache.accounts():
        total = acc.balance_total(USD)
        if total is not None:
            return total.as_double()
    return None


def price(cache: Cache, instrument_id: InstrumentId) -> float | None:
    """Mid of a two-sided quote, else the index price, else the last trade.
    IB sends -1 for a missing side, so anything <= 0 is no price."""
    q = cache.quote_tick(instrument_id)
    if q is not None:
        b, a = q.bid_price.as_double(), q.ask_price.as_double()
        if 0 < b <= a:
            return (b + a) / 2
    ip = cache.index_price(instrument_id)
    if ip is not None and ip.value.as_double() > 0:
        return ip.value.as_double()
    last = cache.price(instrument_id, PriceType.LAST)
    if last is not None and last.as_double() > 0:
        return last.as_double()
    return None


def bid(cache: Cache, instrument_id: InstrumentId) -> float | None:
    q = cache.quote_tick(instrument_id)
    if q is not None and q.bid_price.as_double() > 0:
        return q.bid_price.as_double()
    return None


def held_legs(cache: Cache) -> list[Leg]:
    """Net position per instrument (all strategies, EXTERNAL included).
    ponytail: one instrument split across strategies keeps the average price of
    the side that is net held; exact enough for P&L-of-premium rules."""
    by_id = defaultdict(list)
    for p in cache.positions_open(venue=VENUE):
        by_id[p.instrument_id].append(p)
    legs: list[Leg] = []
    for iid, positions in by_id.items():
        qty = sum(p.signed_qty for p in positions)
        ins = cache.instrument(iid)
        if abs(qty) < 1e-9 or ins is None:
            continue
        held = [p for p in positions if (p.signed_qty > 0) == (qty > 0)]
        avg = sum(p.avg_px_open * abs(p.signed_qty) for p in held) / sum(
            abs(p.signed_qty) for p in held
        )
        leg = leg_of(cache, iid, qty, avg)
        if leg is not None:  # CFDs, futures, ...: not managed
            legs.append(leg)
    return legs


def leg_of(cache: Cache, iid: InstrumentId, qty: float, avg: float) -> Leg | None:
    """A Leg for `qty` of a stock or option in the cache; None for anything else."""
    ins = cache.instrument(iid)
    if isinstance(ins, OptionContract):
        right = "C" if ins.option_kind == OptionKind.CALL else "P"
        symbol, strike = ins.underlying, float(ins.strike_price)
        expiry = ins.expiration_utc.date()
    elif isinstance(ins, Equity):
        right, symbol, strike, expiry = "", iid.symbol.value, 0.0, None
    else:
        return None
    mult = float(ins.multiplier)
    return Leg(iid, symbol, right, strike, expiry, qty, avg, price(cache, iid), mult)


# ------------------------------------------------------------------ greeks


@dataclass(frozen=True)
class Greeks:
    """Per share of one contract (multiply by qty x multiplier for a position)."""

    delta: float
    gamma: float
    theta: float  # $/day
    vega: float  # $ per vol point
    underlying: float
    vol: float
    price: float
    volga: float = 0.0  # vega change ($ per vol point) per vol point


def _ok(*values: float | None) -> bool:
    return all(v is not None and math.isfinite(v) for v in values)


def years_to(ins: OptionContract, today: date) -> float:
    return max((ins.expiration_utc.date() - today).days, 1) / 365.25


def parity_partner(cache: Cache, ins: OptionContract) -> OptionContract | None:
    """The other right at the same expiry and strike: its price gives the
    forward by put-call parity."""
    for other in cache.instruments(VENUE, underlying=ins.underlying):
        if (
            isinstance(other, OptionContract)
            and other.expiration_ns == ins.expiration_ns
            and other.strike_price == ins.strike_price
            and other.option_kind != ins.option_kind
        ):
            return other
    return None


def index_forward(cache: Cache, ins: OptionContract) -> float | None:
    """VIX options price off the VIX future of their expiry: F = C - P + K at the
    same strike (r ~ 0 over a month)."""
    other = parity_partner(cache, ins)
    if other is None:
        return None
    mine, theirs = price(cache, ins.id), price(cache, other.id)
    if mine is None or theirs is None:
        return None
    is_call = ins.option_kind == OptionKind.CALL
    call, put = (mine, theirs) if is_call else (theirs, mine)
    return call - put + float(ins.strike_price)


def option_greeks(
    cache: Cache,
    calc: GreeksCalculator,
    ins: OptionContract,
    today: date,
    forward: float | None = None,
    premium: float | None = None,
) -> Greeks | None:
    """Nautilus GreeksCalculator greeks implied from the option's mid. VIX options
    price off their expiry's VIX future, not the index: Black-76 (carry 0) on the
    parity forward (or `forward`), through the same Rust pricer. None, counted
    as missing greeks, without a usable option price or implied vol. `premium`:
    the option's price when the cache has none (no bid: half its ask)."""
    if premium is None and price(cache, ins.id) is None:  # no quote or last trade
        return None
    if premium is not None and ins.underlying != VIX_ROOT:
        und = price(cache, underlying_id(ins.underlying))
        if und is None:
            return None
        is_call = ins.option_kind == OptionKind.CALL
        strike, years = float(ins.strike_price), years_to(ins, today)
        g = imply_vol_and_greeks(und, RATE, RATE, is_call, strike, years, premium)
        if not _ok(g.delta, g.gamma, g.theta, g.vega, g.vol) or g.vol < MIN_VOL:
            return None
        g_volga = volga(g.vega, und, strike, years, g.vol, RATE)
        return Greeks(g.delta, g.gamma, g.theta, g.vega, und, g.vol, g.price, g_volga)
    if ins.underlying != VIX_ROOT:
        g = calc.instrument_greeks(ins.id)
        if g is None or not _ok(g.delta, g.gamma, g.theta, g.vega, g.vol):
            return None
        if g.vol < MIN_VOL:
            return None
        strike, years = float(ins.strike_price), years_to(ins, today)
        g_volga = volga(g.vega, g.underlying_price, strike, years, g.vol, RATE)
        return Greeks(
            g.delta,
            g.gamma,
            g.theta,
            g.vega,
            g.underlying_price,
            g.vol,
            g.price,
            g_volga,
        )
    opt = premium if premium is not None else price(cache, ins.id)
    und = forward or index_forward(cache, ins)
    if opt is None or und is None:
        return None
    is_call = ins.option_kind == OptionKind.CALL
    strike = float(ins.strike_price)
    g = imply_vol_and_greeks(und, RATE, 0.0, is_call, strike, years_to(ins, today), opt)
    if not _ok(g.delta, g.gamma, g.theta, g.vega, g.vol) or g.vol < MIN_VOL:
        return None
    years = years_to(ins, today)
    g_volga = volga(g.vega, und, strike, years, g.vol, 0.0)  # Black-76: carry 0
    return Greeks(g.delta, g.gamma, g.theta, g.vega, und, g.vol, g.price, g_volga)


# ------------------------------------------------------------------- book


@dataclass
class SymbolRisk:
    beta: float = 1.0
    plain_dollars: float = 0.0  # delta $ without beta
    beta_dollars: float = 0.0
    delta_shares: float = 0.0
    gamma: float = 0.0  # share delta change per $1 underlying move
    theta: float = 0.0
    vega: float = 0.0
    volga: float = 0.0
    price: float = 0.0


@dataclass
class Book:
    """The account in SPX terms. VIX options are left out: they move against SPX
    and price off VIX futures, so delta x beta isn't SPX exposure."""

    spx: float
    beta_dollars: float = 0.0
    plain_dollars: float = 0.0
    gamma: float = 0.0  # SPX delta change per SPX point
    theta: float = 0.0
    vega: float = 0.0
    volga: float = 0.0
    by_symbol: dict[str, SymbolRisk] = field(default_factory=dict)
    greeks: dict[InstrumentId, Greeks] = field(default_factory=dict)
    missing: list[InstrumentId] = field(default_factory=list)

    @property
    def spx_delta(self) -> float:
        return self.beta_dollars / self.spx if self.spx else 0.0


def build_book(
    cache: Cache,
    calc: GreeksCalculator,
    legs: list[Leg],
    betas: dict[str, float],
    spx: float,
    today: date,
) -> Book:
    book = Book(spx)
    for leg in legs:
        if leg.symbol == VIX_ROOT:
            continue
        beta = 1.0 if is_index(leg.symbol) else betas.get(leg.symbol, 1.0)
        row = book.by_symbol.setdefault(leg.symbol, SymbolRisk(beta=beta))
        if not leg.is_option:
            if leg.mid is None:
                book.missing.append(leg.instrument_id)
                continue
            delta, gamma, theta, vega, und = leg.qty, 0.0, 0.0, 0.0, leg.mid
            vol_ = 0.0
        else:
            g = option_greeks(cache, calc, cache.instrument(leg.instrument_id), today)
            if g is None:
                book.missing.append(leg.instrument_id)
                continue
            book.greeks[leg.instrument_id] = g
            size = leg.qty * leg.multiplier
            delta, gamma, und = g.delta * size, g.gamma * size, g.underlying
            theta, vega = g.theta * size, g.vega * size
            vol_ = g.volga * size
        row.price = und
        row.delta_shares += delta
        row.gamma += gamma
        row.theta += theta
        row.vega += vega
        row.volga += vol_
        row.plain_dollars += delta * und
        row.beta_dollars += delta * und * beta
        book.plain_dollars += delta * und
        book.beta_dollars += delta * und * beta
        book.gamma += gamma * (beta * und / spx) ** 2 if spx else 0.0
        book.theta += theta
        book.vega += vega
        book.volga += vol_
    return book


def contract_units(legs: list[Leg], book: Book, spx: float) -> dict[InstrumentId, Unit]:
    """Per contract held long: share delta, SPX gamma, theta, vega, volga."""
    out = {}
    for leg in legs:
        g, row = book.greeks.get(leg.instrument_id), book.by_symbol.get(leg.symbol)
        if g is None or row is None:
            continue
        m = leg.multiplier
        out[leg.instrument_id] = (
            g.delta * m,
            g.gamma * m * (row.beta * g.underlying / spx) ** 2,
            g.theta * m,
            g.vega * m,
            g.volga * m,
        )
    return out


def target_plan(
    cache: Cache,
    legs: list[Leg],
    book: Book,
    spx: float,
    skip: set[str],
    busy: set[str],
) -> list[Planned]:
    """The resize plan (the strategy's trade plan): one order per symbol toward its SPX
    delta = 0 target, priced at the legs' mid. Never adds short options (no margin
    check), never touches symbols in `skip` or with open orders (`busy`)."""
    unit = contract_units(legs, book, spx)
    out = []
    for r in target_resizes(legs, book, unit, skip):
        if not r.units:
            continue
        row, qty, note = book.by_symbol[r.symbol], abs(r.units), ""
        if r.symbol in busy:
            qty, note = 0, "open orders: next run"
        elif r.adds_short:
            qty, note = 0, "adds short options (no margin check): by hand"
        mids = [price(cache, iid) for iid, _ in r.combo]
        px = None
        if all(m is not None for m in mids):
            px = sum(s * m for (_, s), m in zip(r.combo, mids, strict=True))
        elif qty:
            note = "no quote"
        gamma, theta, vega, volga_ = r.greeks if qty else (0.0, 0.0, 0.0, 0.0)
        delta = r.delta if qty else 0.0
        out.append(
            Planned(
                r.text,
                r.symbol,
                list(r.combo),
                qty,
                px,
                note,
                r.delta / abs(r.units) * row.price * row.beta / spx,
                {
                    "beta_delta_dollars": delta * row.price * row.beta,
                    "delta_dollars": delta * row.price,
                    "gamma": gamma,
                    "theta": theta,
                    "vega": vega,
                    "volga": volga_,
                },
                abs(r.units),
            )
        )
    return out


def symbols_with_open_orders(cache: Cache) -> set[str]:
    """Underlying symbols with a working order (any leg of a combo)."""
    out = set()
    for order in cache.orders_open():
        for iid, _ in legs_of(order.instrument_id):
            ins = cache.instrument(iid)
            is_option = isinstance(ins, OptionContract)
            out.add(ins.underlying if is_option else iid.symbol.value)
    return out


def stress_pnl(
    cache: Cache,
    legs: list[Leg],
    book: Book,
    move: float,
    use_beta: bool,
    today: date,
    iv_beta: float = 0.0,
) -> float:
    """P&L if SPX moves by `move` and each underlying by beta x move (or 1 x move),
    options repriced with Nautilus' Black-Scholes at their current implied vol
    (`iv_beta` != 0: IV moved along the skew path, see `_reprice`)."""
    return _reprice(cache, legs, book, move, use_beta, today, iv_beta)[0]


def _reprice(
    cache: Cache,
    legs: list[Leg],
    book: Book,
    move: float,
    use_beta: bool,
    today: date,
    iv_beta: float = 0.0,
    smiles: Smiles | None = None,
) -> tuple[float, float, float | None]:
    """(P&L, vega $ per vol point, |vega|-weighted IV) after the move. Each option's
    IV shifts by iv_beta x its underlying's move: 0 is constant IV (the standard
    greeks); a spot-vol beta (about -1) is the skew path, IV up as SPX falls. With
    `smiles`, a leg whose expiry has one also slides along it as its moneyness moves
    (sticky delta): the beta moves the level, the smile the per-strike shape."""
    total = vega = iv_sum = weight = 0.0
    for leg in legs:
        row = book.by_symbol.get(leg.symbol)
        if row is None:
            continue
        m = max(move * (row.beta if use_beta else 1.0), -0.99)
        if not leg.is_option:
            if leg.mid is not None:
                total += leg.qty * leg.mid * m
            continue
        g = book.greeks.get(leg.instrument_id)
        if g is None or not _ok(g.vol) or g.vol <= 0:
            continue
        years = years_to(cache.instrument(leg.instrument_id), today)
        call = leg.right == "C"
        # ponytail: legs without a smile (index options, not yet measured, past its
        # strikes) get the level shift only; no term structure across expiries
        smile = smiles.get((leg.symbol, leg.expiry)) if smiles else None
        roll = smile.roll(leg.strike, g.underlying, m) if smile else 0.0
        vol = max(g.vol + iv_beta * m + roll, MIN_VOL)
        # moved minus unmoved, both from the same model: no move, no P&L (the
        # calculator's own price uses other conventions and would add an offset)
        moved = black_scholes_greeks(
            g.underlying * (1 + m), RATE, RATE, vol, call, leg.strike, years
        )
        now = black_scholes_greeks(
            g.underlying, RATE, RATE, g.vol, call, leg.strike, years
        ).price
        size = leg.qty * leg.multiplier
        total += size * (moved.price - now)
        vega += size * moved.vega
        iv_sum += abs(size * moved.vega) * vol
        weight += abs(size * moved.vega)
    return total, vega, (iv_sum / weight if weight else None)


def vix_pnl(
    cache: Cache, legs: list[Leg], book: Book, points: float, today: date
) -> float:
    """P&L if VIX moves by `points` with SPX unchanged: every option's implied
    vol shifts by the same vol points; VIX options' underlying moves by `points`
    at its current IV. Stocks don't move."""
    total = 0.0
    for leg in legs:
        g = book.greeks.get(leg.instrument_id)
        if not leg.is_option or g is None or not _ok(g.vol) or g.vol <= 0:
            continue
        years = years_to(cache.instrument(leg.instrument_id), today)
        call = leg.right == "C"
        # ponytail: parallel IV shift; single stocks' IV moves less than 1:1 with VIX,
        # and VIX futures less than spot. Scale by a vol beta if that matters.
        if leg.symbol == VIX_ROOT:
            spots, vols = (
                (max(g.underlying + points, 0.01), g.underlying),
                (g.vol, g.vol),
            )
        else:
            spots, vols = (
                (g.underlying, g.underlying),
                (max(g.vol + points / 100, 0.01), g.vol),
            )
        moved, now = (
            black_scholes_greeks(s, RATE, RATE, v, call, leg.strike, years).price
            for s, v in zip(spots, vols)
        )
        total += leg.qty * leg.multiplier * (moved - now)
    return total


CURVE_MOVES = tuple(i / 100 for i in range(-10, 11))  # SPX -10% .. +10%, 1% apart
VIX_MOVES = tuple(range(-10, 21))  # VIX points: -10 .. +20, floored at 9


def curve(cache: Cache, legs: list[Leg], book: Book, today: date) -> dict[float, float]:
    """{SPX price: theoretical P&L} for CURVE_MOVES (the stress model)."""
    return {
        round(book.spx * (1 + m), 2): stress_pnl(cache, legs, book, m, True, today)
        for m in CURVE_MOVES
    }


def smile_coverage(legs: list[Leg], book: Book, smiles: Smiles) -> float | None:
    """Share of the book's priced options inside their expiry's quoted smile: the
    rest get no per-strike skew, so a low share understates it. None without any."""
    inside = [
        (s := smiles.get((leg.symbol, leg.expiry))) is not None
        and s.covers(math.log(leg.strike / g.underlying))
        for leg in legs
        if leg.is_option
        and leg.symbol in book.by_symbol
        and (g := book.greeks.get(leg.instrument_id)) is not None
        and g.underlying > 0
    ]
    return sum(inside) / len(inside) if inside else None


SHOCK = 0.02  # the SPX +-2% scenarios
STEP = 0.0025  # finite-difference step for delta and gamma, a fraction of SPX
SHADOW_MOVES = tuple(i / 1000 for i in range(-20, 21, 5))  # SPX -2% .. +2%


def scenario_metrics(
    cache: Cache,
    legs: list[Leg],
    book: Book,
    today: date,
    iv_beta: float,
    smiles: Smiles | None = None,
) -> tuple[dict[str, dict[str, float | None]], dict[float, tuple[float, float]]]:
    """calculateScenarioMetrics: the book revalued at SPX now, +2% and -2% (beta-
        weighted, as the stress table), IV held (iv_beta 0) or moved along the skew path:
    the spot-vol beta moves its level, each leg's expiry smile (if given) its shape.

        Delta and gamma are finite differences of that P&L per SPX point, so on the skew
        path they are the shadow (IV-adjusted) delta and gamma: they carry vega x dIV/dSPX
        and vanna, not only Black-Scholes gamma at a fixed IV. Up gamma is the average
        gamma from now to +2%, down gamma from -2% to now.

        Returns ({metric: {shock: value}}, {SPX level: (gamma, P&L)} over -2% .. +2%)."""
    s, h = book.spx, STEP
    memo: dict[float, tuple[float, float, float | None]] = {}

    def at(x: float) -> tuple[float, float, float | None]:
        key = round(x, 6)
        if key not in memo:
            memo[key] = _reprice(cache, legs, book, x, True, today, iv_beta, smiles)
        return memo[key]

    def delta(x: float) -> float:  # SPX delta: $ per SPX point
        return (at(x + h)[0] - at(x - h)[0]) / (2 * h * s)

    def gamma(x: float) -> float:  # SPX delta change per SPX point
        return (at(x + h)[0] - 2 * at(x)[0] + at(x - h)[0]) / (h * s) ** 2

    shocks = {"now": 0.0, "up": SHOCK, "down": -SHOCK}
    out: dict[str, dict[str, float | None]] = {
        "spx_delta": {k: delta(x) for k, x in shocks.items()},
        "beta_delta_dollars": {k: delta(x) * s * (1 + x) for k, x in shocks.items()},
        "gamma": {k: gamma(x) for k, x in shocks.items()},
        "gamma_path": {
            "now": gamma(0.0),
            "up": (delta(SHOCK) - delta(0.0)) / (SHOCK * s),
            "down": (delta(0.0) - delta(-SHOCK)) / (SHOCK * s),
        },
        "vega": {k: at(x)[1] for k, x in shocks.items()},
        "iv": {k: _points(at(x)[2]) for k, x in shocks.items()},
        "pnl": {k: at(x)[0] for k, x in shocks.items()},
    }
    points = {round(s * (1 + x), 2): (gamma(x), at(x)[0]) for x in SHADOW_MOVES}
    return out, points


def _points(iv: float | None) -> float | None:
    return None if iv is None else iv * 100  # vol points, as the $/vol pt rows


def vix_curve(
    cache: Cache, legs: list[Leg], book: Book, vix: float | None, today: date
) -> dict[float, float]:
    """{VIX level: theoretical P&L} for VIX_MOVES; empty without a VIX price."""
    if not vix:
        return {}
    return {
        round(vix + d, 2): vix_pnl(cache, legs, book, d, today)
        for d in VIX_MOVES
        if vix + d >= 9
    }


def proposal_legs(cache: Cache, p: Any) -> list[Leg]:
    """A proposal or planned order (anything with .combo and .qty) as positions,
    at mid (so no P&L yet)."""
    out = []
    for iid, ratio in p.combo:
        leg = leg_of(cache, iid, p.qty * ratio, price(cache, iid) or 0.0)
        if leg is not None:
            out.append(leg)
    return out

"""thetagang_nt: ported decision rules and config loading (run with the
nautilus extra installed: pytest tests_nt)."""

from datetime import date
from types import SimpleNamespace

import pytest

from thetagang_nt.rules import (
    Candidate,
    Leg,
    Plan,
    RollWhen,
    breakeven_move,
    compute_beta,
    credit_pnl,
    debit_take_profit_value,
    delta_band_dollars,
    expected_move,
    gamma_pnl,
    neutrality,
    parse_trade,
    pick_contract,
    position_rows,
    roll_strike_limit,
    should_close,
    should_roll,
    size_plans,
    split_option_legs,
    vix_hedge_weight,
)

EXP = date(2026, 12, 18)


def opt(right: str, strike: float, qty: float, avg: float, mid: float | None) -> Leg:
    return Leg(f"{right}{strike}", "AA", right, strike, EXP, qty, avg, mid)


def stock(qty: float, avg: float = 30.0) -> Leg:
    return Leg("AA", "AA", "", 0.0, None, qty, avg, 31.0, 1.0)


def cand(strike: float, dte: int, delta: float, px: float) -> Candidate:
    return Candidate(strike, strike, EXP, dte, delta, px)


def test_split_pairs_credit_then_debit_and_flags_diagonals() -> None:
    short_put, long_put = opt("P", 30, -2, 1.0, 0.4), opt("P", 25, 2, 0.3, 0.1)
    debit_long, debit_short = opt("C", 35, 1, 2.0, 2.5), opt("C", 40, -1, 0.8, 1.0)
    pairs, unpaired, mixed = split_option_legs(
        [short_put, long_put, debit_long, debit_short]
    )
    assert pairs == [(short_put, long_put), (debit_short, debit_long)]
    assert unpaired == [] and mixed == set()

    # different quantities: no vertical; a short and a long put = diagonal
    legs = [opt("P", 30, -2, 1, 1), opt("P", 25, 1, 1, 1)]
    pairs, unpaired, mixed = split_option_legs(legs)
    assert pairs == [] and mixed == {"P"}


def test_covered_calls_never_pair_with_long_calls() -> None:
    short_call, long_call = opt("C", 40, -1, 1.0, 0.5), opt("C", 35, 1, 2.0, 2.0)
    pairs, _, mixed = split_option_legs([stock(100), short_call, long_call])
    assert pairs == [] and "C" not in mixed


def test_roll_rules_match_roll_when() -> None:
    rw = RollWhen(pnl=0.9, dte=10, min_pnl=0.7, close_at_pnl=0.9)
    assert should_roll(rw, "P", False, 5, 0.75)  # near expiry, enough P&L
    assert not should_roll(rw, "P", False, 5, 0.5)
    assert should_roll(rw, "P", False, 40, 0.95)  # P&L target
    assert not should_roll(RollWhen(itm={"C": True, "P": False}), "P", True, 1, 1.0)
    always = RollWhen(always_when_itm={"C": True, "P": False})
    assert should_roll(always, "C", True, 99, -5)
    assert not should_roll(RollWhen(max_dte=30), "P", False, 45, 0.99)
    assert should_close(rw, 0.95) and not should_close(rw, 0.9)


def test_roll_strike_limit_is_symmetric() -> None:
    # captured 1.0: a put may roll up to strike + 1, a call down to strike - 1
    assert roll_strike_limit("P", 30, 1.0, False, None) == 31
    assert roll_strike_limit("C", 30, 1.0, False, None) == 29
    assert roll_strike_limit("P", 30, 1.0, True, None) == 30  # ITM: same or safer
    assert roll_strike_limit("P", 30, 1.0, False, 30.5) == 30.5  # configured cap


def test_spread_pnl_and_take_profit() -> None:
    short, long = opt("P", 30, -1, 1.0, 0.3), opt("P", 25, 1, 0.2, 0.1)
    assert credit_pnl(short, long) == pytest.approx((0.8 - 0.2) / 0.8)
    # debit 2 on a width of 5: 80% of the max profit 3 -> value 4.4
    d_short, d_long = opt("C", 40, -1, 1.0, 1.0), opt("C", 35, 1, 3.0, 3.0)
    assert debit_take_profit_value(d_short, d_long, 0.8) == pytest.approx(4.4)


def test_pick_contract_nearest_expiry_then_highest_delta_under_target() -> None:
    cands = [
        cand(28, 30, -0.25, 0.6),
        cand(29, 30, -0.31, 0.8),
        cand(27, 30, -0.18, 0.4),
        cand(28, 37, -0.29, 0.9),
    ]
    assert pick_contract(cands, "P", 30, 0.3, 0.05).strike == 28
    # price floor 0.5: 27 is too cheap, 28 still fits
    assert pick_contract(cands, "P", 30, 0.3, 0.5).strike == 28
    # nothing under the target and min_price set: smallest delta above it
    assert pick_contract([cand(29, 30, -0.31, 0.8)], "P", 30, 0.3, 0.05).strike == 29
    assert pick_contract([cand(29, 30, -0.31, 0.8)], "P", 30, 0.3, 0.0) is None


def test_size_plans_by_weight_never_wrong_way() -> None:
    a = Plan(2.0, None, unit_spx=-0.5, priced=True)
    b = Plan(1.0, 3, unit_spx=-0.5, priced=True)
    wrong = Plan(1.0, None, unit_spx=0.5, priced=True)
    size_plans([a, b, wrong], need=-6.0)  # bring SPX delta down by 6
    assert (a.units, b.units, wrong.units) == (8, 3, 0)
    assert "capped" in b.note and "wrong way" in wrong.note


def test_vix_weight_uses_first_matching_band() -> None:
    bands = [
        SimpleNamespace(lower_bound=None, upper_bound=15.0, weight=0.0),
        SimpleNamespace(lower_bound=15.0, upper_bound=30.0, weight=0.01),
        SimpleNamespace(lower_bound=30.0, upper_bound=50.0, weight=0.005),
        SimpleNamespace(lower_bound=50.0, upper_bound=None, weight=0.0),
    ]
    weights = [vix_hedge_weight(bands, v) for v in (12, 15, 29.9, 40, 60)]
    assert weights == [0, 0.01, 0.01, 0.005, 0]


def test_beta_of_a_scaled_series() -> None:
    index = {i: 100 * (1.01 if i % 2 else 0.995) ** i for i in range(40)}
    stock_closes = {d: 50 * (v / 100) ** 2 for d, v in index.items()}  # 2x log returns
    assert compute_beta(stock_closes, index) == pytest.approx(2.0)
    assert compute_beta({1: 1.0}, index) is None


def test_sample_config_loads() -> None:
    pytest.importorskip("nautilus_trader")
    from thetagang_nt.config import load, node_config

    app = load("thetagang.nt.toml")
    assert app.strategy is not None and app.strategy.trading.dry_run
    assert app.strategy.credit.roll_when.rules().close_at_pnl == 0.9
    assert app.strategy.debit.roll_when.dte == 10
    assert node_config(app).trader_id.value == "THETAGANG-001"


def test_roles_split_monitoring_from_trading() -> None:
    pytest.importorskip("nautilus_trader")
    from thetagang_nt.config import load, split

    app = load("thetagang.nt.toml")  # has a [strategy] section, client_id 11
    monitor, strategy, cid = split(app, "monitor")
    assert strategy is None and monitor.publish and cid == 12  # can never trade
    monitor, strategy, cid = split(app, "trade")
    assert (
        strategy is app.strategy and not monitor.publish and cid == 11
    )  # no doubled metrics
    monitor, strategy, cid = split(app, "all")
    assert strategy is app.strategy and monitor.publish and cid == 11
    with pytest.raises(ValueError, match="role"):
        split(app, "everything")


# ------------------------------------------- dashboard: proposals and actions

from thetagang_nt.rules import (  # noqa: E402
    position_actions,
    side_weight,
    stock_trade,
    symbol_adjustment,
    vix_hedge_action,
    zero_delta_targets,
)

TODAY = date(2026, 11, 2)  # EXP is 46 days out


def test_zero_delta_targets_zero_both_totals() -> None:
    now = {"A": 50_000.0, "B": -10_000.0, "C": 20_000.0}
    betas = {"A": 1.5, "B": 0.8, "C": 1.0}
    target = zero_delta_targets(now, betas)
    assert sum(target.values()) == pytest.approx(0, abs=1e-6)
    assert sum(betas[s] * v for s, v in target.items()) == pytest.approx(0, abs=1e-6)
    assert side_weight(-300.0, 1000.0) == (pytest.approx(0.3), "short")
    assert side_weight(0.1, 1000.0) == (0.0, "")


def test_net_target_contracts_never_flip_or_sell_covering_shares() -> None:
    put = opt("P", 30, -2, 1.0, 0.5)  # short 2 puts: +50 share delta per contract
    unit = {put.instrument_id: (-50.0, 0.0, 1.0, -2.0, 0.5)}
    traded, text, _ = symbol_adjustment(
        [put], -500.0, unit
    )  # wants -500: only 2 to buy back
    assert traded == -100.0 and text == "+2 P30"
    shares, call = stock(200), opt("C", 40, -1, 1.0, 0.5)
    traded, text, _ = symbol_adjustment(
        [shares, call], -500.0, {}
    )  # call has no greeks
    assert traded == -100 and text == "-100 shares"  # 100 of the 200 cover the call
    assert stock_trade(-300, 100) == -100 and stock_trade(50, 100) == 50


def test_actions_follow_roll_when_and_show_take_profit() -> None:
    rw = RollWhen(pnl=0.9, dte=10, min_pnl=0.7, close_at_pnl=0.9)

    def act(*legs: Leg) -> dict:
        found = position_actions(list(legs), 40.0, rw, 0.8, TODAY)
        return {a.name: a for a in found}

    shorts = act(opt("P", 30, -1, 1.0, 0.05), opt("C", 50, -1, 2.0, 1.5))
    assert shorts["AA 20261218 30P"].action == "roll"  # 95% of the premium captured
    assert shorts["AA 20261218 30P"].take_profit == pytest.approx(
        0.1
    )  # buy back at <= 10% of 1.0
    assert shorts["AA 20261218 50C"].action == "keep"  # 25% captured
    # standalone longs follow the debit rules: take profit at 2x paid, else roll at DTE
    long_call = act(opt("C", 60, 2, 1.0, 1.2))["AA 20261218 60C"]
    assert long_call.action == "keep" and long_call.take_profit == pytest.approx(2.0)
    assert act(opt("C", 60, 2, 1.0, 2.1))["AA 20261218 60C"].action == (
        "close (take-profit)"
    )
    near = position_actions(
        [opt("C", 60, 2, 1.0, 1.2)], 40.0, rw, 0.8, TODAY, False, 50
    )
    assert near[0].action == "roll (46 days left)"
    # a short and a long call of different sizes are a diagonal: left alone, as before
    mixed = act(opt("C", 50, -1, 2.0, 1.5), opt("C", 60, 2, 1.0, 1.2))
    assert {a.action for a in mixed.values()} == {"by hand (calendar/diagonal)"}


def test_spread_actions_and_index_options_are_left_alone() -> None:
    rw = RollWhen(pnl=0.9, dte=10, min_pnl=0.7, close_at_pnl=0.9)
    # debit put spread: paid 2 for a 5 wide spread now worth 4.5 -> past the 80% take-profit (4.4)
    debit = position_actions(
        [opt("P", 40, 1, 3.0, 5.0), opt("P", 35, -1, 1.0, 0.5)],
        38.0,
        rw,
        0.8,
        TODAY,
    )
    assert debit[0].kind == "debit spread" and debit[0].action == "close (take-profit)"
    assert debit[0].take_profit == pytest.approx(4.4)
    index_put = Leg("SPX P", "^SPX", "P", 6000.0, EXP, -1, 10.0, 1.0)
    assert (
        position_actions([index_put], 7000.0, rw, 0.8, TODAY)[0].action
        == "by hand (index option)"
    )


def test_vix_hedge_action() -> None:
    cfg = SimpleNamespace(
        enabled=True,
        close_hedges_when_vix_exceeds=30.0,
        allocation=[SimpleNamespace(lower_bound=15.0, upper_bound=30.0, weight=0.01)],
    )
    assert vix_hedge_action(5, 35.0, 33.0, cfg)[0] == "sell all (VIX above threshold)"
    assert vix_hedge_action(5, 20.0, 21.0, cfg)[0] == "keep"
    assert vix_hedge_action(0, 20.0, 21.0, cfg) == ("buy calls (1.0% of net liq)", 0.01)
    assert vix_hedge_action(0, 20.0, 40.0, cfg)[0] == "none (weight 0)"


def test_a_metric_label_may_be_called_name() -> None:
    """Regression: a `name` label once broke the whole monitor refresh."""
    pytest.importorskip("nautilus_trader")
    from thetagang_nt.monitor import _Families

    f = _Families()
    f.set("action", "help", 2.0, name="AA 270115P40", field="qty")
    (sample,) = f.by_name["action"].samples
    assert (
        sample.labels == {"name": "AA 270115P40", "field": "qty"}
        and sample.value == 2.0
    )


def test_volga_matches_nautilus_black_scholes() -> None:
    """Volga = change in vega ($ per vol point) per vol point, checked by bumping
    the vol in NautilusTrader's own Black-Scholes."""
    nt = pytest.importorskip("nautilus_trader.core.nautilus_pyo3")
    from thetagang_nt.rules import volga

    spot, strike, years, vol, rate = 100.0, 120.0, 0.5, 0.30, 0.0425

    def vega(v: float) -> float:
        return nt.black_scholes_greeks(spot, rate, rate, v, True, strike, years).vega

    expected = vega(vol + 0.005) - vega(vol - 0.005)  # per vol point
    assert volga(vega(vol), spot, strike, years, vol, rate) == pytest.approx(
        expected, rel=2e-3
    )
    assert volga(1.0, spot, strike, years, float("nan"), rate) == 0.0


def test_dashboard_names_and_wording_follow_the_old_bot() -> None:
    pytest.importorskip("nautilus_trader")
    from thetagang_nt.monitor import action_text, take_profit_text
    from thetagang_nt.rules import Action, option_label, spread_name

    put, long_put = opt("P", 43, -1, 1.0, 0.5), opt("P", 40, 1, 0.4, 0.2)
    assert option_label(put) == "AA 20261218 43P"
    assert spread_name(put, long_put) == "AA 20261218 40/43P"
    index_put = Leg("x", "^SPX", "P", 6000.0, EXP, -1, 10.0, 1.0)
    assert option_label(index_put) == "SPX 20261218 6000P"
    short = Action(
        "short", "AA 20261218 43P", "AA", "P", -1, 40, 0.5, 0.1, "buy <=", "roll"
    )
    assert (
        take_profit_text(short) == "buy <= $0.10"
        and action_text(short.action) == "Roll"
    )
    long = Action("long", "x", "AA", "C", 2, 40, None, 2.0, "sell >=", "keep")
    assert take_profit_text(long) == "sell >= $2.00"
    alert = "roll or close by hand (|delta| >= 0.8)"
    assert action_text(alert) == "Roll or close by hand (|Δ| >= 0.8)"


def test_failed_implied_vol_counts_as_missing_greeks() -> None:
    """Regression: with no quote, Nautilus returned IV 1e-8 and delta 0; that must
    be "no greeks", never a zero-delta position."""
    pytest.importorskip("nautilus_trader")
    from datetime import datetime, timezone

    from thetagang_nt import portfolio

    expiry = datetime(2026, 12, 18, 21, tzinfo=timezone.utc)
    ins = SimpleNamespace(
        underlying="AA", id="AA C40", strike_price=40.0, expiration_utc=expiry
    )
    failed = SimpleNamespace(
        delta=0.0,
        gamma=0.0,
        theta=0.0,
        vega=0.0,
        vol=1e-8,
        underlying_price=40.0,
        price=0.0,
    )
    good = SimpleNamespace(
        delta=0.4,
        gamma=0.05,
        theta=-0.02,
        vega=0.08,
        vol=0.35,
        underlying_price=40.0,
        price=1.2,
    )

    def run(mid: float | None, g: SimpleNamespace) -> object:
        calc = SimpleNamespace(instrument_greeks=lambda iid: g)
        original = portfolio.price
        portfolio.price = lambda cache, iid: mid
        try:
            return portfolio.option_greeks(None, calc, ins, date(2026, 11, 2))
        finally:
            portfolio.price = original

    assert run(1.2, failed) is None  # the solver failed
    assert run(None, good) is None  # no price of its own
    assert run(1.2, good).delta == 0.4


def test_delta_band_is_theta_based_and_capped_by_net_liq():
    # $300/day theta: a 1% SPX day may cost one day of theta -> $30k band
    assert delta_band_dollars(300, 1_000_000, 1.0, 0.05) == pytest.approx(30_000)
    assert delta_band_dollars(-300, 1_000_000, 2.0, 0.05) == pytest.approx(
        50_000
    )  # capped
    assert delta_band_dollars(0, 1_000_000, 1.0, 0.05) == 50_000  # no theta: the cap
    assert [neutrality(x, 30_000) for x in (-30_000, 45_000, -60_001)] == [
        "neutral",
        "drifting",
        "off neutral",
    ]


def test_gamma_pnl_and_breakeven_move():
    # short gamma -0.004 SPX delta per point at SPX 7,500: a 1% day (75 pts) costs 1/2 x 0.004 x 75^2
    assert gamma_pnl(-0.004, 7_500) == pytest.approx(-11.25)
    assert gamma_pnl(-0.004, 7_500, 0.02) == pytest.approx(
        -45.0
    )  # twice the move, 4x the cost
    # $11.25 of theta is exactly paid for by a 1% day
    kind, move = breakeven_move(11.25, -0.004, 7_500)  # short gamma, earning theta
    assert kind == "max" and move == pytest.approx(0.01)  # bigger days lose
    kind, move = breakeven_move(-11.25, 0.004, 7_500)  # long gamma, paying theta
    assert kind == "min" and move == pytest.approx(0.01)  # smaller days lose
    assert breakeven_move(11.25, 0.004, 7_500) is None  # every day wins
    assert breakeven_move(-11.25, -0.004, 7_500) is None  # every day loses
    assert breakeven_move(0.0, -0.004, 7_500) is None  # no theta


def test_expected_move_follows_vix():
    assert expected_move(16) == pytest.approx(0.01, rel=0.01)  # VIX 16: about a 1% day
    assert expected_move(30) == pytest.approx(0.0189, rel=0.01)
    assert expected_move(None) == 0.01  # no VIX price: the fixed 1% day


def test_positions_are_ordered_by_expiry_with_stocks_last():
    stock = Leg("ms", "MS", "", 0.0, None, 200, 183.0, 183.0, 1.0)
    far = Leg("ms2", "MS", "C", 195.0, date(2026, 12, 18), -1, 0.15, 0.1)
    near = Leg("ms1", "MS", "C", 192.5, date(2026, 10, 30), -1, 0.29, 0.2)
    ewq = Leg("ewq", "EWQ", "C", 43.0, EXP, -10, 0.4, 0.3)  # EXP = 2026-12-18
    aa = Leg("aa", "AA", "", 0.0, None, 100, 30.0, 31.0, 1.0)
    rows = position_rows([far, near, ewq, stock, aa])
    assert [(leg.instrument_id, row, stripe) for leg, row, stripe in rows] == [
        ("ms1", 0, 0),  # nearest expiry first,
        ("ewq", 1, 1),  # one date: by symbol, one stripe
        ("ms2", 2, 1),
        ("aa", 3, 0),  # stocks at the bottom, by symbol
        ("ms", 4, 0),
    ]


def test_parse_trade_reads_the_readme_examples():
    stock = parse_trade("buy 100 MS")
    assert (stock.side, stock.qty, stock.symbol, stock.legs) == (1, 100, "MS", ())
    put = parse_trade("sell 2 aa 20261218 40P")
    assert (put.side, put.qty, put.symbol, put.expiry) == (
        -1,
        2,
        "AA",
        date(2026, 12, 18),
    )
    assert put.legs == (("P", 40.0, 1),)
    spread = parse_trade("buy 1 AA 20261218 40P/23P")  # buy the 40 put, sell the 23 put
    assert spread.legs == (("P", 40.0, 1), ("P", 23.0, -1))
    assert parse_trade("sell 1 SPY 20261218 700/690P").legs == (
        ("P", 700.0, 1),
        ("P", 690.0, -1),
    )
    for bad in (
        "buy MS",
        "hold 1 MS",
        "buy 0 MS",
        "buy 1 MS 2026-12-18 40P",
        "buy 1 MS 20261218 40X",
    ):
        with pytest.raises(ValueError):
            parse_trade(bad)


def test_pretrade_runs_beside_the_monitor_and_trader_and_approval_is_checked() -> None:
    pytest.importorskip("nautilus_trader")
    import msgspec

    from thetagang_nt.config import DiscretionaryConfig, load, split

    app = load("thetagang.nt.toml")
    ids = {role: split(app, role)[2] for role in ("trade", "monitor", "pretrade")}
    assert len(set(ids.values())) == 3  # three IB connections, three client ids
    assert not split(app, "pretrade")[0].publish  # its metrics are pretrade's own
    assert app.strategy.trading.approve_trades == "auto"
    with pytest.raises(msgspec.ValidationError):
        msgspec.convert({"trading": {"approve_trades": "maybe"}}, DiscretionaryConfig)


def test_debit_spreads_roll_by_their_own_dte_not_credit_roll_when() -> None:
    spread = [opt("P", 40, 1, 2.0, 2.5), opt("P", 35, -1, 1.0, 1.0)]  # 46 DTE, under tp
    rw = RollWhen(dte=10)  # credit rule: far from rolling
    act = lambda d: position_actions(spread, 38.0, rw, 0.8, TODAY, False, d)
    assert act(10)[0].action != "roll"
    assert act(50)[0].action == "roll (46 days left)"
    # [debit.roll_when] delta: the long leg deep in the money also rolls it
    deep = {"P40": -0.85}
    by_delta = lambda d: (
        position_actions(spread, 38.0, rw, 0.8, TODAY, False, 10, 1.0, None, deep, d)[
            0
        ].action
    )
    assert by_delta(0.7) == "roll (|delta| 0.85 >= 0.7)"
    assert by_delta(0.9) == "keep" and by_delta(0.0) == "keep"


def test_target_orders_point_the_right_way_and_never_add_shorts() -> None:
    from thetagang_nt.rules import symbol_resize

    put = opt("P", 30, -2, 1.0, 0.5)  # short 2 puts: buying back adds share delta
    unit = {put.instrument_id: (-50.0, 0.0, 1.0, -2.0, 0.5)}
    r = symbol_resize("AA", [put], -100.0, unit)
    assert (r.units, r.combo, r.adds_short) == (2, (("P30", 1),), False)  # buy 2 back
    r = symbol_resize("AA", [put], 100.0, unit)  # wants more: sell more puts
    assert (r.units, r.combo, r.adds_short) == (-2, (("P30", -1),), True)
    shares = stock(200)
    r = symbol_resize("AA", [shares], -50.4, {})
    assert (r.units, r.combo, r.text) == (-50, (("AA", -1),), "-50 shares")
    # a credit put spread (short 30, long 25), resized as whole spreads
    short, long = opt("P", 30, -1, 1.0, 0.5), opt("P", 25, 1, 0.4, 0.2)
    unit = {"P30": (-50.0, 0, 1.0, -2.0, 0), "P25": (-30.0, 0, -0.5, 1.0, 0)}
    close = symbol_resize("AA", [short, long], -40.0, unit)  # one spread = +20 shares
    assert close.units == -1 and close.combo == (("P30", 1), ("P25", -1))
    assert not close.adds_short  # closing a spread buys the short back
    more = symbol_resize("AA", [short, long], 40.0, unit)
    assert more.units == 2 and more.adds_short  # opening credit spreads (+20 each)
    assert more.combo == (("P30", -1), ("P25", 1))  # sell the short, buy the long


def test_ignore_missing_greeks_exempts_only_those_symbols() -> None:
    from thetagang_nt.rules import blocking_missing

    missing = [("DGRO 95C", "DGRO"), ("DXYZ 75C", "DXYZ"), ("AA 30P", "AA")]
    assert blocking_missing(missing, set()) == ["DGRO 95C", "DXYZ 75C", "AA 30P"]
    assert blocking_missing(missing, {"DGRO", "DXYZ"}) == ["AA 30P"]
    assert blocking_missing(missing, {"DGRO", "DXYZ", "AA"}) == []


def test_stress_is_zero_without_a_move_and_compares_like_with_like() -> None:
    pytest.importorskip("nautilus_trader")
    from datetime import UTC, datetime

    from thetagang_nt.portfolio import Book, Greeks, SymbolRisk, stress_pnl

    call = Leg("C40", "AA", "C", 40.0, EXP, 2, 1.0, 2.5)
    # the calculator's own price (9.99) differs from the stress model's: it must
    # not leak into the scenarios as a constant offset
    greeks = Greeks(0.5, 0.05, -0.02, 0.06, 40.0, 0.35, 9.99)
    book = Book(
        spx=7000.0, by_symbol={"AA": SymbolRisk(beta=1.2)}, greeks={"C40": greeks}
    )
    expiry = datetime(EXP.year, EXP.month, EXP.day, tzinfo=UTC)
    cache = SimpleNamespace(
        instrument=lambda iid: SimpleNamespace(expiration_utc=expiry)
    )
    today = date(2026, 11, 2)
    assert stress_pnl(cache, [call], book, 0.0, True, today) == pytest.approx(
        0.0, abs=1e-9
    )
    up = stress_pnl(cache, [call], book, 0.01, True, today)
    down = stress_pnl(cache, [call], book, -0.01, True, today)
    assert up > 0 > down  # a long call gains on the way up
    assert abs(up) < 2 * 100 * 0.6 * 40 * 0.012  # about delta x move, not thousands


def test_pretrade_candidates_load_and_are_checked() -> None:
    pytest.importorskip("nautilus_trader")
    import msgspec

    from thetagang_nt.config import PreTradeSectionConfig
    from thetagang_nt.pretrade import Proposal, sendable

    trade = {"symbol": "AA", "structure": "put_debit_spread", "width": 5.0}
    section = msgspec.convert(
        {"candidates": [{"name": "AA spread", "trades": [trade]}]},
        PreTradeSectionConfig,
    )
    assert section.candidates[0].trades[0].width == 5.0
    with pytest.raises(msgspec.ValidationError, match="no trades"):
        msgspec.convert({"candidates": [{"name": "empty"}]}, PreTradeSectionConfig)
    with pytest.raises(msgspec.ValidationError, match="distinct"):
        twice = {"name": "same", "trades": [trade]}
        msgspec.convert({"candidates": [twice, twice]}, PreTradeSectionConfig)
    priced = Proposal("a", "AA", [("x", 1)], 2, 1.5)
    unpriced = Proposal("b", "AA", [("x", 1)], 2, None, "no quote")
    zero = Proposal("c", "AA", [("x", 1)], 0, 1.5, "capped")
    assert sendable([priced, unpriced, zero]) == [priced]


def test_scan_reaches_out_of_the_money_on_a_fine_strike_grid() -> None:
    from thetagang_nt.rules import scan_strikes

    spy = [float(k) for k in range(700, 809)]  # $1 apart, up to 5% above 769.57
    picked = scan_strikes(spy, 769.57, 15)
    assert len(picked) <= 15 and picked == sorted(picked)
    assert min(picked) <= 745 and max(picked) >= 790  # both sides of the money
    aa = [float(k) for k in range(20, 60, 5)]  # a coarse grid: all of it
    assert scan_strikes(aa, 41.0, 15) == aa


def test_an_unanswered_prompt_times_out_and_an_answer_comes_back() -> None:
    pytest.importorskip("nautilus_trader")
    import asyncio
    import builtins

    from thetagang_nt.pretrade import ask_within

    original = builtins.input
    try:
        builtins.input = lambda _prompt: "2"
        assert asyncio.run(ask_within("which? ", 5)) == "2"
        builtins.input = lambda _prompt: __import__("time").sleep(5) or "late"
        assert asyncio.run(ask_within("which? ", 0.2)) is None  # gave up, did not hang
    finally:
        builtins.input = original


def test_pnl_curve_spans_spx_and_is_zero_today() -> None:
    pytest.importorskip("nautilus_trader")
    from datetime import UTC, datetime

    from thetagang_nt.portfolio import Book, Greeks, SymbolRisk, curve

    call = Leg("C40", "AA", "C", 40.0, EXP, 2, 1.0, 2.5)
    greeks = Greeks(0.5, 0.05, -0.02, 0.06, 40.0, 0.35, 2.5)
    book = Book(
        spx=7000.0, by_symbol={"AA": SymbolRisk(beta=1.2)}, greeks={"C40": greeks}
    )
    expiry = datetime(EXP.year, EXP.month, EXP.day, tzinfo=UTC)
    cache = SimpleNamespace(
        instrument=lambda iid: SimpleNamespace(expiration_utc=expiry)
    )
    points = curve(cache, [call], book, date(2026, 11, 2))
    assert (
        len(points) == 21
        and min(points) == pytest.approx(6300)
        and max(points) == pytest.approx(7700)
    )
    assert points[7000.0] == pytest.approx(0.0, abs=1e-9)
    assert points[7700.0] > 0 > points[6300.0]  # a long call: up the curve to the right


def test_spot_vol_beta_recovers_the_slope_of_vix_on_spx() -> None:
    import math

    from thetagang_nt.rules import spot_vol_beta

    spx, vix, s, v = {}, {}, 7000.0, 20.0
    for day in range(60):
        r = 0.01 * math.sin(day)  # SPX log return; VIX -1 point per +1%
        s, v = s * math.exp(r), v - 100 * r
        spx[day], vix[day] = s, v
    assert spot_vol_beta(vix, spx) == pytest.approx(-1.0, rel=1e-6)
    assert spot_vol_beta({0: 20.0}, {0: 7000.0}) is None


def test_shadow_gamma_matches_bs_at_constant_iv_and_moves_iv_on_the_skew() -> None:
    pytest.importorskip("nautilus_trader")
    from datetime import UTC, datetime

    from thetagang_nt.portfolio import (
        RATE,
        Book,
        Greeks,
        SymbolRisk,
        black_scholes_greeks,
        scenario_metrics,
        years_to,
    )

    call = Leg("C40", "AA", "C", 40.0, EXP, 2, 1.0, 2.5)
    greeks = Greeks(0.5, 0.05, -0.02, 0.06, 40.0, 0.35, 2.5)
    book = Book(
        spx=7000.0, by_symbol={"AA": SymbolRisk(beta=1.2)}, greeks={"C40": greeks}
    )
    expiry = datetime(EXP.year, EXP.month, EXP.day, tzinfo=UTC)
    ins = SimpleNamespace(expiration_utc=expiry)
    cache = SimpleNamespace(instrument=lambda iid: ins)
    today = date(2026, 11, 2)
    flat, curve_flat = scenario_metrics(cache, [call], book, today, 0.0)
    skew, curve_skew = scenario_metrics(cache, [call], book, today, -1.0)

    bs = black_scholes_greeks(40.0, RATE, RATE, 0.35, True, 40.0, years_to(ins, today))
    size, scale = 2 * 100.0, 1.2 * 40.0 / 7000.0  # as build_book: SPX terms
    assert flat["spx_delta"]["now"] == pytest.approx(bs.delta * size * scale, rel=1e-3)
    assert flat["gamma"]["now"] == pytest.approx(bs.gamma * size * scale**2, rel=1e-2)
    assert flat["pnl"]["now"] == skew["pnl"]["now"] == 0.0
    # long call, long vega: IV falls on the way up and rises on the way down
    assert skew["spx_delta"]["now"] < flat["spx_delta"]["now"]  # shadow delta
    assert skew["iv"]["down"] > flat["iv"]["down"] > skew["iv"]["up"]
    assert skew["pnl"]["down"] > flat["pnl"]["down"]
    assert flat["gamma_path"]["up"] > 0 and flat["gamma_path"]["down"] > 0
    assert len(curve_flat) == len(curve_skew) == 9


def test_the_pm_smile_adds_per_strike_skew_on_top_of_the_level() -> None:
    import math

    from thetagang_nt.pm.core.surface import Smile

    put_skew = Smile(((-0.1, 0.40), (0.0, 0.35), (0.1, 0.30)))  # IV down with K/S
    # spot -2.4% -> the 40 strike moves to ln(40/39.04) moneyness, lower on the smile
    expected = 0.35 - 0.5 * math.log(40 / 39.04) - 0.35
    assert put_skew.roll(40.0, 40.0, -0.024) == pytest.approx(expected)
    assert put_skew.roll(40.0, 40.0, 0.0) == 0.0
    assert put_skew.roll(80.0, 40.0, -0.024) == 0.0  # past the quoted strikes: flat

    pytest.importorskip("nautilus_trader")
    from datetime import UTC, datetime

    from thetagang_nt.portfolio import (
        Book,
        Greeks,
        SymbolRisk,
        scenario_metrics,
        smile_coverage,
    )

    call = Leg("C40", "AA", "C", 40.0, EXP, 2, 1.0, 2.5)
    far = Leg("C80", "AA", "C", 80.0, EXP, 1, 0.1, 0.1)
    greeks = Greeks(0.5, 0.05, -0.02, 0.06, 40.0, 0.35, 2.5)
    book = Book(
        spx=7000.0,
        by_symbol={"AA": SymbolRisk(beta=1.2)},
        greeks={"C40": greeks, "C80": greeks},
    )
    expiry = datetime(EXP.year, EXP.month, EXP.day, tzinfo=UTC)
    cache = SimpleNamespace(
        instrument=lambda iid: SimpleNamespace(expiration_utc=expiry)
    )
    today, smiles = date(2026, 11, 2), {("AA", EXP): put_skew}
    level, _ = scenario_metrics(cache, [call], book, today, -1.0)
    both, _ = scenario_metrics(cache, [call], book, today, -1.0, smiles)
    # on a drop the call's strike rolls to a lower IV: a long call loses vega P&L
    assert both["iv"]["down"] < level["iv"]["down"]
    assert both["pnl"]["down"] < level["pnl"]["down"]
    assert both["pnl"]["now"] == 0.0
    assert smile_coverage([call, far], book, smiles) == 0.5  # C80 past the strikes
    assert smile_coverage([call], book, {}) == 0.0


def test_vix_curve_is_zero_today_and_long_vega_gains_on_a_spike() -> None:
    pytest.importorskip("nautilus_trader")
    from datetime import UTC, datetime

    from thetagang_nt.portfolio import Book, Greeks, SymbolRisk, vix_curve

    call = Leg("C40", "AA", "C", 40.0, EXP, 2, 1.0, 2.5)
    greeks = Greeks(0.5, 0.05, -0.02, 0.06, 40.0, 0.35, 2.5)
    book = Book(
        spx=7000.0, by_symbol={"AA": SymbolRisk(beta=1.2)}, greeks={"C40": greeks}
    )
    expiry = datetime(EXP.year, EXP.month, EXP.day, tzinfo=UTC)
    cache = SimpleNamespace(
        instrument=lambda iid: SimpleNamespace(expiration_utc=expiry)
    )
    points = vix_curve(cache, [call], book, 15.0, date(2026, 11, 2))
    assert min(points) == pytest.approx(9.0) and max(points) == pytest.approx(35.0)
    assert points[15.0] == pytest.approx(0.0, abs=1e-9)
    assert points[35.0] > 0 > points[9.0]  # long vega: up the curve to the right
    assert vix_curve(cache, [call], book, None, date(2026, 11, 2)) == {}


def test_breakeven_of_a_leg_and_a_vertical() -> None:
    from thetagang_nt.rules import breakeven, vertical_breakeven

    assert breakeven("C", 100.0, 3.0) == 103.0  # long or short call: strike + premium
    assert breakeven("P", 100.0, 3.0) == 97.0
    # put debit spread: buy 40P at 3, sell 35P at 1 -> 2 debit: 40 - 2
    long_p = Leg("P40", "AA", "P", 40.0, EXP, 1, 3.0, None)
    short_p = Leg("P35", "AA", "P", 35.0, EXP, -1, 1.0, None)
    assert vertical_breakeven(short_p, long_p) == 38.0
    # call credit spread: sell 50C at 2.5, buy 55C at 1 -> 1.5 credit: 50 + 1.5
    short_c = Leg("C50", "AA", "C", 50.0, EXP, -1, 2.5, None)
    long_c = Leg("C55", "AA", "C", 55.0, EXP, 1, 1.0, None)
    assert vertical_breakeven(short_c, long_c) == 51.5


def test_realized_move_is_the_stdev_of_recent_daily_returns() -> None:
    from datetime import timedelta

    from thetagang_nt.rules import realized_move

    start = date(2026, 1, 1)
    # alternating +1% / -1% days: a typical move of about 1%
    closes, px = {}, 100.0
    for i in range(30):
        closes[start + timedelta(days=i)] = px
        px *= 1.01 if i % 2 == 0 else 1 / 1.01
    assert realized_move(closes) == pytest.approx(0.01, rel=0.05)
    assert realized_move(dict(list(closes.items())[:10])) is None  # too little history


def test_orders_placed_elsewhere_block_their_symbols_and_failure_trades_nothing() -> (
    None
):
    pytest.importorskip("nautilus_trader")
    import asyncio

    from thetagang_nt.ib_extra import AccountExtras
    from thetagang_nt.strategy import Discretionary

    extras = AccountExtras("127.0.0.1", 7497, 999, None)

    async def tws_orders() -> list[dict]:
        return [{"symbol": "AXTI"}, {"symbol": "VIX"}, {"symbol": "BRK-B"}]

    extras.open_orders = tws_orders  # type: ignore[method-assign]
    assert asyncio.run(extras.order_symbols()) >= {"AXTI", "^VIX", "BRK-B"}

    errors: list[str] = []
    st = SimpleNamespace(
        _extras=extras, _ib_busy=set(), log=SimpleNamespace(error=errors.append)
    )
    assert asyncio.run(Discretionary._load_ib_orders(st)) and "AXTI" in st._ib_busy

    async def down() -> set[str]:
        raise ConnectionError("TWS gone")

    extras.order_symbols = down  # type: ignore[method-assign]
    assert not asyncio.run(Discretionary._load_ib_orders(st))  # fail closed
    assert errors and "nothing traded" in errors[0]
    st._extras = None
    assert asyncio.run(
        Discretionary._load_ib_orders(st)
    )  # no side connection: own orders only


def test_calendar_legs_get_their_own_pnl_and_breakeven() -> None:
    from datetime import timedelta

    from thetagang_nt.rules import RollWhen, position_actions

    near, far = date(2026, 11, 20), date(2027, 1, 15)
    short = Leg("C50a", "AA", "C", 50.0, near, -1, 2.0, 1.0)  # sold at 2, now 1
    long = Leg("C50b", "AA", "C", 50.0, far, 1, 4.0, 5.0)  # bought at 4, now 5
    acts = {
        a.name: a
        for a in position_actions(
            [short, long], 48.0, RollWhen(), 0.8, near - timedelta(days=10)
        )
    }
    s, lg = acts["AA 20261120 50C"], acts["AA 20270115 50C"]
    assert s.action == lg.action == "by hand (calendar/diagonal)"
    assert (
        s.pnl == pytest.approx(0.5) and s.breakeven == 52.0
    )  # half the credit kept; 50 + 2
    assert lg.pnl == pytest.approx(0.25) and lg.breakeven == 54.0  # +25%; 50 + 4


def test_dollar_pnl_of_a_leg_and_a_spread() -> None:
    from thetagang_nt.rules import dollar_pnl

    long_p = Leg("P40", "AA", "P", 40.0, EXP, 2, 3.0, 4.0)  # +1 x 2 x 100
    short_p = Leg("P35", "AA", "P", 35.0, EXP, -2, 1.0, 1.5)  # -0.5 x 2 x 100
    assert dollar_pnl(long_p) == pytest.approx(200.0)
    assert dollar_pnl(long_p, short_p) == pytest.approx(100.0)
    assert dollar_pnl(Leg("C1", "AA", "C", 1.0, EXP, 1, 1.0, None)) is None


def test_structures_are_recognised_and_figured_as_one_position() -> None:
    import math

    from thetagang_nt.rules import (
        find_structures,
        outside_groups,
        structure_figures,
        structure_label,
    )

    fly = [
        opt("C", 35, 1, 6.0, 6.5),
        opt("C", 40, -2, 3.0, 3.0),
        opt("C", 45, 1, 1.5, 1.0),
    ]
    (s,) = find_structures(fly)
    assert s.kind == "long butterfly"
    assert structure_label(s) == "AA 20261218 +1x35C -2x40C +1x45C"
    f = structure_figures(s, {}, TODAY)
    assert f.cost == pytest.approx(150) and f.value == pytest.approx(150)
    assert (f.max_profit, f.max_loss) == pytest.approx((350, -150))
    assert f.breakevens == pytest.approx((36.5, 43.5)) and f.delta is None

    straddle = [opt("P", 40, 1, 2.0, 2.0), opt("C", 40, 1, 2.0, 2.0)]
    (s,) = find_structures(straddle)
    f = structure_figures(
        s,
        {
            "P40": SimpleNamespace(delta=-0.5, gamma=0.1, theta=-0.02, vega=0.05),
            "C40": SimpleNamespace(delta=0.5, gamma=0.1, theta=-0.02, vega=0.05),
        },
        TODAY,
    )
    assert s.kind == "long straddle" and f.max_profit == math.inf
    assert f.max_loss == pytest.approx(-400) and f.breakevens == pytest.approx((36, 44))
    assert f.delta == pytest.approx(0) and f.vega == pytest.approx(10)
    strangle = find_structures([opt("P", 35, 1, 1.0, 1.0), opt("C", 45, 1, 1.0, 1.0)])
    assert [x.kind for x in strangle] == ["long strangle"]
    # a long already in a vertical or a diagonal is never taken into a strangle
    taken = find_structures(
        [
            opt("P", 20, 1, 1.0, 1.0),
            opt("C", 35, 1, 3.0, 3.0),
            opt("C", 75, -1, 0.5, 0.5),
        ]
    )
    assert sorted(x.kind for x in taken) == ["debit spread", "long put"]

    # the bot leaves them alone: not paired, not managed leg by leg
    pairs, unpaired, _ = split_option_legs(fly + straddle)
    assert pairs == [] and unpaired == []
    acts = position_actions(straddle, 40.0, RollWhen(), 0.8, TODAY)
    assert {a.action for a in acts} == {"by hand (long straddle)"}

    later = date(2027, 1, 15)
    cal = [opt("C", 40, -1, 2.0, 1.0), Leg("C40L", "AA", "C", 40.0, later, 1, 3.0, 2.5)]
    (s,) = find_structures(cal)
    assert s.kind == "calendar" and structure_figures(s, {}, TODAY).max_profit is None

    kinds = sorted(
        x.kind
        for x in find_structures(
            [
                opt("P", 40, 1, 3.0, 5.0),
                opt("P", 35, -1, 1.0, 0.5),
                opt("C", 60, -1, 1.0, 0.5),
            ]
        )
    )
    assert kinds == ["debit spread", "short call"]

    # a manual group wins over detection, and the trade plan never sees its legs
    group = {"my fly": ("AA 20261218 35C", "AA 20261218 40C", "AA 20261218 45C")}
    (s,) = find_structures(fly, group)
    assert (s.kind, s.name) == ("group", "my fly")
    others = [opt("P", 35, 1, 1.0, 1.0)]
    assert outside_groups(fly + others, group) == others
    assert (
        find_structures(fly, {"gone": ("AA 20261218 99C",)})[0].kind == "long butterfly"
    )


def test_put_credit_spread_golden_value_pnl_and_expiry_risk() -> None:
    """A two-lot credit vertical keeps short/long legs signed through valuation."""
    from thetagang_nt.rules import find_structures, structure_figures

    spread = [
        opt("P", 40, -2, 3.0, 4.0),
        opt("P", 35, 2, 1.0, 0.5),
    ]
    (structure,) = find_structures(spread)
    figures = structure_figures(structure, {}, TODAY)

    assert structure.kind == "credit spread"
    assert figures.qty == 2
    assert figures.cost == pytest.approx(-400.0)  # $400 received to open
    assert figures.value == pytest.approx(-700.0)  # $700 to close at mid
    assert figures.pnl == pytest.approx(-300.0)
    assert figures.max_profit == pytest.approx(400.0)
    assert figures.max_loss == pytest.approx(-600.0)
    assert figures.breakevens == pytest.approx((38.0,))


def test_structure_recommendations_follow_their_kind() -> None:
    from datetime import timedelta

    from thetagang_nt.rules import find_structures, recommend, structure_figures

    cfg = SimpleNamespace(
        butterfly=SimpleNamespace(
            take_profit=0.5, partial_take_profit=0.25, close_dte=7
        ),
        straddle=SimpleNamespace(
            take_profit_gain=0.5,
            partial_take_profit_gain=0.25,
            leg_delta=0.7,
            roll_dte=21,
        ),
        calendar=SimpleNamespace(take_profit=0.25, short_roll_dte=5, close_dte=10),
    )

    def rec(legs, und=40.0, greeks=None, today=TODAY, groups=None):
        (s,) = find_structures(legs, groups)
        f = structure_figures(s, greeks or {}, today)
        return recommend(s, f, und, greeks or {}, cfg, today)[0]

    def fly(lo_mid):  # cost 150, max profit 350
        return [
            opt("C", 35, 1, 6.0, lo_mid),
            opt("C", 40, -2, 3.0, 3.0),
            opt("C", 45, 1, 1.5, 1.0),
        ]

    assert rec(fly(6.5)) == "keep"  # P&L 0
    assert rec(fly(6.5), und=50.0) == "roll whole (re-center)"
    assert rec(fly(8.5)) == "close (take-profit)"  # P&L 200 = 57% of 350
    (s,) = find_structures(fly(8.5))
    assert recommend(s, structure_figures(s, {}, TODAY), 40.0, {}, cfg, TODAY)[2] == (
        "sell to close 1 AA 20261218 35C at >= $8.50; "
        "buy to close 2 AA 20261218 40C at <= $3.00; "
        "sell to close 1 AA 20261218 45C at >= $1.00"
    )
    assert rec(fly(6.5), today=EXP - timedelta(days=5)) == "close (near expiry)"

    def straddle(call_mid, put_mid=2.0):  # cost 400
        return [opt("P", 40, 1, 2.0, put_mid), opt("C", 40, 1, 2.0, call_mid)]

    assert rec(straddle(3.5)) == "keep"  # +37%, one held: no partial
    assert rec(straddle(4.0, 2.5)) == "close (take-profit)"  # +62%
    g = {"gamma": 0.1, "theta": -0.02, "vega": 0.05}
    deep = {
        "C40": SimpleNamespace(delta=0.75, **g),
        "P40": SimpleNamespace(delta=-0.25, **g),
    }
    assert rec(straddle(3.5), greeks=deep) == "adjust leg: close AA 20261218 40C"
    (s,) = find_structures(straddle(3.5))
    f = structure_figures(s, deep, TODAY)
    assert recommend(s, f, 40.0, deep, cfg, TODAY)[2] == (
        "sell to close 1 AA 20261218 40C at >= $3.50"
    )
    assert (
        rec(straddle(2.2), today=EXP - timedelta(days=20)) == "roll whole (out in time)"
    )

    later = date(2027, 1, 15)
    cal = [opt("C", 40, -1, 2.0, 1.9), Leg("C40L", "AA", "C", 40.0, later, 1, 3.0, 3.0)]
    assert rec(cal) == "keep"  # cost 100, P&L +10%
    assert (
        rec(cal, today=EXP - timedelta(days=3))
        == "adjust leg: roll AA 20261218 40C out"
    )
    (s,) = find_structures(cal)
    near = EXP - timedelta(days=3)
    assert recommend(s, structure_figures(s, {}, near), 40.0, {}, cfg, near)[2] == (
        "buy to close 1 AA 20261218 40C at <= $1.90, then sell the next expiry"
    )
    assert (
        rec(cal) == "keep"
        and recommend(s, structure_figures(s, {}, TODAY), 40.0, {}, cfg, TODAY)[2]
        == "-"
    )
    rich = [
        opt("C", 40, -1, 2.0, 1.0),
        Leg("C40L", "AA", "C", 40.0, later, 1, 3.0, 3.6),
    ]
    assert rec(rich) == "close (take-profit)"  # P&L 160 = +160% of the debit

    group = {"g": ("AA 20261218 40P", "AA 20261218 40C")}
    assert rec(straddle(2.0), groups=group) == "review"


def test_structure_take_profit_is_a_price_per_share() -> None:
    from thetagang_nt.rules import (
        find_structures,
        structure_figures,
        structure_take_profit,
    )

    cfg = SimpleNamespace(
        butterfly=SimpleNamespace(take_profit=0.5),
        straddle=SimpleNamespace(take_profit_gain=0.5),
        calendar=SimpleNamespace(take_profit=0.25),
    )

    def tp(legs):
        (s,) = find_structures(legs)
        return structure_take_profit(s, structure_figures(s, {}, TODAY), cfg)

    fly = [
        opt("C", 35, 1, 6.0, 6.5),
        opt("C", 40, -2, 3.0, 3.0),
        opt("C", 45, 1, 1.5, 1.0),
    ]
    assert tp(fly) == "sell >= $3.25"  # cost 150 + 50% of the 350 max profit
    assert tp([opt("P", 40, 1, 2.0, 2.0), opt("C", 40, 1, 2.0, 2.0)]) == "sell >= $6.00"
    assert tp([opt("P", 40, -1, 2.0, 2.0)]) == "-"  # the bot's rules give its own


def test_structure_orders_close_in_ratio_and_roll_the_calendar_short_for_a_credit() -> (
    None
):
    import asyncio
    from datetime import datetime, timezone

    pytest.importorskip("nautilus_trader")
    from thetagang_nt.rules import find_structures
    from thetagang_nt.strategy import Discretionary, NoContract

    sent: list = []

    async def submit(symbol, action, combo, qty, price):
        sent.append((action, combo, qty, round(price, 2)))

    # a long call butterfly, 2 held: close 1 (partial) as one combo, legs 1 / -2 / 1
    fly = [
        opt("C", 35, 2, 6.0, 6.5),
        opt("C", 40, -4, 3.0, 3.0),
        opt("C", 45, 2, 1.5, 1.0),
    ]
    (s,) = find_structures(fly)
    stub = SimpleNamespace(_submit=submit)
    asyncio.run(Discretionary._close_structure(stub, "AA", s, 2, 1, "close 1 of 2"))
    action, combo, qty, price = sent.pop()
    assert dict(combo) == {"C35": -1, "C40": 2, "C45": -1} and qty == 1
    assert price == -1.5  # a credit: sell the wings, buy back the body

    # a calendar: buy back the short 40C, sell the 40C at the next expiry before the long's
    later, mid = date(2027, 1, 15), date(2027, 1, 8)
    cal = [opt("C", 40, -1, 2.0, 0.3), Leg("C40L", "AA", "C", 40.0, later, 1, 3.0, 3.0)]
    (s,) = find_structures(cal)
    utc = lambda d: datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
    chain = [
        SimpleNamespace(expiration_utc=utc(mid)),
        SimpleNamespace(expiration_utc=utc(later)),
    ]

    async def nothing(*a):
        return None

    def at(symbol, right, expiry, strike):
        return f"{right}{strike:g}@{expiry}" if expiry == mid else None

    async def priced(iid, quote=1.2):
        return quote

    stub = SimpleNamespace(
        _submit=submit,
        _load_chain=nothing,
        _options=lambda symbol, right: chain,
        _option_at=at,
        _price_of=priced,
        config=SimpleNamespace(chain=SimpleNamespace(minimum_credit=0.0)),
    )
    asyncio.run(Discretionary._roll_calendar_short(stub, "AA", s, TODAY))
    action, combo, qty, price = sent.pop()
    assert combo == [("C40", 1), ("C40@2027-01-08", -1)] and qty == 1 and price == -0.9

    async def cheap(iid):  # the new short pays less than the buyback costs: refused
        return 0.2

    stub._price_of = cheap
    with pytest.raises(NoContract):
        asyncio.run(Discretionary._roll_calendar_short(stub, "AA", s, TODAY))
    assert sent == []

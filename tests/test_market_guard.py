"""The market guard: SPY read by arithmetic, and nothing new opened against a market that is running."""

import json
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from tradingagents import market_guard
from tradingagents.dataflows.vendors.alpaca import OptionQuote
from tradingagents.dataflows.vendors.alpaca.trading import Account
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.hedge import (
    describe_hedge,
    hedge_row,
    is_hedge_row,
    kind_of,
    open_hedges,
    plan_hedge,
    record_hedge,
)
from tradingagents.market_guard import Tape, judge
from tradingagents.worker.duty import WorkerContext
from tradingagents.worker.state import WorkerState

# SPY's closes from 2026-11-10 to 11-19, the week the desk kept buying longs.
CLOSES = [749.92, 759.81, 757.12, 754.37, 739.95, 732.44, 730.20, 715.87]
FALLING = Tape(709.72, -0.9, -5.9, 5, -1)
RISING = Tape(790.0, 1.8, 3.4, 5, 1)


def _cfg(tmp_path, **more):
    return {**DEFAULT_CONFIG, "results_dir": str(tmp_path), "worker_state_path": str(tmp_path / "state.json"),
            "hedge_ledger_path": str(tmp_path / "hedges.json"), "feedback_db_url": "sqlite:///" + str(tmp_path / "feedback.db"),
            "worker_trading_enabled": True, "worker_allow_live": False, "market_guard": True, **more}


def _put(expiry, ask):
    return OptionQuote(f"SPY{expiry:%y%m%d}P00710000", expiry, 710.0, ask - 0.05, ask, None)


@pytest.mark.unit
def test_a_market_past_either_limit_is_running_and_one_inside_both_is_not():
    day = judge(739.95, CLOSES[:4], 1.5, 5, 3.0)                # 2026-11-16: -1.9% on the day, -1.3% over five
    assert day.falling and day.barred == "long" and day.day_pct == pytest.approx(-1.91, abs=0.01)
    week = judge(730.20, CLOSES[:6], 1.5, 5, 3.0)               # 2026-11-18: -0.3% on the day, -3.9% from the 11th's close
    assert week.falling and week.period_pct == pytest.approx(-3.90, abs=0.01)
    assert "falling" in week.describe() and "-3.9% over 5 sessions" in week.describe()

    calm = judge(756.0, CLOSES[:4], 1.5, 5, 3.0)
    assert calm.direction == 0 and calm.barred is None and calm.why_not("long") is None

    rally = judge(771.0, CLOSES[:4], 1.5, 5, 3.0)               # +2.2% on the day
    assert rally.barred == "short" and rally.why_not("long") is None
    assert "the market is rising" in rally.why_not("short") and rally.why_not("short").endswith("no new short")


@pytest.mark.unit
def test_a_bounce_inside_a_sell_off_is_neither_and_a_limit_of_nought_is_off():
    bounce = judge(728.0, CLOSES, 1.5, 5, 3.0)                  # +1.7% on the day, -3.5% over five
    assert bounce.day_pct > 1.5 and bounce.period_pct < -3.0 and bounce.direction == 0

    assert judge(700.0, CLOSES, 0, 5, 0).direction == 0         # both readings off
    assert judge(700.0, CLOSES, 0, 5, 3.0).falling              # the day's off, the week's on
    short_history = judge(752.0, CLOSES[:3], 1.5, 5, 3.0)       # three closes: no five-session reading
    assert short_history.period_pct is None and short_history.direction == 0


@pytest.mark.unit
def test_the_tape_is_read_from_spys_closed_sessions_and_its_live_price(monkeypatch):
    import tradingagents.dataflows.vendors.alpaca as alpaca

    asked = []
    index = pd.bdate_range("2026-11-10", periods=len(CLOSES))
    monkeypatch.setattr(alpaca, "get_closes", lambda s, a, b: asked.append((s, a, b)) or pd.Series(CLOSES, index=index))
    monkeypatch.setattr(alpaca, "latest_price", lambda s: 709.72)
    monkeypatch.setattr(market_guard, "minute_closes", lambda today: [])       # no minute bars: the closes decide alone
    now = datetime(2026, 11, 20, 13, 53, tzinfo=UTC)            # 08:53 in New York

    tape = market_guard.read_tape({**DEFAULT_CONFIG, "market_guard": True}, now)
    assert asked == [("SPY", "2026-10-27", "2026-11-20")]       # up to, not including, today
    assert tape.falling and tape.price == 709.72
    assert tape.day_pct == pytest.approx(-0.86, abs=0.01) and tape.period_pct == pytest.approx(-5.92, abs=0.01)

    assert market_guard.read_tape({**DEFAULT_CONFIG, "market_guard": False}, now) is None

    # SPY out of reach: the desk trades as it did without a guard.
    monkeypatch.setattr(alpaca, "latest_price", lambda s: (_ for _ in ()).throw(OSError("no route")))
    assert market_guard.read_tape({**DEFAULT_CONFIG, "market_guard": True}, now) is None
    monkeypatch.setattr(alpaca, "latest_price", lambda s: None)
    assert market_guard.read_tape({**DEFAULT_CONFIG, "market_guard": True}, now) is None


@pytest.mark.unit
def test_a_market_trending_within_the_session_decides_what_may_be_opened(monkeypatch):
    """2026-12-08: SPY had turned up from the day before's low, inside every limit on its closes, and a short was still opened."""
    import tradingagents.dataflows.vendors.alpaca as alpaca
    from tradingagents.market_guard import trend

    falling = [730.0 - 0.04 * i for i in range(260)]                    # a session and more of steady decline, to 719.64
    turned = falling + [719.64 + 0.05 * i for i in range(1, 331)]       # then 330 minutes of steady rise, to 736.14
    assert trend(falling) == (-1, pytest.approx(723.62, abs=0.01))      # price and fast average under a falling slow average
    way, slow = trend(turned)
    assert way == 1 and slow < turned[-1]
    # A turn is not a trend at once: forty minutes up is still under a falling average, and it passes through none on the way.
    states = [trend(turned[:260 + n])[0] for n in range(40, 331, 10)]
    assert states[0] == -1 and states[-1] == 1 and 0 in states and states == sorted(states)
    assert trend(turned, price=slow - 1.0)[0] == 0                      # the live price back under the average: no trend
    assert trend(falling[:150]) == (0, None)                            # too few bars to read
    flat = [720.0] * 300
    assert trend(flat)[0] == 0

    index = pd.bdate_range("2026-11-10", periods=len(CLOSES))
    monkeypatch.setattr(alpaca, "get_closes", lambda s, a, b: pd.Series(CLOSES, index=index))
    monkeypatch.setattr(alpaca, "latest_price", lambda s: 716.0)        # +0.0% on the day, inside both limits on the closes
    now = datetime(2026, 11, 20, 19, 0, tzinfo=UTC)
    cfg = {**DEFAULT_CONFIG, "market_guard": True, "market_guard_period_pct": 0}

    monkeypatch.setattr(market_guard, "minute_closes", lambda today: [x - 20.0 for x in turned])
    up = market_guard.read_tape(cfg, now)
    assert up.direction == 0 and up.intraday == 1 and up.barred == "short" and up.swing == 0 and not up.falling
    assert up.why_not("long") is None and "trending up within the session" in up.why_not("short") and "no new short" in up.why_not("short")
    assert "trending up within the session (above its slow average" in up.describe()

    monkeypatch.setattr(market_guard, "minute_closes", lambda today: falling)
    monkeypatch.setattr(alpaca, "latest_price", lambda s: 719.0)
    down = market_guard.read_tape(cfg, now)
    assert down.intraday == -1 and down.barred == "long" and down.why_not("short") is None

    # The trend decides over the closes: a week past its limit downward, turned up within the day, opens longs and no short.
    monkeypatch.setattr(market_guard, "minute_closes", lambda today: [x - 20.0 for x in turned])
    monkeypatch.setattr(alpaca, "latest_price", lambda s: 716.0)
    week_down = market_guard.read_tape({**DEFAULT_CONFIG, "market_guard": True}, now)
    assert week_down.falling and week_down.intraday == 1 and week_down.barred == "short"     # the hedge still goes by the closes

    # Off, or unreadable, the closes decide alone, as before.
    assert market_guard.read_tape({**cfg, "market_intraday": False}, now).barred is None
    monkeypatch.setattr(market_guard, "minute_closes", lambda today: (_ for _ in ()).throw(OSError("no route")))
    unread = market_guard.read_tape(cfg, now)
    assert unread is not None and unread.intraday == 0 and unread.barred is None


def _book(tmp_path):
    sizing = tmp_path / "backtest" / "sizing"
    sizing.mkdir(parents=True)
    (sizing / "run_a_2026-11-05.csv").write_text(
        "ticker,side,rating,risk_level,ceiling_pct,weight_pct,price,shares,value,stop,stop_from,target\n"
        "GD,long,Overweight,Neutral,5,5.77,364.87,16,5838,344.41,Risk Manager,480\n"
        "FIS,short,Sell,Neutral,4,-4.62,29.76,-156,4643,31.68,Risk Manager,25\n")


def _placing(monkeypatch, tape):
    from tradingagents.worker import runner

    sent = []
    live = {"GD": 365.0, "FIS": 29.80}
    monkeypatch.setattr(runner.trading, "get_account", lambda: Account(100_000, 90_000, True, ()))
    monkeypatch.setattr(runner, "latest_price", lambda t: live.get(t))
    monkeypatch.setattr(runner.trading, "get_clock", lambda: MagicMock(is_open=True))
    monkeypatch.setattr(runner.trading, "open_orders", lambda: {})
    monkeypatch.setattr(runner.trading, "submit_market_order", lambda s, q, side: sent.append((s, q, side)) or f"ord-{s}")
    monkeypatch.setattr(runner, "send_email", lambda *a, **k: True)
    monkeypatch.setattr(runner, "read_tape", lambda config, now=None: tape)
    return runner, sent


@pytest.mark.unit
def test_the_book_opens_no_long_in_a_falling_market_and_no_short_in_a_rising_one(tmp_path, monkeypatch):
    _book(tmp_path)
    runner, sent = _placing(monkeypatch, FALLING)
    cfg = _cfg(tmp_path)
    assert runner.place_book(cfg) == ["FIS"] and sent == [("FIS", 155, "sell")]
    log = "\n".join(p.read_text() for p in Path(tmp_path).rglob("*.log"))
    assert "not placed: GD: the market is falling (SPY 709.72" in log and "no new long" in log

    other = tmp_path / "rising"
    _book(other)
    runner, sent = _placing(monkeypatch, RISING)
    assert runner.place_book(_cfg(other)) == ["GD"] and sent == [("GD", 15, "buy")]


@pytest.mark.unit
def test_the_book_opens_both_sides_when_the_market_is_not_running_or_cannot_be_read(tmp_path, monkeypatch):
    _book(tmp_path)
    runner, sent = _placing(monkeypatch, Tape(756.0, 0.2, -0.5, 5, 0))
    assert runner.place_book(_cfg(tmp_path)) == ["GD", "FIS"]

    other = tmp_path / "unread"
    _book(other)
    runner, sent = _placing(monkeypatch, None)
    assert runner.place_book(_cfg(other)) == ["GD", "FIS"]


def _bench_desk(tmp_path, monkeypatch, tape, bench_rows):
    from tradingagents.worker import replace

    sizing = tmp_path / "backtest" / "sizing"
    sizing.mkdir(parents=True)
    (sizing / "run_a_2026-11-05_bench.csv").write_text(
        "ticker,side,rating,risk_level,ceiling_pct,price,stop,stop_from,target,expected_move_pct\n" + bench_rows)
    live = {"NOW": 109.0, "KIM": 25.9, "PPL": 35.0}
    monkeypatch.setattr(replace, "latest_price", lambda t: live.get(t))
    monkeypatch.setattr(replace.trading, "open_orders", lambda: {})
    monkeypatch.setattr(replace, "read_tape", lambda config, now=None: tape)
    asked = []
    structured = MagicMock()
    structured.invoke.side_effect = lambda prompt: asked.append(prompt) or replace.ReplacementChoice(
        ticker="NOW", reason="the only call the market is not running against", confidence=0.7, evidence=["12.8% to target"])
    llm = MagicMock()
    llm.with_structured_output.return_value = structured
    cfg = _cfg(tmp_path)
    state = WorkerState.load(cfg["worker_state_path"])
    state.book = {"ADI": {"placed_on": "2026-11-06", "side": "long", "value": 4643.0}}
    account = Account(100_000, 0, True, ())                     # ADI is gone: its stop took it out
    monkeypatch.setattr(replace.trading, "get_account", lambda: account)
    return replace, WorkerContext(account, datetime(2026, 11, 6, 15, 0, tzinfo=UTC), cfg, state, llm), asked


LONGS = ("KIM,long,Overweight,Neutral,4,25.88,24.0,Risk Manager,30,15.9\n"
         "PPL,long,Overweight,Neutral,4,35.04,34.0,Risk Manager,40,14.2\n")
A_SHORT = "NOW,short,Underweight,Neutral,3,108.81,114.69,Risk Manager,95,12.7\n"


@pytest.mark.unit
def test_a_long_stopped_out_in_a_falling_market_is_not_replaced_with_another_long(tmp_path, monkeypatch):
    """2026-11-18: three stop-outs were each replaced with a long within minutes, on a bench of ten
    longs, while SPY stood 3.9% under its close of five sessions before. One of them, ADI, was
    stopped out the next day."""
    replace, ctx, asked = _bench_desk(tmp_path, monkeypatch, FALLING, LONGS)

    (finding,) = replace.ReplacementDuty().run(ctx)
    assert finding.action is None and asked == []               # nothing to choose from: the model is not asked
    assert finding.headline == "ADI left the book; no replacement on the bench"
    assert "the market is falling (SPY 709.72" in finding.detail and "no new long" in finding.detail
    assert "ADI" not in ctx.state.book                          # the slot lapses; tomorrow's book refills it


@pytest.mark.unit
def test_the_bench_still_fills_the_slot_from_the_side_the_market_is_not_running_against(tmp_path, monkeypatch):
    replace, ctx, asked = _bench_desk(tmp_path, monkeypatch, FALLING, LONGS + A_SHORT)

    (finding,) = replace.ReplacementDuty().run(ctx)
    assert (finding.action.symbol, finding.action.side) == ("NOW", "sell")
    assert "- NOW:" in asked[0] and "KIM" not in asked[0] and "PPL" not in asked[0]


@pytest.mark.unit
def test_the_bench_is_open_to_both_sides_when_the_market_is_not_running(tmp_path, monkeypatch):
    replace, ctx, asked = _bench_desk(tmp_path, monkeypatch, Tape(756.0, 0.2, -0.5, 5, 0), LONGS + A_SHORT)

    replace.ReplacementDuty().run(ctx)
    assert all(f"- {t}:" in asked[0] for t in ("NOW", "KIM", "PPL"))


WEEKLY_PUT = _put(date(2026, 11, 27), 8.10)


@pytest.mark.unit
def test_a_net_long_book_is_hedged_with_puts_only_while_the_market_falls():
    calm = plan_hedge(80_000, 709.72, WEEKLY_PUT, None)
    assert calm.contracts == 0 and "the market is not falling" in calm.reason and hedge_row(calm) is None

    plan = plan_hedge(80_000, 709.72, WEEKLY_PUT, _put(date(2026, 12, 18), 19.0), falling=True)
    assert (plan.contracts, plan.kind, plan.choice) == (1, "put", "weekly")        # 1.13 contracts; the month is 2.35x
    assert plan.cost == pytest.approx(810) and plan.coverage == pytest.approx(70_972 / 80_000)
    assert "the market is falling and the book is net long" in plan.reason
    row = hedge_row(plan)
    assert row[:2] == ["SPY261127P00710000", "put (weekly hedge)"] and is_hedge_row({"side": row[1]})
    assert describe_hedge(plan).startswith("buy 1 SPY261127P00710000 (weekly) at 8.10, 810 in all")

    small = plan_hedge(30_000, 709.72, WEEKLY_PUT, None, falling=True)               # 0.42 of a contract
    assert small.contracts == 0 and "under half a contract" in small.reason and "put would add more short" in small.reason
    assert plan_hedge(-80_000, 709.72, WEEKLY_PUT, None, falling=True).kind == "call"   # a net-short book is still hedged with calls


@pytest.mark.unit
def test_calls_held_do_not_stand_in_for_puts_and_puts_held_are_not_bought_again(tmp_path):
    ledger = tmp_path / "hedges.json"
    ledger.write_text(json.dumps([{"symbol": "SPY261127C00730000", "contracts": 1, "expiry": "2026-11-27",
                                   "bought_on": "2026-11-17", "cost": 900.0}]))
    assert kind_of("SPY261127C00730000") == "call" and kind_of("SPY261127P00710000") == "put"

    first = plan_hedge(80_000, 709.72, WEEKLY_PUT, None, held=open_hedges(ledger, "2026-11-20"), falling=True)
    assert first.contracts == 1 and first.held == ()            # the call covers a rally, not this fall
    record_hedge(ledger, first, "2026-11-20")

    again = plan_hedge(80_000, 709.72, WEEKLY_PUT, None, held=open_hedges(ledger, "2026-11-23"), falling=True)
    assert again.contracts == 0 and "already hedged: 1 SPY261127P00710000" in again.reason
    assert "the puts held cover 89%" in describe_hedge(again)


@pytest.mark.unit
def test_the_hedge_asks_for_put_quotes_for_a_net_long_book_in_a_falling_market(monkeypatch):
    import tradingagents.dataflows.vendors.alpaca as alpaca
    from tradingagents import hedge
    from tradingagents.sizing import Book, Order

    asked = []
    monkeypatch.setattr(alpaca, "latest_price", lambda s: 709.72)
    monkeypatch.setattr(alpaca, "get_closes", lambda s, a, b: pd.Series([720.0, 715.87], index=pd.to_datetime(["2026-11-18", "2026-11-19"])))
    monkeypatch.setattr(alpaca, "atm_put", lambda u, price, d: asked.append(("put", price)) or _put(d, 8.10))
    monkeypatch.setattr(alpaca, "atm_call", lambda u, price, d: asked.append(("call", price)) or None)
    book = Book(200_000, 75, 10, [Order("T", "Buy", "Neutral", 5, 40, 20.0, 4_000)])   # too little history: beta 1

    plan = hedge.hedge_book(book, "2026-11-19", falling=True)
    assert asked == [("put", 709.72), ("put", 709.72)] and (plan.kind, plan.contracts) == ("put", 1)

    asked.clear()
    assert hedge.hedge_book(book, "2026-11-19").contracts == 0 and {k for k, _ in asked} == {"call"}


@pytest.mark.unit
def test_the_puts_of_the_book_are_bought_though_calls_are_still_held(tmp_path, monkeypatch):
    sizing = tmp_path / "backtest" / "sizing"
    sizing.mkdir(parents=True)
    (sizing / "run_a_2026-11-05.csv").write_text(
        "ticker,side,rating,risk_level,ceiling_pct,weight_pct,price,shares,value,stop,stop_from,target\n"
        "SPY261127P00710000,put (weekly hedge),,,,,8.1,1,810,,,\n")
    cfg = _cfg(tmp_path)
    Path(cfg["hedge_ledger_path"]).write_text(json.dumps([{"symbol": "SPY261231C00730000", "contracts": 1,
                                                           "expiry": "2099-12-31", "bought_on": "2026-11-17", "cost": 900.0}]))
    runner, sent = _placing(monkeypatch, FALLING)
    monkeypatch.setattr("tradingagents.hedge.exposure_of", lambda positions, day: 80_000.0)    # the book as placed is net long

    assert runner.place_book(cfg) == ["SPY261127P00710000"] and sent == [("SPY261127P00710000", 1, "buy")]
    assert [e["symbol"] for e in json.loads(Path(cfg["hedge_ledger_path"]).read_text())] == ["SPY261231C00730000", "SPY261127P00710000"]


@pytest.mark.unit
def test_a_market_past_the_larger_limits_has_swung_and_only_the_way_it_runs():
    running = judge(739.95, CLOSES[:4], 1.5, 5, 3.0, 2.0, 4.0)      # -1.9% on the day: running, not a swing
    assert running.falling and running.swing == 0 and running.closes is None

    down = judge(735.0, CLOSES[:4], 1.5, 5, 3.0, 2.0, 4.0)          # -2.6% on the day
    assert down.swing == -1 and down.closes == "long" and down.describe().endswith("falling, a swing down")
    up = judge(771.0, CLOSES[:4], 1.5, 5, 3.0, 2.0, 4.0)            # +2.2% on the day
    assert up.swing == 1 and up.closes == "short"
    week = judge(709.72, CLOSES, 1.5, 5, 3.0, 2.0, 4.0)             # -0.9% on the day, -5.9% over five
    assert week.swing == -1

    bounce = judge(731.0, CLOSES, 1.5, 5, 3.0, 2.0, 4.0)            # +2.1% on the day against -3.1% over five
    assert bounce.day_pct > 2.0 and bounce.direction == 0 and bounce.swing == 0
    assert judge(771.0, CLOSES[:4], 1.5, 5, 3.0).swing == 0         # the swing limits off


def _held_desk(tmp_path, monkeypatch, tape):
    from tradingagents.dataflows.vendors.alpaca.trading import Holding
    from tradingagents.worker import market

    monkeypatch.setattr(market, "read_tape", lambda config, now=None: tape)
    account = Account(100_000, 50_000, True, (
        Holding("GD", 16, 16 * 380.0, 364.87, "us_equity"),          # a long, +4.1%
        Holding("FIS", -156, -156 * 28.0, 29.76, "us_equity"),       # a short in profit, +5.9%
        Holding("T", -216, -216 * 21.5, 21.0, "us_equity"),          # a short at a loss, -2.4%
        Holding("SPY261127P00710000", 1, 810.0, 8.1, "us_option"),   # the hedge is not the Watcher's
    ))
    cfg = _cfg(tmp_path)
    return market, WorkerContext(account, datetime(2026, 11, 6, 16, 0, tzinfo=UTC), cfg, WorkerState.load(cfg["worker_state_path"]))


@pytest.mark.unit
def test_a_swing_up_closes_the_shorts_at_a_profit_or_a_loss_and_a_swing_down_the_longs_only_when_set(tmp_path, monkeypatch):
    market, ctx = _held_desk(tmp_path, monkeypatch, Tape(790.0, 2.4, 3.4, 5, 1, 1))
    fis, t = market.MarketDuty().run(ctx)
    assert (fis.action.symbol, fis.action.kind, fis.action.side, fis.action.qty) == ("FIS", "exit", "buy", 156)
    assert "swung up" in fis.detail and "taking +5.9%" in fis.detail
    assert (t.action.symbol, t.action.side, t.action.qty) == ("T", "buy", 216) and "cutting -2.4%" in t.detail
    assert fis.action.at_stop and fis.severity == "urgent" and market.MarketDuty.from_the_open   # from the open, like a stop
    from tradingagents.worker.policy import refusal
    early = datetime(2026, 11, 6, 14, 35, tzinfo=UTC)               # 09:35 in New York
    assert refusal(fis.action, market_open=True, paper=True, pending=set(), config=ctx.config, now=early) is None

    market, ctx = _held_desk(tmp_path / "down", monkeypatch, Tape(700.0, -2.2, -5.9, 5, -1, -1))
    (gd,) = market.MarketDuty().run(ctx)
    assert (gd.action.symbol, gd.action.side, gd.action.qty) == ("GD", "sell", 16) and "taking +4.1%" in gd.detail

    # By default a swing down closes nothing: the longs keep their own stops.
    from tradingagents.default_config import DEFAULT_CONFIG
    from tradingagents.market_guard import judged
    assert DEFAULT_CONFIG["market_swing_closes_longs"] is False
    down = judged(DEFAULT_CONFIG, 733.0, CLOSES[:4])
    assert down.swing == -1 and down.closes is None and down.barred == "long"
    market, ctx = _held_desk(tmp_path / "kept", monkeypatch, down)
    assert market.MarketDuty().run(ctx) == []
    assert judged({**DEFAULT_CONFIG, "market_swing_closes_longs": True}, 733.0, CLOSES[:4]).closes == "long"


@pytest.mark.unit
def test_a_market_that_only_runs_or_cannot_be_read_closes_nothing_and_a_stopped_position_is_not_closed_twice(tmp_path, monkeypatch):
    market, ctx = _held_desk(tmp_path, monkeypatch, RISING)          # rising, no swing: the shorts keep their stops
    assert market.MarketDuty().run(ctx) == []
    market, ctx = _held_desk(tmp_path / "unread", monkeypatch, None)
    assert market.MarketDuty().run(ctx) == []

    market, ctx = _held_desk(tmp_path / "stopped", monkeypatch, Tape(790.0, 2.4, 3.4, 5, 1, 1))
    ctx.state.record_order("T", "exit", "buy", 216, "ord-stop", ctx.now, "stop hit")   # the stop guard, this pass
    assert [f.symbol for f in market.MarketDuty().run(ctx)] == ["FIS"]


@pytest.mark.unit
def test_a_turn_within_the_session_pulls_in_the_stops_of_the_positions_against_it(tmp_path, monkeypatch):
    """The desk is nimble: it does not sit through a market that has turned against what it holds."""
    from tradingagents.dataflows.vendors.alpaca.trading import Holding
    from tradingagents.web import data
    from tradingagents.worker import market
    from tradingagents.worker.stops import StopDuty, standing_stop

    def decision(ticker, rating, stop, target):
        folder = tmp_path / "backtest" / "r" / ticker / "TradingAgentsStrategy_logs"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "full_states_log_2026-12-07.json").write_text(json.dumps({
            "company_of_interest": ticker, "final_rating": rating,
            "risk_assessment": f"**Maximum Position**: 2\n\n**Stop Loss**: {stop}\n", "final_trade_decision": f"**Price Target**: {target}\n"}))

    decision("WRB", "Underweight", 78.5, 70.0)
    decision("ICE", "Overweight", 172.0, 195.0)
    decision("LUV", "Underweight", 44.9, 40.0)
    wrb = Holding("WRB", -38, -38 * 75.0, 75.2, "us_equity")            # short at 75.00; the desk's stop 78.50 is 4.7% off
    ice = Holding("ICE", 37, 37 * 181.0, 180.18, "us_equity")           # long: a turn up is its own way
    luv = Holding("LUV", -50, -50 * 44.6, 44.51, "us_equity")           # short at 44.60; its stop 44.90 is already 0.7% off
    cfg = _cfg(tmp_path)
    state = WorkerState(tmp_path / "state.json")
    now = datetime(2026, 12, 8, 20, 0, tzinfo=UTC)
    ctx = WorkerContext(Account(100_000, 0, True, (wrb, ice, luv)), now, cfg, state)
    tapes = {"now": Tape(724.8, 0.5, -1.9, 5, 0, intraday=1, slow_average=723.2)}
    monkeypatch.setattr(market, "read_tape", lambda config, at=None: tapes["now"])

    [f] = market.TurnDuty().run(ctx)
    assert (f.symbol, f.severity, f.action) == ("WRB", "notable", None)
    assert f.headline == "short WRB: stop pulled in from 78.50 to 75.75, the market has turned up"
    assert "it is now 1% from the price 75.00" in f.detail and "falls from 133 to 28" in f.detail
    decisions = data.find_decisions(tmp_path)
    assert standing_stop(wrb, decisions, 2.0, state.tight) == (75.75, "pulled in on the market's turn (Risk Manager: 78.50)")
    assert standing_stop(wrb, decisions, 2.0) == (78.5, "Risk Manager")                     # without the record, the desk's
    assert standing_stop(luv, decisions, 2.0, state.tight) == (44.9, "Risk Manager")        # already nearer than 1%: left alone
    assert "ICE" not in state.tight and market.TurnDuty.from_the_open
    assert market.TurnDuty().run(ctx) == []                                                 # once a turn, not on every pass

    # The stop guard, the order at the broker and the page all go by the stop that was pulled in.
    risen = Holding("WRB", -38, -38 * 75.9, 75.2, "us_equity")
    [hit] = StopDuty().run(WorkerContext(Account(100_000, 0, True, (risen,)), now, cfg, state))
    assert hit.action.kind == "exit" and "75.75 (pulled in on the market's turn" in hit.headline
    row = next(r for r in data.positions_view((wrb, ice), decisions, 2.0, state.tight) if r["ticker"] == "WRB")
    assert row["decision"]["stop"] == 75.75 and row["to_stop_pct"] == pytest.approx(-1.0, abs=0.01)
    assert data.positions_view((wrb,), decisions, 2.0)[0]["decision"]["stop"] == 78.5

    # The turn passes: the stop stays where it was pulled to. A later turn pulls it in further, never out.
    tapes["now"] = Tape(722.0, 0.1, -2.3, 5, 0, intraday=-1, slow_average=723.0)
    lower = Holding("WRB", -38, -38 * 73.0, 75.2, "us_equity")
    down = WorkerContext(Account(100_000, 0, True, (lower, ice, luv)), now, cfg, state)
    [g] = market.TurnDuty().run(down)                                                       # now the long is the one against it
    assert g.symbol == "ICE" and "stop pulled in from 172.00 to 179.19, the market has turned down" in g.headline
    assert state.tight["WRB"]["stop"] == 75.75 and state.tight["WRB"]["against"] is False
    tapes["now"] = Tape(725.5, 0.6, -1.8, 5, 0, intraday=1, slow_average=723.9)
    [again] = market.TurnDuty().run(down)
    assert again.symbol == "WRB" and "from 75.75 to 73.73" in again.headline
    higher = WorkerContext(Account(100_000, 0, True, (wrb,)), now, cfg, state)             # back at 75.00, in the same turn
    assert market.TurnDuty().run(higher) == [] and state.tight["WRB"]["stop"] == 73.73     # not let out again
    assert "ICE" not in state.tight                                                         # ICE is no longer held: its record goes

    # No trend, an unreadable market or the rule switched off pull nothing in; the record survives the state file.
    state.save()
    assert WorkerState.load(tmp_path / "state.json").tight["WRB"]["stop"] == 73.73
    fresh = WorkerContext(Account(100_000, 0, True, (wrb,)), now, {**cfg, "market_turn_stop_pct": 0}, WorkerState(tmp_path / "s2.json"))
    assert market.TurnDuty().run(fresh) == []
    for nothing in (Tape(724.0, 0.3, -2.0, 5, 0), None):
        tapes["now"] = nothing
        assert market.TurnDuty().run(WorkerContext(Account(100_000, 0, True, (wrb,)), now, cfg, WorkerState(tmp_path / "s3.json"))) == []


@pytest.mark.unit
def test_the_watcher_runs_the_market_guard_after_the_stops_and_targets_and_before_the_news():
    from tradingagents.worker import runner

    assert [d.name for d in runner.default_duties()] == ["stops", "stop scan", "targets", "bank", "market", "turn", "earnings", "watcher", "replace", "hedge"]


@pytest.mark.unit
def test_the_book_opens_nothing_past_its_number_of_positions_counting_what_is_held(tmp_path, monkeypatch):
    from tradingagents.dataflows.vendors.alpaca.trading import Holding

    _book(tmp_path)
    runner, sent = _placing(monkeypatch, None)
    held = (Holding("JPM", 10, 3_000.0, 300.0, "us_equity"), Holding("SPY261127P00710000", 1, 810.0, 8.1, "us_option"))
    monkeypatch.setattr(runner.trading, "get_account", lambda: Account(100_000, 90_000, True, held))
    assert runner.place_book(_cfg(tmp_path, max_positions=2)) == ["GD"]      # JPM and GD; the option is no position of the book
    log = "\n".join(p.read_text() for p in Path(tmp_path).rglob("*.log"))
    assert "not placed: FIS: the book is at its 2 positions with what is still held" in log

"""The review of a hedge held: sold when the book no longer needs it, rolled on a gain or near expiry, kept on a loss."""

import json
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tradingagents import hedge
from tradingagents.dataflows.symbols import contract_multiplier
from tradingagents.dataflows.vendors.alpaca import OptionQuote
from tradingagents.dataflows.vendors.alpaca.trading import Account, Holding
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.market_guard import Tape
from tradingagents.worker import hedges
from tradingagents.worker.duty import WorkerContext
from tradingagents.worker.state import WorkerState

NOW = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)         # 11:00 in New York, a Monday
CALL, PUT = "SPY261204C00730000", "SPY261224P00705000"
RISING = Tape(729.19, 0.1, 5.7, 5, 1, 1)
FALLING = Tape(709.72, -0.9, -5.9, 5, -1)
CALM = Tape(729.19, 0.1, 0.4, 5, 0)


def _cfg(tmp_path, **more):
    return {**DEFAULT_CONFIG, "results_dir": str(tmp_path), "worker_state_path": str(tmp_path / "state.json"),
            "hedge_ledger_path": str(tmp_path / "hedges.json"), "worker_trading_enabled": True, **more}


def _context(tmp_path, holdings, **more):
    cfg = _cfg(tmp_path, **more)
    return WorkerContext(Account(100_000, 50_000, True, tuple(holdings)), NOW, cfg, WorkerState.load(cfg["worker_state_path"]))


def _watch(monkeypatch, tape, exposure):
    monkeypatch.setattr(hedges, "read_tape", lambda config, now=None: tape)
    monkeypatch.setattr(hedge, "exposure_of", lambda positions, day: exposure)


@pytest.mark.unit
def test_a_hedge_is_sold_rolled_or_kept_by_arithmetic():
    assert hedge.review(-10, 4, False, "").verdict == "keep" and not hedge.review(-10, 4, False, "").noted
    gone = hedge.review(-76, 18, True, "the market is no longer falling")
    assert gone.verdict == "sell" and gone.why == "the market is no longer falling; -76% on what it cost"
    assert hedge.review(40, 18, True, "the book is no longer net short").verdict == "sell"      # the reason comes first

    up = hedge.review(25, 4, False, "")
    assert up.verdict == "roll" and "up +25% on what it cost, past 25%" in up.why
    down = hedge.review(-25, 4, False, "")
    assert down.verdict == "keep" and down.noted and "the book still needs it: kept" in down.why
    assert hedge.review(24.9, 4, False, "").verdict == "keep" and not hedge.review(-24.9, 4, False, "").noted

    late = hedge.review(-5, 5, True, "")
    assert late.verdict == "roll" and "5 session(s) to its expiry" in late.why
    assert hedge.review(-5, 6, True, "").verdict == "keep"
    assert hedge.review(-5, 2, False, "").verdict == "keep"                # a weekly is bought inside its last week

    assert hedge.review(60, 2, True, "", band_pct=0, roll_sessions=0).verdict == "keep"       # 0 turns a reading off


@pytest.mark.unit
def test_why_a_book_no_longer_needs_its_hedge():
    assert hedge.why_gone("call", -80_000, 729.0, False) == "" and hedge.stands("call", -80_000, 729.0, False)
    assert "no longer net short (beta-weighted exposure +23,676)" in hedge.why_gone("call", 23_676, 729.0, False)
    assert "under half a contract's 72,900" in hedge.why_gone("call", -20_000, 729.0, False)
    assert hedge.why_gone("put", 80_000, 709.0, True) == ""
    assert hedge.why_gone("put", 80_000, 729.0, False) == "the market is no longer falling"
    assert "no longer net long" in hedge.why_gone("put", -80_000, 709.0, True)
    assert "under half a contract's" in hedge.why_gone("put", 23_676, 709.0, True)


@pytest.mark.unit
def test_the_ledger_follows_the_account(tmp_path):
    ledger = tmp_path / "hedges.json"
    ledger.write_text(json.dumps([
        {"symbol": PUT, "contracts": 1, "expiry": "2026-12-24", "bought_on": "2026-11-25", "cost": 2110.0},
        {"symbol": CALL, "contracts": 1, "expiry": "2026-12-04", "bought_on": "2026-11-30", "cost": 833.0},
        {"symbol": "SPY261120C00700000", "contracts": 1, "expiry": "2026-11-20", "bought_on": "2026-11-13", "cost": 900.0}]))
    # The call was bought today and is not in the account yet: an order still filling stays.
    hedge.sync_ledger(ledger, {PUT: (1, 2335.0)}, "2026-11-30")
    assert [e["symbol"] for e in json.loads(ledger.read_text())] == [PUT, CALL]       # the expired one is dropped
    # Sold today, and a roll bought another: the ledger says what is held.
    hedge.sync_ledger(ledger, {"SPY261207C00735000": (1, 640.0)}, "2026-11-30", sold={CALL, PUT})
    assert json.loads(ledger.read_text()) == [{"symbol": "SPY261207C00735000", "contracts": 1, "expiry": "2026-12-07",
                                               "bought_on": "2026-11-30", "cost": 640.0}]


@pytest.mark.unit
def test_the_watcher_sells_a_hedge_the_book_no_longer_needs(tmp_path, monkeypatch):
    # 2026-11-30: every short refused in a rising market, the book net long, and both options still held.
    ctx = _context(tmp_path, [Holding("RTX", 24, 4_766.0, 197.69, "us_equity"),
                              Holding(CALL, 1, 982.0, 7.34, "us_option"), Holding(PUT, 1, 568.0, 23.35, "us_option")])
    _watch(monkeypatch, RISING, 23_676.0)
    findings = hedges.HedgeDuty().run(ctx)
    assert [(f.symbol, f.action.kind, f.action.side, f.action.qty) for f in findings] == [(CALL, "exit", "sell", 1), (PUT, "exit", "sell", 1)]
    assert "no longer net short" in findings[0].detail and "+34% on what it cost (worth 982 against a cost of 734)" in findings[0].detail
    assert "the market is no longer falling (SPY 729.19" in findings[1].detail and "-76% on what it cost" in findings[1].detail
    assert not findings[0].action.at_stop                              # a choice: it waits for the trading window
    # The ledger now holds what the account holds, at what was paid.
    assert [(e["symbol"], e["cost"]) for e in json.loads(Path(ctx.config["hedge_ledger_path"]).read_text())] == [(CALL, 734.0), (PUT, 2335.0)]


@pytest.mark.unit
def test_a_hedge_the_book_still_needs_is_kept_through_a_loss_and_said_once(tmp_path, monkeypatch):
    ctx = _context(tmp_path, [Holding(PUT, 1, 1_600.0, 23.35, "us_option")])             # down 31%
    _watch(monkeypatch, FALLING, 80_000.0)
    first = hedges.HedgeDuty().run(ctx)
    assert len(first) == 1 and first[0].action is None and first[0].severity == "info"
    assert "down -31% on what it cost, past 25%, but the book still needs it: kept" in first[0].headline
    assert hedges.HedgeDuty().run(ctx) == []                           # not again on the next pass

    quiet = _context(tmp_path / "b", [Holding(PUT, 1, 2_200.0, 23.35, "us_option")])     # down 6%
    assert hedges.HedgeDuty().run(quiet) == []


@pytest.mark.unit
def test_a_gain_is_taken_and_the_cover_rolled_to_the_money(tmp_path, monkeypatch):
    ctx = _context(tmp_path, [Holding(PUT, 1, 3_000.0, 23.35, "us_option")])             # up 28%
    _watch(monkeypatch, FALLING, 80_000.0)
    new = OptionQuote("SPY261207P00710000", date(2026, 12, 7), 710.0, 8.0, 8.1, None)
    asked = []
    monkeypatch.setattr(hedge, "roll_quote", lambda kind, price, today, ratio: asked.append((kind, price, today)) or (new, "weekly", ""))
    sell, buy = hedges.HedgeDuty().run(ctx)
    assert asked == [("put", 709.72, date(2026, 11, 30))]
    assert (sell.symbol, sell.action.kind, sell.action.side, sell.action.qty) == (PUT, "exit", "sell", 1)
    assert (buy.symbol, buy.action.kind, buy.action.side, buy.action.qty) == ("SPY261207P00710000", "open", "buy", 1)
    assert "up +28% on what it cost" in sell.detail and "810 in all" in buy.detail

    # Nothing quoted to roll into: the cover is not dropped for the sake of the gain.
    monkeypatch.setattr(hedge, "roll_quote", lambda *a: (None, None, "no SPY call quotes"))
    kept = hedges.HedgeDuty().run(_context(tmp_path / "b", [Holding(PUT, 1, 3_000.0, 23.35, "us_option")]))
    assert len(kept) == 1 and kept[0].action is None and "kept, no SPY option is quoted" in kept[0].headline

    # The option it would be rolled into is already held (the earlier sale failed): sold, not bought twice.
    monkeypatch.setattr(hedge, "roll_quote", lambda *a: (new, "weekly", ""))
    both = _context(tmp_path / "c", [Holding(PUT, 1, 3_000.0, 23.35, "us_option"), Holding(new.symbol, 1, 800.0, 8.1, "us_option")])
    assert [(f.symbol, f.action.side) for f in hedges.HedgeDuty().run(both)] == [(PUT, "sell")]


@pytest.mark.unit
def test_a_monthly_is_not_held_into_its_last_week(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    Path(cfg["hedge_ledger_path"]).write_text(json.dumps(
        [{"symbol": "SPY261204P00705000", "contracts": 1, "expiry": "2026-12-04", "bought_on": "2026-11-06", "cost": 2000.0},
         {"symbol": "SPY261204P00700000", "contracts": 1, "expiry": "2026-12-04", "bought_on": "2026-11-27", "cost": 700.0}]))
    ctx = WorkerContext(Account(100_000, 50_000, True, (Holding("SPY261204P00705000", 1, 1_800.0, 20.0, "us_option"),
                                                        Holding("SPY261204P00700000", 1, 650.0, 7.0, "us_option"))),
                        NOW, cfg, WorkerState.load(cfg["worker_state_path"]))
    _watch(monkeypatch, FALLING, 80_000.0)
    new = OptionQuote("SPY261228P00710000", date(2026, 12, 28), 710.0, 19.0, 19.2, None)
    monkeypatch.setattr(hedge, "roll_quote", lambda *a: (new, "monthly", ""))
    findings = hedges.HedgeDuty().run(ctx)                             # four sessions to 4 December
    assert [(f.symbol, f.action.side) for f in findings] == [("SPY261204P00705000", "sell"), ("SPY261228P00710000", "buy")]
    assert "4 session(s) to its expiry" in findings[0].detail          # the weekly beside it, bought on the 27th, is left


@pytest.mark.unit
def test_the_review_does_nothing_it_cannot_judge(tmp_path, monkeypatch):
    held = [Holding(CALL, 1, 982.0, 7.34, "us_option")]
    monkeypatch.setattr(hedges, "read_tape", lambda config, now=None: None)
    assert hedges.HedgeDuty().run(_context(tmp_path, held)) == []      # the market cannot be read
    monkeypatch.setattr(hedges, "read_tape", lambda config, now=None: RISING)
    monkeypatch.setattr(hedge, "exposure_of", MagicMock(side_effect=RuntimeError("no closes")))
    assert hedges.HedgeDuty().run(_context(tmp_path, held)) == []      # nor the book's exposure
    monkeypatch.setattr(hedge, "exposure_of", lambda *a: 23_676.0)
    assert hedges.HedgeDuty().run(_context(tmp_path, held, hedge_review=False)) == []
    assert hedges.HedgeDuty().run(_context(tmp_path, [Holding(CALL, 1, 0.0, 7.34, "us_option")])) == []    # no price to judge it on
    assert hedges.HedgeDuty().run(_context(tmp_path, [Holding("AAPL261204C00250000", 1, 500.0, 3.0, "us_option")])) == []


@pytest.mark.unit
def test_exposure_is_value_times_beta_and_a_beta_is_worked_out_once_a_day(monkeypatch):
    import pandas as pd

    from tradingagents.dataflows.vendors import alpaca

    days = pd.date_range("2026-01-01", periods=60, freq="B")
    spy = pd.Series([700 * 1.01 ** (i % 3) for i in range(60)], index=days)
    asked = []

    def closes(ticker, start, end):
        asked.append(ticker)
        return spy if ticker == "SPY" else (spy / 7) ** 2 * 0.01      # moves twice as far as SPY

    monkeypatch.setattr(alpaca, "get_closes", closes)
    hedge._BETAS.clear()
    assert hedge.exposure_of({"NVDA": -10_000.0, "ZERO": 0.0}, "2026-11-30") == pytest.approx(-20_000, rel=0.02)
    hedge.exposure_of({"NVDA": 5_000.0}, "2026-11-30")
    assert asked == ["SPY", "NVDA"]


@pytest.mark.unit
def test_the_hedge_is_bought_for_the_book_as_placed_not_as_planned(tmp_path, monkeypatch):
    from tradingagents.worker import runner

    sizing = tmp_path / "backtest" / "sizing"
    sizing.mkdir(parents=True)
    (sizing / "run_a_2026-11-27.csv").write_text(
        "ticker,side,rating,risk_level,ceiling_pct,weight_pct,price,shares,value,stop,stop_from,target\n"
        "GM,long,Overweight,Neutral,5,3,83.9,34,2853,78,Risk Manager,95\n"
        "FIS,short,Sell,Neutral,4,-4.62,29.76,-156,4643,31.68,Risk Manager,25\n"
        f"{CALL},call (weekly hedge),,,,,8.33,1,833,,,\n")
    sent, asked = [], []
    monkeypatch.setattr(runner.trading, "get_account", lambda: Account(100_000, 90_000, True, (Holding("FTNT", 21, 3_056.0, 136.0, "us_equity"),)))
    monkeypatch.setattr(runner, "latest_price", lambda t: {"GM": 83.92, "FIS": 29.80}[t])
    monkeypatch.setattr(runner.trading, "get_clock", lambda: MagicMock(is_open=True))
    monkeypatch.setattr(runner.trading, "open_orders", lambda: {})
    monkeypatch.setattr(runner.trading, "submit_market_order", lambda s, q, side: sent.append((s, q, side)) or f"ord-{s}")
    monkeypatch.setattr(runner, "send_email", lambda *a, **k: True)
    monkeypatch.setattr(runner, "too_early", lambda config, now=None: None)
    monkeypatch.setattr(runner, "read_tape", lambda config, now=None: RISING)
    monkeypatch.setattr(hedge, "exposure_of", lambda positions, day: asked.append(positions) or sum(positions.values()))
    cfg = _cfg(tmp_path, book_risk=False)

    assert runner.place_book(cfg) == ["GM"]                            # the short is refused, and so the call
    assert sent == [("GM", 33, "buy")]
    assert asked == [{"FTNT": 3_056.0, "GM": 2_769.36}]                # what is held and what was opened, not the plan
    log = (tmp_path / "worker" / f"{datetime.now(UTC).astimezone():%Y-%m-%d}.log").read_text()
    assert f"hedge not bought: {CALL}: as placed, the book is no longer net short" in log
    assert not Path(cfg["hedge_ledger_path"]).exists()


@pytest.mark.unit
def test_an_option_is_counted_at_a_hundred_shares_a_contract():
    from tradingagents.web.data import positions_view

    assert contract_multiplier(CALL) == 100 and contract_multiplier("SPY") == 1 and contract_multiplier("BRK.B") == 1
    call, stock = positions_view([Holding(CALL, 1, 982.0, 7.34, "us_option"), Holding("GM", 34, 2_882.0, 83.92, "us_equity")], {}, 2.0)
    assert call["price"] == pytest.approx(9.82) and call["pnl_pct"] == pytest.approx(33.8, abs=0.1)
    assert stock["price"] == pytest.approx(84.76, abs=0.01)

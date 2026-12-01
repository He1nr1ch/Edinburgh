"""The sweep's order: which names it reaches first (promise.py)."""

import json

import pandas as pd
import pytest

from tradingagents import promise as pr


def _bars(rows):
    return pd.DataFrame([{"symbol": s, "day": pd.Timestamp(d), "high": h, "low": l, "close": c} for s, d, h, l, c in rows])


def _decision(results, ticker, date, rating, target, ceiling=5.0, stop=None):
    path = results / ticker / "TradingAgentsStrategy_logs" / f"full_states_log_{date}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    risk = f"**Maximum Position**: {ceiling}%" + (f"\n**Stop Loss**: {stop}" if stop else "")
    path.write_text(json.dumps({"company_of_interest": ticker, "trade_date": date, "final_rating": rating,
                                "risk_assessment": risk, "final_trade_decision": f"**Price Target**: {target}"}))


@pytest.mark.unit
def test_ranks_run_from_nought_to_one_and_equal_values_share():
    assert pr.ranks({"A": 5.0, "B": 1.0, "C": 3.0}) == {"B": 0.0, "C": 0.5, "A": 1.0}
    assert pr.ranks({"A": 0.0, "B": 0.0, "C": 9.0}) == {"A": 0.25, "B": 0.25, "C": 1.0}
    assert pr.ranks({"A": 2.0}) == {"A": 0.0}


@pytest.mark.unit
def test_the_range_is_the_mean_of_the_last_sessions():
    bars = _bars([("AAA", "2026-11-23", 110, 90, 100), ("AAA", "2026-11-24", 102, 98, 100), ("AAA", "2026-11-25", 103, 97, 100),
                  ("BBB", "2026-11-25", 51, 49, 50)])
    assert pr.mean_ranges(bars, sessions=2) == {"AAA": pytest.approx(5.0), "BBB": pytest.approx(4.0)}


@pytest.mark.unit
def test_a_names_recent_calls_are_measured_at_the_closes_they_were_made_on(tmp_path):
    bars = _bars([("AAA", "2026-11-23", 101, 99, 100), ("AAA", "2026-11-24", 111, 109, 110), ("AAA", "2026-11-25", 121, 119, 120),
                  ("BBB", "2026-11-24", 51, 49, 50), ("BBB", "2026-11-25", 51, 49, 50)])
    _decision(tmp_path, "AAA", "2026-11-23", "Overweight", 120)       # +20% from 100
    _decision(tmp_path, "AAA", "2026-11-24", "Hold", 110)             # a Hold: nought
    _decision(tmp_path, "AAA", "2026-11-25", "Underweight", 108)      # a short, +10% from 120
    _decision(tmp_path, "AAA", "2026-11-27", "Overweight", 300)       # after the close asked about: not counted
    _decision(tmp_path, "BBB", "2026-11-24", "Overweight", 52)        # +4%: under the floor, nought
    _decision(tmp_path, "BBB", "2026-11-25", "Overweight", 60, ceiling=0)   # a ceiling of nought: not taken
    _decision(tmp_path, "CCC", "2026-11-25", "Overweight", 60)        # no bars: left out

    moves = pr.recent_moves(tmp_path, bars, "2026-11-25", min_target_pct=5)
    assert moves == {"AAA": pytest.approx(10.0), "BBB": 0.0}
    assert pr.recent_moves(tmp_path, bars, "2026-11-25", 5, calls=1) == {"AAA": pytest.approx(10.0), "BBB": 0.0}
    assert pr.recent_moves(tmp_path, bars, "2026-11-24", 5)["AAA"] == pytest.approx(10.0)    # (20 + 0) / 2


@pytest.mark.unit
def test_promise_is_the_calls_rank_plus_half_the_ranges():
    scores = pr.promise_scores({"A": 20.0, "B": 0.0, "C": 8.0}, {"A": 2.0, "B": 6.0, "D": 4.0})
    # calls: B and D share the bottom (0.5/3), C 2/3, A 1; range: C 0, A 1/3, D 2/3, B 1
    assert scores["A"] == pytest.approx(1 + 0.5 / 3)
    assert scores["B"] == pytest.approx(0.5 / 3 + 0.5)
    assert scores["C"] == pytest.approx(2 / 3)
    assert scores["D"] == pytest.approx(0.5 / 3 + 1 / 3)


@pytest.mark.unit
def test_the_queue_is_ranked_from_bars_and_decisions_and_never_fails_the_sweep(tmp_path, monkeypatch):
    from tradingagents.dataflows.vendors import alpaca

    bars = _bars([("AAA", "2026-11-25", 101, 99, 100), ("BBB", "2026-11-25", 110, 90, 100), ("CCC", "2026-11-25", 100.5, 99.5, 100)])
    asked = {}
    monkeypatch.setattr(alpaca, "daily_bars", lambda symbols, start, end: asked.update(start=start, end=end) or bars)
    _decision(tmp_path, "AAA", "2026-11-25", "Overweight", 130)
    _decision(tmp_path, "BBB", "2026-11-25", "Hold", 100)
    config = {"results_dir": str(tmp_path), "min_target_pct": 5.0, "sweep_by_promise": True}

    scores = pr.promise_for(config, ["AAA", "BBB", "CCC", "DDD"], "2026-11-25")
    assert asked == {"start": "2026-10-11", "end": "2026-11-26"}
    assert scores["AAA"] > scores["BBB"] > scores["CCC"] and scores["DDD"] == 0.0     # DDD has neither bars nor calls
    assert pr.promise_for({**config, "sweep_by_promise": False}, ["AAA"], "2026-11-25") == {}

    def down(symbols, start, end):
        raise RuntimeError("Alpaca is out of reach")
    monkeypatch.setattr(alpaca, "daily_bars", down)
    assert pr.promise_for(config, ["AAA"], "2026-11-25") == {}

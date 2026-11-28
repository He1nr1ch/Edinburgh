"""The book measured as one position: its lean against the market, its volatility, where its risk sits."""
import numpy as np
import pandas as pd
import pytest

from tradingagents import book_risk


def _closes(seed=7, sessions=250):
    """A market, two stocks that follow it (one twice as hard), one that goes its own way, one too new to measure."""
    rng = np.random.default_rng(seed)
    market = rng.normal(0.0004, 0.01, sessions)
    returns = {"SPY": market, "LOW": 0.5 * market + rng.normal(0, 0.002, sessions),
               "HIGH": 2.0 * market + rng.normal(0, 0.002, sessions), "OWN": rng.normal(0, 0.01, sessions)}
    frame = pd.DataFrame({t: 100 * np.cumprod(1 + r) for t, r in returns.items()},
                         index=pd.bdate_range("2025-12-01", periods=sessions))
    frame["NEW"] = np.nan
    frame.loc[frame.index[-10:], "NEW"] = 50.0
    return frame


@pytest.mark.unit
def test_the_net_exposure_is_by_beta_not_by_dollars():
    # Dollar-neutral: 10,000 long the stock that moves half as much as the market, 10,000 short the one that moves twice as much.
    risk = book_risk.measure({"LOW": 10_000, "HIGH": -10_000}, 100_000, _closes())

    assert risk.net == 0 and risk.gross == 20_000
    assert risk.betas["LOW"] == pytest.approx(0.5, abs=0.1) and risk.betas["HIGH"] == pytest.approx(2.0, abs=0.1)
    assert risk.beta_net == pytest.approx(-15_000, rel=0.1)            # net short the market all the same
    assert risk.index_move == pytest.approx(-300, rel=0.1)             # SPY up 2% costs about 300
    assert any("net short the market" in line for line in book_risk.describe(risk))


@pytest.mark.unit
def test_two_positions_that_move_together_are_one_position_by_risk():
    alike = book_risk.measure({"LOW": 10_000, "HIGH": 10_000}, 100_000, _closes())
    apart = book_risk.measure({"LOW": 10_000, "OWN": 10_000}, 100_000, _closes())
    hedged = book_risk.measure({"LOW": 20_000, "HIGH": -5_000}, 100_000, _closes())

    assert alike.correlation > 0.9 and apart.correlation < 0.3
    assert hedged.correlation < -0.9                                   # as held, a long and a short of like stocks offset
    assert alike.effective_by_weight == pytest.approx(2.0) and alike.effective_by_risk < 1.6
    assert alike.shares["HIGH"] > 0.75 and sum(alike.shares.values()) == pytest.approx(1.0, abs=0.001)
    assert alike.volatility_pct > apart.volatility_pct and alike.var_1d > 0 and alike.worst_day < 0


@pytest.mark.unit
def test_a_name_without_history_is_named_and_left_out_and_an_empty_book_is_said():
    risk = book_risk.measure({"LOW": 10_000, "NEW": 5_000, "GONE": -2_000}, 100_000, _closes())
    assert risk.unmeasured == ["GONE", "NEW"] and set(risk.betas) == {"LOW"}
    assert (risk.long, risk.short) == (15_000, -2_000)                 # the dollars still count every name
    assert any("not measured, too little history: GONE, NEW" in line for line in book_risk.describe(risk))
    assert book_risk.describe(book_risk.measure({}, 100_000, _closes())) == ["the book is empty"]
    assert book_risk.measure({"LOW": 1_000}, 100_000, _closes().drop(columns="SPY")).beta_net is None
    assert "lines" in risk.to_dict() and risk.to_dict()["net"] == 13_000


@pytest.mark.unit
def test_the_book_is_saved_with_its_reading_and_its_earnings_dates(tmp_path, monkeypatch):
    from tradingagents import book, earnings
    from tradingagents.sizing import Call

    closes = _closes()
    monkeypatch.setattr(book, "last_closes", lambda tickers, date: dict.fromkeys(tickers, 100.0))
    monkeypatch.setattr(book_risk, "closes_for", lambda tickers, as_of, **k: closes)
    calendar = earnings.Calendar("2026-11-30", "2026-11-23", "2026-12-21",
                                 {"HIGH": [earnings.Report("HIGH", __import__("datetime").date(2026, 12, 2), "after")]})
    monkeypatch.setattr(earnings, "load", lambda config, today=None, fetch=None: calendar)
    config = {"results_dir": str(tmp_path), "min_target_pct": 5.0, "max_positions": 25, "gross_pct": 100.0,
              "position_cap_pct": 5.0, "default_stop_pct": 2.0, "bench_size": 10, "book_risk": True, "earnings_calendar": True}
    calls = [Call("LOW", "Buy", 5.0, target=110.0, decided="2026-11-30"), Call("HIGH", "Sell", 5.0, target=90.0, decided="2026-11-30")]

    built = book.save_book(book.build_book(["fresh_20261130"], "2026-11-30", config, 100_000, calls=calls), config)

    assert built.earnings == {"HIGH": "reports Wed 2026-12-02 after the close"}
    rows = {r["ticker"]: r for r in book.load_rows(built.book_path)}
    assert rows["HIGH"]["earnings"] == "reports Wed 2026-12-02 after the close" and rows["LOW"]["earnings"] == ""
    assert book.earnings_lines(built) == ["short HIGH reports Wed 2026-12-02 after the close"]
    assert built.risk.beta_net < 0 and built.risk_path.name == "fresh_20261130_2026-11-30_risk.json"
    assert any("net short the market" in line for line in book.risk_lines(built))
    assert __import__("json").loads(built.risk_path.read_text())["lines"] == book.risk_lines(built)

    off = book.build_book(["fresh_20261130"], "2026-11-30", {**config, "book_risk": False, "earnings_calendar": False}, 100_000, calls=calls)
    assert off.risk is None and off.earnings == {} and book.risk_lines(off) == []

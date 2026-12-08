"""The positions page: open positions joined to the desk's newest decision, each agent's text on its report."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from tradingagents.dataflows.vendors.alpaca.trading import Account, Holding
from tradingagents.web import data


def _save(results_dir, run, ticker, date, state):
    folder = (results_dir / "backtest" / run / ticker if run else results_dir / ticker) / "TradingAgentsStrategy_logs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"full_states_log_{date}.json"
    path.write_text(json.dumps({"company_of_interest": ticker, **state}), encoding="utf-8")
    return path


COIN = {
    "final_rating": "Underweight", "final_risk_level": "Neutral", "final_position_size_pct": 3.0,
    "market_report": "## Trend\n\nBelow the 50 SMA.\n\n| Indicator | Value |\n|---|---|\n| RSI | 41 |",
    "investment_debate_state": {"bull_history": "Bull: adoption grows.", "bear_history": "Bear: volumes fall."},
    "investment_plan": "**Recommendation**: Underweight",
    "trader_investment_plan": "**Action**: Sell\n\n**Stop Loss**: 165",
    "risk_debate_state": {"aggressive_history": "Aggressive: press it.", "conservative_history": "", "neutral_history": "Neutral: small."},
    "risk_assessment": "**Risk Level**: Neutral\n\n**Maximum Position**: 3\n\n**Stop Loss**: 162.02",
    "final_trade_decision": "**Rating**: Underweight\n\n**Executive Summary**: Short it.\n\n**Price Target**: 120\n\n**Time Horizon**: 1-3 months",
}


@pytest.mark.unit
def test_the_newest_decision_per_ticker_wins(tmp_path):
    _save(tmp_path, "sp500_a", "COIN", "2026-10-27", COIN)
    newest = _save(tmp_path, "sp500_b", "COIN", "2026-11-04", COIN)
    single = _save(tmp_path, None, "NVDA", "2026-10-23", {"final_rating": "Hold"})

    found = data.find_decisions(tmp_path)
    assert found["COIN"].path == newest and found["COIN"].run == "sp500_b"
    assert found["NVDA"].path == single and found["NVDA"].run == "single"


@pytest.mark.unit
def test_the_summary_carries_the_sizing_rules_stop_and_the_expected_move():
    summary = data.decision_summary(COIN | {"company_of_interest": "COIN"}, close=153.50, default_stop_pct=2)
    assert (summary["rating"], summary["side"], summary["stop"], summary["stop_from"]) == ("Underweight", "short", 162.02, "Risk Manager")
    assert summary["target"] == 120 and summary["expected_move_pct"] == pytest.approx(21.82, abs=0.01)
    # A stop further than the 6% limit from the entry is held at the limit, and says whose it was.
    held = data.decision_summary(COIN | {"company_of_interest": "COIN"}, close=140.0, default_stop_pct=2, entry=150.0)
    assert (held["stop"], held["stop_from"]) == (159.0, "6% limit (Risk Manager gave 162.02)")

    no_stop = data.decision_summary({"final_rating": "Overweight", "final_trade_decision": "**Price Target**: 110"}, 100.0, 2)
    assert (no_stop["stop"], no_stop["stop_from"]) == (98.0, "default 2%")


@pytest.mark.unit
def test_every_agent_that_ran_is_listed_in_desk_order():
    names = [name for name, _ in data.agent_outputs(COIN)]
    assert names == ["Market Analyst", "Bull Researcher", "Bear Researcher", "Research Manager", "Trader",
                     "Aggressive Risk Analyst", "Neutral Risk Analyst", "Risk Manager", "Portfolio Manager"]


@pytest.fixture
def client(tmp_path, monkeypatch):
    from tradingagents.web import app as web

    _save(tmp_path, "sp500_b", "COIN", "2026-11-04", COIN)
    (tmp_path / "backtest" / "sizing").mkdir(parents=True)
    (tmp_path / "backtest" / "sizing" / "book.csv").write_text(
        "ticker,side,rating,risk_level,ceiling_pct,weight_pct,price,shares,value,stop,stop_from,target\n"
        "COIN,short,Underweight,Neutral,3,-3.46,151.5,-22,3333,162.02,Risk Manager,120\n"
        "GD,long,Overweight,Neutral,5,5.77,364.87,16,5838,344.41,Risk Manager,480\n")
    monkeypatch.setattr(web, "_results_dir", lambda: tmp_path)
    monkeypatch.setattr(web, "_default_stop", lambda: 2.0)
    holdings = (Holding("COIN", -22, -3_200.0, 151.50, "us_equity"), Holding("AAPL", 10, 3_500.0, 340.0, "us_equity"))
    monkeypatch.setattr(web, "_holdings", lambda: Account(100_000, 60_000, True, holdings))
    return TestClient(web.app)


@pytest.mark.unit
def test_the_index_lists_positions_with_their_levels_and_a_link_to_the_agents(client):
    page = client.get("/").text
    assert "COIN" in page and "Underweight" in page and "162.02" in page and "120.00" in page
    assert '/report/COIN/2026-11-04' in page
    assert "AAPL" in page and ">none<" in page           # held, but the desk never decided on it
    assert "The day&#x27;s book" in page or "The day's book" in page
    assert "GD" in page and ">no<" in page               # in the book, not yet held


@pytest.mark.unit
def test_the_report_shows_each_agents_text_rendered(client):
    page = client.get("/report/COIN/2026-11-04").text
    assert "<h3>Market Analyst</h3>" in page and "<table>" in page and "<td>41</td>" in page
    assert "Bull: adoption grows." in page and "<h3>Portfolio Manager</h3>" in page
    assert "Conservative Risk Analyst" not in page      # did not speak
    assert client.get("/report/COIN").status_code == 200
    assert client.get("/report/XYZ").status_code == 404


@pytest.mark.unit
def test_the_json_routes_carry_the_same_data(client):
    positions = client.get("/api/positions").json()
    coin = next(p for p in positions["positions"] if p["ticker"] == "COIN")
    assert coin["decision"]["target"] == 120 and coin["decision_date"] == "2026-11-04"
    report = client.get("/api/report/COIN/2026-11-04").json()
    assert [a["agent"] for a in report["agents"]][0] == "Market Analyst"
    assert client.get("/health").json()["decisions"] == 1


@pytest.mark.unit
def test_a_models_raw_html_is_not_rendered(tmp_path, monkeypatch):
    from tradingagents.web import app as web

    _save(tmp_path, None, "X", "2026-11-04", {"final_rating": "Hold", "market_report": "<script>alert(1)</script> plain"})
    monkeypatch.setattr(web, "_results_dir", lambda: tmp_path)
    page = TestClient(web.app).get("/report/X/2026-11-04").text
    assert "<script>" not in page and "&lt;script&gt;" in page


@pytest.mark.unit
def test_a_days_record_freezes_the_positions_and_the_decision_that_stood_that_day(tmp_path):
    from datetime import datetime

    from tradingagents.web import snapshots

    _save(tmp_path, "run_a", "COIN", "2026-11-04", COIN)
    later = COIN | {"final_trade_decision": "**Rating**: Hold\n\n**Price Target**: 150"}
    _save(tmp_path, "run_b", "COIN", "2026-11-10", later)
    account = Account(100_000, 60_000, True, (Holding("COIN", -22, -3_200.0, 151.50, "us_equity"),))

    path = snapshots.write_snapshot(tmp_path, account, 2.0, datetime(2026, 11, 6, 16, 5))
    assert path == tmp_path / "positions" / "2026-11-06.json"
    record = snapshots.read_day(tmp_path, "2026-11-06")
    (row,) = record["positions"]
    assert row["decision_date"] == "2026-11-04" and row["decision"]["target"] == 120   # not the 11-10 Hold
    assert snapshots.list_days(tmp_path)[0] == {"date": "2026-11-06", "as_of": "2026-11-06T16:05:00",
                                                "equity": 100_000, "positions": 1, "paper": True}
    assert data.decisions_as_of(tmp_path, "2026-11-03") == {}


@pytest.mark.unit
def test_the_calendar_and_a_past_day_page(client, tmp_path):
    from datetime import datetime

    from tradingagents.web import snapshots

    account = Account(100_000, 60_000, True, (Holding("COIN", -22, -3_200.0, 151.50, "us_equity"),))
    snapshots.write_snapshot(tmp_path, account, 2.0, datetime(2026, 11, 6, 16, 5))
    (tmp_path / "backtest" / "sizing" / "runs_2026-11-06.csv").write_text(
        "ticker,side,rating,risk_level,ceiling_pct,weight_pct,price,shares,value,stop,stop_from,target\n"
        "COIN,short,Underweight,Neutral,3,-3.46,151.5,-22,3333,162.02,Risk Manager,120\n")

    days = client.get("/days").text
    assert '/day/2026-11-06' in days and "16:05" in days
    page = client.get("/day/2026-11-06").text
    assert "On 2026-11-06" in page and "COIN" in page and "/report/COIN/2026-11-04" in page
    assert "The book sized for 2026-11-06" in page and ">yes<" in page
    assert client.get("/day/2026-01-01").status_code == 404
    assert 'href="/days"' in client.get("/").text


def test_trmnl_payload_is_short_rows_and_an_unchanged_screen_is_sent_once(tmp_path, monkeypatch):
    from datetime import datetime

    from tradingagents.web import snapshots
    from tradingagents.worker import trmnl

    account = Account(100_000, 60_000, True, tuple(
        Holding(f"T{i:03d}", -22 if i % 2 else 10, -3_200.0 if i % 2 else 3_500.0, 151.50, "us_equity") for i in range(22)))
    path = snapshots.write_snapshot(tmp_path, account, 2.0, datetime(2026, 11, 6, 15, 39))
    record = json.loads(path.read_text())
    body = trmnl.payload(record)["merge_variables"]
    assert body["as_of"] == "15:39" and body["equity"] == "100,000" and body["account"] == "Paper"
    assert body["rows"][0][:2] == ["T000", "L"] and body["rows"][1][:2] == ["T001", "S"]
    assert len(json.dumps(trmnl.payload(record), separators=(",", ":"))) < trmnl.MAX_BYTES

    posts = []

    class Ok:
        def raise_for_status(self): pass

    monkeypatch.setattr(trmnl, "_last_sent", None)
    monkeypatch.setattr(trmnl.requests, "post", lambda url, **kw: posts.append((url, kw["data"])) or Ok())
    assert trmnl.push(record) is False and not posts          # no webhook set: nothing is sent
    monkeypatch.setenv("TRMNL_WEBHOOK_URL", "https://example.test/hook")
    assert trmnl.push(record) is True
    assert trmnl.push({**record, "as_of": "2026-11-06T15:44:00"}) is False   # only the time changed
    assert len(posts) == 1 and posts[0][0] == "https://example.test/hook"

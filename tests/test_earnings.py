"""The earnings calendar, what the agents are told from it, and the Watcher's earnings watch."""
from datetime import date, datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from tradingagents import earnings
from tradingagents.dataflows.vendors.alpaca.trading import Holding
from tradingagents.earnings import Calendar, Report

ET = ZoneInfo("America/New_York")
MON, TUE, WED, THU, FRI = (date(2026, 11, 30), date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 3), date(2026, 12, 4))


def _calendar(*reports, first="2026-11-23", last="2026-12-21"):
    by_symbol = {}
    for r in reports:
        by_symbol.setdefault(r.symbol, []).append(r)
    return Calendar("2026-11-30", first, last, by_symbol)


def _config(tmp_path):
    return {"earnings_calendar": True, "earnings_calendar_path": str(tmp_path / "earnings.json"), "earnings_days_ahead": 21}


@pytest.fixture(autouse=True)
def _fresh():
    earnings._loaded.clear()
    yield
    earnings._loaded.clear()


@pytest.mark.unit
def test_a_report_after_the_close_is_traded_the_next_session_and_one_before_the_open_the_same_day():
    after, before, unknown = Report("CRM", WED, "after"), Report("BMO", WED, "before"), Report("DELL", WED, "")
    assert (after.first_session, after.held_through) == (THU, WED)
    assert (before.first_session, before.held_through) == (WED, TUE)
    assert unknown.first_session == WED                      # a time not given is taken as the earlier
    assert Report("X", FRI, "after").first_session == date(2026, 12, 7)     # over the weekend
    assert after.said() == "Wed 2026-12-02 after the close"


@pytest.mark.unit
def test_a_row_of_the_calendar_is_read_with_its_time_and_consensus():
    row = earnings._row({"symbol": "BRK/B", "time": "time-after-hours", "epsForecast": "$2.41", "noOfEsts": "13",
                         "fiscalQuarterEnding": "Oct/2026"}, WED)
    assert (row.symbol, row.when, row.estimates) == ("BRK.B", "after", 13)
    assert row.consensus() == "consensus EPS $2.41 from 13 estimates for the quarter ending Oct/2026"
    assert earnings._row({"symbol": "DELL", "time": "time-not-supplied", "noOfEsts": "N/A"}, WED).when == ""


@pytest.mark.unit
def test_the_calendar_is_fetched_once_a_day_and_read_from_its_file_after(tmp_path):
    asked = []

    def fetch(day):
        asked.append(day)
        return [Report("CRM", day, "after", "$2.41", 13)] if day == WED else []

    config = _config(tmp_path)
    first = earnings.load(config, MON, fetch)
    assert first.upcoming("crm", MON).day == WED and first.covers(MON) and not first.covers(date(2027, 1, 4))
    assert all(d.weekday() < 5 for d in asked) and asked[0] == date(2026, 11, 23) and asked[-1] == date(2026, 12, 21)

    earnings._loaded.clear()                                  # another process, the same day: the file serves it
    asked.clear()
    assert earnings.load(config, MON, fetch).upcoming("CRM", MON).day == WED and asked == []
    assert earnings.load(config, TUE, fetch).fetched_on == "2026-12-01" and asked     # the next day it is asked again


@pytest.mark.unit
def test_a_calendar_that_cannot_be_fetched_keeps_what_it_had_and_claims_nothing_new(tmp_path):
    config = _config(tmp_path)
    earnings.load(config, MON, lambda day: [Report("CRM", day, "after")] if day == WED else [])
    earnings._loaded.clear()

    def down(day):
        raise OSError("no network")

    kept = earnings.load(config, TUE, down)
    assert kept.fetched_on == "2026-11-30" and kept.upcoming("CRM", TUE).day == WED
    assert earnings.load({**config, "earnings_calendar_path": str(tmp_path / "none.json")}, TUE, down).known is False
    assert earnings.context_line("CRM", "2026-12-01", {**config, "earnings_calendar_path": str(tmp_path / "none.json")}, TUE) == ""


@pytest.mark.unit
def test_the_agents_are_told_the_next_report_the_session_that_opens_on_it_and_the_consensus(tmp_path, monkeypatch):
    calendar = _calendar(Report("CRM", WED, "after", "$2.41", 13, "Oct/2026"), Report("ADI", date(2026, 11, 24), "before"))
    monkeypatch.setattr(earnings, "load", lambda config, today=None, fetch=None: calendar)

    line = earnings.context_line("CRM", "2026-11-30", {})
    assert "reports Wed 2026-12-02 after the close" in line and "session of 2026-12-03 opens on that report, 3 sessions after" in line
    assert "consensus EPS $2.41 from 13 estimates" in line and "a stop does not limit the loss" in line
    assert "reported Tue 2026-11-24 before the open" in earnings.context_line("ADI", "2026-11-30", {})
    assert earnings.context_line("AAPL", "2026-11-30", {}) == "Earnings: no report is on the calendar through 2026-12-21."
    assert earnings.context_line("CRM", "2026-01-05", {}) == ""          # a run dated outside the calendar is told nothing
    assert earnings.note("CRM", MON, {}, calendar) == "reports Wed 2026-12-02 after the close"
    assert earnings.note("AAPL", MON, {}, calendar) == ""


@pytest.mark.unit
def test_every_agent_of_a_run_reads_the_earnings_line_in_its_instrument_context(monkeypatch):
    from tradingagents.graph import trading_graph
    from tradingagents.graph.trading_graph import TradingAgentsGraph

    monkeypatch.setattr(trading_graph, "resolve_instrument_identity", lambda t: {})
    monkeypatch.setattr(earnings, "context_line", lambda t, d, c: f"Earnings: {t} reports soon." if t == "CRM" else "")
    graph = SimpleNamespace(config={}, _earnings_context=lambda *a: TradingAgentsGraph._earnings_context(graph, *a))

    assert TradingAgentsGraph.resolve_instrument_context(graph, "CRM", "stock", "2026-11-30").endswith("\n\nEarnings: CRM reports soon.")
    assert "Earnings" not in TradingAgentsGraph.resolve_instrument_context(graph, "AAPL", "stock", "2026-11-30")
    assert "Earnings" not in TradingAgentsGraph.resolve_instrument_context(graph, "CRM", "crypto", "2026-11-30")


def _context(now, holdings, state=None):
    from tradingagents.worker.duty import WorkerContext

    days = {}
    state = state or SimpleNamespace(day=lambda d: days.setdefault(d, {}))
    account = SimpleNamespace(holdings=holdings)
    return WorkerContext(account, now, {"earnings_calendar": True}, state)


@pytest.mark.unit
def test_the_watcher_says_once_on_the_day_a_held_position_goes_into_a_report(monkeypatch):
    from tradingagents.worker.earnings import EarningsDuty

    calendar = _calendar(Report("CRM", WED, "after", "$2.41", 13), Report("BMO", WED, "before"),
                         Report("SNOW", FRI, "after"), Report("FIVE", date(2026, 12, 16), "after"))
    monkeypatch.setattr(earnings, "load", lambda config, today=None, fetch=None: calendar)
    held = [Holding(s, q, q * 100.0, 100.0, "us_equity") for s, q in (("CRM", 10), ("BMO", -5), ("SNOW", 3), ("FIVE", 2), ("AAPL", 1))]

    context = _context(datetime(2026, 12, 2, 9, 31, tzinfo=ET), held)
    found = {f.symbol: f for f in EarningsDuty().run(context)}
    assert set(found) == {"CRM", "BMO", "SNOW"}                # FIVE is two weeks off, AAPL has no report
    assert found["CRM"].severity == "notable" and "held into it at today's close" in found["CRM"].headline
    assert "its stop does not limit the loss" in found["CRM"].detail and "consensus EPS $2.41" in found["CRM"].detail
    assert found["BMO"].severity == "notable" and "today's session trades on it" in found["BMO"].headline
    assert found["SNOW"].severity == "info" and "3 sessions from now" in found["SNOW"].headline
    assert all(f.action is None for f in found.values())       # it proposes no order
    assert EarningsDuty().run(context) == []                   # said once a day

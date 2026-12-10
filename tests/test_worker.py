"""The daily worker: news judged for the holder, orders by fixed rules, guardrails on every order."""

from datetime import UTC, datetime

import pytest

from tradingagents.dataflows.vendors.alpaca.trading import Account, Holding
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.worker.duty import Action, WorkerContext
from tradingagents.worker.policy import action_for, refusal
from tradingagents.worker.state import WorkerState

CONFIG = {**DEFAULT_CONFIG, "worker_trim_fraction": 0.5, "worker_add_fraction": 0.25,
          "worker_position_cap_pct": 10.0, "worker_trading_enabled": True, "worker_allow_live": False}
LONG = Holding("JPM", 40, 13_263.2, 300.0, "us_equity")
SHORT = Holding("T", -216, -4_520.9, 21.0, "us_equity")


def _act(h, materiality, direction, surprise=True, equity=100_000):
    return action_for(h, materiality, direction, surprise, equity, CONFIG, "why")


@pytest.mark.unit
def test_adverse_unexpected_news_exits_when_urgent_and_trims_when_notable():
    assert _act(LONG, "high", "adverse") == Action("JPM", "exit", "sell", 40, "why")
    assert _act(LONG, "medium", "adverse") == Action("JPM", "trim", "sell", 20, "why")
    # For a short, closing is buying back.
    assert _act(SHORT, "high", "adverse") == Action("T", "exit", "buy", 216, "why")
    assert _act(SHORT, "medium", "adverse").side == "buy"


@pytest.mark.unit
def test_favorable_urgent_news_adds_up_to_the_cap():
    small = Holding("AMZN", 6, 1_488.0, 248.0, "us_equity")
    assert _act(small, "high", "favorable") == Action("AMZN", "add", "buy", 1, "why")      # 25% of 6
    # JPM is 13.3% of 100k already: past the 10% cap, so no add.
    assert _act(LONG, "high", "favorable") is None
    # A short adds by selling more.
    assert _act(SHORT, "high", "favorable") == Action("T", "add", "sell", 54, "why")


@pytest.mark.unit
@pytest.mark.parametrize("materiality, direction, surprise", [
    ("high", "adverse", False),       # expected: an alert, not an order
    ("high", "mixed", True),
    ("low", "adverse", True),
    ("medium", "favorable", True),    # good but not urgent: alert only
])
def test_expected_mixed_minor_or_merely_good_news_only_alerts(materiality, direction, surprise):
    assert _act(LONG, materiality, direction, surprise) is None


@pytest.mark.unit
def test_the_guardrails():
    a = Action("JPM", "exit", "sell", 40, "why")
    ok = dict(market_open=True, paper=True, pending=set(), config=CONFIG)
    assert refusal(a, **ok) is None
    assert "closed" in refusal(a, **{**ok, "market_open": False})
    assert "live" in refusal(a, **{**ok, "paper": False})
    assert refusal(a, **{**ok, "paper": False, "config": {**CONFIG, "worker_allow_live": True}}) is None
    assert "turned off" in refusal(a, **{**ok, "config": {**CONFIG, "worker_trading_enabled": False}})
    assert "not filled" in refusal(a, **{**ok, "pending": {"JPM"}})
    assert refusal(a, **{**ok, "pending": {"T"}}) is None     # another symbol's open order does not block it


@pytest.mark.unit
def test_there_is_no_daily_limit_on_orders():
    """A symbol can trade again the same day, and any number of symbols can, once filled."""
    a = Action("JPM", "trim", "sell", 20, "why")
    import inspect

    import tradingagents.worker.policy as policy
    assert "orders_today" not in inspect.signature(policy.refusal).parameters
    assert "worker_max_orders_per_day" not in DEFAULT_CONFIG
    assert refusal(a, market_open=True, paper=True, pending=set(), config=CONFIG) is None


@pytest.mark.unit
def test_only_equity_positions_are_watched_and_the_list_can_be_narrowed():
    call = Holding("SPY261120C00760000", 1, 1_464.0, 14.64, "us_option")
    account = Account(100_000, 90_000, True, (LONG, SHORT, call))
    ctx = WorkerContext(account, datetime.now(UTC), CONFIG, None)
    assert [h.symbol for h in ctx.watched()] == ["JPM", "T"]
    ctx = WorkerContext(account, datetime.now(UTC), {**CONFIG, "worker_symbols": "t"}, None)
    assert [h.symbol for h in ctx.watched()] == ["T"]


@pytest.mark.unit
def test_the_state_remembers_articles_and_the_days_orders(tmp_path):
    state = WorkerState.load(tmp_path / "state.json")
    state.mark_seen("JPM", ["a1", "a2"])
    state.record_order("JPM", "trim", "sell", 20, "ord-1", datetime(2026, 10, 26, 10, 5, tzinfo=UTC))
    state.save()

    again = WorkerState.load(tmp_path / "state.json")
    assert not again.is_new("JPM", "a1") and again.is_new("JPM", "a3")
    assert [o["symbol"] for o in again.orders_on("2026-10-26")] == ["JPM"]
    assert again.orders_on("2026-10-27") == []


@pytest.mark.unit
def test_a_close_cancels_the_symbols_waiting_orders_and_only_the_workers_own_orders_hold_it_back(monkeypatch, tmp_path):
    """A bracket's take-profit left after a close would later open the position the other way."""
    from tradingagents.worker import runner
    from tradingagents.worker.duty import Finding

    sent, cancelled = [], []
    monkeypatch.setattr(runner.trading, "submit_market_order", lambda s, q, side: sent.append((s, q, side)) or "ord-9")
    monkeypatch.setattr(runner.trading, "cancel_orders_for",
                        lambda s, open_now: cancelled.append(s) or sum(v == s for v in open_now.values()))
    state = WorkerState.load(tmp_path / "s.json")
    ctx = WorkerContext(Account(100_000, 0, True, (LONG,)), datetime.now(UTC), CONFIG, state)
    open_now = {"bracket-tp": "JPM", "bracket-sl": "JPM", "other": "T"}

    f = Finding("news", "JPM", "urgent", "h", "d", Action("JPM", "exit", "sell", 40, "why"))
    runner._act(f, ctx, market_open=True, pending=set(), open_now=open_now, dry_run=False)
    assert cancelled == ["JPM"] and sent == [("JPM", 40, "sell")]
    assert "cancelled 2 waiting order(s)" in f.outcome

    add = Finding("news", "T", "urgent", "h", "d", Action("T", "add", "sell", 5, "why"))
    runner._act(add, ctx, market_open=True, pending=set(), open_now=open_now, dry_run=False)
    assert cancelled == ["JPM"]          # an add leaves the waiting orders alone


@pytest.mark.unit
def test_an_add_cancels_the_positions_own_stop_first_and_nothing_else(monkeypatch, tmp_path):
    """Alpaca refuses an add while the position's stop, an order on the other side, is waiting."""
    from tradingagents.dataflows.errors import VendorNotConfiguredError
    from tradingagents.worker import runner
    from tradingagents.worker.duty import Finding

    wash = VendorNotConfiguredError('Alpaca refused the request (403) while fetching a sell order for 20 SMCI: {"code":40310000,'
                                    '"existing_order_id":"stop-1","message":"potential wash trade detected. use complex orders",'
                                    '"reject_reason":"opposite side market/stop order exists"}')
    open_now = {"stop-1": "SMCI", "someone-elses": "SMCI", "stop-2": "T"}
    cancelled, answers = [], []

    def cancel(symbol, orders):
        cancelled.append(dict(orders))
        return len(orders)

    def submit(s, q, side):
        if "stop-1" not in [k for c in cancelled for k in c]:
            raise wash                                    # the stop still stands: refused, as on 2026-11-27 and 2026-12-07
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(runner.trading, "submit_market_order", submit)
    monkeypatch.setattr(runner.trading, "cancel_orders_for", cancel)
    monkeypatch.setattr(runner.time, "sleep", lambda s: None)
    smci = Holding("SMCI", -81, -1_987.0, 25.21, "us_equity")
    state = WorkerState.load(tmp_path / "s.json")
    state.stops["SMCI"] = {"order_id": "stop-1", "side": "buy", "held": "short", "qty": 81, "stop": 26.72, "entry_price": 25.21}
    ctx = WorkerContext(Account(100_000, 0, True, (smci,)), datetime.now(UTC), CONFIG, state)

    answers[:] = [wash, "ord-1"]                          # Alpaca is a moment behind its own cancel: sent again
    f = Finding("news", "SMCI", "urgent", "h", "d", Action("SMCI", "add", "sell", 20, "why"))
    runner._act(f, ctx, market_open=True, pending=set(), open_now=open_now, dry_run=False)
    assert cancelled == [{"stop-1": "SMCI"}]              # its own stop, not the other order for the name, not T's
    assert f.outcome == "sent, order ord-1; the position's stop was cancelled first and is left again for the larger position"
    assert state.orders[-1]["kind"] == "add" and state.orders[-1]["qty"] == 20

    answers[:] = [VendorNotConfiguredError("Alpaca refused the request (403): forbidden")]
    f = Finding("news", "SMCI", "urgent", "h", "d", Action("SMCI", "add", "sell", 20, "why"))
    runner._act(f, ctx, market_open=True, pending=set(), open_now=open_now, dry_run=False)
    assert f.outcome.startswith("failed:") and f.outcome.endswith("the position's stop was cancelled for it and is left again on this pass")

    dry = Finding("news", "SMCI", "urgent", "h", "d", Action("SMCI", "add", "sell", 20, "why"))
    runner._act(dry, ctx, market_open=True, pending=set(), open_now=open_now, dry_run=True)
    assert dry.outcome == "dry run: not sent; would first cancel the position's stop" and len(cancelled) == 2

    # A stop that is no longer waiting at Alpaca is not there to cancel: the add simply goes.
    cancelled.append({"stop-1": "SMCI"}); answers[:] = ["ord-2"]
    f = Finding("news", "SMCI", "urgent", "h", "d", Action("SMCI", "add", "sell", 20, "why"))
    runner._act(f, ctx, market_open=True, pending=set(), open_now={"stop-2": "T"}, dry_run=False)
    assert f.outcome == "sent, order ord-2" and len(cancelled) == 3


@pytest.mark.unit
def test_a_close_refused_for_shares_a_cancelled_stop_still_holds_is_sent_again(monkeypatch, tmp_path):
    """Alpaca frees a cancelled stop's shares a moment after it reports the cancel."""
    from tradingagents.dataflows.errors import VendorNotConfiguredError
    from tradingagents.worker import runner
    from tradingagents.worker.duty import Finding

    held = VendorNotConfiguredError('Alpaca refused the request (403) while fetching a sell order for 40 JPM: '
                                    '{"code":40310000,"message":"insufficient qty available for order"}')
    answers = [held, held, "ord-9"]

    def submit(s, q, side):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(runner.trading, "submit_market_order", submit)
    monkeypatch.setattr(runner.trading, "cancel_orders_for", lambda s, open_now: sum(v == s for v in open_now.values()))
    monkeypatch.setattr(runner.time, "sleep", lambda s: None)
    state = WorkerState.load(tmp_path / "s.json")
    ctx = WorkerContext(Account(100_000, 0, True, (LONG,)), datetime.now(UTC), CONFIG, state)

    f = Finding("market", "JPM", "urgent", "h", "d", Action("JPM", "exit", "sell", 40, "why"))
    runner._act(f, ctx, market_open=True, pending=set(), open_now={"stop": "JPM"}, dry_run=False)
    assert f.outcome.startswith("sent, order ord-9") and not answers

    # With nothing cancelled there is nothing to wait for; any other refusal is not tried again.
    for open_now, error in (({}, held), ({"stop": "JPM"}, VendorNotConfiguredError("Alpaca refused the request (403): forbidden"))):
        answers[:] = [error, "ord-10"]
        f = Finding("market", "JPM", "urgent", "h", "d", Action("JPM", "exit", "sell", 40, "why"))
        runner._act(f, ctx, market_open=True, pending=set(), open_now=open_now, dry_run=False)
        assert f.outcome.startswith("failed:") and answers == ["ord-10"]


@pytest.mark.unit
def test_the_forever_loop_sleeps_through_the_close_and_survives_errors(monkeypatch):
    """Closed: nap half a minute at a time so the sweep's pool stays full. An error: log it, wait a minute, carry on."""
    from datetime import timedelta

    from tradingagents.dataflows.vendors.alpaca.trading import Clock
    from tradingagents.worker import runner

    now = datetime(2026, 10, 25, 20, 0, tzinfo=UTC)
    clocks = iter([Clock(False, now, now + timedelta(hours=17, minutes=30), now), RuntimeError("down")])

    def clock():
        c = next(clocks)
        if isinstance(c, Exception):
            raise c
        return c

    slept = []

    class Stop(Exception):
        pass

    def sleep(seconds):
        slept.append(seconds)
        if len(slept) == 2:
            raise Stop

    monkeypatch.setattr(runner.trading, "get_clock", clock)
    monkeypatch.setattr(runner.time, "sleep", sleep)
    monkeypatch.setattr(runner.futures, "watch", lambda config: None)
    with pytest.raises(Stop):
        runner.run_forever(CONFIG, None, [], 5)
    assert slept == [30, 60]           # a half-minute nap (the sweep's pool is looked in on), then the retry wait


def _decision(results_dir, ticker, date, **state):
    folder = results_dir / "backtest" / "run" / ticker / "TradingAgentsStrategy_logs"
    folder.mkdir(parents=True, exist_ok=True)
    import json as _json
    (folder / f"full_states_log_{date}.json").write_text(_json.dumps({"company_of_interest": ticker, **state}))


@pytest.mark.unit
def test_the_stop_guard_closes_a_position_through_its_stop_and_leaves_the_rest(tmp_path):
    from tradingagents.worker.stops import StopDuty, breached, standing_stop

    _decision(tmp_path, "JPM", "2026-11-04", final_rating="Overweight",
              risk_assessment="**Maximum Position**: 5\n\n**Stop Loss**: 341.64\n", final_trade_decision="**Price Target**: 385\n")
    _decision(tmp_path, "T", "2026-11-04", final_rating="Underweight",
              risk_assessment="**Maximum Position**: 2\n\n**Stop Loss**: 88.09\n", final_trade_decision="**Price Target**: 75\n")
    cfg = {**CONFIG, "results_dir": str(tmp_path), "default_stop_pct": 2.0}
    jpm_fine = Holding("JPM", 10, 3_500.0, 352.11, "us_equity")          # 350, above the 341.64 stop
    jpm_hit = Holding("JPM", 10, 3_400.0, 352.11, "us_equity")           # 340, through it
    t_hit = Holding("T", -100, -8_900.0, 83.25, "us_equity")             # short at 83.25, price 89 > 88.09
    orphan = Holding("ZZZ", 50, 4_800.0, 100.0, "us_equity")             # no decision: 2% from entry is 98; price 96
    ctx = WorkerContext(Account(100_000, 0, True, (jpm_fine, jpm_hit, t_hit, orphan)), datetime.now(UTC), cfg, None)

    from tradingagents.web import data
    decisions = data.find_decisions(tmp_path)
    assert standing_stop(jpm_fine, decisions, 2.0) == (341.64, "Risk Manager")
    assert standing_stop(orphan, decisions, 2.0) == (98.0, "default 2%")
    assert not breached(jpm_fine, 341.64) and breached(jpm_hit, 341.64) and breached(t_hit, 88.09)

    findings = StopDuty().run(ctx)
    assert [(f.symbol, f.action.kind, f.action.side, f.action.qty) for f in findings] == [
        ("JPM", "exit", "sell", 10), ("T", "exit", "buy", 100), ("ZZZ", "exit", "sell", 50)]
    assert all(f.severity == "urgent" for f in findings)
    assert "through the stop 341.64 (Risk Manager)" in findings[0].detail
    assert all(f.action.at_stop for f in findings) and StopDuty.from_the_open      # not held for the trading window
    from tradingagents.worker.stops import TargetDuty
    assert not getattr(TargetDuty, "from_the_open", False)                          # a target is the desk's choice: it waits


@pytest.mark.unit
def test_a_stop_past_the_limit_is_held_at_it_and_the_opening_scan_says_so(tmp_path):
    from tradingagents.dataflows.config import run_config
    from tradingagents.sizing import Call, capped_stop, stop_for
    from tradingagents.web import data
    from tradingagents.worker.stops import StopDuty, StopScanDuty, desk_stop, standing_stop

    _decision(tmp_path, "RDDT", "2026-12-04", final_rating="Underweight",
              risk_assessment="**Maximum Position**: 2\n\n**Stop Loss**: 131.85\n", final_trade_decision="**Price Target**: 85.4\n")
    _decision(tmp_path, "REGN", "2026-12-04", final_rating="Overweight",
              risk_assessment="**Maximum Position**: 5\n\n**Stop Loss**: 904.6\n", final_trade_decision="**Price Target**: 1152\n")
    _decision(tmp_path, "T", "2026-12-04", final_rating="Underweight",
              risk_assessment="**Maximum Position**: 2\n\n**Stop Loss**: 24.2\n", final_trade_decision="**Price Target**: 21.5\n")
    cfg = {**CONFIG, "results_dir": str(tmp_path), "default_stop_pct": 2.0}
    rddt = Holding("RDDT", -20, -1_940.0, 94.09, "us_equity")            # short from 94.09: the desk's 131.85 is 40.1% off
    regn = Holding("REGN", 4, 4_075.36, 994.05, "us_equity")             # long from 994.05: the desk's 904.60 is 9.0% off
    t = Holding("T", -146, -3_343.4, 23.22, "us_equity")                 # short from 23.22: 24.20 is 4.2% off, within the limit
    orphan = Holding("ZZZ", 50, 5_000.0, 100.0, "us_equity")             # no decision: the 2% default
    decisions = data.find_decisions(tmp_path)

    # The rule itself: a wider stop is held at 6% from the entry on the losing side, a nearer one is the desk's.
    assert capped_stop(-1, 94.09, 131.85, "Risk Manager", 6.0) == (99.74, "6% limit (Risk Manager gave 131.85)")
    assert capped_stop(1, 994.05, 904.6, "Risk Manager", 6.0) == (934.41, "6% limit (Risk Manager gave 904.60)")
    assert capped_stop(-1, 23.22, 24.2, "Risk Manager", 6.0) == (24.2, "Risk Manager")
    assert capped_stop(-1, 94.09, 131.85, "Risk Manager", 0) == (131.85, "Risk Manager")          # 0 sets no limit
    # A call not yet opened is held to the limit from the close it is sized on.
    assert stop_for(Call("RDDT", "Underweight", None, stop=131.85, stop_from="Trader"), 97.0, 2.0) == (102.82, "6% limit (Trader gave 131.85)")

    assert desk_stop(rddt, decisions, 2.0) == (131.85, "Risk Manager")
    assert standing_stop(rddt, decisions, 2.0) == (99.74, "6% limit (Risk Manager gave 131.85)")
    assert standing_stop(t, decisions, 2.0) == (24.2, "Risk Manager") and standing_stop(orphan, decisions, 2.0) == (98.0, "default 2%")

    state = WorkerState(tmp_path / "state.json")
    now = datetime(2026, 12, 7, 14, 30, tzinfo=UTC)                       # 09:30 in New York
    ctx = WorkerContext(Account(100_000, 0, True, (t, regn, rddt, orphan)), now, cfg, state)
    findings = StopScanDuty().run(ctx)
    assert [(f.symbol, f.severity, f.action) for f in findings] == [("RDDT", "notable", None), ("REGN", "notable", None)]   # furthest first
    assert ("opening scan, the desk's stop 131.85 (Risk Manager) is 40.1% from the entry 94.09; "
            "the stop is now 99.74, the 6% limit") in findings[0].headline
    assert findings[0].detail.startswith("The most the position can lose to its stop falls from 755 to 113 on 20 shares.")
    assert "The stop order at the broker is moved to 99.74." in findings[0].detail
    assert StopScanDuty.from_the_open and state.day("2026-12-07")["stop_scan"]
    assert StopScanDuty().run(ctx) == []                                  # said once, not on every pass

    # The stop guard acts on the limit: at 100.50 the short is through 99.74, though far from the desk's 131.85.
    through = Holding("RDDT", -20, -2_010.0, 94.09, "us_equity")
    [hit] = StopDuty().run(WorkerContext(Account(100_000, 0, True, (through,)), now, cfg, state))
    assert (hit.symbol, hit.action.kind, hit.action.side) == ("RDDT", "exit", "buy") and "6% limit" in hit.headline
    [said] = StopScanDuty().run(WorkerContext(Account(100_000, 0, True, (through,)), now, cfg, WorkerState(tmp_path / "b.json")))
    assert "The price 100.50 is already through 99.74: the stop guard closes the position." in said.detail

    # A stop the desk moves during the day is said when it moves; the next morning starts again.
    _decision(tmp_path, "RDDT", "2026-12-07", final_rating="Underweight",
              risk_assessment="**Maximum Position**: 2\n\n**Stop Loss**: 120\n", final_trade_decision="**Price Target**: 85.4\n")
    assert [f.symbol for f in StopScanDuty().run(ctx)] == ["RDDT"]
    later = WorkerContext(ctx.account, datetime(2026, 12, 8, 14, 30, tzinfo=UTC), cfg, state)
    assert [f.symbol for f in StopScanDuty().run(later)] == ["RDDT", "REGN"]

    quiet = WorkerContext(Account(100_000, 0, True, (t, orphan)), now, cfg, WorkerState(tmp_path / "other.json"))
    [none] = StopScanDuty().run(quiet)
    assert (none.severity, none.headline) == ("info", "opening scan: no stop is more than 6% from its entry")   # the scan ran, and says so
    assert StopScanDuty().run(quiet) == []
    with run_config({**cfg, "max_stop_pct": 0}):
        assert StopScanDuty().run(WorkerContext(ctx.account, now, cfg, WorkerState(tmp_path / "off.json"))) == []
        assert standing_stop(rddt, decisions, 2.0) == (131.85, "Risk Manager")


@pytest.mark.unit
def test_the_review_is_told_what_the_watchers_code_cannot_be_taught(monkeypatch):
    from tradingagents.reports import daily

    monkeypatch.setattr(daily, "_facts_text", lambda facts: "the day")
    prompt = daily._prompt({}, "")
    assert "are code, not a model: they read no lessons" in prompt and "addressed to the Desk" in prompt
    assert "No stop stands more than 6% from a position's entry" in prompt and "the order at the broker is moved to it" in prompt
    assert "marked 'opening scan'" in prompt and "the scan ran all the same" in prompt
    assert "No agent looks at the book before the open" in prompt


@pytest.mark.unit
def test_the_watcher_judges_news_against_the_desks_case(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    from tradingagents.worker import news

    _decision(tmp_path, "JPM", "2026-11-04", final_rating="Overweight",
              risk_assessment="**Stop Loss**: 341.64\n",
              final_trade_decision="**Rating**: Overweight\n\n**Executive Summary**: Buy the dip.\n\n"
                                   "**Investment Thesis**: Net interest income grows; the known risk is the Basel capital rule.\n\n"
                                   "**Price Target**: 385\n\n**Time Horizon**: 1-3 months",
              news_report="## JPM News\n\n### Basel III endgame rule lands (Reuters)")
    cfg = {**CONFIG, "results_dir": str(tmp_path), "worker_news_lookback_hours": 18,
           "feedback_db_url": "sqlite:///" + str(tmp_path / "feedback.db")}
    article = {"id": "a1", "headline": "JPMorgan CFO resigns abruptly", "summary": "", "source": "WSJ",
               "created_at": datetime(2026, 11, 6, 15, 0, tzinfo=UTC), "url": "u"}
    monkeypatch.setattr(news, "articles_since", lambda s, since, limit=20: [article])
    monkeypatch.setattr(news, "_name", lambda s: "JPMorgan Chase")
    captured = {}
    structured = MagicMock()
    structured.invoke.side_effect = lambda prompt: captured.__setitem__("prompt", prompt) or news.NewsAssessment(
        materiality="high", direction="adverse", accounted_for=False, summary="CFO out.", rationale="Not in the thesis.",
        confidence="80%", evidence=["CFO resigned 2026-11-06", "thesis names only the Basel rule"])
    llm = MagicMock(); llm.with_structured_output.return_value = structured
    state = WorkerState.load(tmp_path / "state.json")
    ctx = WorkerContext(Account(100_000, 0, True, (LONG,)), datetime(2026, 11, 6, 15, 5, tzinfo=UTC), cfg, state, llm)

    (finding,) = news.WatcherDuty().run(ctx)
    prompt = captured["prompt"]
    assert "The desk's case, decided on 2026-11-04 (Overweight, target 385.00, stop 341.64, 1-3 months)" in prompt
    assert "the known risk is the Basel capital rule" in prompt and "Basel III endgame rule lands" in prompt
    assert "CFO resigns" in prompt
    assert finding.severity == "urgent" and finding.action.kind == "exit" and finding.action.qty == 40
    assert "not accounted for" in finding.headline
    assert "**Confidence**: 0.8" in finding.detail and "CFO resigned 2026-11-06" in finding.detail

    structured.invoke.side_effect = lambda prompt: news.NewsAssessment(
        materiality="high", direction="adverse", accounted_for=True, summary="Basel rule.", rationale="Known.")
    state.last_check.clear(); state.seen.clear()
    (finding,) = news.WatcherDuty().run(ctx)
    assert finding.action is None and finding.severity == "notable" and "(accounted for)" in finding.headline

    # Both judgements are kept as typed verdicts, with what the desk did and what it was asked about.
    from tradingagents.feedback import FeedbackStore
    first, second = FeedbackStore(cfg).desk_verdicts(kind="news", ticker="JPM")
    assert (first["agent"], first["call"], first["confidence"], first["action"]) == ("Watcher", "high adverse", 0.8, "exit 40")
    assert first["evidence"] == ["CFO resigned 2026-11-06", "thesis names only the Basel rule"] and first["thesis"] == "Not in the thesis."
    assert first["fields"]["accounted_for"] is False and first["context"]["articles"][0]["headline"].startswith("JPMorgan CFO")
    assert first["day"] == "2026-11-06" and first["ok"] and first["latency_s"] is not None
    assert (second["action"], second["confidence"], second["fields"]["accounted_for"]) == ("none", None, True)

    # An answer that does not meet the contract is kept too, as a failed verdict.
    structured.invoke.side_effect = ValueError("not the schema")
    state.last_check.clear()
    state.seen.clear()
    news.WatcherDuty().run(ctx)
    failed = FeedbackStore(cfg).desk_verdicts(kind="news")[-1]
    assert not failed["ok"] and "not the schema" in failed["error"] and failed["call"] is None


@pytest.mark.unit
def test_a_decision_for_the_other_side_does_not_speak_for_the_position(tmp_path):
    """The review closes a long now rated Underweight; until it has, the short's stop above the price is not the long's."""
    from tradingagents.web import data
    from tradingagents.worker.stops import StopDuty, TargetDuty, standing_stop, standing_target

    _decision(tmp_path, "CPAY", "2026-11-12", final_rating="Underweight",
              risk_assessment="**Maximum Position**: 2\n\n**Stop Loss**: 483.50\n", final_trade_decision="**Price Target**: 405\n")
    _decision(tmp_path, "GD", "2026-11-12", final_rating="Overweight",
              risk_assessment="**Maximum Position**: 2\n\n**Stop Loss**: 337.00\n", final_trade_decision="**Price Target**: 395\n")
    cfg = {**CONFIG, "results_dir": str(tmp_path), "default_stop_pct": 2.0}
    long_cpay = Holding("CPAY", 9, 9 * 459.37, 459.74, "us_equity")       # long, the desk now says short
    short_gd = Holding("GD", -11, -11 * 364.94, 364.65, "us_equity")      # short, the desk now says long
    decisions = data.find_decisions(tmp_path)

    assert standing_stop(long_cpay, decisions, 2.0) == (pytest.approx(450.55, abs=0.01), "default 2%")
    assert standing_stop(short_gd, decisions, 2.0) == (pytest.approx(371.94, abs=0.01), "default 2%")
    assert standing_target(long_cpay, decisions) is None and standing_target(short_gd, decisions) is None

    ctx = WorkerContext(Account(100_000, 0, True, (long_cpay, short_gd)), datetime.now(UTC), cfg, None)
    assert StopDuty().run(ctx) == [] and TargetDuty().run(ctx) == []

    # The default still guards it: 2% against the long from its entry closes it.
    fallen = Holding("CPAY", 9, 9 * 449.0, 459.74, "us_equity")
    ctx = WorkerContext(Account(100_000, 0, True, (fallen,)), datetime.now(UTC), cfg, None)
    assert [(f.symbol, f.action.side, f.action.qty) for f in StopDuty().run(ctx)] == [("CPAY", "sell", 9)]


@pytest.mark.unit
def test_an_exit_never_sells_or_covers_more_than_is_held_now(monkeypatch, tmp_path):
    """The pass's picture of the account is minutes old when its orders go out: an exit for a position
    the review has already closed would open it the other way round."""
    from tradingagents.worker import runner
    from tradingagents.worker.duty import Finding

    sent = []
    monkeypatch.setattr(runner.trading, "submit_market_order", lambda s, q, side: sent.append((s, q, side)) or "ord-1")
    monkeypatch.setattr(runner.trading, "cancel_orders_for", lambda s, open_now: 0)
    state = WorkerState.load(tmp_path / "s.json")
    ctx = WorkerContext(Account(100_000, 0, True, (LONG, SHORT)), datetime.now(UTC), CONFIG, state)

    def act(action, live):
        f = Finding("stops", action.symbol, "urgent", "h", "d", action)
        runner._act(f, ctx, market_open=True, pending=set(), open_now={}, dry_run=False, live=live)
        return f

    gone = act(Action("JPM", "exit", "sell", 40, "stop"), {"T": -216})                  # already closed
    assert sent == [] and gone.outcome == "not sent: JPM is no longer held long"
    flipped = act(Action("JPM", "exit", "sell", 40, "stop"), {"JPM": -40})              # held the other way now
    assert sent == [] and "no longer held long" in flipped.outcome
    covered = act(Action("T", "exit", "buy", 216, "stop"), {})
    assert sent == [] and covered.outcome == "not sent: T is no longer held short"

    live = {"JPM": 15}
    part = act(Action("JPM", "exit", "sell", 40, "stop"), live)                         # trimmed since the pass began
    assert sent == [("JPM", 15, "sell")] and part.action.qty == 15 and live["JPM"] == 0
    again = act(Action("JPM", "exit", "sell", 40, "target"), live)                      # a second exit in the same batch
    assert sent == [("JPM", 15, "sell")] and "no longer held" in again.outcome

    act(Action("AMZN", "replace", "sell", 5, "bench"), {})                              # an opening order is not capped
    assert sent[-1] == ("AMZN", 5, "sell")


@pytest.mark.unit
def test_each_dutys_orders_go_out_before_the_next_duty_runs(monkeypatch, tmp_path):
    """A stop found in the first second does not wait for the news duty's ten minutes with the model."""
    from tradingagents.worker import runner
    from tradingagents.worker.duty import Finding

    events = []
    holdings = [LONG]
    monkeypatch.setattr(runner.trading, "get_account", lambda *a, **k: Account(100_000, 0, True, tuple(holdings)))
    monkeypatch.setattr(runner.trading, "get_clock", lambda: type("C", (), {"is_open": True})())
    monkeypatch.setattr(runner.trading, "open_orders", lambda *a, **k: {})
    monkeypatch.setattr(runner.trading, "cancel_orders_for", lambda s, open_now: 0)
    monkeypatch.setattr(runner, "write_snapshot", lambda *a, **k: None)
    monkeypatch.setattr(runner, "send_email", lambda *a, **k: True)

    def submit(symbol, qty, side):
        events.append(f"order {side} {qty} {symbol}")
        holdings.clear()                     # it fills at once: the position is gone
        return "ord-1"
    monkeypatch.setattr(runner.trading, "submit_market_order", submit)

    class Stops:
        name = "stops"
        def run(self, context):
            events.append("stops ran")
            return [Finding("stops", "JPM", "urgent", "h", "d", Action("JPM", "exit", "sell", 40, "stop"))]

    class News:
        name = "news"
        def run(self, context):              # slow, and still looking at the pass's first picture of the account
            events.append("news ran")
            return [Finding("news", "JPM", "urgent", "h", "d", Action("JPM", "exit", "sell", 40, "adverse news"))]

    cfg = {**CONFIG, "results_dir": str(tmp_path), "worker_state_path": str(tmp_path / "s.json"), "mirror_enabled": False,
           "worker_broker_stops": False}
    findings = runner.run_pass(cfg, None, [Stops(), News()])
    assert events == ["stops ran", "order sell 40 JPM", "news ran"]
    assert findings[0].outcome.startswith("sent") and findings[1].outcome == "not sent: JPM is no longer held long"
    assert len(WorkerState.load(tmp_path / "s.json").orders) == 1


@pytest.mark.unit
def test_no_order_of_the_desks_choosing_goes_out_before_the_trading_window_but_its_stops_do(monkeypatch, tmp_path):
    from zoneinfo import ZoneInfo

    from tradingagents.worker import runner
    from tradingagents.worker.policy import too_early

    et = ZoneInfo("America/New_York")
    cfg = {**CONFIG, "worker_trade_from": "10:30"}
    at = lambda h, m: datetime(2026, 11, 16, h, m, tzinfo=et)       # noqa: E731
    exit_ = Action("JPM", "exit", "sell", 40, "review: no longer long")
    stop = Action("JPM", "exit", "sell", 40, "price 293.00 is through the stop 294.00", at_stop=True)
    ok = dict(market_open=True, paper=True, pending=set())

    assert too_early(cfg, at(9, 30)) == "no trades before 10:30 ET (worker_trade_from)"
    assert too_early(cfg, at(10, 29)) and too_early(cfg, at(10, 30)) is None and too_early(cfg, at(15, 59)) is None
    assert too_early(cfg, datetime(2026, 11, 16, 15, 0, tzinfo=UTC)) is not None          # 10:00 ET, whatever the clock's zone
    assert too_early({**cfg, "worker_trade_from": ""}, at(9, 30)) is None
    assert "no trades before 10:30" in refusal(exit_, **ok, config=cfg, now=at(9, 45))
    assert refusal(exit_, **ok, config=cfg, now=at(10, 30)) is None
    # A stop is not held for the clock; every other guardrail still stands for it.
    assert refusal(stop, **ok, config=cfg, now=at(9, 31)) is None
    assert refusal(stop, market_open=False, paper=True, pending=set(), config=cfg, now=at(9, 31)) == "the market is closed"
    assert "has not filled yet" in refusal(stop, market_open=True, paper=True, pending={"JPM"}, config=cfg, now=at(9, 31))
    assert DEFAULT_CONFIG["worker_trade_from"] == "10:30"

    # Until the window opens the day's loop runs the stop guard alone and places no book; then the book, once, and every duty.
    from tradingagents.worker.stops import StopDuty

    class Chooses:
        name = "chooses"

    duties = [StopDuty(), Chooses()]
    calls, clock = [], iter([True, True, False])
    early = iter(["no trades before 10:30 ET", None, None])
    monkeypatch.setattr(runner, "too_early", lambda config, now=None: next(early))
    monkeypatch.setattr(runner, "place_book", lambda config, dry_run=False: calls.append("book") or [])
    monkeypatch.setattr(runner, "run_pass", lambda config, llm, duties, dry_run=False: calls.append([d.name for d in duties]) or [])
    monkeypatch.setattr(runner.trading, "get_clock", lambda: type("C", (), {"is_open": next(clock)})())
    monkeypatch.setattr(runner.time, "sleep", lambda s: None)
    monkeypatch.setattr(runner, "send_email", lambda *a, **k: True)
    monkeypatch.setattr(runner, "summarize_day", lambda *a, **k: "")
    monkeypatch.setattr(runner, "run_reports", lambda *a, **k: None)
    runner.run_day({**cfg, "results_dir": str(tmp_path), "worker_state_path": str(tmp_path / "s.json")}, None, duties, 5)
    assert calls == [["stops"], "book", ["stops", "chooses"], ["stops", "chooses"]]


@pytest.mark.unit
def test_the_desks_stop_stands_for_a_position_entered_beyond_it(tmp_path):
    """Short FDX entered at 322.10 with the desk's stop at 318: the stop is the desk's, not 2% from the entry."""
    from tradingagents.web import data
    from tradingagents.worker.stops import StopDuty, standing_stop

    _decision(tmp_path, "FDX", "2026-11-13", final_rating="Underweight",
              risk_assessment="**Maximum Position**: 3\n\n**Stop Loss**: 318.0\n", final_trade_decision="**Price Target**: 288\n")
    cfg = {**CONFIG, "results_dir": str(tmp_path), "default_stop_pct": 2.0}
    above = Holding("FDX", -3, -3 * 320.0, 322.10, "us_equity")
    below = Holding("FDX", -3, -3 * 316.0, 322.10, "us_equity")
    assert standing_stop(above, data.find_decisions(tmp_path), 2.0) == (318.0, "Risk Manager")

    (finding,) = StopDuty().run(WorkerContext(Account(100_000, 0, True, (above,)), datetime.now(UTC), cfg, None))
    assert "stop hit at 318.00 (Risk Manager)" in finding.headline and finding.action.side == "buy"
    assert StopDuty().run(WorkerContext(Account(100_000, 0, True, (below,)), datetime.now(UTC), cfg, None)) == []


@pytest.mark.unit
def test_a_call_sized_on_the_close_is_judged_again_at_the_live_price():
    from tradingagents.worker.policy import stale_levels

    assert stale_levels("long", 237.14, 247.5, 296.56, 5) == "the price 237.14 is already through its stop 247.50"
    assert stale_levels("short", 325.29, 322.63, 250.77, 5) == "the price 325.29 is already through its stop 322.63"
    assert "only +1.7% is left to its target" in stale_levels("long", 29.5, 25.0, 30.0, 5)
    assert stale_levels("long", 269.0, 247.5, 296.56, 5) is None and stale_levels("short", 303.0, 318.0, 270.0, 5) is None
    assert stale_levels("long", None, 95.0, 120.0, 5) == "no live price"
    assert stale_levels("long", 100.0, None, 120.0, 5) is None                         # no stop given: the default applies
    # A stop within reach of ordinary noise, and a move that has largely happened already.
    assert "only 0.9% from the price 95.37" in stale_levels("long", 95.37, 94.5, 125.0, 5, min_stop_pct=2)
    assert "only 1.6% from the price 374.62" not in (stale_levels("short", 374.62, 383.0, 320.0, 5, min_stop_pct=2) or "")
    assert stale_levels("short", 374.62, 383.0, 320.0, 5, min_stop_pct=2) is None      # 2.2% away
    assert "already run +6.0% its way" in stale_levels("long", 106.0, 95.0, 130.0, 5, close=100.0, max_run_pct=5)
    assert stale_levels("short", 94.0, 107.0, 70.0, 5, close=100.0, max_run_pct=5) is not None   # a short that has dropped 6%
    assert stale_levels("long", 97.0, 90.0, 130.0, 5, close=100.0, max_run_pct=5) is None        # against it: the stop's business


@pytest.mark.unit
def test_a_book_position_the_pass_has_not_seen_yet_is_not_replaced(tmp_path, monkeypatch):
    """2026-11-12, 09:30: PSX was opened as the pass began, so the pass's account did not show it; by the
    time the replacement duty ran the order had filled and was not waiting either. TRV "replaced" it
    while it stood. The duty reads the broker itself, and the broker shows PSX held."""
    from tradingagents.worker import replace

    state = WorkerState.load(tmp_path / "state.json")
    state.book = {"PSX": {"placed_on": "2026-11-12", "side": "short", "value": 2335.0}}
    monkeypatch.setattr(replace.trading, "open_orders", lambda: {})
    monkeypatch.setattr(replace.trading, "get_account",
                        lambda: Account(100_000, 0, True, (Holding("PSX", -9, -2335.0, 259.49, "us_equity"),)))
    monkeypatch.setattr(replace, "latest_bench", lambda *a: pytest.fail("nothing left the book"))
    stale = WorkerContext(Account(100_000, 0, True, ()), datetime(2026, 11, 12, 14, 30, tzinfo=UTC),
                          {**CONFIG, "results_dir": str(tmp_path)}, state)

    assert replace.ReplacementDuty().run(stale) == [] and "PSX" in state.book

    # Still on its way to the exchange: waiting, not gone.
    monkeypatch.setattr(replace.trading, "open_orders", lambda: {"ord-1": "PSX"})
    monkeypatch.setattr(replace.trading, "get_account", lambda: Account(100_000, 0, True, ()))
    assert replace.ReplacementDuty().run(stale) == [] and "PSX" in state.book


@pytest.mark.unit
def test_the_days_record_keeps_every_build_that_ran_in_the_session(tmp_path, monkeypatch):
    from tradingagents.worker import runner

    cfg = {**CONFIG, "results_dir": str(tmp_path), "worker_state_path": str(tmp_path / "state.json")}
    monkeypatch.setattr(runner, "too_early", lambda config, now=None: None)
    monkeypatch.setattr(runner, "place_book", lambda *a, **k: [])
    monkeypatch.setattr(runner, "run_pass", lambda *a, **k: [])
    monkeypatch.setattr(runner.trading, "get_clock", lambda: type("C", (), {"is_open": False})())
    monkeypatch.setattr(runner, "send_email", lambda *a, **k: True)
    monkeypatch.setattr(runner, "summarize_day", lambda *a, **k: "")
    monkeypatch.setattr(runner, "run_reports", lambda *a, **k: None)

    for running in ("1.2026.11.11.19 (d668d94)", "1.2026.11.11.19 (d668d94)", "1.2026.11.13.12 (4fc228e)"):
        monkeypatch.setattr(runner.build, "describe", lambda running=running: running)
        runner.run_day(cfg, None, [], 5)
    (record,) = [d["build"] for d in WorkerState.load(cfg["worker_state_path"]).days.values()]
    assert record.startswith("1.2026.11.11.19 (d668d94); then 1.2026.11.13.12 (4fc228e) from ") and record.count("then") == 1


@pytest.mark.unit
def test_a_stock_now_under_the_minimum_price_is_not_opened_or_added_to():
    from tradingagents.worker.policy import stale_levels

    # Sized on a 5.40 close, 4.80 at the open: not opened, long or short.
    assert stale_levels("long", 4.80, 4.50, 6.50, 5, min_price=5) == "the price 4.80 is under the 5.00 minimum"
    assert stale_levels("short", 4.80, 5.20, 3.50, 5, min_price=5) == "the price 4.80 is under the 5.00 minimum"
    assert stale_levels("long", 5.40, 5.00, 6.50, 5, min_price=5) is None
    assert stale_levels("long", 4.80, 4.50, 6.50, 5) is None                          # no minimum set
    # A held name that has fallen under it is not added to on good news.
    cheap = Holding("PNY", 400, 1_800.0, 6.0, "us_equity")                            # 4.50 a share now
    assert CONFIG["min_price"] == 5.0 and action_for(cheap, "high", "favorable", True, 100_000, CONFIG, "why") is None
    assert action_for(cheap, "high", "favorable", True, 100_000, {**CONFIG, "min_price": 0}, "why") == Action("PNY", "add", "buy", 100, "why")
    # It can still be sold: the rule opens nothing, it does not trap a position.
    assert action_for(cheap, "high", "adverse", True, 100_000, CONFIG, "why").kind == "exit"


def _near_the_close(tmp_path, holdings, minutes_left, **config):
    from datetime import timedelta

    now = datetime(2026, 12, 10, 20, 30, tzinfo=UTC)
    cfg = {**CONFIG, "results_dir": str(tmp_path), "worker_state_path": str(tmp_path / "state.json"), **config}
    return WorkerContext(Account(100_000, 0, True, tuple(holdings)), now, cfg, WorkerState.load(cfg["worker_state_path"]),
                         closes=now + timedelta(minutes=minutes_left))


@pytest.mark.unit
def test_the_gains_are_banked_before_the_close_and_not_before(tmp_path):
    """2026-12-10: 25 shorts stood 1,230 up at 15:18 with nothing to guard the gain overnight."""
    from tradingagents.worker.bank import BankDuty

    fslr = Holding("FSLR", -21, -21 * 142.39, 153.56, "us_equity")         # short, +7.3%
    j = Holding("J", -35, -35 * 150.30, 150.47, "us_equity")               # short, +0.1%: keeps its stop and its night
    mpc = Holding("MPC", -17, -17 * 358.71, 356.06, "us_equity")           # short, losing
    gd = Holding("GD", 16, 16 * 380.0, 364.87, "us_equity")                # long, +4.1%
    held = (fslr, j, mpc, gd)

    assert BankDuty().run(_near_the_close(tmp_path, held, 90)) == []       # the afternoon is not the close
    findings = BankDuty().run(_near_the_close(tmp_path, held, 25))
    assert [(f.symbol, f.action.kind, f.action.side, f.action.qty) for f in findings] == [
        ("FSLR", "exit", "buy", 21), ("GD", "exit", "sell", 16)]
    assert all(not f.action.refill and not f.action.at_stop for f in findings)
    assert findings[0].headline == "short FSLR: +7.3% banked before the close"
    assert "over the 2% line with 25 minutes left; 235 taken" in findings[0].detail
    assert BankDuty().run(_near_the_close(tmp_path, held, 25, bank_gain_pct=0)) == []
    assert BankDuty().run(_near_the_close(tmp_path, held, 25, bank_before_close_minutes=0)) == []
    assert BankDuty().run(_near_the_close(tmp_path, held, -1)) == []       # the close has passed


@pytest.mark.unit
def test_a_banked_position_leaves_the_book_so_the_bench_does_not_refill_it(tmp_path, monkeypatch):
    from tradingagents.worker import runner
    from tradingagents.worker.duty import Finding

    fslr = Holding("FSLR", -21, -21 * 142.39, 153.56, "us_equity")
    ctx = _near_the_close(tmp_path, (fslr,), 25)
    ctx.state.book = {"FSLR": {"placed_on": "2026-12-08", "side": "short", "value": 3224.0},
                      "J": {"placed_on": "2026-12-08", "side": "short", "value": 5266.0}}
    monkeypatch.setattr(runner.trading, "cancel_orders_for", lambda symbol, open_now: 0)
    monkeypatch.setattr(runner.trading, "submit_market_order", lambda symbol, qty, side: "order-1")
    f = Finding("bank", "FSLR", "notable", "banked", "why", Action("FSLR", "exit", "buy", 21, "why", refill=False))

    runner._act(f, ctx, True, set(), {}, False, {"FSLR": -21})
    assert f.outcome == "sent, order order-1" and list(ctx.state.book) == ["J"]


@pytest.mark.unit
def test_nothing_new_is_opened_once_the_gains_are_being_banked(tmp_path, monkeypatch):
    """The user's rule, 2026-12-10: no new position after the profits are closed."""
    from unittest.mock import MagicMock

    from tradingagents.worker import replace

    ctx = _near_the_close(tmp_path, (), 20)
    ctx.llm = MagicMock()
    ctx.state.book = {"ADI": {"placed_on": "2026-12-08", "side": "long", "value": 4643.0}}     # stopped out at 15:38
    monkeypatch.setattr(replace.trading, "open_orders", lambda: {})
    monkeypatch.setattr(replace.trading, "get_account", lambda: ctx.account)
    monkeypatch.setattr(replace, "latest_bench", lambda results: pytest.fail("the bench is not read so near the close"))

    (finding,) = replace.ReplacementDuty().run(ctx)
    assert finding.action is None and finding.headline == "ADI left the book; not replaced so near the close"
    assert "20 minutes are left" in finding.detail and "the last 30" in finding.detail
    assert ctx.state.book == {} and not ctx.llm.mock_calls                  # the slot lapses; the model is not asked

"""The daily and weekly reports, and the lessons that flow back to the agents."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from unittest.mock import MagicMock

import pytest

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.lessons import Lessons, desk_lessons
from tradingagents.reports import daily, weekly
from tradingagents.worker.state import WorkerState


def _cfg(tmp_path, **more):
    return {**DEFAULT_CONFIG, "results_dir": str(tmp_path), "worker_state_path": str(tmp_path / "memory" / "state.json"),
            "sweep_state_path": str(tmp_path / "memory" / "sweep.json"), "lessons_path": str(tmp_path / "memory" / "lessons.json"),
            "feedback_db_url": "sqlite:///" + str(tmp_path / "memory" / "feedback.db"), **more}


def _day_data(tmp_path, cfg, monkeypatch, day="2026-11-09"):
    """A day as the desk records it: a snapshot, orders with reasons, a worker log, a book, the broker's fills."""
    from tradingagents.dataflows.vendors.alpaca import trading
    from tradingagents.web import snapshots
    from tradingagents.dataflows.vendors.alpaca.trading import Account, Holding

    monkeypatch.setattr(trading, "fills_on", lambda d: {"o3": {"filled_avg_price": 111.50, "filled_qty": 18, "status": "filled"}} if d == day else {})

    (tmp_path / "memory").mkdir(exist_ok=True)
    state = WorkerState.load(cfg["worker_state_path"])
    at = lambda h, m: datetime(2026, 11, 9, h, m, tzinfo=UTC)  # noqa: E731
    state.record_order("GD", "open", "buy", 16, "o1", at(14, 30), "the day's book (b.csv)")
    state.record_order("TROW", "open", "sell", 18, "o2", at(14, 30), "the day's book (b.csv)")
    state.record_order("TROW", "exit", "buy", 18, "o3", at(15, 50), "price 111.41 is through the stop 111.36 (Risk Manager); -2.1% on the position", entry_price=109.10)
    state.record_order("ACGL", "replace", "buy", 18, "o4", at(15, 56), "replaces TROW: best score on the bench (score 6.5, +17.5% to target)")
    state.day(day).update(build="1.2026.11.09.22 (abc1234)", book_path=str(tmp_path / "b.csv"))
    state.save()
    (tmp_path / "b.csv").write_text("ticker,side,rating,risk_level,ceiling_pct,weight_pct,price,shares,value,stop,stop_from,target,score\n"
                                    "GD,long,Overweight,Neutral,5,5.77,364.87,16,5838,344.41,Risk Manager,480,5.2\n"
                                    "TROW,short,Underweight,Neutral,2,-2.31,109.1,-18,1964,111.36,Risk Manager,100,3.1\n")
    folder = tmp_path / "backtest" / "r" / "GD" / "TradingAgentsStrategy_logs"
    folder.mkdir(parents=True)
    (folder / f"full_states_log_{day}.json").write_text(json.dumps({
        "company_of_interest": "GD", "final_rating": "Overweight", "final_risk_level": "Neutral",
        "risk_assessment": "**Maximum Position**: 5\n\n**Stop Loss**: 344.41\n", "final_trade_decision": "**Price Target**: 480\n"}))
    account = Account(99_800, 60_000, True, (Holding("GD", 16, 16 * 370.0, 364.87, "us_equity"), Holding("ACGL", 18, 18 * 107.0, 106.52, "us_equity")))
    snapshots.write_snapshot(tmp_path, account, 2.0, datetime(2026, 11, 9, 16, 5))
    snapshots.write_snapshot(tmp_path, Account(100_000, 100_000, True, ()), 2.0, datetime(2026, 11, 6, 16, 5))
    (tmp_path / "worker").mkdir()
    (tmp_path / "worker" / f"{day}.log").write_text("15:50:59   [urgent] TROW short TROW: stop hit at 111.36 (Risk Manager) -> exit buy 18 [sent, order o3]\n"
                                                    "15:56:00   [urgent] ACGL long ACGL replaces TROW -> replace buy 18 [sent, order o4]\n")
    (tmp_path / "memory" / "sweep.json").write_text(json.dumps({"cycle": 1, "date": day, "queue": ["A", "B"], "analysed_this_cycle": 40}))
    return state


def _fake_llm(result):
    structured = MagicMock()
    structured.invoke.side_effect = lambda prompt: (setattr(structured, "prompt", prompt) or result)
    llm = MagicMock()
    llm.with_structured_output.return_value = structured
    return llm, structured


@pytest.mark.unit
def test_the_lessons_store_keeps_daily_lessons_thirty_days_and_the_standing_set_small(tmp_path):
    store = Lessons(tmp_path / "lessons.json")
    store.add_daily("2026-10-01", [{"agent": "Risk Manager", "lesson": "old", "evidence": "x"}])
    store.add_daily("2026-11-09", [{"agent": "Risk Manager", "lesson": "A 2% default stop on a short of a volatile name is noise; use 1 ATR.", "evidence": "LEN, TROW stopped within a day"},
                                   {"agent": "Watcher", "lesson": "A closed short is best replaced by a short.", "evidence": "TROW → ACGL"}])
    store.add_daily("2026-11-09", [{"agent": "Watcher", "lesson": "A closed short is best replaced by a short.", "evidence": "TROW → ACGL"}])   # a rerun replaces the day
    again = Lessons(tmp_path / "lessons.json")
    assert [l["agent"] for l in again.daily] == ["Watcher"] and again.daily[0]["date"] == "2026-11-09"          # old pruned, rerun idempotent
    again.set_standing("2026-11-13", [{"agent": "Desk", "lesson": f"Rule {i}.", "evidence": "x"} for i in range(20)]
                       + [{"agent": "Desk", "lesson": "Rule 0.", "evidence": "a repeat"}])
    assert len(Lessons(tmp_path / "lessons.json").standing) == 12                                  # capped, repeats dropped
    again.set_standing("2026-11-13", [{"agent": "Desk", "lesson": "Default stops at 2% fire on noise; widen to 1 ATR.", "evidence": "4 of 6 stops hit within a day"}])
    text = again.render_for("Watcher", as_of="2026-11-10")
    assert "for the Watcher and the desk" in text and "closed short is best replaced" in text and "Default stops at 2%" in text and "standing" in text
    assert again.render_for("Market Analyst", as_of="2026-11-10").count("\n- ") == 1        # only the Desk lesson applies
    assert Lessons(tmp_path / "none.json").render_for("Trader") == ""


@pytest.mark.unit
def test_the_deciding_agents_and_the_watcher_read_their_lessons(tmp_path, monkeypatch):
    from tradingagents.dataflows.config import run_config

    store = Lessons(tmp_path / "lessons.json")
    store.add_daily(date.today().isoformat(), [{"agent": "Risk Manager", "lesson": "Place the stop beyond one ATR, never inside 2%.", "evidence": "LEN"},
                                               {"agent": "Watcher", "lesson": "Replace a closed short with a short.", "evidence": "TROW"}])
    with run_config({"lessons_path": str(tmp_path / "lessons.json")}):
        assert "beyond one ATR" in desk_lessons("Risk Manager")
        assert desk_lessons("Research Manager") == ""

        from tradingagents.agents.managers.risk_manager import create_risk_manager
        from tradingagents.agents.schemas import RiskAssessment, RiskLevel

        llm, structured = _fake_llm(RiskAssessment(risk_level=RiskLevel.NEUTRAL, max_position_pct=5, rationale="r"))
        create_risk_manager(llm)({"company_of_interest": "GD", "trader_investment_plan": "**Action**: Buy",
                                  "risk_debate_state": {"history": "h", "aggressive_history": "", "conservative_history": "", "neutral_history": "", "count": 1}})
        assert "beyond one ATR" in structured.prompt

        from tradingagents.worker import news
        from tradingagents.dataflows.vendors.alpaca.trading import Holding
        prompt = news._prompt(Holding("TROW", -18, -2000.0, 109.1, "us_equity"), [{"created_at": datetime(2026, 11, 9, 15, 0, tzinfo=UTC), "source": "s", "headline": "h", "summary": ""}])
        assert "Replace a closed short with a short" in prompt


@pytest.mark.unit
def test_the_daily_report_gathers_the_day_and_the_review_teaches(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    _day_data(tmp_path, cfg, monkeypatch)
    facts = daily.gather(cfg, "2026-11-09")
    assert facts["equity"] == 99_800 and facts["equity_change"] == -200 and facts["realised"] == -43.2
    assert facts["exits_by_cause"] == {"stop": 1} and facts["entries"] == 3 and facts["book_held"] == 1
    assert len(facts["findings"]) == 2 and facts["sweep"]["queued"] == 2 and facts["sweep"]["decided_today"] == 1
    # The sweep dates a decision by the close it analyses: counted on the sweep's date, not the calendar's.
    (tmp_path / "memory" / "sweep.json").write_text(json.dumps({"cycle": 2, "date": "2026-11-06", "queue": [], "analysed_this_cycle": 3}))
    earlier = daily.gather(cfg, "2026-11-09")["sweep"]
    assert (earlier["decided_on"], earlier["decided_today"]) == ("2026-11-06", 0)
    assert "decisions on record for 2026-11-06's close" in daily._facts_text(daily.gather(cfg, "2026-11-09"))
    # A position with no stop standing at Alpaca is named as such, to the reviewer and in the report.
    bare = {**facts, "positions": [{**p, "broker_stop": False} for p in facts["positions"]]}
    assert "NO BROKER STOP" not in daily._facts_text(facts) and "no broker stop" not in daily.render(facts, None)
    assert "NO BROKER STOP" in daily._facts_text(bare) and "**no broker stop**" in daily.render(bare, None)
    assert "stop " in daily._facts_text(bare).split("Open positions at the close")[1]      # the stop's distance is on the line too
    (tmp_path / "memory" / "sweep.json").write_text(json.dumps({"cycle": 1, "date": "2026-11-09", "queue": ["A", "B"], "analysed_this_cycle": 40}))
    assert facts["build"].startswith("1.2026.11.09.22")
    # TROW short from 109.10 with the book's stop at 111.36 (2.07% of risk), bought back at 111.50: a little over 1R lost.
    assert facts["r"] == {"n": 1, "total": -1.06, "mean": -1.06} and facts["r_by_side"] == {"short": facts["r"]}
    assert facts["decisions_r"] == {}                                    # nothing settled yet

    # The count of the book's orders still held is said beside the open positions list, and sums to it.
    assert facts["held_outside_book"] == ["ACGL"] and facts["book_held"] + len(facts["held_outside_book"]) == len(facts["positions"])
    assert ("Book this morning: 2 orders, 1 of them still held at the close; open positions at the close: 2 "
            "(1 from the book and 1 not in it, carried over or opened as replacements: ACGL)") in daily._facts_text(facts)
    # The equity change is set against realised and the change in unrealised, and what is left is named.
    rec = facts["reconciliation"]
    assert facts["unrealised"] == 90.72 and (rec["unrealised_prior"], rec["unrealised_change"], rec["explained"]) == (0.0, 90.72, 47.52)
    assert rec["gap"] == -247.52 and rec["equity_change"] == rec["explained"] + rec["gap"] and not rec["reconciles"]
    assert "a gap of -247.52. The gap is not explained by the desk's records" in daily._facts_text(facts)
    assert "fees, borrow, interest and dividends" in daily._facts_text(facts) and "2026-11-06T16:05:00" in daily._facts_text(facts)

    rev = daily.DailyReview(what_happened="TROW stopped out for -43.20.", what_worked="The stop guard fired within 5 s of the breach.",
                            what_did_not="TROW's stop sat 2.1% above entry, inside one day's range.",
                            lessons=[daily.Lesson(agent="Risk Manager", lesson="Place a short's stop beyond one ATR above entry.", evidence="TROW stop 111.36 hit at 10:50")],
                            rule_suggestions=["Raise default_stop_pct to 3% for names with ATR over 2% (LEN, TROW)."],
                            confidence=0.6, evidence=["one stop-out, -43.20"])
    llm, structured = _fake_llm(rev)
    path, got = daily.run(cfg, "2026-11-09", llm)
    assert "Today's record:" in structured.prompt and "TROW" in structured.prompt and "Feedback scorecard" not in structured.prompt   # nothing settled yet
    text = path.read_text()
    assert text.startswith("# Edinburgh daily report, 2026-11-09") and "**Risk Manager**: Place a short's stop" in text
    assert "| 15:50 | Exited | TROW |" in text and "-43.20" in text and "## Rule suggestions" in text
    assert "**In R today** -1.06R over 1 exit, -1.06R each (short -1.06R over 1)" in text and "| -2.2% | -1.06R | stop |" in text
    assert "In R today: -1.06R over 1 exit" in structured.prompt and "-1.06R on a 2.1% stop" in structured.prompt
    assert Lessons(cfg["lessons_path"]).for_agent("Risk Manager", as_of="2026-11-10")[0]["lesson"].startswith("Place a short's stop")
    assert json.loads((tmp_path / "reports" / "daily" / "2026-11-09.json").read_text())["review"]["lessons"][0]["agent"] == "Risk Manager"
    assert "## How sure the review is" in text and "**Confidence**: 0.6" in text
    from tradingagents.feedback import FeedbackStore
    (kept,) = FeedbackStore(cfg).desk_verdicts(kind="daily_review")
    assert (kept["agent"], kept["day"], kept["confidence"], kept["action"]) == ("Daily review", "2026-11-09", 0.6, "1 lesson(s)")
    assert kept["thesis"] == "TROW stopped out for -43.20." and kept["fields"]["lessons"][0]["agent"] == "Risk Manager"


@pytest.mark.unit
def test_the_review_reads_the_adoption_log_and_the_scorecard_by_call(tmp_path, monkeypatch):
    from tradingagents.agents.schemas import (ResearchPlan, RiskAssessment, render_research_plan, render_risk_assessment)
    from tradingagents.feedback.extract import adoption_line

    # Each manager says which argument it adopted in a field of its own, which its schema always asks for.
    plan = ResearchPlan(recommendation="Overweight", rationale="r", strategic_actions="a",
                        adopted="Adopted Bull on the 40.6% FCF margin with zero debt.")
    assessment = RiskAssessment(risk_level="Conservative", max_position_pct=2, stop_loss=344.41, rationale="r",
                                adopted="Adopted Conservative on stop because the 344.41 low is 1.7 ATRs away.")
    assert "adopted" in ResearchPlan.model_json_schema()["required"] and "adopted" in RiskAssessment.model_json_schema()["required"]
    assert "**Adopted**: Adopted Bull on the 40.6% FCF margin with zero debt." in render_research_plan(plan)
    assert adoption_line(render_risk_assessment(assessment)) == "Adopted Conservative on stop because the 344.41 low is 1.7 ATRs away."
    assert "**Adopted**" not in render_risk_assessment(RiskAssessment(risk_level="Neutral", max_position_pct=5, rationale="r"))
    # A decision from before the field carries the sentence in its rationale, figures and all; one without says nothing.
    old = "**Rationale**: The trend is down. Adopted Bear on the break of the 200 SMA ($149.43), 35% above. The rest is noise."
    assert adoption_line(old) == "Adopted Bear on the break of the 200 SMA ($149.43), 35% above."
    assert adoption_line("**Rationale**: The desk adopted nothing in particular.") == "" and adoption_line("") == ""

    cfg = _cfg(tmp_path)
    _day_data(tmp_path, cfg, monkeypatch)
    folder = tmp_path / "backtest" / "r" / "GD" / "TradingAgentsStrategy_logs"
    (folder / "full_states_log_2026-11-09.json").write_text(json.dumps({
        "company_of_interest": "GD", "final_rating": "Overweight", "investment_plan": render_research_plan(plan),
        "risk_assessment": render_risk_assessment(assessment), "final_trade_decision": "**Price Target**: 480\n"}))
    other = tmp_path / "backtest" / "r" / "ACGL" / "TradingAgentsStrategy_logs"
    other.mkdir(parents=True)
    (other / "full_states_log_2026-11-09.json").write_text(json.dumps({
        "company_of_interest": "ACGL", "final_rating": "Overweight", "investment_plan": "**Recommendation**: Overweight\n\n**Rationale**: r",
        "risk_assessment": "", "final_trade_decision": "**Price Target**: 125\n"}))
    facts = daily.gather(cfg, "2026-11-09")
    by = {a["ticker"]: a for a in facts["adoptions"]}
    assert by["GD"]["research_manager"].startswith("Adopted Bull on the 40.6% FCF margin") and by["GD"]["risk_manager"].startswith("Adopted Conservative on stop")
    assert by["ACGL"]["research_manager"] == "" and "TROW" not in by           # no decision on record for TROW: nothing to quote
    assert facts["adoption_cover"] == {"date": "2026-11-09", "plans": 2, "plans_with": 1, "assessments": 1, "assessments_with": 1}
    text = daily._facts_text(facts)
    assert ("- long GD (decision of 2026-11-09): Research Manager: Adopted Bull on the 40.6% FCF margin with zero debt.; "
            "Risk Manager: Adopted Conservative on stop because the 344.41 low is 1.7 ATRs away.") in text
    assert "- long ACGL (decision of 2026-11-09): Research Manager: no adoption line; Risk Manager: no adoption line" in text
    assert "Research Manager 1 of 2 plans, Risk Manager 1 of 1 assessments." in text
    assert "## Adoption log" in daily.render(facts, None)

    # The scorecard is broken down by the call made: for the Risk Manager, the stance it adopted.
    facts["scorecard"] = {"risk_manager": {"n": 29, "hits": 18, "mean": -0.003, "by_call": {
        "Neutral": {"n": 9, "hits": 4, "mean": -0.011}, "Conservative": {"n": 16, "hits": 12, "mean": 0.004}, "Aggressive": {"n": 4, "hits": 2, "mean": None}}}}
    assert "- risk_manager: 18/29, -0.3%; by call: Conservative 12/16 (+0.4%), Neutral 4/9 (-1.1%), Aggressive 2/4" in daily._facts_text(facts)
    assert "| risk_manager | 18/29 | -0.3% | Conservative 12/16 (+0.4%), Neutral 4/9 (-1.1%), Aggressive 2/4 |" in daily.render(facts, None)
    prompt = daily._prompt(facts, "")
    assert "The adoption log is in the record" in prompt and "do not report the log as absent when it is there" in prompt


@pytest.mark.unit
def test_the_weekly_report_aggregates_the_days_and_sets_the_standing_lessons(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    _day_data(tmp_path, cfg, monkeypatch)
    llm, _ = _fake_llm(daily.DailyReview(what_happened="h", what_worked="w", what_did_not="n",
                                         lessons=[daily.Lesson(agent="Watcher", lesson="Replace a short with a short.", evidence="TROW")], rule_suggestions=[]))
    daily.run(cfg, "2026-11-09", llm)
    w = weekly.gather(cfg, "2026-11-13")
    assert [d["day"] for d in w["days"]] == ["2026-11-09"] and w["realised_week"] == -43.2
    assert w["by_cause"] == {"stop": {"n": 1, "pnl": -43.2}} and w["by_side"]["short"]["wins"] == 0
    assert w["daily_lessons"][0]["agent"] == "Watcher" and w["equity_start"] == 100_000 and w["equity_end"] == 99_800
    assert w["r_week"] == {"n": 1, "total": -1.06, "mean": -1.06} and w["r_by_day"]["2026-11-09"]["total"] == -1.06

    rev = weekly.WeeklyReview(summary="s", by_agent="Risk Manager: stops too tight.",
                              standing_lessons=[daily.Lesson(agent="Desk", lesson="Stops inside one day's range fire on noise.", evidence="2 of 2 stops hit within hours")],
                              rule_suggestions=[])
    wllm, structured = _fake_llm(rev)
    path, got = weekly.run(cfg, "2026-11-13", wllm)
    assert "The week's daily lessons:" in structured.prompt and "Replace a short with a short" in structured.prompt
    assert "## Standing lessons (carried forward)" in path.read_text() and "| stop | 1 | -43.20 |" in path.read_text()
    assert "In R over the week: -1.06R over 1 exit" in structured.prompt and "| 2026-11-09 | -43.20 | -1.06R |" in path.read_text()
    standing = Lessons(cfg["lessons_path"]).standing
    assert len(standing) == 1 and standing[0]["since"] == "2026-11-13"
    from tradingagents.feedback import FeedbackStore
    (kept,) = FeedbackStore(cfg).desk_verdicts(kind="weekly_review")
    assert (kept["agent"], kept["day"], kept["action"], kept["thesis"]) == ("Weekly review", "2026-11-13", "1 standing lesson(s)", "s")
    from tradingagents.dataflows.config import run_config
    with run_config({"lessons_path": cfg["lessons_path"]}):
        assert "Stops inside one day" in desk_lessons("Trader")          # a Desk lesson reaches every deciding agent


@pytest.mark.unit
def test_the_week_ends_when_the_next_open_is_in_a_later_week():
    from zoneinfo import ZoneInfo

    et = ZoneInfo("America/New_York")
    assert daily.is_week_end("2026-11-13", datetime(2026, 11, 16, 9, 30, tzinfo=et))        # Friday → Monday
    assert not daily.is_week_end("2026-11-12", datetime(2026, 11, 13, 9, 30, tzinfo=et))
    assert daily.is_week_end("2026-11-25", datetime(2026, 11, 30, 9, 30, tzinfo=et))        # Wednesday before a long holiday
    assert daily.week_days("2026-11-11") == ["2026-11-09", "2026-11-10", "2026-11-11"]


@pytest.mark.unit
def test_the_reports_pages(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from tradingagents.web import app as web

    cfg = _cfg(tmp_path)
    (tmp_path / "reports" / "daily").mkdir(parents=True)
    (tmp_path / "reports" / "daily" / "2026-11-09.md").write_text("# Edinburgh daily report, 2026-11-09\n\n## Lessons\n- **Risk Manager**: wider stops\n")
    Lessons(cfg["lessons_path"]).set_standing("2026-11-06", [{"agent": "Desk", "lesson": "Stops inside noise fire.", "evidence": "x"}])
    monkeypatch.setattr(web, "get_config", lambda: cfg)
    client = TestClient(web.app)
    index = client.get("/reports").text
    assert '/reports/2026-11-09' in index and "Stops inside noise fire." in index
    page = client.get("/reports/2026-11-09").text
    assert "<h1>Edinburgh daily report, 2026-11-09</h1>" in page and "wider stops" in page
    assert client.get("/reports/2026-01-01").status_code == 404
    assert client.get("/reports/week/2026-11-13").status_code == 404


@pytest.mark.unit
@pytest.mark.usefixtures("free_text_contract")
def test_the_analysts_and_the_researchers_read_their_lessons(tmp_path):
    """A lesson addressed to an analyst or a researcher reaches that agent's prompt, and no other's."""
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.runnables import RunnableLambda

    from tradingagents.agents.analysts.fundamentals_analyst import create_fundamentals_analyst
    from tradingagents.agents.analysts.market_analyst import create_market_analyst
    from tradingagents.agents.analysts.news_analyst import create_news_analyst
    from tradingagents.agents.researchers.bear_researcher import create_bear_researcher
    from tradingagents.agents.researchers.bull_researcher import create_bull_researcher
    from tradingagents.dataflows.config import run_config

    marks = {"Market Analyst": "MARKET-MARK {braces} stay literal", "News Analyst": "NEWS-MARK", "Fundamentals Analyst": "FUND-MARK",
             "Bull Researcher": "BULL-MARK", "Bear Researcher": "BEAR-MARK"}
    store = Lessons(tmp_path / "lessons.json")
    store.add_daily(date.today().isoformat(), [{"agent": a, "lesson": m, "evidence": "x"} for a, m in marks.items()])
    store.set_standing(date.today().isoformat(), [{"agent": "Desk", "lesson": "DESK-MARK", "evidence": "x"}])

    def analyst_prompt(factory) -> str:
        seen = {}

        class Llm:
            def bind_tools(self, tools):
                return RunnableLambda(lambda value: seen.__setitem__("text", value.to_string()) or AIMessage(content="report"))

        factory(Llm())({"trade_date": "2026-11-10", "company_of_interest": "GD", "asset_type": "stock",
                        "messages": [HumanMessage(content="GD")]})
        return seen["text"]

    def researcher_prompt(factory) -> str:
        seen = {}
        llm = MagicMock()
        llm.invoke.side_effect = lambda prompt: seen.__setitem__("text", prompt) or MagicMock(content="argument")
        factory(llm)({"company_of_interest": "GD", "asset_type": "stock", "market_report": "m", "news_report": "n",
                      "fundamentals_report": "f",
                      "investment_debate_state": {"history": "", "bull_history": "", "bear_history": "", "current_response": "", "count": 0}})
        return seen["text"]

    with run_config({"lessons_path": str(tmp_path / "lessons.json")}):
        prompts = {"Market Analyst": analyst_prompt(create_market_analyst), "News Analyst": analyst_prompt(create_news_analyst),
                   "Fundamentals Analyst": analyst_prompt(create_fundamentals_analyst),
                   "Bull Researcher": researcher_prompt(create_bull_researcher), "Bear Researcher": researcher_prompt(create_bear_researcher)}
    for agent, text in prompts.items():
        assert marks[agent] in text and "DESK-MARK" in text, agent
        assert not any(m in text for a, m in marks.items() if a != agent), agent

    with run_config({"lessons_path": str(tmp_path / "none.json")}):      # nothing learned yet: the prompt carries no block
        assert "Lessons from the desk" not in researcher_prompt(create_bull_researcher)
        assert "Lessons from the desk" not in analyst_prompt(create_market_analyst)


@pytest.mark.unit
def test_each_risk_analyst_reads_its_own_lessons_and_the_reviewers_can_address_them(tmp_path):
    from typing import get_args

    from tradingagents.agents.risk_mgmt.aggressive_debator import create_aggressive_debator
    from tradingagents.agents.risk_mgmt.conservative_debator import create_conservative_debator
    from tradingagents.agents.risk_mgmt.neutral_debator import create_neutral_debator
    from tradingagents.dataflows.config import run_config
    from tradingagents.lessons import AGENTS
    from tradingagents.reports import daily, weekly

    factories = {"Aggressive Risk Analyst": create_aggressive_debator, "Conservative Risk Analyst": create_conservative_debator,
                 "Neutral Risk Analyst": create_neutral_debator}
    marks = {a: f"{a.split()[0].upper()}-MARK" for a in factories}
    marks["Risk Manager"] = "MANAGER-MARK"
    assert set(factories) <= set(AGENTS) and set(AGENTS) == set(get_args(daily.AgentName))
    store = Lessons(tmp_path / "lessons.json")
    store.add_daily(date.today().isoformat(), [{"agent": a, "lesson": m, "evidence": "x"} for a, m in marks.items()])
    store.set_standing(date.today().isoformat(), [{"agent": "Desk", "lesson": "DESK-MARK", "evidence": "x"}])

    def debater_prompt(factory) -> str:
        seen = []
        llm = MagicMock()
        llm.invoke.side_effect = lambda prompt: seen.append(prompt) or MagicMock(content="argument")
        llm.with_structured_output.return_value.invoke.side_effect = lambda prompt: seen.append(prompt) or MagicMock(content="argument")
        factory(llm)({"company_of_interest": "GD", "asset_type": "stock", "market_report": "m", "news_report": "n",
                      "fundamentals_report": "f", "trader_investment_plan": "plan",
                      "risk_debate_state": {"history": "", "aggressive_history": "", "conservative_history": "", "neutral_history": "",
                                            "current_aggressive_response": "", "current_conservative_response": "",
                                            "current_neutral_response": "", "count": 0}})
        return str(seen[0])

    with run_config({"lessons_path": str(tmp_path / "lessons.json"), "contract_fallback": "free_text"}):
        prompts = {agent: debater_prompt(factory) for agent, factory in factories.items()}
    for agent, text in prompts.items():
        assert marks[agent] in text and "DESK-MARK" in text, agent
        assert not any(m in text for a, m in marks.items() if a != agent), agent

    with run_config({"lessons_path": str(tmp_path / "none.json"), "contract_fallback": "free_text"}):
        assert "Lessons from the desk" not in debater_prompt(create_neutral_debator)

    # The reviewers know the three exist and that a lesson must not argue one out of its stance.
    import inspect
    for module in (daily, weekly):
        source = inspect.getsource(module._prompt)
        assert "Risk Analysts" in source and "give up its" in source, module.__name__


@pytest.mark.unit
def test_a_cycle_minutes_old_is_not_reported_as_a_sweep_that_produced_nothing():
    from tradingagents.reports import daily

    lines = daily._sweep_lines({"cycle": 8, "date": "2026-11-17", "queued": 497, "analysed_this_cycle": 0, "decided_today": 0,
                                "decided_on": "2026-11-17", "progress": {},
                                "last_cycle": {"cycle": 7, "date": "2026-11-16", "analysed": 408, "queued": 91, "decisions": 414}})
    assert "cycle 7 on 2026-11-16's close ended with 408 analysed" in lines[0] and "414 decisions are on record" in lines[0]
    assert "cycle 8 on 2026-11-17's close, 0 analysed so far" in lines[1] and "is not a fault" in lines[1]
    # Mid-cycle there is nothing to explain away; and a state from before the last cycle was kept still names the close.
    running = daily._sweep_lines({"cycle": 8, "date": "2026-11-17", "queued": 300, "analysed_this_cycle": 200, "decided_today": 205,
                                  "decided_on": "2026-11-17", "progress": {"minutes_per_ticker": 3.0},
                                  "last_cycle": {"date": "2026-11-16", "decisions": 414}})
    assert "not a fault" not in running[1] and "pace 3.0 min per ticker" in running[1]
    assert "the cycle before, on 2026-11-16's close: 414 decisions" in running[0]


@pytest.mark.unit
def test_a_sweep_waiting_out_the_weekend_is_reported_as_idle_by_design():
    from tradingagents.reports import daily

    lines = daily._sweep_lines({"cycle": 55, "date": "2026-11-20", "queued": 0, "analysed_this_cycle": 503, "decided_today": 503,
                                "decided_on": "2026-11-20", "progress": {"minutes_per_ticker": 4.2, "waiting": True}})
    assert "idle by design" in lines[-1] and "not a fault" in lines[-1]


@pytest.mark.unit
def test_an_exit_is_logged_under_the_rule_that_caused_it():
    # The model's words after the colon do not name the cause (MRVL, 2026-12-02, was counted as a stop).
    assert daily._cause("high, adverse, not accounted for: a gap through the stop on an acquisition announcement "
                        "is the worst outcome; the take-out is through the target too") == "news"
    assert daily._cause("replaces FLEX: Take the first. It sits well short of where price went through the stop") == "replacement"
    assert daily._cause("price 80.44 is through the stop 79.74 (default 2%); -2.9% on the position") == "stop"
    assert daily._cause("the stop 227.78 held at Alpaca filled at 228.44") == "stop"
    assert daily._cause("price 150.03 is through the target 151.00; +4.6% on the position") == "target"
    assert daily._cause("review on 2026-12-01: rated Hold, no longer short") == "review"
    assert daily._cause("the day's book (fresh_20261201_2026-12-01.csv): its SPY call hedge") == "book"
    assert daily._cause("the market has swung down (SPY -2.3% on the day); the long is closed at 101.20, cutting -1.4% on the position") == "market swing"
    assert daily._cause("the stop 111.36 held at Alpaca filled at 111.40") == "stop"
    assert daily._cause("price 111.41 is through the stop 111.36 (Risk Manager); -2.1% on the position") == "stop"
    assert daily._cause("review on 2026-11-09: rated Hold, no longer short") == "review"
    assert daily._cause("closed by hand") == "other"


@pytest.mark.unit
def test_the_equity_change_reconciles_to_realised_and_the_change_in_unrealised():
    held = lambda t, qty, entry, price: {"ticker": t, "qty": qty, "avg_entry_price": entry, "market_value": qty * price, "asset_class": "us_equity"}  # noqa: E731
    # Yesterday: long A up 500 and short B up 300, both unrealised. Today A is sold for +600 from entry and B gives back 250.
    prior = {"equity": 100_000, "as_of": "d1", "positions": [held("A", 100, 50, 55), held("B", -100, 40, 37)]}
    snap = {"equity": 99_850, "as_of": "d2", "positions": [held("B", -100, 40, 39.5)]}
    txns = [{"flow": "out", "pnl": 600.0, "ticker": "A"}]
    rec = daily._reconcile(snap, prior, txns, 600.0, daily._unrealised(snap["positions"]))
    assert (rec["unrealised_prior"], rec["unrealised"], rec["unrealised_change"]) == (800.0, 50.0, -750.0)
    assert (rec["equity_change"], rec["explained"], rec["gap"]) == (-150.0, -150.0, 0.0) and rec["reconciles"]
    assert "It reconciles" in daily._reconcile_line(rec)
    # An exit whose fill never came back is named as the data issue behind the gap.
    rec = daily._reconcile(snap, prior, [{"flow": "out", "pnl": None, "ticker": "A"}], None, 50.0)
    assert rec["gap"] == 600.0 and rec["unpriced_exits"] == ["A"] and "1 exit(s) with no P/L on record (A): a data issue" in daily._reconcile_line(rec)
    assert daily._reconcile(snap, {}, txns, 600.0, 50.0) is None                 # no prior snapshot: nothing to set it against

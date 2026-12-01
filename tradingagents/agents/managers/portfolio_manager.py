"""Portfolio Manager: synthesises the risk-analyst debate into the final decision.

Uses LangChain's ``with_structured_output`` so the LLM produces a typed
``PortfolioDecision`` directly, in a single call. Its rating is the run's
``final_rating``, and the decision is rendered to markdown as
``final_trade_decision`` for the memory log, CLI display and saved reports.
When any agent's answer has not met its contract (its own included), no call
is made: the decision says which agent failed and the rating is REVIEW. Under
the ``contract_fallback: free_text`` opt-out the agent answers in prose
instead and the rating is read from that text.
"""

from __future__ import annotations

from tradingagents.agents.context import (
    length_brief,
    get_instrument_context_from_state,
    get_portfolio_context_from_state,
)
from tradingagents.agents.rating import RATING_REVIEW, parse_rating, parse_risk_level
from tradingagents.agents.schemas import PortfolioDecision, render_pm_decision
from tradingagents.lessons import desk_lessons
from tradingagents import shadow as shadow_log
from tradingagents.agents.structured import NO_EXTERNAL_TOOLS, bind_structured, decide, failed_upstream, settle


def create_portfolio_manager(llm, shadow_llm=None):
    """The Portfolio Manager's node. ``shadow_llm``, when given, is asked the same decision beside it.

    The shadow (see ``tradingagents.shadow``) gets the same prompt at the same
    moment; its answer is recorded next to the Portfolio Manager's and is
    never used: not for the rating, not for the size, not in the state.
    """
    structured_llm = bind_structured(llm, PortfolioDecision, "Portfolio Manager")
    shadow_structured = bind_structured(shadow_llm, PortfolioDecision, shadow_log.AGENT) if shadow_llm is not None else None

    def portfolio_manager_node(state) -> dict:
        instrument_context = get_instrument_context_from_state(state)
        portfolio_context = get_portfolio_context_from_state(state)

        history = state["risk_debate_state"]["history"]
        risk_debate_state = state["risk_debate_state"]
        if failed_upstream(state):
            # An earlier agent gave no valid answer: there is nothing sound to decide on.
            return _closed(state, failed_upstream(state))
        research_plan = state["investment_plan"]
        trader_plan = state["trader_investment_plan"]
        risk_assessment = (state.get("risk_assessment") or "").strip()
        risk_line = (
            f"- Risk Management's verdict (stance and position ceiling):\n{risk_assessment}\n"
            if risk_assessment
            else "- Risk Management's verdict: not available this run; set the stance and size yourself.\n"
        )

        past_context = state.get("past_context", "")
        lessons_line = (
            f"- Lessons from prior decisions and outcomes:\n{past_context}\n"
            if past_context
            else ""
        )

        brevity = length_brief("decision")
        brevity = f"{brevity}\n\n" if brevity else ""
        prompt = f"""As the Portfolio Manager, synthesize the risk analysts' debate and deliver the final trading decision.

{instrument_context}

{portfolio_context}

---

**Rating Scale** (use exactly one):
- **Buy**: Strong conviction to enter or add to position
- **Overweight**: Favorable outlook, gradually increase exposure
- **Hold**: Maintain current position, no action needed
- **Underweight**: The bear case wins; a small short position
- **Sell**: Strong conviction to be short; a full short position

This desk runs long and short. A Sell or Underweight is a short sale of the stock, sized like a long; it is never merely "stay out".

**Context:**
- Research Manager's investment plan: **{research_plan}**
- Trader's transaction proposal: **{trader_plan}**
{risk_line}{lessons_line}
**Risk Analysts Debate History:**
{history}

---

Ground every conclusion in specific evidence from the analysts. The risk debate always contains conflicting stances; deciding which is stronger is the job, so conflict alone is not a reason to Hold. Commit to the stronger case, sized by how decisively it wins. Choose Hold only when the evidence is still balanced after that weighing, or too thin to support a call; do not force a direction to appear decisive. Weigh the analysts on their merits, independent of speaking order.

You decide the direction and the size. The size is the target position after this decision as a percentage of total portfolio equity, one number, the same for a long and for a short: 0 means hold nothing. Stay within Risk Management's maximum unless the thesis says why not, and name the risk stance you adopt.

Set a price target as an absolute price, the level at which the position takes its profit: above the current price for a Buy or Overweight, below it for a Sell or Underweight (a short covers there), grounded in the levels the trader and Risk Management cite (resistance, support, the bands, the moving averages). Give the time horizon over which you expect it to be reached.

## Output

Write these sections, in this order, starting with the rating on its own line:

- **Rating**: exactly one of Buy / Overweight / Hold / Underweight / Sell
- **Position Size**: the target position as a percentage of portfolio equity, e.g. 4.5
- **Risk Level**: exactly one of Aggressive / Neutral / Conservative
- **Executive Summary**: the call and how to act on it
- **Investment Thesis**: the evidence that decided it, and what would change it
- **Price Target**: an absolute price, e.g. 231.5; not provided only for a Hold with no position
- **Time Horizon**: e.g. 2-4 weeks

{desk_lessons("Portfolio Manager")}{brevity}{NO_EXTERNAL_TOOLS}"""

        # The typed rating is the decision; the rendered text only carries it.
        # Read back from text, a rating the thesis quotes could replace it.
        shadow = (shadow_log.Shadow(lambda: decide(shadow_structured, prompt, shadow_log.AGENT))
                  if shadow_structured is not None else None)
        try:
            outcome = settle(structured_llm, llm, prompt, "Portfolio Manager")
        except BaseException as exc:
            if shadow is not None:          # the Portfolio Manager gave no answer: the shadow's is kept all the same
                shadow_log.record(state["company_of_interest"], str(state.get("trade_date") or ""),
                                  {"ok": False, "error": f"{type(exc).__name__}: {' '.join(str(exc).split())[:300]}"},
                                  shadow.verdict())
            raise
        if shadow is not None:
            shadow_log.record(state["company_of_interest"], str(state.get("trade_date") or ""),
                              shadow_log.entry(outcome.verdict), shadow.verdict())
        decision = outcome.result
        if outcome.closed:
            return {**_closed(state, f"{outcome.verdict.agent}: {outcome.verdict.error}"), **outcome.update("portfolio_manager")}
        if decision is not None:
            final_trade_decision = render_pm_decision(decision)
            final_rating = decision.rating.value
            position_size = decision.position_size_pct
            # A decision that names no stance takes Risk Management's.
            final_risk_level = (decision.risk_level.value if decision.risk_level
                                else state.get("risk_level") or parse_risk_level(""))
        else:
            final_trade_decision = outcome.text
            final_rating = parse_rating(final_trade_decision)
            position_size = None
            final_risk_level = parse_risk_level(final_trade_decision, default=state.get("risk_level") or parse_risk_level(""))

        new_risk_debate_state = {
            "history": risk_debate_state["history"],
            "aggressive_history": risk_debate_state["aggressive_history"],
            "conservative_history": risk_debate_state["conservative_history"],
            "neutral_history": risk_debate_state["neutral_history"],
            "latest_speaker": "Judge",
            "current_aggressive_response": risk_debate_state["current_aggressive_response"],
            "current_conservative_response": risk_debate_state["current_conservative_response"],
            "current_neutral_response": risk_debate_state["current_neutral_response"],
            "count": risk_debate_state["count"],
        }

        return {
            "risk_debate_state": new_risk_debate_state,
            "final_trade_decision": final_trade_decision,
            "final_rating": final_rating,
            "final_position_size_pct": position_size,
            "final_risk_level": final_risk_level,
            **outcome.update("portfolio_manager"),
        }

    return portfolio_manager_node


def _closed(state, failure: str) -> dict:
    """The run's end when a contract was not met: no rating, no size, and the reason in the decision."""
    debate = dict(state["risk_debate_state"])
    debate["latest_speaker"] = "Judge"
    return {
        "risk_debate_state": debate,
        "final_trade_decision": (
            f"**Rating**: {RATING_REVIEW}\n\n"
            f"**Reason**: No call was made. An agent's answer did not meet its contract after a corrected "
            f"retry, so the run was closed rather than decided on prose nobody could check.\n\n"
            f"**Failed**: {failure}"
        ),
        "final_rating": RATING_REVIEW,
        "final_position_size_pct": None,
        "final_risk_level": RATING_REVIEW,
        "contract_failure": failure,
    }


def stand_aside(state) -> dict:
    """The run's end when the Research Manager recommends Hold and ``stop_on_research_hold`` is on.

    No model is asked. Of 612 such recommendations in November 2026 the
    Portfolio Manager turned 30 into a call the book would take, and the
    Trader, the risk debate and the two managers after it are four tenths of
    a run's time. The decision is a Hold with no target, so the book passes
    it by; the sweep leaves a held name's run whole (see sweep.py), since a
    Hold there closes the position.
    """
    debate = dict(state["risk_debate_state"])
    debate["latest_speaker"] = "Judge"
    return {
        "risk_debate_state": debate,
        "final_trade_decision": (
            "**Rating**: Hold\n\n"
            "**Reason**: The Research Manager weighed the debate and recommended Hold, and the analysis ended "
            "there: the Trader, the risk desk and the Portfolio Manager were not asked. Its plan follows.\n\n"
            f"{state.get('investment_plan') or ''}"
        ).rstrip(),
        "final_rating": "Hold",
        "final_position_size_pct": None,
        "final_risk_level": "",
    }


"""Risk Manager: settles the risk debate into a stance and a position ceiling.

The aggressive, neutral and conservative analysts argue the trader's proposal;
this node decides the level of risk the desk takes on it, as a typed
``RiskAssessment`` (risk level, maximum position, stop). The Portfolio Manager
then sizes within that ceiling, and the feedback loop can score the stance.
"""

from __future__ import annotations

from tradingagents.agents.context import (
    length_brief,
    get_instrument_context_from_state,
    get_portfolio_context_from_state,
)
from tradingagents.agents.rating import parse_risk_level
from tradingagents.agents.schemas import RiskAssessment, render_risk_assessment
from tradingagents.lessons import desk_lessons
from tradingagents.agents.structured import NO_EXTERNAL_TOOLS, bind_structured, settle


def create_risk_manager(llm):
    structured_llm = bind_structured(llm, RiskAssessment, "Risk Manager")

    def risk_manager_node(state) -> dict:
        instrument_context = get_instrument_context_from_state(state)
        portfolio_context = get_portfolio_context_from_state(state)
        history = state["risk_debate_state"]["history"]
        trader_plan = state["trader_investment_plan"]
        market_report = (state.get("market_report") or "").strip()
        market_section = f"**Technical market report** (for price levels):\n{market_report}\n\n" if market_report else ""
        past_context = (state.get("past_context") or "").strip()
        record_section = f"**Track record and lessons from settled decisions:**\n{past_context}\n\n" if past_context else ""

        brevity = length_brief("decision")
        brevity = f"{brevity}\n\n" if brevity else ""
        prompt = f"""As the Risk Manager, settle the risk analysts' debate: decide the level of risk the desk takes on the trader's proposal, and the ceiling on the position.

{instrument_context}

{portfolio_context}

---

**Risk levels** (use exactly one):
- **Aggressive**: the upside case is strong enough to carry a full-size position with wide stops
- **Neutral**: a standard position with ordinary stops
- **Conservative**: the downside case warrants a small position, tight stops, or no position at all

**Trader's transaction proposal:**
{trader_plan}

{market_section}{record_section}**Risk analysts' debate:**
{history}

---

Weigh the three stances on their evidence, independent of speaking order. The debate always contains conflicting stances; choosing between them is the job. Set the maximum position as a percentage of total portfolio equity, one number from 0 to 100, and a stop-loss as an absolute price when the market report gives the levels to ground one. This desk runs long and short: for a Sell or Underweight the position is a short, so its stop is above the current price, the level at which the short is bought back; for a Buy or Overweight the stop is below.

## Output

Write these sections, in this order, starting with the risk level on its own line:

- **Risk Level**: exactly one of Aggressive / Neutral / Conservative
- **Maximum Position**: the ceiling as a percentage of portfolio equity, e.g. 5
- **Stop Loss**: an absolute price, above the price for a short and below it for a long, or not provided
- **Rationale**: the risks that decided the stance and bound the size
- **Adopted**: one sentence, 'Adopted <Aggressive, Conservative or Neutral> on <stance, ceiling or stop> because ...', naming the data point or level that decided it

{desk_lessons("Risk Manager")}{brevity}{NO_EXTERNAL_TOOLS}"""

        outcome = settle(structured_llm, llm, prompt, "Risk Manager")
        rendered = outcome.markdown(render_risk_assessment)
        if outcome.result is not None:
            level = outcome.result.risk_level.value
        else:
            # Prose under the free-text opt-out names its stance; a closed run has none.
            level = parse_risk_level(rendered if outcome.text is not None else "")

        return {"risk_assessment": rendered, "risk_level": level, **outcome.update("risk_manager")}

    return risk_manager_node

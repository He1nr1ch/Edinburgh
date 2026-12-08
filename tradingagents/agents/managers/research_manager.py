"""Research Manager: turns the bull/bear debate into a structured investment plan for the trader."""

from __future__ import annotations

from tradingagents.agents.context import get_instrument_context_from_state, length_brief
from tradingagents.lessons import desk_lessons
from tradingagents.agents.schemas import ResearchPlan, render_research_plan
from tradingagents.agents.structured import (
    NO_EXTERNAL_TOOLS,
    bind_structured,
    settle,
)


def create_research_manager(llm):
    structured_llm = bind_structured(llm, ResearchPlan, "Research Manager")

    def research_manager_node(state) -> dict:
        instrument_context = get_instrument_context_from_state(state)
        history = state["investment_debate_state"].get("history", "")

        investment_debate_state = state["investment_debate_state"]

        brevity = length_brief("decision")
        brevity = f"{brevity}\n\n" if brevity else ""
        prompt = f"""As the Research Manager and debate facilitator, your role is to critically evaluate this round of debate and deliver a clear, actionable investment plan for the trader.

{instrument_context}

---

**Rating Scale** (use exactly one):
- **Buy**: Strong conviction in the bull thesis; recommend taking or growing the position
- **Overweight**: Constructive view; recommend gradually increasing exposure
- **Hold**: Balanced view; recommend maintaining the current position
- **Underweight**: The bear case is the stronger; recommend a small short position
- **Sell**: Strong conviction in the bear thesis; recommend a full short position

This desk runs long and short: a bearish call is an instruction to sell the stock short, not merely to stay out of it.

The debate always contains conflicting arguments; deciding which side is stronger is the job, so conflict alone is not a reason to Hold. Commit to the side with the stronger case, sized by how decisively it wins. Choose Hold only when the evidence is still balanced after that weighing, or too thin to support a call; do not manufacture a direction to appear decisive. Weigh the bull and bear cases on their merits, independent of which side spoke first or last.

---

**Debate History:**
{history}

## Output

Write these sections, in this order, starting with the recommendation on its own line:

- **Recommendation**: exactly one of Buy / Overweight / Hold / Underweight / Sell
- **Rationale**: which arguments decided it
- **Adopted**: one sentence, 'Adopted Bull on ...' or 'Adopted Bear on ...', naming the catalyst, weakness, valuation gap or level that decided it; 'Adopted neither: ...' for a Hold
- **Strategic Actions**: concrete steps for the trader, sized against a standard allocation
- **Pre-mortem**: the position was taken and stopped out at a loss five sessions later; what most likely happened, from this stock's own evidence
- **Against Consensus**: what the market already believes about this stock and where your view differs; say so when it simply agrees

Answer the pre-mortem and the consensus question for yourself before you settle the recommendation, and let them move it: a failure that comes to mind at once, or a view the price already holds, is a reason for a smaller call or none.

{desk_lessons("Research Manager")}{brevity}{NO_EXTERNAL_TOOLS}"""

        outcome = settle(structured_llm, llm, prompt, "Research Manager")
        investment_plan = outcome.markdown(render_research_plan)

        new_investment_debate_state = {
            "history": investment_debate_state.get("history", ""),
            "bear_history": investment_debate_state.get("bear_history", ""),
            "bull_history": investment_debate_state.get("bull_history", ""),
            "current_response": investment_plan,
            "count": investment_debate_state["count"],
        }

        return {
            "investment_debate_state": new_investment_debate_state,
            "investment_plan": investment_plan,
            **outcome.update("research_manager"),
        }

    return research_manager_node

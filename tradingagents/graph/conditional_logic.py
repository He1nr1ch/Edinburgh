from tradingagents.agents.state import AgentState
from tradingagents.feedback.extract import research_recommendation


class ConditionalLogic:
    """Handles conditional logic for determining graph flow."""

    def __init__(self, max_debate_rounds=1, max_risk_discuss_rounds=1, stop_on_research_hold=False):
        """Initialize with configuration parameters."""
        self.max_debate_rounds = max_debate_rounds
        self.max_risk_discuss_rounds = max_risk_discuss_rounds
        self.stop_on_research_hold = stop_on_research_hold

    @staticmethod
    def closed(state: AgentState) -> bool:
        """Whether an agent's answer failed its contract: the run then goes straight to its end."""
        return bool(state.get("contract_failure"))

    def stands_aside(self, state: AgentState) -> bool:
        """Whether the Research Manager recommended Hold and the run is to end on it (``stop_on_research_hold``)."""
        if not self.stop_on_research_hold:
            return False
        verdict = (state.get("verdicts") or {}).get("research_manager") or {}
        call = verdict.get("call") if verdict.get("ok") else research_recommendation(state.get("investment_plan") or "")
        return call == "Hold"

    def after_research_manager(self, state: AgentState) -> str:
        if self.closed(state):
            return "Portfolio Manager"
        return "Stand Aside" if self.stands_aside(state) else "Trader"

    def after_trader(self, state: AgentState) -> str:
        return "Portfolio Manager" if self.closed(state) else "Aggressive Analyst"

    def should_continue_debate(self, state: AgentState) -> str:
        """Determine if debate should continue."""
        if self.closed(state):
            return "Portfolio Manager"

        if (
            state["investment_debate_state"]["count"] >= 2 * self.max_debate_rounds
        ):  # max_debate_rounds turns each for bull and bear
            return "Research Manager"
        if state["investment_debate_state"]["current_response"].startswith("Bull"):
            return "Bear Researcher"
        return "Bull Researcher"

    def should_continue_risk_analysis(self, state: AgentState) -> str:
        """Determine if risk analysis should continue."""
        if self.closed(state):
            return "Portfolio Manager"
        if (
            state["risk_debate_state"]["count"] >= 3 * self.max_risk_discuss_rounds
        ):  # max_risk_discuss_rounds turns each for the three risk analysts
            return "Risk Manager"
        if state["risk_debate_state"]["latest_speaker"].startswith("Aggressive"):
            return "Conservative Analyst"
        if state["risk_debate_state"]["latest_speaker"].startswith("Conservative"):
            return "Neutral Analyst"
        return "Aggressive Analyst"

import logging
from collections import Counter
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from tradingagents.agents import (
    create_aggressive_debator,
    create_bear_researcher,
    create_bull_researcher,
    create_conservative_debator,
    create_fundamentals_analyst,
    create_market_analyst,
    create_neutral_debator,
    create_news_analyst,
    create_portfolio_manager,
    create_research_manager,
    create_risk_manager,
    create_trader,
)
from tradingagents.agents.analysts.turn import WRAP_UP
from tradingagents.agents.managers.portfolio_manager import stand_aside
from tradingagents.agents.state import AgentState
from tradingagents.llm_clients.factory import for_agent

from .analyst_execution import build_analyst_execution_plan
from .conditional_logic import ConditionalLogic

logger = logging.getLogger(__name__)

# Every target a shared conditional router can return. Each edge driven by the
# router maps all of them, so a fall-through return (e.g. under prompt/i18n/
# refactor drift in the speaker labels) can never hit a missing path_map entry
# and crash LangGraph mid-run (#1088).
DEBATE_PATH_MAP = {
    "Bull Researcher": "Bull Researcher",
    "Bear Researcher": "Bear Researcher",
    "Research Manager": "Research Manager",
    # Where a run goes when an agent's answer failed its contract: the
    # Portfolio Manager closes it as REVIEW without asking anyone else.
    "Portfolio Manager": "Portfolio Manager",
}
RISK_ANALYSIS_PATH_MAP = {
    "Aggressive Analyst": "Aggressive Analyst",
    "Conservative Analyst": "Conservative Analyst",
    "Neutral Analyst": "Neutral Analyst",
    "Risk Manager": "Risk Manager",
    # A closed run (see DEBATE_PATH_MAP), and a router that names the manager directly.
    "Portfolio Manager": "Portfolio Manager",
}


def _tools_or_done(state) -> str:
    """Route an analyst's turn: run its tool calls, or finish with its report."""
    return "tools" if state["messages"][-1].tool_calls else END


TRUNCATED_NOTE = (
    "\n\n[... {more:,} more characters withheld: this result is longer than one call may return. "
    "Ask for a narrower window or fewer items if you need the rest.]"
)


def clamp_tool_output(messages, limit: int):
    """Tool results longer than ``limit`` characters, cut and marked as cut.

    A model asked for years of daily prices, or many indicators over long
    windows, fills the context window with tool results and the call fails
    past the user message. A result is cut where it stands, and told so.
    """
    for message in messages:
        if isinstance(message, ToolMessage) and isinstance(message.content, str) and len(message.content) > limit:
            more = len(message.content) - limit
            message.content = message.content[:limit] + TRUNCATED_NOTE.format(more=more)
    return messages


def tool_history_chars(messages) -> int:
    """How much of the history is tool results, in characters."""
    return sum(len(m.content) for m in messages if isinstance(m, ToolMessage) and isinstance(m.content, str))


def _analyst_graph(spec, agent, max_tool_rounds: int, max_tool_output_chars: int = 16_000,
                   max_tool_history_chars: int = 160_000):
    """One analyst as a graph of its own: the model and its tools, on a private message history.

    It returns only its report and its verdict (verdicts merge by agent), so
    analysts running side by side never overwrite one another, and its tool calls never reach the other analysts' messages. After
    ``max_tool_rounds`` rounds of tool calls, or once its tool results hold more
    than ``max_tool_history_chars``, it is told to write its report, and that
    turn ends it whatever it answers, so a model that keeps calling tools cannot
    run the graph into its recursion limit or the model's context window. Each
    result is capped at ``max_tool_output_chars``.
    """
    output = TypedDict(f"{spec.key.capitalize()}Report", {spec.report_key: str, "verdicts": dict})
    graph = StateGraph(AgentState, output_schema=output)
    graph.add_node("agent", agent)
    graph.add_edge(START, "agent")
    if not spec.tools:
        graph.add_edge("agent", END)
        return graph.compile()

    def calls(messages):
        return [call["name"] for m in messages for call in (getattr(m, "tool_calls", None) or [])]

    def rounds(messages) -> int:
        return sum(1 for m in messages if getattr(m, "tool_calls", None))

    def more_or_wrap_up(state) -> str:
        messages = state["messages"]
        if rounds(messages) >= max_tool_rounds:
            return "wrap_up"
        if tool_history_chars(messages) > max_tool_history_chars:
            logger.warning("%s has %d characters of tool results, past its budget of %d; asking for its report",
                           spec.agent_node, tool_history_chars(messages), max_tool_history_chars)
            return "wrap_up"
        return "agent"

    def wrap_up(state):
        repeated = ", ".join(f"{name} x{n}" for name, n in Counter(calls(state["messages"])).most_common())
        logger.warning("%s is done with its tools after %d rounds (%s); asking for its report",
                       spec.agent_node, rounds(state["messages"]), repeated)
        return agent({**state, "messages": [*state["messages"], HumanMessage(WRAP_UP)]})

    tool_node = ToolNode(list(spec.tools))

    def run_tools(state):
        result = tool_node.invoke(state)
        clamp_tool_output(result["messages"], max_tool_output_chars)
        return result

    graph.add_node("tools", run_tools)
    graph.add_node("wrap_up", wrap_up)
    graph.add_conditional_edges("agent", _tools_or_done, ["tools", END])
    graph.add_conditional_edges("tools", more_or_wrap_up, ["agent", "wrap_up"])
    graph.add_edge("wrap_up", END)
    return graph.compile()


class GraphSetup:
    """Handles the setup and configuration of the agent graph."""

    def __init__(
        self,
        quick_thinking_llm: Any,
        deep_thinking_llm: Any,
        conditional_logic: ConditionalLogic,
        max_tool_rounds: int,
        max_tool_output_chars: int = 16_000,
        max_tool_history_chars: int = 160_000,
        config: dict | None = None,
    ):
        """Initialize with required components."""
        self.config = config or {}
        self.quick_thinking_llm = quick_thinking_llm
        self.deep_thinking_llm = deep_thinking_llm
        self.conditional_logic = conditional_logic
        self.max_tool_rounds = max_tool_rounds
        self.max_tool_output_chars = max_tool_output_chars
        self.max_tool_history_chars = max_tool_history_chars

    def setup_graph(
        self, selected_analysts=("market", "news", "fundamentals"), memory_node=None
    ):
        """Set up and compile the agent workflow graph.

        Args:
            selected_analysts (list): List of analyst types to include. Options are:
                - "market": Market analyst
                - "news": News analyst
                - "fundamentals": Fundamentals analyst
            memory_node: Node that settles past decisions and returns the run's
                ``past_context``. It runs alongside the analysts.
        """
        plan = build_analyst_execution_plan(selected_analysts)

        quick = lambda agent: for_agent(self.quick_thinking_llm, self.config, agent, "quick")   # noqa: E731
        deep = lambda agent: for_agent(self.deep_thinking_llm, self.config, agent, "deep")      # noqa: E731

        analyst_factories = {
            "market": lambda: create_market_analyst(quick("Market Analyst")),
            "news": lambda: create_news_analyst(quick("News Analyst")),
            "fundamentals": lambda: create_fundamentals_analyst(quick("Fundamentals Analyst")),
        }

        bull_researcher_node = create_bull_researcher(quick("Bull Researcher"))
        bear_researcher_node = create_bear_researcher(quick("Bear Researcher"))
        research_manager_node = create_research_manager(deep("Research Manager"))
        trader_node = create_trader(quick("Trader"))

        aggressive_analyst = create_aggressive_debator(quick("Aggressive Analyst"))
        neutral_analyst = create_neutral_debator(quick("Neutral Analyst"))
        conservative_analyst = create_conservative_debator(quick("Conservative Analyst"))
        risk_manager_node = create_risk_manager(deep("Risk Manager"))
        # The shadow is the deep tier's own model, with any settings of its own, never the Portfolio Manager's.
        shadow_llm = deep("Shadow Portfolio Manager") if self.config.get("shadow_portfolio_manager") else None
        portfolio_manager_node = create_portfolio_manager(deep("Portfolio Manager"), shadow_llm)

        workflow = StateGraph(AgentState)

        for spec in plan.specs:
            workflow.add_node(spec.agent_node,
                              _analyst_graph(spec, analyst_factories[spec.key](), self.max_tool_rounds,
                                             self.max_tool_output_chars, self.max_tool_history_chars))

        workflow.add_node("Bull Researcher", bull_researcher_node)
        workflow.add_node("Bear Researcher", bear_researcher_node)
        workflow.add_node("Research Manager", research_manager_node)
        workflow.add_node("Trader", trader_node)
        workflow.add_node("Aggressive Analyst", aggressive_analyst)
        workflow.add_node("Neutral Analyst", neutral_analyst)
        workflow.add_node("Conservative Analyst", conservative_analyst)
        workflow.add_node("Risk Manager", risk_manager_node)
        workflow.add_node("Portfolio Manager", portfolio_manager_node)
        workflow.add_node("Stand Aside", stand_aside)

        # The analysts work at the same time; the research debate starts once
        # every one of them has filed its report. The memory log settles past
        # decisions alongside them: only the Portfolio Manager reads its lessons.
        first_steps = [spec.agent_node for spec in plan.specs]
        if memory_node is not None:
            workflow.add_node("Memory Log", memory_node)
            first_steps.append("Memory Log")
        for node in first_steps:
            workflow.add_edge(START, node)
        workflow.add_edge(first_steps, "Bull Researcher")

        # Both research-debate edges share the complete DEBATE_PATH_MAP (#1088).
        for debate_node in ("Bull Researcher", "Bear Researcher"):
            workflow.add_conditional_edges(
                debate_node,
                self.conditional_logic.should_continue_debate,
                DEBATE_PATH_MAP,
            )
        # A Research Manager's Hold ends the run there (stop_on_research_hold):
        # nobody after it is asked, and the decision is a Hold in its name.
        workflow.add_conditional_edges("Research Manager", self.conditional_logic.after_research_manager,
                                       ["Trader", "Stand Aside", "Portfolio Manager"])
        workflow.add_edge("Stand Aside", END)
        workflow.add_conditional_edges("Trader", self.conditional_logic.after_trader,
                                       ["Aggressive Analyst", "Portfolio Manager"])
        # All three risk edges share the complete RISK_ANALYSIS_PATH_MAP (#1088).
        for risk_node in ("Aggressive Analyst", "Conservative Analyst", "Neutral Analyst"):
            workflow.add_conditional_edges(
                risk_node,
                self.conditional_logic.should_continue_risk_analysis,
                RISK_ANALYSIS_PATH_MAP,
            )

        workflow.add_edge("Risk Manager", "Portfolio Manager")
        workflow.add_edge("Portfolio Manager", END)

        return workflow

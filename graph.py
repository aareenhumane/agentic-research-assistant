from langgraph.graph import StateGraph, END

from state import AgentState
from nodes import planner_node, synthesizer_node, verifier_node
from config import MAX_RESEARCH_ITERATIONS


def should_continue_research(state: dict) -> str:
    if state.get("iteration", 0) >= MAX_RESEARCH_ITERATIONS:
        return "synthesize"
    if state.get("needs_more_research", False):
        return "continue_research"
    return "synthesize"


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("verifier", verifier_node)

    graph.set_entry_point("planner")

    graph.add_conditional_edges(
        "planner",
        should_continue_research,
        {
            "continue_research": "planner",
            "synthesize": "synthesizer",
        },
    )

    graph.add_edge("synthesizer", "verifier")
    graph.add_edge("verifier", END)

    return graph.compile()
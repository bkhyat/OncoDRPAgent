"""
LangGraph Workflow Assembly for the Multi-Agent Drug Response Prediction System.
"""

import logging
from langgraph.graph import StateGraph, START, END

from agents.state import AgentState
from graph.nodes import (
    parse_query_node,
    resolve_entities_node,
    disambiguation_node,
    execute_pipeline_node,
    gather_evidence_node,
    synthesize_report_node
)

logger = logging.getLogger(__name__)


def route_after_resolution(state: AgentState) -> str:
    """Conditional router deciding whether to ask for clarification or proceed with model."""
    if state.get("disambiguation_needed", False):
        return "disambiguation"
    return "execute_pipeline"


def build_drug_response_graph() -> StateGraph:
    """Constructs and returns the compiled multi-agent LangGraph workflow."""
    workflow = StateGraph(AgentState)

    # 1. Add Graph Nodes
    workflow.add_node("parse_query", parse_query_node)
    workflow.add_node("resolve_entities", resolve_entities_node)
    workflow.add_node("disambiguation", disambiguation_node)
    workflow.add_node("execute_pipeline", execute_pipeline_node)
    workflow.add_node("gather_evidence", gather_evidence_node)
    workflow.add_node("synthesize_report", synthesize_report_node)

    # 2. Add Fixed Edges
    workflow.add_edge(START, "parse_query")
    workflow.add_edge("parse_query", "resolve_entities")

    # 3. Add Conditional Edge for Disambiguation
    workflow.add_conditional_edges(
        "resolve_entities",
        route_after_resolution,
        {
            "disambiguation": "disambiguation",
            "execute_pipeline": "execute_pipeline"
        }
    )

    workflow.add_edge("disambiguation", END)
    workflow.add_edge("execute_pipeline", "gather_evidence")
    workflow.add_edge("gather_evidence", "synthesize_report")
    workflow.add_edge("synthesize_report", END)

    return workflow.compile()


# Global compiled app
app = build_drug_response_graph()


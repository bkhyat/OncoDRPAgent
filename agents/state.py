"""
State schema for the LangGraph Multi-Agent Drug Sensitivity Framework.
"""

from typing import TypedDict, Optional, List, Dict, Any
from langchain_core.messages import BaseMessage


class AgentState(TypedDict, total=False):
    # User Input & Intent
    user_query: str
    query_mode: str  # "single_prediction" | "drug_recommendation" | "comparative" | "clarification"
    cell_line_query: Optional[str]
    drug_query: Optional[str]
    drug_query_2: Optional[str]

    # Entity Resolution
    cell_line_resolved: Optional[Dict[str, Any]]
    drug_resolved: Optional[Dict[str, Any]]
    drug_resolved_2: Optional[Dict[str, Any]]
    disambiguation_needed: bool
    disambiguation_message: Optional[str]

    # Execution & Inference Data
    prediction_results: Optional[Dict[str, Any]]
    prediction_results_2: Optional[Dict[str, Any]]
    recommendation_results: Optional[List[Dict[str, Any]]]

    # Evidence Gathered by Domain Agents
    drug_evidence: Optional[Dict[str, Any]]
    drug_evidence_2: Optional[Dict[str, Any]]
    bio_evidence: Optional[Dict[str, Any]]

    # Final Synthesis & Report
    final_report: Optional[str]
    conflict_notes: Optional[str]
    citations: Optional[List[Dict[str, str]]]

    # LangChain message trace
    messages: List[BaseMessage]


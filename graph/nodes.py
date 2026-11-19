"""
Graph Node Definitions for the LangGraph Multi-Agent Drug Response Pipeline.
"""

import logging
from typing import Dict, Any

from agents.state import AgentState
from agents.orchestrator_agent import OrchestratorAgent
from agents.drug_agent import DrugAgent
from agents.bio_agent import BioAgent
from services.llm_service import get_llm

logger = logging.getLogger(__name__)


def get_agent_instances():
    """Helper to instantiate agents."""
    llm = get_llm()
    orchestrator = OrchestratorAgent(llm=llm)
    drug_agent = DrugAgent()
    bio_agent = BioAgent()
    return orchestrator, drug_agent, bio_agent


def parse_query_node(state: AgentState) -> Dict[str, Any]:
    """Node: Orchestrator parses user query into mode and candidate entities."""
    orchestrator, _, _ = get_agent_instances()
    user_query = state.get("user_query", "")
    parsed = orchestrator.parse_user_query(user_query)

    return {
        "query_mode": parsed["query_mode"],
        "cell_line_query": parsed["cell_line_query"],
        "drug_query": parsed["drug_query"],
        "drug_query_2": parsed.get("drug_query_2"),
        "disambiguation_needed": False,
        "disambiguation_message": None
    }


def resolve_entities_node(state: AgentState) -> Dict[str, Any]:
    """Node: Resolves cell line and drug identifiers across databases."""
    _, drug_agent, bio_agent = get_agent_instances()

    cell_query = state.get("cell_line_query")
    drug_query = state.get("drug_query")
    drug_query_2 = state.get("drug_query_2")
    mode = state.get("query_mode", "single_prediction")

    # 1. Resolve Cell Line
    cell_resolved = bio_agent.resolve_cell_line(cell_query) if cell_query else None

    # 2. Resolve Drug(s)
    drug_resolved = None
    drug_resolved_2 = None

    if mode in ["single_prediction", "comparative"]:
        drug_resolved = drug_agent.resolve_drug(drug_query) if drug_query else None
    if mode == "comparative":
        drug_resolved_2 = drug_agent.resolve_drug(drug_query_2) if drug_query_2 else None

    # Check Disambiguation Requirements
    disambig_needed = False
    disambig_msg = None

    if not cell_resolved:
        disambig_needed = True
        disambig_msg = (
            f"Unable to uniquely identify the cell line from input '{cell_query}'. "
            "Please confirm or provide the exact Cell Line Name (e.g. DOV13, 451Lu), "
            "COSMIC ID (e.g. 1479987), or Model ID (e.g. SIDM01240)."
        )
    elif mode == "single_prediction" and not drug_resolved:
        disambig_needed = True
        disambig_msg = (
            f"Cell line '{cell_resolved['cell_line_name']}' was successfully identified, "
            f"but the drug '{drug_query}' could not be resolved. "
            "Please specify a known drug name (e.g. Cisplatin, Talazoparib), "
            "a ChEMBL ID (e.g. CHEMBL523435), PubChem CID, or valid SMILES string."
        )
    elif mode == "comparative" and (not drug_resolved or not drug_resolved_2):
        disambig_needed = True
        unresolved = []
        if not drug_resolved:
            unresolved.append(f"Drug 1: '{drug_query}'")
        if not drug_resolved_2:
            unresolved.append(f"Drug 2: '{drug_query_2}'")
        disambig_msg = (
            f"Cell line '{cell_resolved['cell_line_name']}' was successfully identified, "
            f"but the following comparison candidate(s) could not be resolved: {', '.join(unresolved)}. "
            "Please provide recognized drug names, ChEMBL IDs, PubChem CIDs, or SMILES strings."
        )

    return {
        "cell_line_resolved": cell_resolved,
        "drug_resolved": drug_resolved,
        "drug_resolved_2": drug_resolved_2,
        "disambiguation_needed": disambig_needed,
        "disambiguation_message": disambig_msg
    }


def disambiguation_node(state: AgentState) -> Dict[str, Any]:
    """Node: Formulates user clarification response and halts workflow."""
    msg = state.get("disambiguation_message", "Please clarify your cell line or drug query.")
    report = f"### Clarification Required\n\n{msg}\n\n*Please provide the missing or corrected identifiers to proceed.*"
    return {
        "final_report": report
    }


def execute_pipeline_node(state: AgentState) -> Dict[str, Any]:
    """Node: Executes PathPCNet deep learning model and SHAP explainability."""
    _, _, bio_agent = get_agent_instances()
    mode = state.get("query_mode", "single_prediction")
    cell_resolved = state["cell_line_resolved"]

    if mode == "single_prediction":
        drug_resolved = state["drug_resolved"]
        pred_res = bio_agent.run_prediction_and_xai(
            cell_profile=cell_resolved,
            drug_smiles=drug_resolved["smiles"],
            drug_name=drug_resolved.get("name", "drug")
        )
        return {
            "prediction_results": pred_res,
            "prediction_results_2": None,
            "recommendation_results": None
        }
    elif mode == "comparative":
        drug_1 = state["drug_resolved"]
        drug_2 = state["drug_resolved_2"]
        pred_1 = bio_agent.run_prediction_and_xai(
            cell_profile=cell_resolved,
            drug_smiles=drug_1["smiles"],
            drug_name=drug_1.get("name", "drug1")
        )
        pred_2 = bio_agent.run_prediction_and_xai(
            cell_profile=cell_resolved,
            drug_smiles=drug_2["smiles"],
            drug_name=drug_2.get("name", "drug2")
        )
        return {
            "prediction_results": pred_1,
            "prediction_results_2": pred_2,
            "recommendation_results": None
        }
    else:
        # Drug recommendation mode: top 3 candidates
        top_candidates = bio_agent.run_recommendation(
            cell_profile=cell_resolved,
            top_n=3
        )
        return {
            "prediction_results": None,
            "prediction_results_2": None,
            "recommendation_results": top_candidates
        }


def gather_evidence_node(state: AgentState) -> Dict[str, Any]:
    """Node: Domain agents gather pharmacology, genomics, and PubMed literature."""
    _, drug_agent, bio_agent = get_agent_instances()
    mode = state.get("query_mode", "single_prediction")
    cell_resolved = state["cell_line_resolved"]

    if mode == "single_prediction":
        drug_resolved = state["drug_resolved"]
        pred_res = state.get("prediction_results", {})

        drug_ev = drug_agent.gather_drug_profile(drug_resolved)
        bio_ev = bio_agent.gather_biological_evidence(
            cell_profile=cell_resolved,
            drug_name=drug_resolved.get("name"),
            prediction_results=pred_res
        )
        return {
            "drug_evidence": drug_ev,
            "drug_evidence_2": None,
            "bio_evidence": bio_ev
        }
    elif mode == "comparative":
        d1 = state["drug_resolved"]
        d2 = state["drug_resolved_2"]
        p1 = state.get("prediction_results", {})
        p2 = state.get("prediction_results_2", {})

        d1_ev = drug_agent.gather_drug_profile(d1)
        d2_ev = drug_agent.gather_drug_profile(d2)
        bio_ev = bio_agent.gather_biological_evidence(
            cell_profile=cell_resolved,
            drug_name=d1.get("name"),
            prediction_results=p1
        )
        return {
            "drug_evidence": d1_ev,
            "drug_evidence_2": d2_ev,
            "bio_evidence": bio_ev
        }
    else:
        # Recommendation mode
        top_candidates = state.get("recommendation_results", [])
        profiled_candidates = drug_agent.profile_top_candidates(top_candidates)
        bio_ev = bio_agent.gather_biological_evidence(
            cell_profile=cell_resolved,
            drug_name=None,
            prediction_results=None
        )
        return {
            "recommendation_results": profiled_candidates,
            "drug_evidence": {"candidates": profiled_candidates},
            "bio_evidence": bio_ev
        }


def synthesize_report_node(state: AgentState) -> Dict[str, Any]:
    """Node: Orchestrator synthesizes final evidence-grounded report with conflict analysis."""
    orchestrator, _, _ = get_agent_instances()
    mode = state.get("query_mode", "single_prediction")
    cell_resolved = state["cell_line_resolved"]

    if mode == "single_prediction":
        drug_resolved = state["drug_resolved"]
        pred_res = state["prediction_results"]
        drug_ev = state["drug_evidence"]
        bio_ev = state["bio_evidence"]

        report = orchestrator.synthesize_single_prediction_report(
            cell_resolved=cell_resolved,
            drug_resolved=drug_resolved,
            pred_results=pred_res,
            drug_evidence=drug_ev,
            bio_evidence=bio_ev
        )
        return {"final_report": report}
    elif mode == "comparative":
        d1 = state["drug_resolved"]
        d2 = state["drug_resolved_2"]
        p1 = state["prediction_results"]
        p2 = state["prediction_results_2"]
        d1_ev = state["drug_evidence"]
        d2_ev = state["drug_evidence_2"]
        bio_ev = state["bio_evidence"]

        report = orchestrator.synthesize_comparative_report(
            cell_resolved=cell_resolved,
            drug_1_resolved=d1,
            drug_2_resolved=d2,
            pred_1=p1,
            pred_2=p2,
            drug_1_ev=d1_ev,
            drug_2_ev=d2_ev,
            bio_ev=bio_ev
        )
        return {"final_report": report}
    else:
        top_candidates = state["recommendation_results"]
        bio_ev = state["bio_evidence"]

        report = orchestrator.synthesize_recommendation_report(
            cell_resolved=cell_resolved,
            top_candidates=top_candidates,
            bio_evidence=bio_ev
        )
        return {"final_report": report}


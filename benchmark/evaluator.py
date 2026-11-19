"""
Publication-Grade Automated Evaluation Harness for Multi-Agent Precision Oncology Framework.
Executes benchmark queries through LangGraph state machine, extracts quantitative
agent performance metrics, verifies citations against NCBI Entrez API, and exports
statistical result summaries for academic publication.
"""

import os
import sys
import re
import json
import time
import argparse
import logging
from typing import Dict, Any, List, Optional
import requests
import pandas as pd

# Ensure project root in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from graph.workflow import app as agent_app

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("BenchmarkEvaluator")

BENCHMARK_DIR = os.path.join(PROJECT_ROOT, "benchmark")
DATASET_PATH = os.path.join(BENCHMARK_DIR, "benchmark_dataset.json")
RESULTS_JSON = os.path.join(BENCHMARK_DIR, "evaluation_results.json")
RESULTS_CSV = os.path.join(BENCHMARK_DIR, "evaluation_results.csv")


def verify_pmid_exists(pmid: str, timeout: int = 5) -> bool:
    """Verifies that a cited PubMed ID exists in the NCBI Entrez database."""
    try:
        url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id={pmid}&retmode=json"
        resp = requests.get(url, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json().get("result", {})
            return pmid in data and "error" not in data.get(pmid, {})
    except Exception as e:
        logger.warning(f"Error validating PMID {pmid}: {e}")
    return False


def evaluate_single_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """Runs a single benchmark item through the multi-agent graph and records metrics."""
    bid = item["benchmark_id"]
    task_type = item["task_type"]
    query = item["query"]
    cell_gt = item["cell_line"]
    drug1_gt = item.get("drug_1") or {}
    drug2_gt = item.get("drug_2") or {}

    logger.info(f"\n{'='*70}\n[Evaluating {bid}] ({task_type})\nQuery: \"{query}\"\n{'='*70}")

    start_time = time.time()
    result_state = {}
    error_msg = None

    try:
        result_state = agent_app.invoke({"user_query": query})
    except Exception as e:
        logger.error(f"Execution error on {bid}: {e}", exc_info=True)
        error_msg = str(e)

    elapsed = time.time() - start_time

    # 1. Intent Classification Metric
    predicted_mode = result_state.get("query_mode", "")
    intent_match = (
        (predicted_mode == task_type) or
        (task_type == "recommendation" and predicted_mode in ["recommendation", "drug_recommendation"]) or
        (task_type == "single_prediction" and predicted_mode in ["single_prediction", "prediction"]) or
        (task_type == "comparative" and predicted_mode == "comparative")
    )

    # 2. Cell Line Resolution Metric
    resolved_cell = result_state.get("cell_line_resolved") or {}
    expected_cell_name = cell_gt["cell_line_name"].lower()
    actual_cell_name = (resolved_cell.get("cell_line_name") or "").lower()
    cell_resolved_correct = (expected_cell_name == actual_cell_name) or (cell_gt["cosmic_id"] == resolved_cell.get("cosmic_id"))

    # 3. Drug 1 Resolution Metric
    drug1_resolved_correct = False
    resolved_drug1 = result_state.get("drug_resolved") or {}
    if task_type in ["single_prediction", "comparative"]:
        expected_d1 = drug1_gt.get("canonical_name", "").lower()
        actual_d1 = (resolved_drug1.get("name") or "").lower()
        # Match by name or PubChem CID
        drug1_resolved_correct = (expected_d1 == actual_d1) or (drug1_gt.get("pubchem_cid") == resolved_drug1.get("cid"))
    else:
        drug1_resolved_correct = True  # Not applicable for recommendation

    # 4. Drug 2 Resolution Metric (Comparative only)
    drug2_resolved_correct = False
    resolved_drug2 = result_state.get("drug_resolved_2") or {}
    if task_type == "comparative":
        expected_d2 = drug2_gt.get("canonical_name", "").lower()
        actual_d2 = (resolved_drug2.get("name") or "").lower()
        drug2_resolved_correct = (expected_d2 == actual_d2) or (drug2_gt.get("pubchem_cid") == resolved_drug2.get("cid"))
    else:
        drug2_resolved_correct = True

    # 5. Pipeline / Task Execution Completeness
    report_text = result_state.get("final_report", "")
    pipeline_success = bool(report_text and not result_state.get("disambiguation_needed"))

    # Persist report for qualitative inspection
    reports_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
    os.makedirs(reports_dir, exist_ok=True)
    if report_text:
        with open(os.path.join(reports_dir, f"{bid}.md"), "w", encoding="utf-8") as rf:
            rf.write(f"# Benchmark Report: {bid}\n**Task:** {task_type}\n**Query:** {query}\n\n" + report_text)

    # 6. Citation Verification Rate (CVR)
    cited_pmids = re.findall(r'PMID:\s*(\d+)', report_text, flags=re.IGNORECASE)
    valid_pmid_count = 0
    checked_pmids = list(set(cited_pmids))
    for pmid in checked_pmids:
        if verify_pmid_exists(pmid):
            valid_pmid_count += 1

    cvr = (valid_pmid_count / len(checked_pmids)) if checked_pmids else 1.0  # 1.0 if no citations needed

    record = {
        "benchmark_id": bid,
        "task_type": task_type,
        "query": query,
        "cell_line_gt": cell_gt["cell_line_name"],
        "cell_rep_type": cell_gt["representation_type"],
        "cell_rep_val": cell_gt["representation_value"],
        "drug1_gt": drug1_gt.get("canonical_name", "N/A"),
        "drug1_rep_type": drug1_gt.get("representation_type", "N/A"),
        "drug1_rep_val": drug1_gt.get("representation_value", "N/A"),
        "drug2_gt": drug2_gt.get("canonical_name", "N/A"),
        "drug2_rep_type": drug2_gt.get("representation_type", "N/A"),
        "drug2_rep_val": drug2_gt.get("representation_value", "N/A"),
        "predicted_mode": predicted_mode,
        "intent_match": intent_match,
        "actual_cell_name": resolved_cell.get("cell_line_name", "None"),
        "cell_resolved_correct": cell_resolved_correct,
        "actual_drug1_name": resolved_drug1.get("name", "None") if task_type in ["single_prediction", "comparative"] else "N/A",
        "drug1_resolved_correct": drug1_resolved_correct,
        "actual_drug2_name": resolved_drug2.get("name", "None") if task_type == "comparative" else "N/A",
        "drug2_resolved_correct": drug2_resolved_correct,
        "pipeline_success": pipeline_success,
        "elapsed_seconds": round(elapsed, 2),
        "total_citations_cited": len(checked_pmids),
        "valid_citations_verified": valid_pmid_count,
        "cvr": round(cvr, 4),
        "report_length_chars": len(report_text),
        "error": error_msg
    }

    logger.info(
        f"Result {bid}: Intent={intent_match} | CellRes={cell_resolved_correct} | "
        f"Drug1Res={drug1_resolved_correct} | Success={pipeline_success} | CVR={cvr:.2f} | Time={elapsed:.1f}s"
    )

    return record


def run_evaluation(selected_ids: Optional[List[str]] = None) -> pd.DataFrame:
    """Executes the benchmark evaluation harness across specified items."""
    with open(DATASET_PATH, "r") as f:
        dataset = json.load(f)

    if selected_ids:
        items_to_run = [it for it in dataset if it["benchmark_id"] in selected_ids]
    else:
        items_to_run = dataset

    logger.info(f"Starting Multi-Agent Evaluation on {len(items_to_run)} items...")

    records = []
    for item in items_to_run:
        rec = evaluate_single_item(item)
        records.append(rec)

    # Save outputs
    with open(RESULTS_JSON, "w") as f:
        json.dump(records, f, indent=2)

    df_res = pd.DataFrame(records)
    df_res.to_csv(RESULTS_CSV, index=False)

    print_summary_table(df_res)
    return df_res


def print_summary_table(df: pd.DataFrame):
    """Prints a clean publication-ready summary table."""
    total = len(df)
    intent_acc = df["intent_match"].mean() * 100
    cell_acc = df["cell_resolved_correct"].mean() * 100
    drug1_acc = df[df["task_type"] != "recommendation"]["drug1_resolved_correct"].mean() * 100
    e2e_sr = df["pipeline_success"].mean() * 100
    mean_cvr = df["cvr"].mean() * 100
    avg_latency = df["elapsed_seconds"].mean()

    print("\n" + "="*80)
    print("        ACADEMIC MULTI-AGENT BENCHMARK EVALUATION SUMMARY")
    print("="*80)
    print(f"Total Benchmark Cases Evaluated : {total}")
    print(f"Task Intent Classification Acc  : {intent_acc:.2f}%")
    print(f"Cell Line Resolution Accuracy   : {cell_acc:.2f}%")
    print(f"Drug Entity Resolution Accuracy : {drug1_acc:.2f}%")
    print(f"Citation Verification Rate (CVR): {mean_cvr:.2f}%")
    print(f"End-to-End Task Success Rate    : {e2e_sr:.2f}%")
    print(f"Mean Execution Latency          : {avg_latency:.2f}s per query")
    print("="*80)

    print("\nBreakdown by Task Type:")
    task_grp = df.groupby("task_type").agg(
        Count=("benchmark_id", "count"),
        Intent_Acc=("intent_match", lambda x: f"{x.mean()*100:.1f}%"),
        Cell_Acc=("cell_resolved_correct", lambda x: f"{x.mean()*100:.1f}%"),
        Success_Rate=("pipeline_success", lambda x: f"{x.mean()*100:.1f}%"),
        Mean_CVR=("cvr", lambda x: f"{x.mean()*100:.1f}%"),
        Mean_Time=("elapsed_seconds", lambda x: f"{x.mean():.1f}s")
    )
    print(task_grp.to_string())

    print("\nBreakdown by Cell Line Representation:")
    cell_grp = df.groupby("cell_rep_type").agg(
        Count=("benchmark_id", "count"),
        Cell_Resolution_Acc=("cell_resolved_correct", lambda x: f"{x.mean()*100:.1f}%")
    )
    print(cell_grp.to_string())
    print("="*80 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Agent Benchmark Evaluator")
    parser.add_argument("--ids", nargs="+", help="Specific benchmark IDs to run (e.g. BENCH-001 BENCH-026)")
    parser.add_argument("--representative", action="store_true", help="Run a representative subset across all 3 tasks")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print prompt and agent response in terminal for LLM calls")
    args = parser.parse_args()

    if args.verbose:
        from config import get_config
        get_config().set_verbose(True)

    # Representative test cases covering diverse representations across all 3 tasks in Lung Cancer:
    REPRESENTATIVE_IDS = [
        "BENCH-017",  # Task 1: Name + Name (NCI-H1993 + Savolitinib - Sensitive)
        "BENCH-021",  # Task 1: Name + Trade Synonym (NCI-H3122 + Xalkori - Sensitive)
        "BENCH-002",  # Task 1: Model ID + Trade Synonym (SIDM00320 + MLN8237 - Sensitive)
        "BENCH-007",  # Task 1: COSMIC ID + Name (724878 + Lapatinib - Resistant)
        "BENCH-041",  # Task 2: Comparative (NCI-H1993: Savolitinib vs WIKI4 - Paired Sensitive vs Resistant)
        "BENCH-049"   # Task 3: Recommendation (Screening catalog for VMRC-LCD)
    ]

    target_ids = None
    if args.ids:
        target_ids = args.ids
    elif args.representative:
        target_ids = REPRESENTATIVE_IDS

    run_evaluation(target_ids)

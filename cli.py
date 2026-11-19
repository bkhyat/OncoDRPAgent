"""
Interactive CLI for the Multi-Agent Drug Sensitivity Prediction & Recommendation System.
Usage:
    python cli.py --query "Predict response of DOV13 to Cisplatin"
    python cli.py --query "Recommend a drug for SIDM01240" --verbose
    python cli.py --interactive
"""

import os
import sys
import argparse
import logging

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import get_config
from graph.workflow import app

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("cli")


def run_query(query_text: str):
    """Executes a user query through the LangGraph multi-agent system."""
    cfg = get_config()
    print("\n" + "=" * 80)
    print(f"🔬 USER QUERY: {query_text}")
    print(f"⚙️  ACTIVE CONFIG: Provider={cfg.provider} | Verbose={cfg.verbose}")
    print("=" * 80)

    initial_state = {
        "user_query": query_text,
        "messages": []
    }

    try:
        final_state = app.invoke(initial_state)

        # 1. Summary of Resolution
        mode = final_state.get("query_mode", "N/A")
        cell_res = final_state.get("cell_line_resolved")
        drug_res = final_state.get("drug_resolved")
        drug_res_2 = final_state.get("drug_resolved_2")
        disambig = final_state.get("disambiguation_needed", False)

        print("\n--- [AGENT EXECUTION SUMMARY] ---")
        print(f"• Execution Mode: {mode}")
        if cell_res:
            print(f"• Resolved Cell Line: {cell_res['cell_line_name']} (COSMIC ID: {cell_res['cosmic_id']}, Cancer: {cell_res['cancer_type']})")
        if drug_res:
            print(f"• Resolved Drug 1: {drug_res.get('name')} (SMILES: {str(drug_res.get('smiles'))[:35]}...)")
        if drug_res_2:
            print(f"• Resolved Drug 2: {drug_res_2.get('name')} (SMILES: {str(drug_res_2.get('smiles'))[:35]}...)")

        if disambig:
            print("\n⚠️  CLARIFICATION / DISAMBIGUATION REQUIRED:")
            print(final_state.get("final_report"))
            return final_state

        # 2. Quantitative Results
        pred = final_state.get("prediction_results")
        if pred:
            print(f"\n🎯 MODEL PREDICTION: ln(IC50) = {pred['ln_ic50']:.4f} | IC50 = {pred['ic50']:.4f} µM -> Call: [{pred['sensitivity_call']}]")
            print("Top Contributing Pathways:")
            for p in pred["top_pathways"][:3]:
                print(f"   - {p['pathway']}: {p['combined_score']:+.4f} ({p['direction']})")
            print("Top Contributing Genes:")
            for g in pred["top_genes"][:3]:
                print(f"   - {g['gene']}: {g['combined_score']:+.4f} ({g['direction']})")

        rec = final_state.get("recommendation_results")
        if rec:
            print("\n💊 TOP 3 RECOMMENDED DRUGS (Most Potent):")
            for c in rec:
                print(f"   Rank {c['rank']}: {c['drug_name']} (ID: {c['drug_id']}) -> Predicted IC50: {c['predicted_ic50']} µM")

        # 3. Evidence-Grounded Final Report
        report = final_state.get("final_report")
        if report:
            print("\n" + "=" * 80)
            print("📑 SYNTHESIZED EVIDENCE-GROUNDED REPORT:")
            print("=" * 80)
            print(report)
            print("=" * 80)

        return final_state

    except Exception as e:
        logger.error(f"Error running pipeline: {e}", exc_info=True)
        return None


def main():
    parser = argparse.ArgumentParser(description="Multi-Agent Drug Sensitivity System")
    parser.add_argument("--query", "-q", type=str, help="Natural language query to execute")
    parser.add_argument("--interactive", "-i", action="store_true", help="Launch interactive CLI loop")
    parser.add_argument("--provider", type=str, choices=["gemini", "ollama"], help="Force LLM provider")
    parser.add_argument("--model", type=str, help="Override LLM model name")
    parser.add_argument("--api-key", type=str, help="Set Gemini API Key")
    parser.add_argument("--verbose", "-v", action="store_true", default=None, help="Enable verbose terminal logging of prompts and agent responses")
    parser.add_argument("--no-verbose", action="store_false", dest="verbose", help="Disable verbose terminal logging")

    args = parser.parse_args()
    cfg = get_config()

    if args.verbose is not None:
        cfg.set_verbose(args.verbose)
    if args.provider:
        cfg.set_provider(args.provider)
    if args.model:
        if (args.provider or cfg.provider) == "gemini":
            cfg.gemini_model = args.model
            os.environ["GEMINI_MODEL"] = args.model
        else:
            cfg.set_ollama_model(args.model)
    if args.api_key:
        cfg.set_gemini_api_key(args.api_key)

    if args.query:
        run_query(args.query)
    elif args.interactive:
        print("\n🚀 Welcome to the Multi-Agent Drug Sensitivity Framework (LangGraph + PathPCNet)")
        print(f"Loaded config from config.yaml / .env (Provider: {cfg.provider}, Verbose: {cfg.verbose})")
        print("Type your query below or type 'exit' to quit.\n")
        while True:
            try:
                user_q = input("\n🧬 Enter Query: ").strip()
                if user_q.lower() in ["exit", "quit", "q"]:
                    print("Exiting. Goodbye!")
                    break
                if not user_q:
                    continue
                run_query(user_q)
            except (KeyboardInterrupt, EOFError):
                break
    else:
        print("No query provided. Run with --query or --interactive.")
        parser.print_help()


if __name__ == "__main__":
    main()

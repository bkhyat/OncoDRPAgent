"""
Integration Test Suite for Multi-Agent Drug Response Framework.
Runs automated tests across all 4 target examples and ambiguity handling.
"""

import os
import sys
import unittest

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from graph.workflow import app
from config import get_config
from tools.pubchem_tool import PubChemTool
from tools.chembl_tool import ChEMBLTool
from tools.opentargets_tool import OpenTargetsTool
from tools.pubmed_tool import PubMedTool
from agents.drug_agent import DrugAgent
from agents.bio_agent import BioAgent


class TestMultiAgentSystem(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Configure fast local model via config manager
        cls.cfg = get_config()
        cls.cfg.set_ollama_model("llama3.2:1b")

    def test_01_tools_connectivity(self):
        """Tests that external APIs and data utilities respond."""
        # PubChem
        pc = PubChemTool.get_compound_by_name("Cisplatin")
        self.assertIsNotNone(pc)
        self.assertEqual(pc["cid"], 5702198)

        # ChEMBL / UniChem
        ch = ChEMBLTool.resolve_chembl_id("ChemBL 523435")
        self.assertIsNotNone(ch)
        self.assertEqual(ch["cid"], 24825779)

        # Open Targets
        ot = OpenTargetsTool.search_drug_by_name("Talazoparib")
        self.assertIsNotNone(ot)
        self.assertEqual(ot["name"], "TALAZOPARIB")

        # PubMed
        lit = PubMedTool.search_pair_literature("Cisplatin", "DOV13", max_results=1)
        self.assertGreaterEqual(len(lit), 1)

    def test_02_example_1_dov13_cisplatin(self):
        """Query 1: Predict response of DOV13 to Cisplatin."""
        res = app.invoke({"user_query": "Predict response of DOV13 (cell line) to Cisplatin (drug)"})
        self.assertEqual(res["query_mode"], "single_prediction")
        self.assertEqual(res["cell_line_resolved"]["cell_line_name"], "DOV13")
        self.assertEqual(res["drug_resolved"]["name"], "Cisplatin")
        self.assertFalse(res["disambiguation_needed"])
        self.assertIn("ic50", res["prediction_results"])
        self.assertIsNotNone(res["final_report"])

    def test_03_example_2_dov13_smiles(self):
        """Query 2: How does dov13 respond to CN1C... (Talazoparib SMILES)."""
        smiles = "CN1C(=NC=N1)[C@@H]2[C@H](N=C3C=C(C=C4C3=C2NNC4=O)F)C5=CC=C(C=C5)F"
        res = app.invoke({"user_query": f"How does dov13 respond to {smiles}"})
        self.assertEqual(res["query_mode"], "single_prediction")
        self.assertEqual(res["cell_line_resolved"]["cell_line_name"], "DOV13")
        self.assertEqual(res["drug_resolved"]["name"], "Talazoparib")
        self.assertFalse(res["disambiguation_needed"])
        self.assertIn("ic50", res["prediction_results"])

    def test_04_example_3_recommendation(self):
        """Query 3: Recommend a drug for SIDM01240 (Model ID)."""
        res = app.invoke({"user_query": "Recommend a drug for SIDM01240 (Model ID)"})
        self.assertEqual(res["query_mode"], "drug_recommendation")
        self.assertEqual(res["cell_line_resolved"]["cell_line_name"], "451Lu")
        self.assertFalse(res["disambiguation_needed"])
        recs = res["recommendation_results"]
        self.assertEqual(len(recs), 3)
        self.assertIn("predicted_ic50", recs[0])

    def test_05_example_4_cosmic_and_chembl(self):
        """Query 4: How does 1287706 respond to ChemBL 523435."""
        res = app.invoke({"user_query": "How does 1287706 respond to ChemBL 523435"})
        self.assertEqual(res["query_mode"], "single_prediction")
        self.assertEqual(res["cell_line_resolved"]["cell_line_name"], "451Lu")
        self.assertEqual(res["drug_resolved"]["cid"], 24825779)
        self.assertFalse(res["disambiguation_needed"])
        self.assertIn("ic50", res["prediction_results"])

    def test_06_disambiguation(self):
        """Ambiguity test: invalid cell line."""
        res = app.invoke({"user_query": "Predict response of NonExistentCellLine99 to Cisplatin"})
        self.assertTrue(res["disambiguation_needed"])
        self.assertIn("Clarification Required", res["final_report"])

    def test_07_becker_docetaxel_question(self):
        """Query 5: Is Becker resistant to Docetaxel? (Question phrasing with catalog matching)."""
        res = app.invoke({"user_query": "Is Becker resistant to Docetaxel?"})
        self.assertEqual(res["query_mode"], "single_prediction")
        self.assertEqual(res["cell_line_resolved"]["cell_line_name"].lower(), "becker")
        self.assertEqual(res["drug_resolved"]["name"].lower(), "docetaxel")
        self.assertFalse(res["disambiguation_needed"])
        self.assertIn("ic50", res["prediction_results"])
        self.assertIsNotNone(res["final_report"])

    def test_08_config_and_verbose_mode(self):
        """Verifies config loading, default verbose=False, and verbose terminal callback behavior."""
        from services.llm_service import get_llm, VerboseTerminalCallback
        cfg = get_config()
        self.assertIsNotNone(cfg.provider)
        self.assertFalse(cfg.verbose)  # Default is False

        # Non-verbose LLM should have no verbose terminal callback
        llm_quiet = get_llm(verbose=False)
        self.assertFalse(any(isinstance(cb, VerboseTerminalCallback) for cb in getattr(llm_quiet, "callbacks", []) or []))

        # Verbose LLM should attach VerboseTerminalCallback
        llm_verbose = get_llm(verbose=True)
        self.assertTrue(any(isinstance(cb, VerboseTerminalCallback) for cb in getattr(llm_verbose, "callbacks", []) or []))


if __name__ == "__main__":
    unittest.main()


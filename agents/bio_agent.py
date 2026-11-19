"""
Biological Interpretation Agent: Responsible for Multi-Omics, Genomics, XAI Execution,
and Biological Contextualization.
"""

import os
import sys
import logging
from typing import Dict, Any, Optional, List, Union

# Ensure data directory is on path for data_utils
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
if DATA_DIR not in sys.path:
    sys.path.insert(0, DATA_DIR)

from data_utils import CellLineDataManager
from tools.pipeline_tool import PipelineTool
from tools.pubmed_tool import PubMedTool

logger = logging.getLogger(__name__)


class BioAgent:
    """Specialized agent for cell line genomics, multi-omics data, and XAI biological interpretation."""

    def __init__(self):
        self.data_manager = CellLineDataManager.get_instance()
        self.pipeline_tool = PipelineTool.get_instance()

    def resolve_cell_line(self, query: Union[str, int]) -> Optional[Dict[str, Any]]:
        """
        Resolves cell line identifier across:
        - COSMIC ID (int or str e.g. '1287706', 'COSMIC 1479987')
        - Model ID (e.g. 'SIDM01240', 'SIDM00969')
        - Cell Line Name (e.g. 'DOV13', '451Lu', 'dov13')
        Returns profile dictionary including cached omics path and genomic alterations.
        """
        if query is None:
            return None
        try:
            profile = self.data_manager.get_cell_line_profile(query)
            return profile
        except KeyError:
            logger.warning(f"Cell line '{query}' could not be resolved.")
            return None
        except Exception as e:
            logger.error(f"Error resolving cell line '{query}': {e}")
            return None

    def run_prediction_and_xai(
        self,
        cell_profile: Dict[str, Any],
        drug_smiles: str,
        drug_name: str
    ) -> Dict[str, Any]:
        """
        Executes PathPCNet and SHAP DeepExplainer for the resolved cell line and drug.
        Returns predicted IC50, top 10 pathways, top 10 genes, and plot paths.
        """
        omics_path = cell_profile["omics_path"]
        cell_name = cell_profile["cell_line_name"]

        pred_res = self.pipeline_tool.run_single_prediction(
            omics_data_path=omics_path,
            drug_smiles=drug_smiles,
            drug_name=drug_name,
            cell_line_name=cell_name
        )
        return pred_res

    def run_recommendation(
        self,
        cell_profile: Dict[str, Any],
        top_n: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Executes batch inference across all 182 drugs for the resolved cell line.
        Returns the top 3 lowest IC50 compounds.
        """
        omics_path = cell_profile["omics_path"]
        rec_res = self.pipeline_tool.run_drug_recommendation(
            omics_data_path=omics_path,
            top_n=top_n
        )
        return rec_res

    def gather_biological_evidence(
        self,
        cell_profile: Dict[str, Any],
        drug_name: Optional[str] = None,
        prediction_results: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Gathers evidence across:
        1. Baseline genomic profile (mutations, amplifications, deletions).
        2. Cell line & cancer type PubMed literature.
        3. Cell line + drug pair PubMed literature.
        4. Top XAI pathways & genes PubMed literature.
        """
        cell_name = cell_profile["cell_line_name"]
        cancer_type = cell_profile["cancer_type"]
        genomic_features = cell_profile.get("genomic_features", {})

        # 1. Cell line / cancer type literature
        cell_lit = PubMedTool.search_cell_line_literature(cell_name, cancer_type, max_results=3)

        # 2. Pair literature (if drug provided)
        pair_lit = []
        if drug_name:
            pair_lit = PubMedTool.search_pair_literature(drug_name, cell_name, max_results=3)

        # 3. Top XAI pathways and genes literature
        xai_lit = []
        if prediction_results:
            top_genes = [g["gene"] for g in prediction_results.get("top_genes", [])[:3]]
            top_paths = [p["pathway"] for p in prediction_results.get("top_pathways", [])[:3]]
            xai_lit = PubMedTool.search_xai_literature(
                genes=top_genes,
                pathways=top_paths,
                cancer_type=cancer_type,
                drug_name=drug_name,
                max_results=3
            )

        return {
            "cell_line_name": cell_name,
            "cancer_type": cancer_type,
            "tissue": cell_profile.get("tissue"),
            "genomic_features": genomic_features,
            "cell_literature": cell_lit,
            "pair_literature": pair_lit,
            "xai_literature": xai_lit
        }


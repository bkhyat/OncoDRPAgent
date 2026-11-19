"""
Prediction Pipeline Tool.
Wraps PathPCNet inference, SHAP XAI extraction, and batch drug recommendation.
"""

import os
import logging
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import pipeline

logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "static", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


class PipelineTool:
    """Singleton service for PathPCNet model execution and SHAP explainability."""
    _instance: Optional["PipelineTool"] = None

    def __init__(self):
        self.transform_path = os.path.join(DATA_DIR, "input_transformation.joblib")
        self.background_path = os.path.join(DATA_DIR, "background.npy")
        self.checkpoint_path = os.path.join(DATA_DIR, "checkpoints", "EXP+CNV+MUT_PC1_final.pt")
        self.drug_list_path = os.path.join(DATA_DIR, "drug_smiles.csv")

        self.input_transformation = None
        self.drug_list_df = None
        self.background = None
        self.model = None
        self._is_loaded = False

    @classmethod
    def get_instance(cls) -> "PipelineTool":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def load_resources(self):
        """Loads transformation bundle, background sample, drug list, and PyTorch model."""
        if self._is_loaded:
            return

        logger.info("Loading PathPCNet weights and SHAP background...")
        self.input_transformation = pipeline.load_input_transformation(self.transform_path)
        self.drug_list_df = pipeline.load_drug_list(self.drug_list_path)
        self.background = pipeline.load_background(self.background_path)

        # Compute input dimension (256 fingerprint bits + PCA pathway components)
        dim = 256
        for modality in self.input_transformation["pca"]:
            for pathway in self.input_transformation["pca"][modality]:
                dim += self.input_transformation["pca"][modality][pathway]["pca"].n_components

        self.model = pipeline.load_model(dim, self.checkpoint_path)
        self._is_loaded = True
        logger.info("PathPCNet resources loaded successfully.")

    def run_single_prediction(
        self,
        omics_data_path: str,
        drug_smiles: str,
        drug_name: str = "drug",
        cell_line_name: str = "cell_line"
    ) -> Dict[str, Any]:
        """
        Executes single drug inference and SHAP explainability.
        Returns predicted IC50, formatted top pathways, top genes, and saved plot paths.
        """
        self.load_resources()

        raw_result = pipeline.run_pipeline(
            input_transformation=self.input_transformation,
            drug_smiles=drug_smiles,
            omics_data_path=omics_data_path,
            model=self.model,
            background=self.background
        )

        # Save figures to static/plots
        clean_drug = "".join(c if c.isalnum() else "_" for c in drug_name)[:20]
        clean_cell = "".join(c if c.isalnum() else "_" for c in cell_line_name)[:20]

        drug_plot_path = os.path.join(PLOTS_DIR, f"{clean_cell}_{clean_drug}_drug_shap.png")
        path_plot_path = os.path.join(PLOTS_DIR, f"{clean_cell}_{clean_drug}_pathway_shap.png")
        gene_plot_path = os.path.join(PLOTS_DIR, f"{clean_cell}_{clean_drug}_gene_shap.png")

        try:
            raw_result["drug_cont_fig"].savefig(drug_plot_path, bbox_inches="tight")
            plt.close(raw_result["drug_cont_fig"])
            raw_result["pathway_fig"].savefig(path_plot_path, bbox_inches="tight")
            plt.close(raw_result["pathway_fig"])
            raw_result["gene_fig"].savefig(gene_plot_path, bbox_inches="tight")
            plt.close(raw_result["gene_fig"])
        except Exception as e:
            logger.warning(f"Plot saving error: {e}")

        # Format Top Pathways
        pathways_df = raw_result["top_pathways"]
        top_pathways = []
        for _, row in pathways_df.iterrows():
            comb = float(row.get("combined", 0.0))
            direction = "Resistance" if comb > 0 else "Sensitivity"
            p_name = str(row.get("index", "")).replace("PID_", "")
            top_pathways.append({
                "pathway": p_name,
                "combined_score": round(comb, 4),
                "direction": direction,
                "cnv": round(float(row.get("CNV", 0.0)), 4),
                "exp": round(float(row.get("EXP", 0.0)), 4),
                "mut": round(float(row.get("MUT", 0.0)), 4)
            })

        # Format Top Genes
        genes_df = raw_result["top_genes"]
        top_genes = []
        for _, row in genes_df.iterrows():
            comb = float(row.get("combined", 0.0))
            direction = "Resistance" if comb > 0 else "Sensitivity"
            g_name = str(row.get("index", ""))
            top_genes.append({
                "gene": g_name,
                "combined_score": round(comb, 4),
                "direction": direction,
                "cnv": round(float(row.get("CNV", 0.0)), 4),
                "exp": round(float(row.get("EXP", 0.0)), 4),
                "mut": round(float(row.get("MUT", 0.0)), 4)
            })

        ic50_val = float(raw_result["ic50"])
        ln_ic50_val = float(raw_result["ln_ic50"])

        # Sensitive if IC50 < 8.0 uM (standard GDSC/clinical micromolar cutoff)
        sensitivity_call = "Sensitive" if ic50_val < 8.0 else "Resistant"

        return {
            "ic50": round(ic50_val, 4),
            "ln_ic50": round(ln_ic50_val, 4),
            "sensitivity_call": sensitivity_call,
            "top_pathways": top_pathways,
            "top_genes": top_genes,
            "plots": {
                "drug_shap": drug_plot_path,
                "pathway_shap": path_plot_path,
                "gene_shap": gene_plot_path
            }
        }

    def run_drug_recommendation(
        self,
        omics_data_path: str,
        top_n: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Scores all 182 drugs in drug_smiles.csv and returns top N most potent (lowest IC50).
        """
        self.load_resources()

        ranked_df = pipeline.predict_all_drugs(
            input_transformation=self.input_transformation,
            drug_list_df=self.drug_list_df,
            smiles_col="SMILES",
            omics_data_path=omics_data_path,
            model=self.model
        )

        top_candidates = []
        for idx, row in ranked_df.head(top_n).iterrows():
            top_candidates.append({
                "rank": idx + 1,
                "drug_id": int(row["drug_id"]),
                "drug_name": str(row["drug_name"]),
                "smiles": str(row["SMILES"]),
                "predicted_ic50": round(float(row["predicted_ic50"]), 4),
                "predicted_ln_ic50": round(float(np.log(max(row["predicted_ic50"], 1e-9))), 4)
            })

        return top_candidates


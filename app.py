"""
Drug Sensitivity Prediction Dashboard
======================================
Two modes:

1. Single drug prediction — upload an omics CSV, pick a drug, see the
   predicted IC50 plus three SHAP-based explanation figures.
2. Drug recommendation — upload an omics CSV only. The model scores every
   drug in the reference list, and the top 3 lowest (most sensitive)
   predicted IC50 candidates are shown. Click any of them to see the same
   explanation figures for that drug.

Run with:
    streamlit run app.py

Expects these files to exist (paths are editable in the sidebar):
    out-demo/input_transformation.joblib
    out-demo/drug_smiles.csv
    out-demo/background.npy
    out-demo/checkpoints/EXP+CNV+MUT_PC1_final.pt
"""

import os
import hashlib
import tempfile
from pathlib import Path

import streamlit as st

import pipeline

st.set_page_config(page_title="Drug Sensitivity Dashboard", layout="wide")

# --------------------------------------------------------------------------
# Cached loaders — these only re-run when the given path/args change
# --------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading input transformation...")
def get_input_transformation(path):
    return pipeline.load_input_transformation(path)


@st.cache_data(show_spinner="Loading drug list...")
def get_drug_list(path):
    return pipeline.load_drug_list(path)


@st.cache_resource(show_spinner="Loading SHAP background sample...")
def get_background(path):
    return pipeline.load_background(path)


@st.cache_resource(show_spinner="Loading model...")
def get_model(input_dim, path):
    return pipeline.load_model(input_dim, path)


def compute_input_dim(input_transformation):
    """256 drug fingerprint bits + PCA components across all modalities/pathways."""
    dim = 256
    for modality in input_transformation["pca"]:
        for pathway in input_transformation["pca"][modality]:
            dim += input_transformation["pca"][modality][pathway]["pca"].n_components
    return dim


def write_temp_csv(file_bytes):
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        tmp.write(file_bytes)
        return tmp.name


def render_explanation_grid(result):
    """2x2 layout: drug molecule diagram spans the top row, pathway
    contribution bottom-left, gene contribution bottom-right."""
    st.metric("Predicted IC50", f"{result['ic50']:.4f}μM")

    st.markdown("##### Drug contribution")
    st.pyplot(result["drug_cont_fig"], use_container_width=True)

    bottom_left, bottom_right = st.columns(2)
    with bottom_left:
        st.markdown("##### Pathway contribution")
        st.pyplot(result["pathway_fig"], use_container_width=True)
    with bottom_right:
        st.markdown("##### Gene contribution")
        st.pyplot(result["gene_fig"], use_container_width=True)


def run_and_cache_explanation(cache_key, drug_label, drug_smiles, file_bytes,
                               input_transformation, background, checkpoint_path):
    """Runs the full SHAP explanation pipeline for one drug, caching the
    result in session_state so re-selecting the same drug is instant."""
    if "results_cache" not in st.session_state:
        st.session_state["results_cache"] = {}
    results_cache = st.session_state["results_cache"]

    if cache_key not in results_cache:
        with st.spinner(f"Running model for {drug_label}..."):
            tmp_path = write_temp_csv(file_bytes)
            try:
                input_dim = compute_input_dim(input_transformation)
                model = get_model(input_dim, checkpoint_path)
                result = pipeline.run_pipeline(
                    input_transformation=input_transformation,
                    drug_smiles=drug_smiles,
                    omics_data_path=tmp_path,
                    model=model,
                    background=background,
                )
                results_cache[cache_key] = result
            except Exception as e:
                st.error(f"Pipeline failed: {e}")
                return None
            finally:
                Path(tmp_path).unlink(missing_ok=True)

    return results_cache[cache_key]


# --------------------------------------------------------------------------
# Sidebar: paths, mode, omics upload
# --------------------------------------------------------------------------

st.sidebar.header("Model & Reference Files")
with st.sidebar.expander("File paths", expanded=False):
    transformation_path = st.text_input(
        "input_transformation.joblib", value="data/input_transformation.joblib"
    )
    drug_list_path = st.text_input("drug_smiles.csv", value="data/drug_smiles.csv")
    background_path = st.text_input("background.npy", value="data/background.npy")
    checkpoint_path = st.text_input(
        "model checkpoint (.pt)",
        value="data/checkpoints/EXP+CNV+MUT_PC1_final.pt",
    )

st.sidebar.header("1. Choose mode")
mode = st.sidebar.radio(
    "Mode",
    ["AI Multi-Agent Copilot", "Single drug prediction", "Drug recommendation"],
    label_visibility="collapsed",
)

st.sidebar.header("2. Upload omics data")
sample_csv_path = "data/sample_data_CESC_COSMIC_ID_906824.csv"
if os.path.exists(sample_csv_path):
    with open(sample_csv_path, "rb") as f:
        st.sidebar.download_button(
            label="📥 Download Sample CSV",
            data=f,
            file_name="sample_omics.csv",
            mime="text/csv",
            help="Download an example file showing the expected input format."
        )
omics_file = st.sidebar.file_uploader(
    "Omics CSV (expects a 'Data_Modality' column with exp/mut/cnv rows)",
    type=["csv"],
)

# --------------------------------------------------------------------------
# Load reference files (fails gracefully with a clear message if missing)
# --------------------------------------------------------------------------

try:
    input_transformation = get_input_transformation(transformation_path)
    drug_list_df = get_drug_list(drug_list_path)
    background = get_background(background_path)
except FileNotFoundError as e:
    st.error(
        f"Couldn't find a required file: {e}\n\n"
        "Check the paths in the sidebar's 'File paths' section."
    )
    st.stop()

# Figure out which column in drug_list_df is the human-readable drug name
name_col_candidates = [
    c for c in drug_list_df.columns if c.upper() in ("DRUG_NAME", "NAME", "DRUG")
]
name_col = name_col_candidates[0] if name_col_candidates else drug_list_df.columns[0]
smiles_col_candidates = [c for c in drug_list_df.columns if c.upper() == "SMILES"]
smiles_col = smiles_col_candidates[0] if smiles_col_candidates else drug_list_df.columns[-1]

# --------------------------------------------------------------------------
# Main area
# --------------------------------------------------------------------------

st.title("PathPCNet Drug Prediction and Multi-Agent Playground")

if mode == "AI Multi-Agent Copilot":
    st.caption("Ask natural language queries for single drug response prediction or drug recommendations grounded in multi-omics, pharmacology databases, and PubMed literature.")
    
    col_input, col_btn = st.columns([4, 1])
    with col_input:
        default_examples = [
            "Predict response of DOV13 to Cisplatin",
            "How does dov13 respond to CN1C(=NC=N1)[C@@H]2[C@H](N=C3C=C(C=C4C3=C2NNC4=O)F)C5=CC=C(C=C5)F",
            "Recommend a drug for SIDM01240",
            "How does 1287706 respond to ChemBL 523435"
        ]
        user_query = st.text_input("Enter natural language query:", value=default_examples[0])
    with col_btn:
        st.write("")
        st.write("")
        submit_agent = st.button("Submit Query", type="primary")

    with st.expander("💡 Example Queries"):
        for ex in default_examples:
            st.code(ex, language="text")

    if submit_agent and user_query:
        from graph.workflow import app as agent_app
        with st.spinner("Multi-Agent Framework executing (Orchestrator, Drug Agent, Bio Agent)..."):
            final_state = agent_app.invoke({"user_query": user_query, "messages": []})
        
        # Display agent summary
        if final_state.get("disambiguation_needed"):
            st.warning(final_state.get("final_report"))
        else:
            cell_res = final_state.get("cell_line_resolved", {})
            drug_res = final_state.get("drug_resolved", {})
            mode_run = final_state.get("query_mode")
            
            st.success(f"**Mode**: {mode_run} | **Cell Line**: {cell_res.get('cell_line_name')} (COSMIC: {cell_res.get('cosmic_id')}, Cancer: {cell_res.get('cancer_type')})")
            
            pred = final_state.get("prediction_results")
            if pred:
                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted IC50", f"{pred['ic50']:.4f} µM")
                m2.metric("Predicted ln(IC50)", f"{pred['ln_ic50']:.4f}")
                m3.metric("Sensitivity Call", pred['sensitivity_call'])
                
                plots = pred.get("plots", {})
                if plots:
                    st.markdown("##### SHAP Biomarker Explanations")
                    p_cols = st.columns(3)
                    if os.path.exists(plots.get("drug_shap", "")):
                        p_cols[0].image(plots["drug_shap"], caption="Drug Atom/Bond SHAP")
                    if os.path.exists(plots.get("pathway_shap", "")):
                        p_cols[1].image(plots["pathway_shap"], caption="Pathway SHAP")
                    if os.path.exists(plots.get("gene_shap", "")):
                        p_cols[2].image(plots["gene_shap"], caption="Gene SHAP")
            
            recs = final_state.get("recommendation_results")
            if recs:
                st.markdown("##### Top 3 Recommended Compounds")
                r_cols = st.columns(3)
                for i, c in enumerate(recs[:3]):
                    r_cols[i].metric(f"#{c['rank']} {c['drug_name']}", f"{c['predicted_ic50']:.4f} µM")
            
            st.divider()
            st.markdown("### 📑 Synthesized Evidence-Grounded Report")
            st.markdown(final_state.get("final_report", "No report generated."))
            
    st.stop()

if omics_file is None:
    st.info("Upload an omics CSV in the sidebar to get started with manual mode.")
    st.stop()
else:
    st.warning(
        """
        **Research Use Only**
        PathPCNet is an investigational machine learning framework intended solely for research and educational purposes. It has not undergone clinical validation and should not be used to guide patient care, treatment selection, or any medical decision-making. Predictions and explanations are generated from computational models and may be inaccurate, incomplete, or not generalizable to all biological contexts. Users should independently verify all results before drawing scientific or clinical conclusions.
        """
    )
    # Citation
with st.expander("📖 Citation"):
    st.markdown(
        """
        If you use **PathPCNet** in your research, please cite:

        ```bibtex
        @article{adhikari2025pathpcnet,
          title={PathPCNet: Pathway Principal Component-Based Interpretable Framework for Drug Sensitivity Prediction},
          author={Adhikari, Bikhyat and Sobhan, Masrur and Sutradhar, Ananda and Narasimhan, Giri and Mondal, Ananda Mohan},
          journal={bioRxiv},
          pages={2025--08},
          year={2025},
          publisher={Cold Spring Harbor Laboratory}
        }
        ```
        """
    )
file_bytes = omics_file.getvalue()
file_hash = hashlib.sha256(file_bytes).hexdigest()[:16]

# ============================================================
# Mode 1: Single drug prediction
# ============================================================
if mode == "Single drug prediction":
    st.caption(
        "Choose a drug and run the model to see the predicted IC50 plus "
        "SHAP-based explanations."
    )

    drug_names = drug_list_df[name_col].tolist()
    selected_drug_name = st.sidebar.selectbox("Drug", options=drug_names)
    selected_row = drug_list_df[drug_list_df[name_col] == selected_drug_name].iloc[0]
    selected_smiles = selected_row[smiles_col]

    run_clicked = st.sidebar.button("Run prediction", type="primary")

    cache_key = (file_hash, selected_smiles)
    already_cached = cache_key in st.session_state.get("results_cache", {})

    if run_clicked or already_cached:
        result = run_and_cache_explanation(
            cache_key, selected_drug_name, selected_smiles, file_bytes,
            input_transformation, background, checkpoint_path,
        )
        if result is not None:
            st.subheader(f"Prediction for {selected_drug_name}")
            render_explanation_grid(result)
    else:
        st.info(f"Selected **{selected_drug_name}**. Click **Run prediction** in the sidebar.")

# ============================================================
# Mode 2: Drug recommendation
# ============================================================
else:
    st.caption(
        "The model scores every drug in the reference list against your "
        "uploaded omics profile. The 3 candidates with the lowest predicted "
        "IC50 (most sensitive) are shown below — click one to see its "
        "explanation figures."
    )

    find_clicked = st.sidebar.button("Find top drug candidates", type="primary")

    if "recommend_cache" not in st.session_state:
        st.session_state["recommend_cache"] = {}
    recommend_cache = st.session_state["recommend_cache"]

    if find_clicked and file_hash not in recommend_cache:
        with st.spinner("Scoring all drugs..."):
            tmp_path = write_temp_csv(file_bytes)
            try:
                input_dim = compute_input_dim(input_transformation)
                model = get_model(input_dim, checkpoint_path)
                ranked_df = pipeline.predict_all_drugs(
                    input_transformation=input_transformation,
                    drug_list_df=drug_list_df,
                    smiles_col=smiles_col,
                    omics_data_path=tmp_path,
                    model=model,
                )
                recommend_cache[file_hash] = ranked_df
            except Exception as e:
                st.error(f"Scoring failed: {e}")
            finally:
                Path(tmp_path).unlink(missing_ok=True)

    if file_hash not in recommend_cache:
        st.info("Click **Find top drug candidates** in the sidebar.")
        st.stop()

    ranked_df = recommend_cache[file_hash]
    top3 = ranked_df.head(3).reset_index(drop=True)

    st.subheader("Top 3 candidates (lowest predicted IC50)")
    cols = st.columns(3)
    for i, (col, row) in enumerate(zip(cols, top3.to_dict("records"))):
        drug_name = row[name_col]
        drug_ic50 = row["predicted_ic50"]
        with col:
            st.markdown(f"**#{i + 1}. {drug_name}**")
            st.metric("Predicted IC50", f"{drug_ic50:.4f}μM")
            if st.button("View explanation", key=f"explain_{i}_{drug_name}"):
                st.session_state["selected_recommend_drug"] = drug_name

    with st.expander("See all drugs ranked"):
        display_df = ranked_df[[name_col, "predicted_ic50"]].rename(
            columns={name_col: "Drug", "predicted_ic50": "Predicted IC50"}
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    selected_drug_name = st.session_state.get("selected_recommend_drug")
    if selected_drug_name is not None:
        selected_row = drug_list_df[drug_list_df[name_col] == selected_drug_name].iloc[0]
        selected_smiles = selected_row[smiles_col]
        cache_key = (file_hash, selected_smiles)

        st.divider()
        result = run_and_cache_explanation(
            cache_key, selected_drug_name, selected_smiles, file_bytes,
            input_transformation, background, checkpoint_path,
        )
        if result is not None:
            st.subheader(f"Explanation for {selected_drug_name}")
            render_explanation_grid(result)
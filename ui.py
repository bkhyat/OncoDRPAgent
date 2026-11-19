"""
ChatGPT-Style Multi-Agent Web Interface for Drug Sensitivity Prediction & Recommendation.
Standalone UI replacing app.py.
Run with:
    streamlit run ui.py
"""

import os
import sys
import uuid
import logging
import requests
import streamlit as st

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import get_config
from graph.workflow import app as agent_app
from services.llm_service import get_available_ollama_llama_model

# Page configuration
st.set_page_config(
    page_title="BioAgent - Drug Sensitivity AI",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for ChatGPT-like aesthetic
st.markdown("""
<style>
    /* Main container styling */
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 4rem;
        padding-left: 3rem;
        padding-right: 3rem;
        max-width: 1000px;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #f7f7f8;
        border-right: 1px solid #e5e5e5;
    }
    
    /* New Chat Button */
    .stButton>button[kind="primary"] {
        border-radius: 8px;
        font-weight: 600;
    }

    /* Suggestion Prompt Cards */
    .prompt-card {
        background-color: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
        cursor: pointer;
        transition: all 0.2s ease-in-out;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .prompt-card:hover {
        border-color: #3b82f6;
        box-shadow: 0 4px 6px -1px rgba(59, 130, 246, 0.1);
        transform: translateY(-2px);
    }
    .prompt-title {
        font-weight: 600;
        color: #1f2937;
        margin-bottom: 4px;
        font-size: 0.95rem;
    }
    .prompt-desc {
        color: #6b7280;
        font-size: 0.82rem;
    }

    /* Metric card pill */
    .metric-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 16px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .pill-sensitive {
        background-color: #dcfce7;
        color: #166534;
    }
    .pill-resistant {
        background-color: #fee2e2;
        color: #991b1b;
    }
    .pill-mode {
        background-color: #eff6ff;
        color: #1e40af;
    }
</style>
""", unsafe_allow_html=True)


# Initialize Session State
if "conversations" not in st.session_state:
    initial_id = str(uuid.uuid4())
    st.session_state.conversations = {
        initial_id: {
            "id": initial_id,
            "title": "New Conversation",
            "messages": []
        }
    }
    st.session_state.current_chat_id = initial_id

if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = list(st.session_state.conversations.keys())[0]

# Ensure current chat exists
if st.session_state.current_chat_id not in st.session_state.conversations:
    if st.session_state.conversations:
        st.session_state.current_chat_id = list(st.session_state.conversations.keys())[0]
    else:
        new_id = str(uuid.uuid4())
        st.session_state.conversations[new_id] = {
            "id": new_id,
            "title": "New Conversation",
            "messages": []
        }
        st.session_state.current_chat_id = new_id

current_chat = st.session_state.conversations[st.session_state.current_chat_id]


# -----------------------------------------------------------------------------
# SIDEBAR: ChatGPT-Style Left Navigation Panel
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🧬 **BioAgent AI**")
    st.caption("Multi-Agent Drug Sensitivity Copilot")

    # New Chat Button
    if st.button("➕ **New Chat**", use_container_width=True, type="primary"):
        new_id = str(uuid.uuid4())
        st.session_state.conversations[new_id] = {
            "id": new_id,
            "title": "New Conversation",
            "messages": []
        }
        st.session_state.current_chat_id = new_id
        st.rerun()

    st.markdown("---")
    st.markdown("##### 💬 **Recent Conversations**")

    # List conversations
    chat_ids = list(st.session_state.conversations.keys())
    for cid in reversed(chat_ids):
        conv = st.session_state.conversations[cid]
        col_chat, col_del = st.columns([5, 1])
        
        is_active = (cid == st.session_state.current_chat_id)
        btn_label = f"💬 {conv['title'][:22]}" + ("..." if len(conv['title']) > 22 else "")
        if is_active:
            btn_label = f"👉 **{conv['title'][:20]}**"

        with col_chat:
            if st.button(btn_label, key=f"chat_nav_{cid}", use_container_width=True):
                st.session_state.current_chat_id = cid
                st.rerun()
        with col_del:
            if st.button("✕", key=f"del_nav_{cid}", help="Delete chat"):
                del st.session_state.conversations[cid]
                if st.session_state.current_chat_id == cid:
                    remaining = list(st.session_state.conversations.keys())
                    if remaining:
                        st.session_state.current_chat_id = remaining[0]
                    else:
                        new_id = str(uuid.uuid4())
                        st.session_state.conversations[new_id] = {
                            "id": new_id,
                            "title": "New Conversation",
                            "messages": []
                        }
                        st.session_state.current_chat_id = new_id
                st.rerun()

    st.markdown("---")
    
    # Model & Engine Settings
    with st.expander("⚙️ **Engine Settings**", expanded=False):
        cfg = get_config()
        default_prov_idx = 1 if cfg.provider == "gemini" else 0
        provider_choice = st.selectbox(
            "LLM Provider",
            ["Local Ollama", "Google Gemini API"],
            index=default_prov_idx
        )
        
        if provider_choice == "Local Ollama":
            cfg.set_provider("ollama")
            # Discover Ollama models
            ollama_models = []
            try:
                r = requests.get(f"{cfg.ollama_base_url}/api/tags", timeout=2).json()
                ollama_models = [m["name"] for m in r.get("models", [])]
            except Exception:
                ollama_models = ["llama3:70b", "llama3.2:1b"]

            # Sort so Llama models are top
            ollama_models.sort(key=lambda x: (not ("llama" in x.lower()), x))
            
            curr_model_idx = 0
            if cfg.ollama_model in ollama_models:
                curr_model_idx = ollama_models.index(cfg.ollama_model)

            selected_model = st.selectbox("Ollama Model", options=ollama_models, index=curr_model_idx)
            cfg.set_ollama_model(selected_model)
            st.success(f"Connected to Ollama (`{selected_model}`)")
        else:
            cfg.set_provider("gemini")
            gemini_key = st.text_input("Gemini API Key", value=cfg.gemini_api_key, type="password")
            if gemini_key:
                cfg.set_gemini_api_key(gemini_key)
            gemini_model = st.selectbox("Gemini Model", ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash"], index=0)
            os.environ["GEMINI_MODEL"] = gemini_model

        verbose_toggle = st.toggle(
            "Verbose LLM Terminal Logging",
            value=cfg.verbose,
            help="Print full LLM prompts and agent responses to the terminal"
        )
        cfg.set_verbose(verbose_toggle)

    # Research Disclaimer
    st.markdown("---")
    st.caption(
        "🔬 **Research Use Only**\n"
        "Predictions powered by **PathPCNet** multi-omics PCA deep neural network. Grounded by PubMed, PubChem, ChEMBL & Open Targets."
    )


# -----------------------------------------------------------------------------
# MAIN CENTER PANEL: Active Chat Stream
# -----------------------------------------------------------------------------

# Function to execute and store assistant response
def handle_user_submission(user_text: str):
    if not user_text.strip():
        return

    # Add user message to current chat
    current_chat["messages"].append({
        "role": "user",
        "content": user_text
    })

    # Auto-rename conversation title if it is still "New Conversation"
    if current_chat["title"] == "New Conversation":
        current_chat["title"] = user_text[:28] + ("..." if len(user_text) > 28 else "")

    # Execute LangGraph Pipeline with dynamic status
    with st.chat_message("assistant"):
        with st.status("🧠 Agents collaborating on query...", expanded=True) as status_box:
            st.write("1. **Orchestration Agent**: Parsing intent & resolving entities...")
            initial_state = {
                "user_query": user_text,
                "messages": []
            }
            
            st.write("2. **Biological & Drug Agents**: Querying multi-omics, pharmacology & PubMed...")
            final_state = agent_app.invoke(initial_state)
            
            st.write("3. **Orchestrator**: Cross-referencing model output with literature for conflicts...")
            status_box.update(label="Analysis complete!", state="complete", expanded=False)

        # Store complete response state in message
        current_chat["messages"].append({
            "role": "assistant",
            "state": final_state
        })

    st.rerun()


# Render past messages in current conversation
messages = current_chat["messages"]

# If no messages, render Welcome Hero with Suggestion Cards
if not messages:
    st.markdown("<h2 style='text-align: center; margin-top: 1.5rem;'>🧬 Precision Oncology Multi-Agent Copilot</h2>", unsafe_allow_html=True)
    st.markdown(
        "<p style='text-align: center; color: #6b7280; font-size: 1.05rem; margin-bottom: 2.5rem;'>"
        "Predict cancer cell line drug sensitivity (ln(IC50)), explain biological drivers via XAI pathways, "
        "and receive literature-grounded recommendations."
        "</p>",
        unsafe_allow_html=True
    )

    st.markdown("#### 💡 **Try an example query:**")
    col1, col2 = st.columns(2)

    prompt_examples = [
        {
            "title": "Predict DOV13 to Cisplatin",
            "desc": "Single drug sensitivity prediction on Ovarian cancer cell line",
            "query": "Predict response of DOV13 (cell line) to Cisplatin (drug)"
        },
        {
            "title": "Talazoparib SMILES in DOV13",
            "desc": "Detect raw SMILES string and evaluate PARP inhibitor response",
            "query": "How does dov13 respond to CN1C(=NC=N1)[C@@H]2[C@H](N=C3C=C(C=C4C3=C2NNC4=O)F)C5=CC=C(C=C5)F"
        },
        {
            "title": "Drug Recommendation for SIDM01240",
            "desc": "Scores 182 drugs to find top 3 most potent candidates for Model ID",
            "query": "Recommend a drug for SIDM01240 (Model ID)"
        },
        {
            "title": "COSMIC 1287706 with ChemBL 523435",
            "desc": "Resolve identifiers across COSMIC and ChEMBL / UniChem databases",
            "query": "How does 1287706 respond to ChemBL 523435"
        }
    ]

    for i, ex in enumerate(prompt_examples):
        target_col = col1 if i % 2 == 0 else col2
        with target_col:
            if st.button(f"**{ex['title']}**\n\n_{ex['desc']}_", key=f"card_{i}", use_container_width=True):
                handle_user_submission(ex["query"])

else:
    # Render full message history
    for msg in messages:
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.markdown(msg["content"])
        else:
            with st.chat_message("assistant"):
                state = msg.get("state", {})
                
                # Check if Disambiguation was needed
                if state.get("disambiguation_needed"):
                    st.warning(state.get("final_report", "Please provide more specific cell line or drug information."))
                    continue

                # Execution Capsule
                mode = state.get("query_mode", "")
                cell_res = state.get("cell_line_resolved") or {}
                drug_res = state.get("drug_resolved") or {}

                cell_name = cell_res.get("cell_line_name", "N/A")
                cancer_type = cell_res.get("cancer_type", "N/A")
                cosmic_id = cell_res.get("cosmic_id", "N/A")
                drug_name = drug_res.get("name", "N/A")

                # Header Pills
                st.markdown(
                    f"<span class='metric-pill pill-mode'>MODE: {mode.upper()}</span> "
                    f"<span class='metric-pill'>CELL: {cell_name} ({cancer_type}, COSMIC: {cosmic_id})</span> "
                    + (f"<span class='metric-pill'>DRUG: {drug_name}</span>" if drug_name != "N/A" else ""),
                    unsafe_allow_html=True
                )

                # Mode 1: Single Prediction Visualizations
                pred = state.get("prediction_results")
                if pred:
                    st.write("")
                    m1, m2, m3 = st.columns(3)
                    call_class = "pill-sensitive" if pred.get("sensitivity_call") == "Sensitive" else "pill-resistant"
                    m1.metric("Predicted IC50", f"{pred.get('ic50', 0.0):.4f} µM")
                    m2.metric("Predicted ln(IC50)", f"{pred.get('ln_ic50', 0.0):.4f}")
                    m3.markdown(f"**Sensitivity Status:**<br><span class='metric-pill {call_class}'>{pred.get('sensitivity_call', 'N/A').upper()}</span>", unsafe_allow_html=True)

                    # XAI Plots & Data
                    plots = pred.get("plots", {})
                    top_paths = pred.get("top_pathways", [])
                    top_genes = pred.get("top_genes", [])

                    with st.expander("📊 **Explainable AI (SHAP) Biomarker Attributions**", expanded=False):
                        tab_mol, tab_path, tab_gene, tab_table = st.tabs([
                            "Molecule SHAP", "Pathway Decomposition", "Gene Contributions", "Features Table"
                        ])
                        with tab_mol:
                            mol_p = plots.get("drug_shap")
                            if mol_p and os.path.exists(mol_p):
                                st.image(mol_p, caption="Atom & Bond SHAP Attributions (Green: Sensitive, Red: Resistant)", use_container_width=True)
                        with tab_path:
                            path_p = plots.get("pathway_shap")
                            if path_p and os.path.exists(path_p):
                                st.image(path_p, caption="Top 10 Pathway Multi-Omics Contributions", use_container_width=True)
                        with tab_gene:
                            gene_p = plots.get("gene_shap")
                            if gene_p and os.path.exists(gene_p):
                                st.image(gene_p, caption="Top 10 Gene Multi-Omics Contributions", use_container_width=True)
                        with tab_table:
                            c1, c2 = st.columns(2)
                            with c1:
                                st.markdown("**Top Pathways**")
                                if top_paths:
                                    st.dataframe(top_paths, hide_index=True)
                            with c2:
                                st.markdown("**Top Genes**")
                                if top_genes:
                                    st.dataframe(top_genes, hide_index=True)

                # Mode 2: Drug Recommendation Cards
                recs = state.get("recommendation_results")
                if recs:
                    st.write("")
                    st.markdown("#### 🏆 **Top 3 Recommended Compounds**")
                    r_cols = st.columns(3)
                    for idx, c in enumerate(recs[:3]):
                        with r_cols[idx]:
                            st.markdown(f"**#{c['rank']} {c['drug_name']}**")
                            st.metric("Predicted IC50", f"{c['predicted_ic50']:.4f} µM")
                            ot_mechs = (c.get("opentargets") or {}).get("mechanisms", [])
                            mech_text = ot_mechs[0] if ot_mechs else "Standard antineoplastic"
                            st.caption(f"**Target**: {mech_text}")

                # Final Report
                report_content = state.get("final_report")
                if report_content:
                    st.write("")
                    st.markdown("### 📑 **Evidence-Grounded Synthesis Report**")
                    st.markdown(report_content)


# -----------------------------------------------------------------------------
# BOTTOM INPUT BAR
# -----------------------------------------------------------------------------
user_prompt = st.chat_input("Ask a question (e.g. 'Predict response of DOV13 to Cisplatin' or 'Recommend a drug for SIDM01240')...")
if user_prompt:
    handle_user_submission(user_prompt)

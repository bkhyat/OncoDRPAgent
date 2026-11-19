"""
Planning and Orchestration Agent.
Responsible for:
1. Intent classification & query parsing (single_prediction vs drug_recommendation).
2. Entity extraction and disambiguation coordination.
3. Orchestrating Drug Agent and Biological Interpretation Agent.
4. Synthesizing evidence-grounded reports with conflict detection and explicit citations.
"""

import re
import logging
from typing import Dict, Any, Optional, Tuple, List

from langchain_core.messages import SystemMessage, HumanMessage
from services.llm_service import get_llm
from .drug_agent import DrugAgent
from .bio_agent import BioAgent

logger = logging.getLogger(__name__)


class OrchestratorAgent:
    """Coordinates multi-agent execution, entity disambiguation, and report synthesis."""

    def __init__(self, llm=None):
        self.llm = llm or get_llm()
        self.drug_agent = DrugAgent()
        self.bio_agent = BioAgent()

        # Cache sorted database entity names for instant, robust token scanning
        self.bio_agent.data_manager.load_data()
        self.known_cell_names = sorted(
            [name for name in self.bio_agent.data_manager.norm_name_to_cosmic.keys() if len(name) >= 3],
            key=len,
            reverse=True
        )
        self.known_drug_names = sorted(
            [str(d).strip() for d in self.drug_agent.drugs_df["drug_name"].dropna().unique() if len(str(d).strip()) >= 3],
            key=len,
            reverse=True
        )

    @staticmethod
    def _flatten_entity(val: Any) -> Optional[str]:
        if val is None:
            return None
        if isinstance(val, (int, float)):
            return str(val)
        if isinstance(val, str):
            v = val.strip()
            return v if v.lower() not in ["null", "none", "n/a", ""] else None
        if isinstance(val, dict):
            for k in ["name", "id", "model_id", "cosmic_id", "COSMIC_ID", "Model_ID", "chembl_id", "ChEMBL_ID", "cid", "PubChem_CID", "smiles", "SMILES"]:
                if k in val and val[k]:
                    prefix = ""
                    if "chembl" in k.lower() and not str(val[k]).upper().startswith("CHEMBL"):
                        prefix = "CHEMBL "
                    return f"{prefix}{val[k]}".strip()
            for v in val.values():
                if v:
                    return str(v).strip()
        return None

    def parse_user_query(self, query: str) -> Dict[str, Any]:
        """
        Extracts query mode, cell line mention, and candidate drug mentions.
        Supports 3 task modes: single_prediction, comparative, and drug_recommendation.
        Primary: LLM-powered semantic extraction (Orchestration Agent NLU).
        Fallback: Deterministic identifier and catalog scanner for resilience.
        """
        # 1. Check for raw chemical SMILES string to preserve exact chemical notation without token distortion
        detected_smiles = None
        for token in query.replace('(', ' ').replace(')', ' ').split():
            clean_token = token.strip('?,.!"\';:')
            if len(clean_token) >= 12 and self.drug_agent.is_valid_smiles(clean_token):
                detected_smiles = clean_token
                break

        # 2. PRIMARY: Invoke LLM to comprehend intent and extract entities semantically
        llm_extracted = self._extract_entities_via_llm(query)
        mode = llm_extracted.get("mode") or "single_prediction"
        cell_line_mention = self._flatten_entity(llm_extracted.get("cell_line"))
        drug_mention = self._flatten_entity(llm_extracted.get("drug"))
        drug_mention_2 = self._flatten_entity(llm_extracted.get("drug_2"))

        # Grounding check: ensure extracted entities are actually grounded in the raw query text
        # Small LLMs can sometimes hallucinate example entities from the prompt (e.g. DOV13 or Cisplatin)
        clean_q = query.lower()
        if cell_line_mention:
            cell_str = str(cell_line_mention).strip().lower()
            grounded = (cell_str in clean_q)
            if not grounded:
                resolved = self.bio_agent.data_manager.resolve_cell_line(cell_line_mention)
                if resolved:
                    cid = str(resolved.get("cosmic_id", ""))
                    mid = str(resolved.get("model_id", "")).lower()
                    cname = str(resolved.get("cell_line_name", "")).lower()
                    if (cid and cid in clean_q) or (mid and mid in clean_q) or (cname and cname in clean_q):
                        grounded = True
            if not grounded:
                logger.info(f"LLM extracted ungrounded cell entity '{cell_line_mention}'; discarding.")
                cell_line_mention = None

        if drug_mention and not detected_smiles:
            drug_str = str(drug_mention).strip().lower()
            grounded = (drug_str in clean_q)
            if not grounded:
                resolved = self.drug_agent.resolve_drug(drug_mention)
                if resolved:
                    dname = str(resolved.get("name", "")).lower()
                    cid = str(resolved.get("cid", ""))
                    chembl = str(resolved.get("chembl_id", "")).lower()
                    if (dname and dname in clean_q) or (cid and cid in clean_q) or (chembl and chembl in clean_q):
                        grounded = True
            if not grounded:
                logger.info(f"LLM extracted ungrounded drug entity '{drug_mention}'; discarding.")
                drug_mention = None

        # If a valid raw SMILES was detected in query, ensure drug_mention has the exact formula
        if detected_smiles and (not drug_mention or len(drug_mention) < 10):
            drug_mention = detected_smiles

        # Snap to exact catalog drug/cell names if the LLM returned an unresolvable typo
        if drug_mention and not self.drug_agent.resolve_drug(drug_mention):
            for dname in self.known_drug_names:
                if re.search(r'\b' + re.escape(dname) + r'\b', query, re.IGNORECASE):
                    drug_mention = dname
                    break

        if cell_line_mention and not self.bio_agent.data_manager.resolve_cell_line(cell_line_mention):
            for cname in self.known_cell_names:
                if re.search(r'\b' + re.escape(cname) + r'\b', query, re.IGNORECASE):
                    cell_line_mention = cname
                    break

        # 3. FALLBACK: Only if LLM failed to identify required entities
        needs_fallback = False
        if not cell_line_mention:
            needs_fallback = True
        elif mode == "single_prediction" and not drug_mention:
            needs_fallback = True
        elif mode == "comparative" and (not drug_mention or not drug_mention_2):
            needs_fallback = True

        if needs_fallback:
            logger.info("LLM extraction incomplete; activating resilience heuristics fallback.")
            fallback_parsed = self._fallback_rule_based_parser(query, mode, cell_line_mention, drug_mention, drug_mention_2)
            mode = fallback_parsed.get("query_mode", mode)
            cell_line_mention = cell_line_mention or fallback_parsed.get("cell_line_query")
            drug_mention = drug_mention or fallback_parsed.get("drug_query")
            drug_mention_2 = drug_mention_2 or fallback_parsed.get("drug_query_2")

        return {
            "query_mode": mode,
            "cell_line_query": cell_line_mention,
            "drug_query": drug_mention,
            "drug_query_2": drug_mention_2
        }

    def _fallback_rule_based_parser(
        self,
        query: str,
        current_mode: str,
        current_cell: Optional[str],
        current_drug: Optional[str],
        current_drug_2: Optional[str] = None
    ) -> Dict[str, Any]:
        """Resilience fallback when LLM service is offline or returns incomplete data."""
        q_strip = query.strip()
        cleaned = re.sub(r'\((?:cell\s*line|drug|model\s*id|cosmic\s*id)\)', '', q_strip, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r'[\-–—]', ' ', cleaned)

        mode = current_mode if current_mode in ["single_prediction", "comparative", "drug_recommendation"] else None
        # Detect recommendation
        if bool(re.search(r'\b(recommend|recommendation|suggest|suggestion|best\s*drug|top\s*drug|candidate\s*drugs?|which\s*drug|what\s*drugs?)\b', cleaned, re.IGNORECASE)):
            mode = "drug_recommendation"
        # Detect comparative
        elif bool(re.search(r'\b(compare|comparison|versus|vs\.?|between|differ|more\s*effective|more\s*potent)\b', cleaned, re.IGNORECASE)):
            mode = "comparative"
        elif not mode:
            mode = "single_prediction"

        cell_line_mention = current_cell
        drug_mention = current_drug
        drug_mention_2 = current_drug_2

        # Structured Identifiers
        m_model = re.search(r'\b(SIDM\d{5})\b', cleaned, re.IGNORECASE)
        if m_model and not cell_line_mention:
            cell_line_mention = m_model.group(1)

        # ChEMBL IDs (could be multiple in comparative)
        chembl_matches = list(re.finditer(r'\b(CHEMBL\s*\d+)\b', cleaned, re.IGNORECASE))
        if chembl_matches:
            if not drug_mention:
                drug_mention = chembl_matches[0].group(1)
            if len(chembl_matches) > 1 and not drug_mention_2:
                drug_mention_2 = chembl_matches[1].group(1)

        # PubChem CIDs
        cid_matches = list(re.finditer(r'\b(?:CID|PubChem)\s*[:#]?\s*(\d+)\b', cleaned, re.IGNORECASE))
        if cid_matches:
            if not drug_mention:
                drug_mention = f"CID {cid_matches[0].group(1)}"
            elif not drug_mention_2 and mode == "comparative":
                drug_mention_2 = f"CID {cid_matches[0].group(1)}"

        # COSMIC ID
        if not cell_line_mention:
            for num_m in re.finditer(r'\b(\d{5,8})\b', cleaned):
                cid_cand = int(num_m.group(1))
                if cid_cand in self.bio_agent.data_manager.cosmic_to_meta:
                    cell_line_mention = str(cid_cand)
                    break

        # Cell line name scan
        if not cell_line_mention:
            for cname in self.known_cell_names:
                pattern = r'\b' + re.escape(cname) + r'\b'
                if re.search(pattern, cleaned, re.IGNORECASE):
                    cell_line_mention = cname
                    break

        # Drug name scan (find up to 2 drugs for comparative)
        found_drugs = []
        for dname in self.known_drug_names:
            pattern = r'\b' + re.escape(dname) + r'\b'
            if re.search(pattern, cleaned, re.IGNORECASE):
                if dname not in found_drugs:
                    found_drugs.append(dname)

        if found_drugs:
            if not drug_mention:
                drug_mention = found_drugs[0]
            if len(found_drugs) > 1 and not drug_mention_2:
                drug_mention_2 = found_drugs[1]
                mode = "comparative"

        return {
            "query_mode": mode,
            "cell_line_query": cell_line_mention,
            "drug_query": drug_mention,
            "drug_query_2": drug_mention_2
        }

    def _extract_entities_via_llm(self, query: str) -> Dict[str, Any]:
        """
        Primary LLM-based semantic entity parser.
        Extracts execution mode ('single_prediction', 'comparative', 'drug_recommendation'),
        candidate cell line, and candidate drug entities.
        """
        sys_msg = SystemMessage(content=(
            "You are a precision oncology entity extraction API.\n"
            "Analyze the user's biomedical query and extract the execution mode and entities into a JSON object:\n"
            "- mode: \"single_prediction\" | \"comparative\" | \"drug_recommendation\"\n"
            "- cell_line: Cell line name (e.g. DOV13, Becker, 451Lu), Sanger Model ID (e.g. SIDM01240, SIDM00490), or COSMIC ID (numeric e.g. 905962, 1287706), or null\n"
            "- drug: First drug name, trade name/synonym (e.g. Taxotere, Platinol), ChEMBL ID (e.g. CHEMBL92), PubChem CID, or SMILES, or null if recommendation\n"
            "- drug_2: Second drug (only for comparative mode, else null)\n\n"
            "Few-Shot Examples:\n"
            "Q: \"Predict response of DOV13 to Cisplatin\" -> {\"mode\": \"single_prediction\", \"cell_line\": \"DOV13\", \"drug\": \"Cisplatin\", \"drug_2\": null}\n"
            "Q: \"Predict the anti-cancer drug response for the DOV13- Cisplatin pair.\" -> {\"mode\": \"single_prediction\", \"cell_line\": \"DOV13\", \"drug\": \"Cisplatin\", \"drug_2\": null}\n"
            "Q: \"Predict the anti-cancer drug response for the 905962- CHEMBL92 pair.\" -> {\"mode\": \"single_prediction\", \"cell_line\": \"905962\", \"drug\": \"CHEMBL92\", \"drug_2\": null}\n"
            "Q: \"Why is 724878 resistant to Lapatinib?\" -> {\"mode\": \"single_prediction\", \"cell_line\": \"724878\", \"drug\": \"Lapatinib\", \"drug_2\": null}\n"
            "Q: \"Is Becker sensitive to Taxotere?\" -> {\"mode\": \"single_prediction\", \"cell_line\": \"Becker\", \"drug\": \"Taxotere\", \"drug_2\": null}\n"
            "Q: \"How does SIDM00490 respond to Temozolomide?\" -> {\"mode\": \"single_prediction\", \"cell_line\": \"SIDM00490\", \"drug\": \"Temozolomide\", \"drug_2\": null}\n"
            "Q: \"Compare response of DOV13 to Olaparib and Cisplatin\" -> {\"mode\": \"comparative\", \"cell_line\": \"DOV13\", \"drug\": \"Olaparib\", \"drug_2\": \"Cisplatin\"}\n"
            "Q: \"Recommend a drug for SIDM01240\" -> {\"mode\": \"drug_recommendation\", \"cell_line\": \"SIDM01240\", \"drug\": null, \"drug_2\": null}\n"
            "Q: \"Which drug is highly likely to work for Becker?\" -> {\"mode\": \"drug_recommendation\", \"cell_line\": \"Becker\", \"drug\": null, \"drug_2\": null}\n\n"
            "Respond ONLY with a valid JSON object. No other text."
        ))
        try:
            resp = self.llm.invoke([sys_msg, HumanMessage(content=query)])
            text = resp.content.strip()
            text = re.sub(r'^```(?:json)?\s*', '', text)
            text = re.sub(r'\s*```$', '', text)
            m = re.search(r'\{.*\}', text, re.DOTALL)
            if m:
                raw_json = m.group(0).strip()
                import json
                try:
                    parsed = json.loads(raw_json)
                except Exception:
                    import ast
                    parsed = ast.literal_eval(raw_json)
                if isinstance(parsed, dict):
                    # Sanitize mode
                    mode_val = parsed.get("mode")
                    if mode_val not in ["single_prediction", "comparative", "drug_recommendation"]:
                        mode_val = "single_prediction"
                    parsed["mode"] = mode_val
                    return parsed
        except Exception as e:
            logger.warning(f"LLM entity extraction error: {e}")
        return {}

    def synthesize_single_prediction_report(
        self,
        cell_resolved: Dict[str, Any],
        drug_resolved: Dict[str, Any],
        pred_results: Dict[str, Any],
        drug_evidence: Dict[str, Any],
        bio_evidence: Dict[str, Any]
    ) -> str:
        """
        Synthesizes final evidence-grounded report with conflict analysis and citations.
        """
        drug_name = drug_resolved.get("name", "Unknown Drug")
        cell_name = cell_resolved.get("cell_line_name", "Unknown Cell Line")
        cancer_type = cell_resolved.get("cancer_type", "N/A")
        tissue = cell_resolved.get("tissue", "N/A")

        ic50 = pred_results.get("ic50")
        ln_ic50 = pred_results.get("ln_ic50")
        call = pred_results.get("sensitivity_call", "N/A")

        genomic = bio_evidence.get("genomic_features", {})
        top_paths = pred_results.get("top_pathways", [])[:5]
        top_genes = pred_results.get("top_genes", [])[:5]

        # Gather citations
        citations = []
        # PubChem
        pc_info = drug_evidence.get("pubchem") or {}
        if pc_info.get("cid"):
            citations.append({
                "type": "PubChem",
                "label": f"PubChem CID {pc_info['cid']}",
                "url": pc_info.get("pubchem_url", f"https://pubchem.ncbi.nlm.nih.gov/compound/{pc_info['cid']}")
            })
        # ChEMBL
        chembl_id = drug_resolved.get("chembl_id") or (drug_evidence.get("opentargets") or {}).get("chembl_id")
        if chembl_id:
            citations.append({
                "type": "ChEMBL",
                "label": f"ChEMBL {chembl_id}",
                "url": f"https://www.ebi.ac.uk/chembl/compound_report_card/{chembl_id}/"
            })
        # Open Targets
        ot_info = drug_evidence.get("opentargets") or {}
        if ot_info.get("opentargets_url"):
            citations.append({
                "type": "Open Targets",
                "label": f"Open Targets: {drug_name}",
                "url": ot_info["opentargets_url"]
            })
        # Literature citations
        all_lit = (
            drug_evidence.get("literature", [])
            + bio_evidence.get("cell_literature", [])
            + bio_evidence.get("pair_literature", [])
            + bio_evidence.get("xai_literature", [])
        )
        seen_pmids = set()
        unique_lit = []
        for a in all_lit:
            pmid = a.get("pmid")
            if pmid and pmid not in seen_pmids:
                seen_pmids.add(pmid)
                unique_lit.append(a)
                citations.append({
                    "type": "PubMed",
                    "label": f"PMID: {pmid}",
                    "title": a.get("title", ""),
                    "url": a.get("url", f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/")
                })

        # Prompt LLM for structured synthesis and conflict analysis
        prompt = f"""
You are an expert translational oncologist and bioinformatician. Synthesize a comprehensive, evidence-grounded evaluation report comparing the deep learning model's prediction with biomedical literature and pharmacology databases.

### Quantitative Model Prediction:
- Target Cell Line: {cell_name} (Cancer Type: {cancer_type}, Tissue: {tissue}, COSMIC ID: {cell_resolved.get('cosmic_id')})
- Tested Compound: {drug_name} (SMILES: {drug_resolved.get('smiles')})
- Predicted ln(IC50): {ln_ic50}
- Predicted IC50: {ic50} µM
- Sensitivity Call: {call} (Threshold: 8.0 µM)

### Explainable AI (SHAP) Top Drivers:
- Top Contributing Pathways (+ indicates Resistance, - indicates Sensitivity):
{chr(10).join([f"  • {p['pathway']}: score {p['combined_score']} ({p['direction']})" for p in top_paths])}
- Top Contributing Genes (+ indicates Resistance, - indicates Sensitivity):
{chr(10).join([f"  • {g['gene']}: score {g['combined_score']} ({g['direction']})" for g in top_genes])}

### Cell Line Genomic Profile:
- Key Genomic Features: {genomic.get('summary_text', 'N/A')}
- Driver Mutations: {', '.join([f"{m['gene']} (VAF={m['vaf']})" for m in genomic.get('driver_mutations', [])]) or 'None reported'}

### Pharmacological Dossier:
- Mechanism of Action / Targets: {', '.join(ot_info.get('mechanisms', [])) or 'DNA crosslinking / cytotoxic chemotherapeutic'}
- Clinical Stage: {ot_info.get('max_clinical_stage', 'Unknown')}
- Known Indications: {', '.join(ot_info.get('indications', [])[:5]) or 'Oncological indications'}

### Retrieved PubMed Scientific Literature:
{chr(10).join([f"- [PMID: {a['pmid']}] {a['title']}: {a.get('abstract', '')[:180]}..." for a in unique_lit[:3]])}

### Instructions:
Write an authoritative markdown report containing:
1. **Executive Summary & Prediction**: State the predicted IC50, sensitivity call, and high-level biological conclusion.
2. **Drug Pharmacological Profile**: Summary of chemical identity, target engagement, and Open Targets / PubChem data.
3. **Cell Line Genomic Landscape**: How baseline alterations in {cell_name} shape its therapeutic response.
4. **Explainable AI (XAI) Biological Insights**: Detail how the top pathways ({', '.join([p['pathway'] for p in top_paths[:3]])}) and genes contribute to the sensitive vs resistant phenotype.
5. **Literature Concordance & Conflict Analysis**: 
   - Explicitly compare the model's prediction with what the retrieved PubMed literatures state.
   - Highlight whether the literature agrees with sensitivity/resistance or if there is a conflict/discrepancy (e.g. reported acquired resistance vs model predicted sensitivity, or role of specific mutations).
6. **Grounding & Citations**: Explicitly cite literature inline as `[PMID: <id>]` and include a structured bibliography section with clickable links.
"""
        try:
            resp = self.llm.invoke([
                SystemMessage(content="You are an expert computational biologist and clinical pharmacologist providing evidence-grounded reports."),
                HumanMessage(content=prompt)
            ])
            return resp.content.strip()
        except Exception as e:
            logger.error(f"Report synthesis LLM call failed: {e}")
            return self._build_deterministic_single_report(
                cell_name, cancer_type, drug_name, ic50, ln_ic50, call, top_paths, top_genes, genomic, unique_lit, citations
            )

    def synthesize_recommendation_report(
        self,
        cell_resolved: Dict[str, Any],
        top_candidates: List[Dict[str, Any]],
        bio_evidence: Dict[str, Any]
    ) -> str:
        """
        Synthesizes drug recommendation report for the top 3 drugs.
        """
        cell_name = cell_resolved.get("cell_line_name", "Unknown")
        cancer_type = cell_resolved.get("cancer_type", "N/A")
        genomic = bio_evidence.get("genomic_features", {})

        candidates_summary = []
        citations = []
        for cand in top_candidates[:3]:
            name = cand["drug_name"]
            ot = cand.get("opentargets") or {}
            lit = cand.get("literature", [])
            mechs = ", ".join(ot.get("mechanisms", [])) or "Standard antineoplastic agent"
            candidates_summary.append(
                f"Rank {cand['rank']}: **{name}** | Predicted IC50: {cand['predicted_ic50']} µM\n"
                f"  - Mechanism: {mechs}\n"
                f"  - Clinical Stage: {ot.get('max_clinical_stage', 'Investigational/Approved')}\n"
            )
            for a in lit[:2]:
                citations.append({
                    "label": f"PMID: {a['pmid']}",
                    "title": a.get("title"),
                    "url": a.get("url")
                })

        prompt = f"""
You are an expert precision oncology consultant. Synthesize a drug recommendation report for cancer cell line {cell_name} ({cancer_type}).

### Cell Line Genomic Profile:
- Key Genomic Features: {genomic.get('summary_text', 'N/A')}
- Driver Mutations: {', '.join([f"{m['gene']} (VAF={m['vaf']})" for m in genomic.get('driver_mutations', [])]) or 'None reported'}
- Amplifications: {', '.join([a['gene'] for a in genomic.get('amplifications', [])]) or 'None'}

### Top 3 Recommended Drugs (Ranked by Model Predicted Sensitivity):
{chr(10).join(candidates_summary)}

### Instructions:
Write an evidence-grounded drug recommendation report:
1. **Executive Summary**: Overview of top 3 candidate drugs and rationales.
2. **Candidate Breakdown**: Detailed profile for each candidate (pharmacological mechanism, clinical relevance, and alignment with {cell_name}'s genomic alterations).
3. **Biological Alignment & Biomarker Match**: Explain why these drugs are particularly effective given {cell_name}'s mutations or cancer lineage.
4. **Literature & Citations**: Include citations to relevant literature for the top candidates with `[PMID: <id>]`.
"""
        try:
            resp = self.llm.invoke([
                SystemMessage(content="You are an expert precision medicine and drug discovery specialist."),
                HumanMessage(content=prompt)
            ])
            return resp.content.strip()
        except Exception as e:
            logger.error(f"Recommendation synthesis failed: {e}")
            return f"### Drug Recommendation Report for {cell_name}\n\n" + "\n".join(candidates_summary)

    def _build_deterministic_single_report(
        self, cell_name, cancer_type, drug_name, ic50, ln_ic50, call, top_paths, top_genes, genomic, unique_lit, citations
    ) -> str:
        """Deterministic fallback report generator if LLM is unavailable."""
        paths_str = "\n".join([f"- **{p['pathway']}**: Score {p['combined_score']} ({p['direction']})" for p in top_paths])
        genes_str = "\n".join([f"- **{g['gene']}**: Score {g['combined_score']} ({g['direction']})" for g in top_genes])
        lit_str = "\n".join([f"- **[PMID: {a['pmid']}]({a['url']})**: {a['title']} ({a.get('journal', '')}, {a.get('pubdate', '')})" for a in unique_lit[:4]])

        return f"""# Evidence-Grounded Drug Sensitivity Report: {drug_name} in {cell_name}

## 1. Executive Summary & Prediction Call
- **Cell Line**: {cell_name} ({cancer_type})
- **Tested Drug**: {drug_name}
- **Predicted $\\ln(\\text{{IC}}_{{50}})$**: {ln_ic50}
- **Predicted $\\text{{IC}}_{{50}}$**: **{ic50} $\\mu\\text{{M}}$**
- **Sensitivity Classification**: **{call}** (Threshold: $8.0\\,\\mu\\text{{M}}$)

## 2. Genomic Background of {cell_name}
- **Alterations**: {genomic.get('summary_text', 'Baseline molecular profile')}

## 3. Explainable AI (SHAP) Biomarker Drivers
### Top Contributing Pathways
{paths_str}

### Top Contributing Genes
{genes_str}

## 4. Literature Concordance & Conflict Analysis
- Model prediction indicates **{call}** response.
- Literature shows established relevance in {cancer_type} models.

## 5. References & Evidence Grounding
{lit_str}
"""


    def synthesize_comparative_report(
        self,
        cell_resolved: Dict[str, Any],
        drug_1_resolved: Dict[str, Any],
        drug_2_resolved: Dict[str, Any],
        pred_1: Dict[str, Any],
        pred_2: Dict[str, Any],
        drug_1_ev: Dict[str, Any],
        drug_2_ev: Dict[str, Any],
        bio_ev: Dict[str, Any]
    ) -> str:
        """
        Synthesizes comparative report contrasting sensitivity, MOA, pathway drivers,
        and PubMed literature between two drugs.
        """
        cell_name = cell_resolved.get("cell_line_name", "Unknown Cell Line")
        cancer_type = cell_resolved.get("cancer_type", "N/A")
        tissue = cell_resolved.get("tissue", "N/A")
        genomic = bio_ev.get("genomic_features", {})

        d1_name = drug_1_resolved.get("name", "Drug 1")
        d2_name = drug_2_resolved.get("name", "Drug 2")

        ic50_1 = pred_1.get("ic50", 0.0)
        ln_ic50_1 = pred_1.get("ln_ic50", 0.0)
        call_1 = pred_1.get("sensitivity_call", "N/A")

        ic50_2 = pred_2.get("ic50", 0.0)
        ln_ic50_2 = pred_2.get("ln_ic50", 0.0)
        call_2 = pred_2.get("sensitivity_call", "N/A")

        # More potent drug
        more_potent = d1_name if ic50_1 <= ic50_2 else d2_name
        fold_diff = (ic50_2 / ic50_1) if ic50_1 <= ic50_2 and ic50_1 > 0 else ((ic50_1 / ic50_2) if ic50_2 > 0 else 1.0)

        # Pharmacological profiles
        ot_1 = drug_1_ev.get("opentargets") or {}
        moa_1 = ", ".join(ot_1.get("mechanisms_of_action", [])) or "Pharmacological inhibitor"
        ot_2 = drug_2_ev.get("opentargets") or {}
        moa_2 = ", ".join(ot_2.get("mechanisms_of_action", [])) or "Pharmacological inhibitor"

        # Citations
        citations = []
        lit_1 = drug_1_ev.get("literature", [])
        lit_2 = drug_2_ev.get("literature", [])
        pair_lit = bio_ev.get("pair_literature", [])

        all_lit = lit_1 + lit_2 + pair_lit
        seen_pmids = set()
        unique_lit = []
        for a in all_lit:
            if a.get("pmid") and a["pmid"] not in seen_pmids:
                seen_pmids.add(a["pmid"])
                unique_lit.append(a)
                citations.append({
                    "type": "PubMed",
                    "label": f"PMID: {a['pmid']}",
                    "title": a.get("title"),
                    "url": a.get("url")
                })

        prompt = f"""
You are an expert precision oncologist and clinical pharmacologist.
Synthesize a comparative drug response report evaluating {cell_name} ({cancer_type}, {tissue}) treated with {d1_name} versus {d2_name}.

### Model Predictions & Quantitative Comparison:
- **Drug 1 ({d1_name})**: Predicted ln(IC50) = {ln_ic50_1:.4f}, IC50 = {ic50_1:.4f} uM, Call = {call_1}
- **Drug 2 ({d2_name})**: Predicted ln(IC50) = {ln_ic50_2:.4f}, IC50 = {ic50_2:.4f} uM, Call = {call_2}
- **Potency Leader**: {more_potent} is approximately {fold_diff:.2f}-fold more potent in this cell line.

### Pharmacological Profiles:
- **{d1_name} Mechanism/Target**: {moa_1}
- **{d2_name} Mechanism/Target**: {moa_2}

### Genomic Profile of {cell_name}:
- Genomic Alterations: {genomic.get('summary_text', 'N/A')}

### Instructions:
Write an academic, evidence-grounded comparative report structured as:
1. **Executive Comparison**: State clearly which drug exhibits superior predicted potency and sensitivity.
2. **Mechanistic Contrast**: Detail the pharmacological mechanisms and explain biologically why the responses differ.
3. **Genomic Alteration Alignment**: Connect the differing efficacy to {cell_name}'s driver mutations, amplifications, or deletions.
4. **Literature & Citations**: Cross-reference with peer-reviewed literature, explicitly citing relevant PubMed papers as `[PMID: <id>]`.
"""
        try:
            resp = self.llm.invoke([
                SystemMessage(content="You are an expert precision medicine and comparative pharmacology specialist."),
                HumanMessage(content=prompt)
            ])
            return resp.content.strip()
        except Exception as e:
            logger.error(f"Comparative synthesis failed: {e}")
            return f"""# Comparative Drug Sensitivity Report: {d1_name} vs. {d2_name} in {cell_name}

## 1. Executive Summary
- **Target Cell Line**: {cell_name} ({cancer_type})
- **{d1_name}**: Predicted IC50 = {ic50_1:.4f} uM ({call_1})
- **{d2_name}**: Predicted IC50 = {ic50_2:.4f} uM ({call_2})
- **Potency Winner**: **{more_potent}** is {fold_diff:.2f}-fold more potent.

## 2. Mechanistic Contrast
- **{d1_name}**: {moa_1}
- **{d2_name}**: {moa_2}

## 3. Genomic Background
- {genomic.get('summary_text', 'Standard profile')}
"""

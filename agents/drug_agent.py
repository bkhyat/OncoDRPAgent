"""
Drug Agent: Responsible for Chemical and Pharmacological Profiling.
Handles:
1. Multi-identifier resolution (Name, Synonyms, ChEMBL ID, PubChem CID, SMILES).
2. Chemical validation via RDKit.
3. Multi-database knowledge retrieval (PubChem, ChEMBL, Open Targets).
4. Drug literature retrieval from PubMed.
5. Recommendation candidate profiling for top 3 drugs.
"""

import os
import re
import logging
from typing import Dict, Any, Optional, List
import pandas as pd
from rdkit import Chem, rdBase
rdBase.DisableLog('rdApp.error')

from tools.pubchem_tool import PubChemTool
from tools.chembl_tool import ChEMBLTool
from tools.opentargets_tool import OpenTargetsTool
from tools.pubmed_tool import PubMedTool

logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRUG_SMILES_PATH = os.path.join(PROJECT_ROOT, "data", "drug_smiles.csv")


class DrugAgent:
    """Specialized agent for pharmacology, chemical resolution, and drug literature."""

    def __init__(self):
        self.drugs_df = pd.read_csv(DRUG_SMILES_PATH)
        # Normalize local catalog
        self.name_to_row = {}
        self.noniso_to_row = {}
        for _, r in self.drugs_df.iterrows():
            clean_name = re.sub(r'[^a-zA-Z0-9]', '', str(r["drug_name"])).lower()
            self.name_to_row[clean_name] = r
            try:
                parent = max(str(r["SMILES"]).split("."), key=len)
                m = Chem.MolFromSmiles(parent)
                if m:
                    noniso = Chem.MolToSmiles(m, isomericSmiles=False)
                    self.noniso_to_row[noniso] = r
            except Exception:
                pass

    def _find_catalog_match_by_smiles(self, smiles: str) -> Optional[pd.Series]:
        """Matches a SMILES or its parent desalted scaffold to a drug in data/drug_smiles.csv."""
        if not smiles:
            return None
        try:
            parent = max(smiles.split("."), key=len)
            m = Chem.MolFromSmiles(parent)
            if m:
                noniso = Chem.MolToSmiles(m, isomericSmiles=False)
                return self.noniso_to_row.get(noniso)
        except Exception:
            pass
        return None

    def is_valid_smiles(self, text: str) -> bool:
        """Checks if string is a valid chemical SMILES."""
        if not text or len(text.strip()) < 3:
            return False
        # SMILES usually contain elements, rings, or brackets
        if not any(c in text for c in "=()[]#+-"):
            # Could be simple molecule, check with RDKit
            pass
        try:
            m = Chem.MolFromSmiles(text.strip())
            return m is not None
        except Exception:
            return False

    def resolve_drug(self, raw_input: str) -> Optional[Dict[str, Any]]:
        """
        Resolves drug from various formats:
        - Direct SMILES
        - ChEMBL ID (e.g. ChemBL 523435, CHEMBL523435)
        - PubChem CID (e.g. CID 5702198, PubChem 24825779)
        - Specific Drug Name in catalog or external database
        """
        if not raw_input:
            return None

        clean_text = raw_input.strip()
        # Clean off common trailing tags like "(drug)"
        clean_text = re.sub(r'\(.*drug.*\)', '', clean_text, flags=re.IGNORECASE).strip()

        # 1. Direct SMILES check
        if self.is_valid_smiles(clean_text):
            # Check if this SMILES matches a known compound in our catalog
            canon_input = Chem.CanonSmiles(clean_text)
            catalog_match = None
            for _, r in self.drugs_df.iterrows():
                try:
                    if Chem.CanonSmiles(str(r["SMILES"])) == canon_input:
                        catalog_match = r
                        break
                except Exception:
                    pass

            if catalog_match is not None:
                return {
                    "name": str(catalog_match["drug_name"]),
                    "smiles": clean_text,
                    "canonical_smiles": canon_input,
                    "drug_id": int(catalog_match["drug_id"]),
                    "source": "local_catalog_smiles_match"
                }

            # Lookup name on PubChem for this SMILES
            pc_info = PubChemTool.get_compound_by_smiles(clean_text)
            comp_name = pc_info.get("name") if pc_info else "Custom SMILES Compound"
            return {
                "name": comp_name,
                "smiles": clean_text,
                "canonical_smiles": canon_input,
                "cid": pc_info.get("cid") if pc_info else None,
                "formula": pc_info.get("formula") if pc_info else None,
                "source": "user_smiles"
            }

        # 2. ChEMBL ID pattern (e.g. "ChemBL 523435", "CHEMBL11359")
        if re.search(r'CHEMBL\s*\d+', clean_text, re.IGNORECASE):
            chembl_res = ChEMBLTool.resolve_chembl_id(clean_text)
            if chembl_res and chembl_res.get("smiles"):
                return {
                    "name": chembl_res.get("name", clean_text),
                    "smiles": chembl_res.get("smiles"),
                    "chembl_id": chembl_res.get("chembl_id"),
                    "cid": chembl_res.get("cid"),
                    "formula": chembl_res.get("formula"),
                    "inchikey": chembl_res.get("inchikey"),
                    "chembl_url": chembl_res.get("chembl_url"),
                    "source": "chembl_resolution"
                }

        # 3. PubChem CID pattern (e.g. "CID 5702198", "PubChem 24825779")
        cid_match = re.search(r'(?:CID|PubChem)\s*[:#]?\s*(\d+)', clean_text, re.IGNORECASE)
        if cid_match:
            cid = int(cid_match.group(1))
            pc_res = PubChemTool.get_compound_by_cid(cid)
            if pc_res and pc_res.get("smiles"):
                return {
                    "name": pc_res.get("name"),
                    "smiles": pc_res.get("smiles"),
                    "cid": cid,
                    "formula": pc_res.get("formula"),
                    "inchikey": pc_res.get("inchikey"),
                    "pubchem_url": pc_res.get("pubchem_url"),
                    "source": "pubchem_cid_resolution"
                }

        # 4. Check Local Catalog by Name (Exact or Normalized)
        norm_key = re.sub(r'[^a-zA-Z0-9]', '', clean_text).lower()
        if norm_key in self.name_to_row:
            row = self.name_to_row[norm_key]
            return {
                "name": str(row["drug_name"]),
                "smiles": str(row["SMILES"]),
                "drug_id": int(row["drug_id"]),
                "source": "local_catalog"
            }

        # Substring search in local catalog
        for k, row in self.name_to_row.items():
            if len(norm_key) >= 4 and (norm_key in k or k in norm_key):
                return {
                    "name": str(row["drug_name"]),
                    "smiles": str(row["SMILES"]),
                    "drug_id": int(row["drug_id"]),
                    "source": "local_catalog_fuzzy"
                }

        # 5. External PubChem lookup by name
        pc_lookup = PubChemTool.get_compound_by_name(clean_text)
        if pc_lookup and pc_lookup.get("smiles"):
            raw_smiles = pc_lookup.get("smiles")
            cat_match = self._find_catalog_match_by_smiles(raw_smiles)
            if cat_match is not None:
                return {
                    "name": str(cat_match["drug_name"]),
                    "smiles": str(cat_match["SMILES"]),
                    "drug_id": int(cat_match["drug_id"]),
                    "cid": pc_lookup.get("cid"),
                    "formula": pc_lookup.get("formula"),
                    "inchikey": pc_lookup.get("inchikey"),
                    "pubchem_url": pc_lookup.get("pubchem_url"),
                    "source": "catalog_pubchem_synonym_match"
                }
            return {
                "name": pc_lookup.get("name", clean_text),
                "smiles": raw_smiles,
                "cid": pc_lookup.get("cid"),
                "formula": pc_lookup.get("formula"),
                "inchikey": pc_lookup.get("inchikey"),
                "pubchem_url": pc_lookup.get("pubchem_url"),
                "source": "pubchem_name_lookup"
            }

        # 6. External Open Targets search by name
        ot_lookup = OpenTargetsTool.search_drug_by_name(clean_text)
        if ot_lookup and ot_lookup.get("chembl_id"):
            # Resolve ChEMBL ID to SMILES
            chembl_res = ChEMBLTool.resolve_chembl_id(ot_lookup["chembl_id"])
            if chembl_res and chembl_res.get("smiles"):
                raw_smiles = chembl_res.get("smiles")
                cat_match = self._find_catalog_match_by_smiles(raw_smiles)
                if cat_match is not None:
                    return {
                        "name": str(cat_match["drug_name"]),
                        "smiles": str(cat_match["SMILES"]),
                        "drug_id": int(cat_match["drug_id"]),
                        "chembl_id": ot_lookup.get("chembl_id"),
                        "cid": chembl_res.get("cid"),
                        "opentargets": ot_lookup,
                        "source": "catalog_opentargets_synonym_match"
                    }
                return {
                    "name": ot_lookup.get("name", clean_text),
                    "smiles": raw_smiles,
                    "chembl_id": ot_lookup.get("chembl_id"),
                    "cid": chembl_res.get("cid"),
                    "opentargets": ot_lookup,
                    "source": "opentargets_lookup"
                }

        return None

    def gather_drug_profile(self, drug_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Pulls comprehensive pharmacological knowledge from PubChem, ChEMBL, Open Targets, and PubMed.
        """
        drug_name = drug_info.get("name", "Unknown Drug")
        chembl_id = drug_info.get("chembl_id")
        cid = drug_info.get("cid")

        # 1. PubChem Properties
        pubchem_data = None
        if cid:
            pubchem_data = PubChemTool.get_compound_by_cid(cid)
        elif drug_name:
            pubchem_data = PubChemTool.get_compound_by_name(drug_name)

        # 2. Open Targets Mechanism & Indications
        ot_data = None
        if chembl_id:
            ot_data = OpenTargetsTool.get_drug_by_chembl_id(chembl_id)
        if not ot_data and drug_name:
            ot_data = OpenTargetsTool.search_drug_by_name(drug_name)

        # 3. PubMed Drug Literature
        drug_articles = PubMedTool.search_drug_literature(drug_name, max_results=3)

        return {
            "drug_name": drug_name,
            "smiles": drug_info.get("smiles"),
            "pubchem": pubchem_data,
            "opentargets": ot_data,
            "literature": drug_articles
        }

    def profile_top_candidates(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Profiles the top 3 recommended drugs with Open Targets and PubMed."""
        profiled = []
        for cand in candidates[:3]:
            name = cand["drug_name"]
            ot = OpenTargetsTool.search_drug_by_name(name)
            lit = PubMedTool.search_drug_literature(name, max_results=2)
            c_copy = dict(cand)
            c_copy["opentargets"] = ot
            c_copy["literature"] = lit
            profiled.append(c_copy)
        return profiled

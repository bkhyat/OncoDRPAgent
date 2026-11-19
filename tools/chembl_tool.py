"""
ChEMBL & UniChem Tool for Bioactive Molecule Resolution and Profiling.
Uses UniChem v1 API for high-reliability cross-referencing and ChEMBL REST for bioactivity.
"""

import re
import logging
from typing import Dict, Any, Optional
import requests

from .pubchem_tool import PubChemTool

logger = logging.getLogger(__name__)

CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"
UNICHEM_BASE = "https://www.ebi.ac.uk/unichem/api/v1"


class ChEMBLTool:
    """Handles ChEMBL ID resolution and pharmacology data retrieval."""

    @staticmethod
    def normalize_chembl_id(identifier: str) -> str:
        """Extracts and normalizes CHEMBL ID e.g. 'ChemBL 523435' -> 'CHEMBL523435'."""
        m = re.search(r'CHEMBL\s*(\d+)', identifier, re.IGNORECASE)
        if m:
            return f"CHEMBL{m.group(1)}"
        m_num = re.match(r'^\d+$', identifier.strip())
        if m_num:
            return f"CHEMBL{identifier.strip()}"
        return identifier.strip().upper()

    @classmethod
    def resolve_chembl_id(cls, chembl_id_str: str) -> Optional[Dict[str, Any]]:
        """
        Resolves ChEMBL ID via UniChem v1 to obtain InChIKey, PubChem CID, and SMILES.
        UniChem is maintained by EMBL-EBI and provides rock-solid cross-referencing.
        """
        chembl_id = cls.normalize_chembl_id(chembl_id_str)
        try:
            # Query UniChem source 1 (ChEMBL)
            payload = {
                "compound": chembl_id,
                "type": "sourceID",
                "sourceID": 1
            }
            resp = requests.post(f"{UNICHEM_BASE}/compounds", json=payload, timeout=8)
            if resp.status_code == 200:
                data = resp.json()
                compounds = data.get("compounds", [])
                if compounds:
                    c = compounds[0]
                    inchikey = c.get("standardInchiKey", "")
                    sources = c.get("sources", [])
                    pubchem_cid = None
                    for src in sources:
                        if src.get("shortName") == "pubchem":
                            try:
                                pubchem_cid = int(src.get("compoundId"))
                            except (ValueError, TypeError):
                                pass

                    # If we got a PubChem CID, pull full properties from PubChem
                    if pubchem_cid:
                        pc_info = PubChemTool.get_compound_by_cid(pubchem_cid)
                        if pc_info:
                            pc_info["chembl_id"] = chembl_id
                            pc_info["chembl_url"] = f"https://www.ebi.ac.uk/chembl/compound_report_card/{chembl_id}/"
                            return pc_info

                    return {
                        "chembl_id": chembl_id,
                        "cid": pubchem_cid,
                        "inchikey": inchikey,
                        "chembl_url": f"https://www.ebi.ac.uk/chembl/compound_report_card/{chembl_id}/"
                    }
        except Exception as e:
            logger.warning(f"UniChem lookup for '{chembl_id}' failed: {e}")

        # Fallback to direct ChEMBL REST if reachable
        try:
            resp = requests.get(
                f"{CHEMBL_BASE}/molecule/{chembl_id}?format=json",
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=6
            )
            if resp.status_code == 200:
                m_data = resp.json()
                structs = m_data.get("molecule_structures") or {}
                smiles = structs.get("canonical_smiles", "")
                pref_name = m_data.get("pref_name") or chembl_id
                return {
                    "chembl_id": chembl_id,
                    "name": pref_name,
                    "smiles": smiles,
                    "molecule_type": m_data.get("molecule_type", ""),
                    "max_phase": m_data.get("max_phase", ""),
                    "chembl_url": f"https://www.ebi.ac.uk/chembl/compound_report_card/{chembl_id}/"
                }
        except Exception as e:
            logger.warning(f"Direct ChEMBL REST lookup for '{chembl_id}' failed: {e}")

        return None


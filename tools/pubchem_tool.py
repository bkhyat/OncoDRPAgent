"""
PubChem Tool for Chemical and Pharmacological Data Retrieval.
Interacts with PubChem PUG REST API.
"""

import logging
from typing import Dict, Any, Optional
import requests

logger = logging.getLogger(__name__)

PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"


class PubChemTool:
    """Retrieves chemical properties, identifiers, and synonyms from PubChem."""

    @staticmethod
    def get_compound_by_name(name: str) -> Optional[Dict[str, Any]]:
        """Resolves compound by name or synonym."""
        try:
            url = f"{PUBCHEM_BASE}/compound/name/{requests.utils.quote(name)}/property/Title,IUPACName,MolecularFormula,MolecularWeight,ConnectivitySMILES,CanonicalSMILES,InChIKey/JSON"
            resp = requests.get(url, timeout=10)
            if resp.status_code == 200:
                props = resp.json().get("PropertyTable", {}).get("Properties", [])
                if props:
                    p = props[0]
                    smiles = p.get("ConnectivitySMILES") or p.get("CanonicalSMILES", "")
                    cid = p.get("CID")
                    return {
                        "cid": cid,
                        "name": p.get("Title", name),
                        "iupac_name": p.get("IUPACName", ""),
                        "formula": p.get("MolecularFormula", ""),
                        "molecular_weight": p.get("MolecularWeight", ""),
                        "smiles": smiles,
                        "inchikey": p.get("InChIKey", ""),
                        "pubchem_url": f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}" if cid else ""
                    }
        except Exception as e:
            logger.warning(f"PubChem lookup for '{name}' failed: {e}")
        return None

    @staticmethod
    def get_compound_by_cid(cid: int) -> Optional[Dict[str, Any]]:
        """Retrieves compound metadata by PubChem CID."""
        try:
            url = f"{PUBCHEM_BASE}/compound/cid/{cid}/property/Title,IUPACName,MolecularFormula,MolecularWeight,ConnectivitySMILES,CanonicalSMILES,InChIKey/JSON"
            resp = requests.get(url, timeout=10)
            if resp.status_code == 200:
                props = resp.json().get("PropertyTable", {}).get("Properties", [])
                if props:
                    p = props[0]
                    smiles = p.get("ConnectivitySMILES") or p.get("CanonicalSMILES", "")
                    return {
                        "cid": cid,
                        "name": p.get("Title", f"CID-{cid}"),
                        "iupac_name": p.get("IUPACName", ""),
                        "formula": p.get("MolecularFormula", ""),
                        "molecular_weight": p.get("MolecularWeight", ""),
                        "smiles": smiles,
                        "inchikey": p.get("InChIKey", ""),
                        "pubchem_url": f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}"
                    }
        except Exception as e:
            logger.warning(f"PubChem lookup for CID '{cid}' failed: {e}")
        return None

    @staticmethod
    def get_compound_by_smiles(smiles: str) -> Optional[Dict[str, Any]]:
        """Identifies compound metadata from a SMILES string."""
        try:
            url = f"{PUBCHEM_BASE}/compound/smiles/{requests.utils.quote(smiles)}/property/Title,IUPACName,MolecularFormula,MolecularWeight,ConnectivitySMILES,CanonicalSMILES,InChIKey/JSON"
            resp = requests.get(url, timeout=10)
            if resp.status_code == 200:
                props = resp.json().get("PropertyTable", {}).get("Properties", [])
                if props:
                    p = props[0]
                    cid = p.get("CID")
                    return {
                        "cid": cid,
                        "name": p.get("Title", "Unknown Compound"),
                        "iupac_name": p.get("IUPACName", ""),
                        "formula": p.get("MolecularFormula", ""),
                        "molecular_weight": p.get("MolecularWeight", ""),
                        "smiles": p.get("ConnectivitySMILES") or p.get("CanonicalSMILES", smiles),
                        "inchikey": p.get("InChIKey", ""),
                        "pubchem_url": f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}" if cid else ""
                    }
        except Exception as e:
            logger.warning(f"PubChem SMILES lookup failed: {e}")
        return None


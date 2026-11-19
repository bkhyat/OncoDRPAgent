"""
Open Targets Tool for Mechanism of Action and Clinical Target Profiling.
Interacts with the Open Targets GraphQL API (v4).
"""

import logging
from typing import Dict, Any, Optional, List
import requests

logger = logging.getLogger(__name__)

OPENTARGETS_GRAPHQL_URL = "https://api.platform.opentargets.org/api/v4/graphql"


class OpenTargetsTool:
    """Retrieves mechanism of action, molecular targets, clinical phase, and indications."""

    @staticmethod
    def get_drug_by_chembl_id(chembl_id: str) -> Optional[Dict[str, Any]]:
        """Queries Open Targets for a specific ChEMBL ID."""
        query = """
        query drugInfo($chemblId: String!) {
          drug(chemblId: $chemblId) {
            id
            name
            description
            drugType
            maximumClinicalStage
            mechanismsOfAction {
              rows {
                mechanismOfAction
                actionType
                targets {
                  id
                  approvedSymbol
                  approvedName
                }
              }
            }
            indications {
              rows {
                disease {
                  id
                  name
                }
              }
            }
          }
        }
        """
        try:
            resp = requests.post(
                OPENTARGETS_GRAPHQL_URL,
                json={"query": query, "variables": {"chemblId": chembl_id}},
                timeout=10
            )
            if resp.status_code == 200:
                data = resp.json().get("data", {}).get("drug")
                if data:
                    return OpenTargetsTool._format_drug_data(data)
        except Exception as e:
            logger.warning(f"Open Targets drug lookup failed for {chembl_id}: {e}")
        return None

    @staticmethod
    def search_drug_by_name(drug_name: str) -> Optional[Dict[str, Any]]:
        """Searches Open Targets for a drug name and retrieves full profile."""
        search_query = """
        query searchDrug($name: String!) {
          search(queryString: $name, entityNames: ["drug"]) {
            hits {
              id
              name
              description
              entity
            }
          }
        }
        """
        try:
            resp = requests.post(
                OPENTARGETS_GRAPHQL_URL,
                json={"query": search_query, "variables": {"name": drug_name}},
                timeout=10
            )
            if resp.status_code == 200:
                hits = resp.json().get("data", {}).get("search", {}).get("hits", [])
                if hits:
                    best_chembl_id = hits[0]["id"]
                    return OpenTargetsTool.get_drug_by_chembl_id(best_chembl_id)
        except Exception as e:
            logger.warning(f"Open Targets drug search failed for '{drug_name}': {e}")
        return None

    @staticmethod
    def _format_drug_data(raw: Dict[str, Any]) -> Dict[str, Any]:
        """Formats Open Targets drug response into clean structured summary."""
        moa_dict = raw.get("mechanismsOfAction") or {}
        moa_rows = moa_dict.get("rows", []) if isinstance(moa_dict, dict) else []
        mechanisms = []
        all_targets = []
        for row in moa_rows:
            action = row.get("mechanismOfAction", "")
            action_type = row.get("actionType", "")
            for t in row.get("targets", []):
                sym = t.get("approvedSymbol", "")
                name = t.get("approvedName", "")
                all_targets.append({"symbol": sym, "name": name, "ensembl_id": t.get("id")})
                label = f"{action} [{sym}]" if sym else action
                if label and label not in mechanisms:
                    mechanisms.append(label)

        indications_dict = raw.get("indications") or {}
        indications_rows = indications_dict.get("rows", []) if isinstance(indications_dict, dict) else []
        indications = []
        for ind in indications_rows[:8]:
            disease = ind.get("disease", {}).get("name")
            if disease and disease not in indications:
                indications.append(disease)

        return {
            "chembl_id": raw.get("id"),
            "name": raw.get("name"),
            "description": raw.get("description") or "No description available.",
            "drug_type": raw.get("drugType"),
            "max_clinical_stage": raw.get("maximumClinicalStage"),
            "mechanisms": mechanisms,
            "target_genes": all_targets,
            "indications": indications,
            "opentargets_url": f"https://platform.opentargets.org/drug/{raw.get('id')}"
        }

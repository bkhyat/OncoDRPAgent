"""
PubMed Tool for Evidence Retrieval via NCBI E-utilities.
Provides search, summary, and abstract retrieval with caching.
"""

import logging
import xml.etree.ElementTree as ET
from typing import List, Dict, Any, Optional
import requests

logger = logging.getLogger(__name__)

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


class PubMedTool:
    """Queries PubMed E-utilities for scientific literature."""
    _cache: Dict[str, List[Dict[str, Any]]] = {}

    @classmethod
    def query_pubmed(cls, term: str, max_results: int = 3) -> List[Dict[str, Any]]:
        """Executes esearch + esummary + efetch to retrieve metadata & abstract snippets."""
        cache_key = f"{term}_{max_results}"
        if cache_key in cls._cache:
            return cls._cache[cache_key]

        try:
            # 1. Search for PMIDs
            search_url = f"{EUTILS_BASE}/esearch.fcgi"
            params = {
                "db": "pubmed",
                "term": term,
                "retmode": "json",
                "retmax": max_results,
                "sort": "relevance"
            }
            res = requests.get(search_url, params=params, timeout=8).json()
            id_list = res.get("esearchresult", {}).get("idlist", [])
            if not id_list:
                cls._cache[cache_key] = []
                return []

            # 2. Fetch Summaries
            summary_url = f"{EUTILS_BASE}/esummary.fcgi"
            sum_params = {
                "db": "pubmed",
                "id": ",".join(id_list),
                "retmode": "json"
            }
            sum_res = requests.get(summary_url, params=sum_params, timeout=8).json().get("result", {})

            # 3. Fetch Abstracts via efetch XML
            abstracts: Dict[str, str] = {}
            try:
                fetch_url = f"{EUTILS_BASE}/efetch.fcgi"
                fetch_params = {
                    "db": "pubmed",
                    "id": ",".join(id_list),
                    "retmode": "xml"
                }
                f_resp = requests.get(fetch_url, params=fetch_params, timeout=10)
                if f_resp.status_code == 200:
                    root = ET.fromstring(f_resp.content)
                    for article in root.iter("PubmedArticle"):
                        pmid_elem = article.find(".//PMID")
                        if pmid_elem is not None and pmid_elem.text:
                            curr_pmid = pmid_elem.text.strip()
                            texts = [elem.text for elem in article.iter("AbstractText") if elem.text]
                            if texts:
                                abstracts[curr_pmid] = " ".join(texts)
            except Exception as e:
                logger.debug(f"Abstract fetch optional fallback: {e}")

            articles = []
            for pmid in id_list:
                doc = sum_res.get(pmid, {})
                title = doc.get("title", "No Title")
                source = doc.get("source", "")
                pubdate = doc.get("pubdate", "")
                authors = [a.get("name", "") for a in doc.get("authors", [])[:3]]
                author_str = ", ".join(authors) if authors else "Unknown"

                raw_abstract = abstracts.get(pmid, "")
                abstract_snippet = (raw_abstract[:350] + "...") if len(raw_abstract) > 350 else raw_abstract

                articles.append({
                    "pmid": pmid,
                    "title": title,
                    "authors": author_str,
                    "journal": source,
                    "pubdate": pubdate,
                    "abstract": abstract_snippet or "Abstract text not indexed or unavailable.",
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                })

            cls._cache[cache_key] = articles
            return articles
        except Exception as e:
            logger.warning(f"PubMed query failed for '{term}': {e}")
            return []

    @classmethod
    def search_drug_literature(cls, drug_name: str, max_results: int = 3) -> List[Dict[str, Any]]:
        """Searches oncology & pharmacology literature for a drug."""
        query = f'"{drug_name}"[Title/Abstract] AND (cancer OR oncology OR "mechanism of action" OR resistance OR sensitivity)'
        return cls.query_pubmed(query, max_results=max_results)

    @classmethod
    def search_cell_line_literature(cls, cell_line_name: str, cancer_type: Optional[str] = None, max_results: int = 3) -> List[Dict[str, Any]]:
        """Searches cancer biology literature for a cell line."""
        if cancer_type and cancer_type != "UNCLASSIFIED":
            query = f'("{cell_line_name}"[Title/Abstract]) AND ("{cancer_type}" OR cancer OR tumor)'
        else:
            query = f'"{cell_line_name}"[Title/Abstract] AND (cancer OR cell line)'
        return cls.query_pubmed(query, max_results=max_results)

    @classmethod
    def search_pair_literature(cls, drug_name: str, cell_line_name: str, max_results: int = 3) -> List[Dict[str, Any]]:
        """Searches specific literature discussing the drug and cell line interaction."""
        query = f'"{drug_name}"[Title/Abstract] AND "{cell_line_name}"[Title/Abstract]'
        res = cls.query_pubmed(query, max_results=max_results)
        # If no strict exact match, broaden slightly
        if not res:
            query_broad = f'"{drug_name}" AND "{cell_line_name}"'
            res = cls.query_pubmed(query_broad, max_results=max_results)
        return res

    @classmethod
    def search_xai_literature(
        cls,
        genes: List[str],
        pathways: List[str],
        cancer_type: Optional[str] = None,
        drug_name: Optional[str] = None,
        max_results: int = 3
    ) -> List[Dict[str, Any]]:
        """Searches literature connecting top XAI genes/pathways to the cancer type and drug response."""
        top_genes = [g for g in genes if g][:3]
        if not top_genes:
            return []
        gene_clause = " OR ".join([f'"{g}"[Title/Abstract]' for g in top_genes])
        context_parts = []
        if drug_name:
            context_parts.append(f'"{drug_name}"')
        if cancer_type and cancer_type != "UNCLASSIFIED":
            context_parts.append(f'"{cancer_type}"')

        context_str = " AND ".join(context_parts) if context_parts else "cancer"
        query = f"({gene_clause}) AND ({context_str}) AND (resistance OR sensitivity OR response)"
        return cls.query_pubmed(query, max_results=max_results)

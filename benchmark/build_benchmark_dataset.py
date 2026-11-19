"""
Script to build, validate, and export the Multi-Agent Precision Oncology Benchmark Dataset.
Strictly focused on Lung Cancer (NSCLC: LUAD & LUSC) cell lines and their exact most sensitive
and most resistant paired drugs from GDSC/CTRP/PathDSP experimental data.

Cell Lines (8):
  - VMRC-LCD   (COSMIC: 713869,  Model: SIDM00320, LUAD) -> Drugs: [1051, 1191]
  - SW1573     (COSMIC: 724878,  Model: SIDM01163, LUAD) -> Drugs: [1023, 1558]
  - KNS-62     (COSMIC: 753569,  Model: SIDM00606, LUSC) -> Drugs: [1553, 1849]
  - LC-2-ad    (COSMIC: 907786,  Model: SIDM00297, LUAD) -> Drugs: [1507, 1008]
  - NCI-H1993  (COSMIC: 908476,  Model: SIDM00758, LUAD) -> Drugs: [1936, 1940]
  - NCI-H3122  (COSMIC: 1240190, Model: SIDM00137, LUAD) -> Drugs: [1083, 1191]
  - EMC-BAC-1  (COSMIC: 1503369, Model: SIDM00048, LUAD) -> Drugs: [1563, 1037]
  - EMC-BAC-2  (COSMIC: 1503370, Model: SIDM00047, LUAD) -> Drugs: [1617, 2111]

Drugs (15):
  - 1051: Alisertib
  - 1191: Bortezomib
  - 1023: GW441756
  - 1558: Lapatinib
  - 1553: Uprosertib
  - 1849: Sabutoclax
  - 1507: Ruxolitinib
  - 1008: Methotrexate
  - 1936: Savolitinib
  - 1940: WIKI4
  - 1083: Crizotinib
  - 1563: EPZ5676
  - 1037: BX795
  - 1617: AZD5582
  - 2111: VE821

Tasks:
  1. Single Prediction / Interpretation: Tested strictly within the assigned sensitive/resistant pair
  2. Comparative: Directly contrasts the assigned sensitive vs. resistant drug pair
  3. Recommendation / Screening: Recommends candidates across the 8 cell lines
"""

import os
import json
from typing import Dict, Any, List
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
BENCHMARK_DIR = os.path.join(PROJECT_ROOT, "benchmark")

# 1. Load project data to validate exact catalog alignment
cell_df = pd.read_csv(os.path.join(DATA_DIR, "cell_lines.csv"))
drug_df = pd.read_csv(os.path.join(DATA_DIR, "drug_smiles.csv"))

# Build index of verified drugs in drug_smiles.csv
drug_smiles_lookup = {}
for _, row in drug_df.iterrows():
    drug_smiles_lookup[row["drug_name"].lower()] = {
        "drug_id": int(row["drug_id"]),
        "drug_name": str(row["drug_name"]),
        "smiles": str(row["SMILES"])
    }

# Build index of verified cell lines in cell_lines.csv
cell_line_lookup = {}
for _, row in cell_df.iterrows():
    c_name = str(row["Cell line Name"])
    cell_line_lookup[c_name.lower()] = {
        "cell_line_name": c_name,
        "model_id": str(row["Model ID"]),
        "cosmic_id": int(row["COSMIC ID"]),
        "tissue": str(row["Tissue"]),
        "cancer_type": str(row["TCGA Classfication"])
    }

# -----------------------------------------------------------------------------
# CURATED DRUGS (15) - Enriched via PubChem, ChEMBL, and OpenTargets
# -----------------------------------------------------------------------------
CURATED_DRUGS = {
    "alisertib": {
        "canonical_name": "Alisertib",
        "synonym": "MLN8237",
        "pubchem_cid": 24771867,
        "chembl_id": "CHEMBL483158",
        "moa": "Selective Aurora kinase A (AURKA) inhibitor causing mitotic spindle disruption, G2/M arrest, and apoptosis",
        "therapeutic_class": "Aurora Kinase A Inhibitor",
        "primary_target": "AURKA"
    },
    "bortezomib": {
        "canonical_name": "Bortezomib",
        "synonym": "Velcade",
        "pubchem_cid": 387447,
        "chembl_id": "CHEMBL325041",
        "moa": "Reversible 26S proteasome inhibitor leading to accumulation of polyubiquitinated pro-apoptotic proteins and NF-kB suppression",
        "therapeutic_class": "26S Proteasome Inhibitor",
        "primary_target": "PSMB5"
    },
    "gw441756": {
        "canonical_name": "GW441756",
        "synonym": "GW-441756",
        "pubchem_cid": 73755109,
        "chembl_id": "CHEMBL5308477",
        "moa": "Potent and selective ATP-competitive inhibitor of TrkA (NTRK1) receptor tyrosine kinase",
        "therapeutic_class": "TrkA Inhibitor",
        "primary_target": "NTRK1"
    },
    "lapatinib": {
        "canonical_name": "Lapatinib",
        "synonym": "Tykerb",
        "pubchem_cid": 208908,
        "chembl_id": "CHEMBL554",
        "moa": "Dual reversible tyrosine kinase inhibitor of EGFR (HER1) and ERBB2 (HER2)",
        "therapeutic_class": "Dual EGFR/HER2 Inhibitor",
        "primary_target": "EGFR, ERBB2"
    },
    "uprosertib": {
        "canonical_name": "Uprosertib",
        "synonym": "GSK2141795",
        "pubchem_cid": 51042438,
        "chembl_id": "CHEMBL3137336",
        "moa": "Potent, ATP-competitive pan-Akt (Akt1/Akt2/Akt3) kinase inhibitor blocking downstream survival and mTOR signaling",
        "therapeutic_class": "Pan-Akt Kinase Inhibitor",
        "primary_target": "AKT1, AKT2, AKT3"
    },
    "sabutoclax": {
        "canonical_name": "Sabutoclax",
        "synonym": "BI-97C1",
        "pubchem_cid": 46236925,
        "chembl_id": "CHEMBL6150362",
        "moa": "Pan-Bcl-2 family protein antagonist (inhibits Bcl-2, Bcl-xL, Mcl-1, and Bfl-1), activating mitochondrial apoptosis",
        "therapeutic_class": "Pan-Bcl-2 Family Antagonist",
        "primary_target": "BCL2, BCL2L1, MCL1"
    },
    "ruxolitinib": {
        "canonical_name": "Ruxolitinib",
        "synonym": "Jakafi",
        "pubchem_cid": 25126798,
        "chembl_id": "CHEMBL1789941",
        "moa": "Selective Janus kinase 1 and 2 (JAK1/JAK2) inhibitor, suppressing STAT3/STAT5 phosphorylation and signaling",
        "therapeutic_class": "JAK1/JAK2 Inhibitor",
        "primary_target": "JAK1, JAK2"
    },
    "methotrexate": {
        "canonical_name": "Methotrexate",
        "synonym": "Rheumatrex",
        "pubchem_cid": 126941,
        "chembl_id": "CHEMBL34259",
        "moa": "Inhibition of dihydrofolate reductase (DHFR), depleting tetrahydrofolates and blocking de novo purine/thymidylate synthesis",
        "therapeutic_class": "Antifolate Antimetabolite",
        "primary_target": "DHFR"
    },
    "savolitinib": {
        "canonical_name": "Savolitinib",
        "synonym": "Orpathys",
        "pubchem_cid": 68289010,
        "chembl_id": "CHEMBL3334567",
        "moa": "Potent and selective ATP-competitive small-molecule inhibitor of MET receptor tyrosine kinase",
        "therapeutic_class": "Selective MET Inhibitor",
        "primary_target": "MET"
    },
    "wiki4": {
        "canonical_name": "WIKI4",
        "synonym": "WIKI-4",
        "pubchem_cid": 2984337,
        "chembl_id": "CHEMBL4303453",
        "moa": "Selective inhibitor of tankyrase 1 and 2 (TNKS1/2), preventing AXIN degradation and suppressing Wnt/beta-catenin signaling",
        "therapeutic_class": "Tankyrase / Wnt Inhibitor",
        "primary_target": "TNKS1, TNKS2"
    },
    "crizotinib": {
        "canonical_name": "Crizotinib",
        "synonym": "Xalkori",
        "pubchem_cid": 11626560,
        "chembl_id": "CHEMBL601719",
        "moa": "Reversible ATP-competitive inhibitor of ALK, MET, and ROS1 receptor tyrosine kinases",
        "therapeutic_class": "ALK/MET/ROS1 Inhibitor",
        "primary_target": "ALK, MET, ROS1"
    },
    "epz5676": {
        "canonical_name": "EPZ5676",
        "synonym": "Pinometostat",
        "pubchem_cid": 57345410,
        "chembl_id": "CHEMBL3414626",
        "moa": "Selective S-adenosylmethionine (SAM)-competitive inhibitor of DOT1L histone H3K79 methyltransferase",
        "therapeutic_class": "DOT1L Methyltransferase Inhibitor",
        "primary_target": "DOT1L"
    },
    "bx795": {
        "canonical_name": "BX795",
        "synonym": "BX-795",
        "pubchem_cid": 10077147,
        "chembl_id": "CHEMBL577784",
        "moa": "Dual inhibitor of 3-phosphoinositide-dependent kinase-1 (PDK1) and TBK1 / IKKepsilon kinases",
        "therapeutic_class": "PDK1/TBK1 Kinase Inhibitor",
        "primary_target": "PDPK1, TBK1"
    },
    "azd5582": {
        "canonical_name": "AZD5582",
        "synonym": "AZD-5582",
        "pubchem_cid": 49847690,
        "chembl_id": "CHEMBL3108827",
        "moa": "Dimeric Smac mimetic / IAP antagonist inducing rapid degradation of cIAP1/cIAP2 and XIAP, triggering caspase-8 activation",
        "therapeutic_class": "Smac Mimetic / IAP Antagonist",
        "primary_target": "BIRC2, BIRC3, XIAP"
    },
    "ve821": {
        "canonical_name": "VE821",
        "synonym": "VE-821",
        "pubchem_cid": 51000408,
        "chembl_id": "CHEMBL1766779",
        "moa": "Potent, selective ATP-competitive inhibitor of ATR kinase, sensitizing cancer cells to replication fork collapse",
        "therapeutic_class": "ATR Kinase Inhibitor",
        "primary_target": "ATR"
    }
}

# Attach SMILES and drug_id from drug_smiles.csv
for k, v in CURATED_DRUGS.items():
    if k in drug_smiles_lookup:
        v["smiles"] = drug_smiles_lookup[k]["smiles"]
        v["drug_id"] = drug_smiles_lookup[k]["drug_id"]
    else:
        raise ValueError(f"Drug '{k}' not found in drug_smiles.csv!")

# -----------------------------------------------------------------------------
# CURATED CELL LINES (8) - Lung Cancer Focus (LUAD & LUSC) with Paired Sensitive/Resistant Drugs
# -----------------------------------------------------------------------------
CURATED_CELL_LINES = {
    "vmrc-lcd": {
        "name": "VMRC-LCD",
        "model_id": "SIDM00320",
        "cosmic_id": 713869,
        "tissue": "lung",
        "cancer_type": "LUAD",
        "drivers": ["STK11 (VAF=1.0)", "TP53 (VAF=1.0)", "PIK3CA (VAF=1.0)", "CDK4 (+2)", "CDKN2A (-2)"],
        "context": "Aggressive lung adenocarcinoma with co-mutant STK11/TP53/PIK3CA and CDK4 amplification, driving dependency on mitotic regulators.",
        "sensitive_drug_key": "alisertib",
        "sensitive_drug_id": 1051,
        "sensitive_ln_ic50": -1.0755,
        "resistant_drug_key": "bortezomib",
        "resistant_drug_id": 1191,
        "resistant_ln_ic50": 3.8022
    },
    "sw1573": {
        "name": "SW1573",
        "model_id": "SIDM01163",
        "cosmic_id": 724878,
        "tissue": "lung",
        "cancer_type": "LUAD",
        "drivers": ["KRAS G12C (VAF=0.85)", "CTNNB1 (VAF=0.64)", "ATM (VAF=0.53)", "CDKN2A (-2)", "SMAD4 (-2)"],
        "context": "Canonical KRAS G12C mutant LUAD line; downstream MAPK activation bypasses EGFR/HER2 blockade causing intrinsic Lapatinib resistance.",
        "sensitive_drug_key": "gw441756",
        "sensitive_drug_id": 1023,
        "sensitive_ln_ic50": -0.9119,
        "resistant_drug_key": "lapatinib",
        "resistant_drug_id": 1558,
        "resistant_ln_ic50": 2.8884
    },
    "kns-62": {
        "name": "KNS-62",
        "model_id": "SIDM00606",
        "cosmic_id": 753569,
        "tissue": "lung",
        "cancer_type": "LUSC",
        "drivers": ["ATM (VAF=1.0)", "CDKN2A (VAF=1.0)", "RB1 (VAF=1.0)", "EGFR (+2)", "PIK3CA (+2)"],
        "context": "Squamous lung carcinoma with high-level PIK3CA amplification driving hyperactive Akt survival signaling and marked sensitivity to Uprosertib.",
        "sensitive_drug_key": "uprosertib",
        "sensitive_drug_id": 1553,
        "sensitive_ln_ic50": -1.7290,
        "resistant_drug_key": "sabutoclax",
        "resistant_drug_id": 1849,
        "resistant_ln_ic50": 1.9488
    },
    "lc-2-ad": {
        "name": "LC-2-ad",
        "model_id": "SIDM00297",
        "cosmic_id": 907786,
        "tissue": "lung",
        "cancer_type": "LUAD",
        "drivers": ["CCDC6-RET (fusion)", "ATM (VAF=1.0)", "JAK2 (VAF=1.0)", "MYC (+2)", "EGFR (+1)", "CDKN2A (-2)"],
        "context": "CCDC6-RET fusion-driven LUAD with concurrent JAK2 alteration, conferring pathway vulnerability to Ruxolitinib over antimetabolites.",
        "sensitive_drug_key": "ruxolitinib",
        "sensitive_drug_id": 1507,
        "sensitive_ln_ic50": -1.6773,
        "resistant_drug_key": "methotrexate",
        "resistant_drug_id": 1008,
        "resistant_ln_ic50": 0.9595
    },
    "nci-h1993": {
        "name": "NCI-H1993",
        "model_id": "SIDM00758",
        "cosmic_id": 908476,
        "tissue": "lung",
        "cancer_type": "LUAD",
        "drivers": ["MET (+2)", "CDK4 (+2)", "ATM (+2)", "STK11 (VAF=1.0)", "TP53 (VAF=1.0)"],
        "context": "Gold-standard high-level MET amplified lung adenocarcinoma with constitutive MET activation, exhibiting profound sensitivity to Savolitinib.",
        "sensitive_drug_key": "savolitinib",
        "sensitive_drug_id": 1936,
        "sensitive_ln_ic50": -5.2236,
        "resistant_drug_key": "wiki4",
        "resistant_drug_id": 1940,
        "resistant_ln_ic50": 1.5319
    },
    "nci-h3122": {
        "name": "NCI-H3122",
        "model_id": "SIDM00137",
        "cosmic_id": 1240190,
        "tissue": "lung",
        "cancer_type": "LUAD",
        "drivers": ["EML4-ALK variant 1 (fusion)", "ATM (VAF=1.0)", "TP53 (VAF=0.99)", "NF1 (VAF=0.97)", "AKT1 (+1)"],
        "context": "Benchmark EML4-ALK rearranged lung adenocarcinoma displaying canonical clinical sensitivity to frontline ALK inhibitor Crizotinib.",
        "sensitive_drug_key": "crizotinib",
        "sensitive_drug_id": 1083,
        "sensitive_ln_ic50": -1.9777,
        "resistant_drug_key": "bortezomib",
        "resistant_drug_id": 1191,
        "resistant_ln_ic50": 1.8609
    },
    "emc-bac-1": {
        "name": "EMC-BAC-1",
        "model_id": "SIDM00048",
        "cosmic_id": 1503369,
        "tissue": "lung",
        "cancer_type": "LUAD",
        "drivers": ["TSC2 (VAF=1.0)", "STK11 (VAF=1.0)", "JAK2 (VAF=1.0)", "CDK4 (+1)", "CDKN2A (-2)"],
        "context": "LUAD model with STK11/TSC2 inactivation and chromatin state alterations, demonstrating heightened response to DOT1L inhibitor EPZ5676.",
        "sensitive_drug_key": "epz5676",
        "sensitive_drug_id": 1563,
        "sensitive_ln_ic50": -2.7886,
        "resistant_drug_key": "bx795",
        "resistant_drug_id": 1037,
        "resistant_ln_ic50": 1.8433
    },
    "emc-bac-2": {
        "name": "EMC-BAC-2",
        "model_id": "SIDM00047",
        "cosmic_id": 1503370,
        "tissue": "lung",
        "cancer_type": "LUAD",
        "drivers": ["KRAS (VAF=1.0)", "MAP2K1 (VAF=1.0)", "STK11 (VAF=1.0)", "ERBB2 (+2)", "NF1 (+2)", "CDKN2A (-2)"],
        "context": "Aggressive dual MAPK-altered (KRAS/MAP2K1) lung carcinoma susceptible to IAP degradation and TNF-mediated apoptosis via AZD5582.",
        "sensitive_drug_key": "azd5582",
        "sensitive_drug_id": 1617,
        "sensitive_ln_ic50": -2.3208,
        "resistant_drug_key": "ve821",
        "resistant_drug_id": 2111,
        "resistant_ln_ic50": 1.2643
    }
}

# Verify all cell lines exist in cell_lines.csv
for k, v in CURATED_CELL_LINES.items():
    if k not in cell_line_lookup:
        raise ValueError(f"Cell line '{k}' not found in cell_lines.csv!")


def create_cell_rep(cell_key: str, rep_type: str) -> Dict[str, Any]:
    c = CURATED_CELL_LINES[cell_key.lower()]
    val = c["name"]
    if rep_type == "model_id":
        val = c["model_id"]
    elif rep_type == "cosmic_id":
        val = str(c["cosmic_id"])
    return {
        "cell_line_name": c["name"],
        "model_id": c["model_id"],
        "cosmic_id": c["cosmic_id"],
        "tissue": c["tissue"],
        "cancer_type": c["cancer_type"],
        "representation_type": rep_type,
        "representation_value": val,
        "key_genomic_drivers": c["drivers"],
        "biological_context": c["context"],
        "sensitive_drug_key": c["sensitive_drug_key"],
        "sensitive_drug_id": c["sensitive_drug_id"],
        "sensitive_ln_ic50": c["sensitive_ln_ic50"],
        "resistant_drug_key": c["resistant_drug_key"],
        "resistant_drug_id": c["resistant_drug_id"],
        "resistant_ln_ic50": c["resistant_ln_ic50"]
    }


def create_drug_rep(drug_key: str, rep_type: str) -> Dict[str, Any]:
    d = CURATED_DRUGS[drug_key.lower()]
    val = d["canonical_name"]
    if rep_type == "synonym":
        val = d["synonym"]
    elif rep_type == "pubchem_id":
        val = f"CID {d['pubchem_cid']}"
    elif rep_type == "chembl_id":
        val = d["chembl_id"]
    elif rep_type == "smiles":
        val = d["smiles"]
    return {
        "canonical_name": d["canonical_name"],
        "generic_synonym": d["synonym"],
        "pubchem_cid": d["pubchem_cid"],
        "chembl_id": d["chembl_id"],
        "drug_id": d["drug_id"],
        "smiles": d["smiles"],
        "moa": d["moa"],
        "therapeutic_class": d["therapeutic_class"],
        "primary_target": d["primary_target"],
        "representation_type": rep_type,
        "representation_value": val
    }


# -----------------------------------------------------------------------------
# TASK 1: SINGLE PREDICTION / INTERPRETATION (32 Items: 4 per cell line)
# Strictly uses the paired sensitive (2 items) and resistant (2 items) drugs.
# Queries:
#   - Is {cell} sensitive to {drug}?
#   - Why is {cell} resistant to {drug}?
#   - How does {cell} respond to {drug}?
#   - Explain the response of {cell} to {drug}.
#   - Predict the anti-cancer drug response for the {cell}- {drug} pair.
# -----------------------------------------------------------------------------
task1_specs = [
    # 1. VMRC-LCD (713869) -> Sensitive: Alisertib (1051), Resistant: Bortezomib (1191)
    ("vmrc-lcd", "name", "alisertib", "name", "Is {cell} sensitive to {drug}?", "sensitive", -1.0755,
     "Assess sensitivity of CDK4-amplified LUAD cell line VMRC-LCD to Aurora kinase A inhibitor Alisertib."),
    ("vmrc-lcd", "model_id", "alisertib", "synonym", "Predict the anti-cancer drug response for the {cell}- {drug} pair.", "sensitive", -1.0755,
     "Predict response of SIDM00320 to MLN8237 (Alisertib)."),
    ("vmrc-lcd", "cosmic_id", "bortezomib", "pubchem_id", "Why is {cell} resistant to {drug}?", "resistant", 3.8022,
     "Investigate marked resistance of COSMIC 713869 to proteasome inhibitor CID 387447 (Bortezomib)."),
    ("vmrc-lcd", "name", "bortezomib", "chembl_id", "How does {cell} respond to {drug}?", "resistant", 3.8022,
     "Evaluate response of VMRC-LCD to CHEMBL325041 (Bortezomib)."),

    # 2. SW1573 (724878) -> Sensitive: GW441756 (1023), Resistant: Lapatinib (1558)
    ("sw1573", "name", "gw441756", "smiles", "Is {cell} sensitive to {drug}?", "sensitive", -0.9119,
     "Assess sensitivity of KRAS-mutant SW1573 to the raw SMILES structure of TrkA inhibitor GW441756."),
    ("sw1573", "model_id", "gw441756", "name", "Explain the response of {cell} to {drug}.", "sensitive", -0.9119,
     "Explain the response of KRAS G12C model SIDM01163 to GW441756."),
    ("sw1573", "cosmic_id", "lapatinib", "name", "Why is {cell} resistant to {drug}?", "resistant", 2.8884,
     "Explain why KRAS-mutant COSMIC 724878 is resistant to EGFR/HER2 dual inhibitor Lapatinib."),
    ("sw1573", "name", "lapatinib", "synonym", "How does {cell} respond to {drug}?", "resistant", 2.8884,
     "Analyze response of SW1573 to Tykerb (Lapatinib)."),

    # 3. KNS-62 (753569) -> Sensitive: Uprosertib (1553), Resistant: Sabutoclax (1849)
    ("kns-62", "name", "uprosertib", "name", "Is {cell} sensitive to {drug}?", "sensitive", -1.7290,
     "Test sensitivity of PIK3CA-amplified LUSC model KNS-62 to pan-Akt inhibitor Uprosertib."),
    ("kns-62", "model_id", "uprosertib", "chembl_id", "Predict the anti-cancer drug response for the {cell}- {drug} pair.", "sensitive", -1.7290,
     "Predict response of SIDM00606 to CHEMBL3137336 (Uprosertib)."),
    ("kns-62", "cosmic_id", "sabutoclax", "synonym", "Why is {cell} resistant to {drug}?", "resistant", 1.9488,
     "Investigate why squamous line COSMIC 753569 exhibits resistance to pan-Bcl-2 antagonist BI-97C1."),
    ("kns-62", "name", "sabutoclax", "pubchem_id", "Explain the response of {cell} to {drug}.", "resistant", 1.9488,
     "Profile response of KNS-62 to pan-Bcl-2 inhibitor CID 46236925 (Sabutoclax)."),

    # 4. LC-2-ad (907786) -> Sensitive: Ruxolitinib (1507), Resistant: Methotrexate (1008)
    ("lc-2-ad", "name", "ruxolitinib", "synonym", "Is {cell} sensitive to {drug}?", "sensitive", -1.6773,
     "Assess sensitivity of CCDC6-RET rearranged LC-2-ad with JAK2 alteration to Jakafi (Ruxolitinib)."),
    ("lc-2-ad", "model_id", "ruxolitinib", "smiles", "How does {cell} respond to {drug}?", "sensitive", -1.6773,
     "Evaluate response of RET-fusion model SIDM00297 to raw SMILES string of Ruxolitinib."),
    ("lc-2-ad", "cosmic_id", "methotrexate", "name", "Why is {cell} resistant to {drug}?", "resistant", 0.9595,
     "Explain relative resistance of COSMIC 907786 to antifolate antimetabolite Methotrexate."),
    ("lc-2-ad", "name", "methotrexate", "chembl_id", "Predict the anti-cancer drug response for the {cell}- {drug} pair.", "resistant", 0.9595,
     "Predict anti-cancer response of LC-2-ad to CHEMBL34259 (Methotrexate)."),

    # 5. NCI-H1993 (908476) -> Sensitive: Savolitinib (1936), Resistant: WIKI4 (1940)
    ("nci-h1993", "name", "savolitinib", "name", "Predict the anti-cancer drug response for the {cell}- {drug} pair.", "sensitive", -5.2236,
     "Evaluate profound therapeutic response of MET-amplified NCI-H1993 to selective MET inhibitor Savolitinib."),
    ("nci-h1993", "model_id", "savolitinib", "chembl_id", "Is {cell} sensitive to {drug}?", "sensitive", -5.2236,
     "Determine whether MET-driven model SIDM00758 is highly sensitive to CHEMBL3334567."),
    ("nci-h1993", "cosmic_id", "wiki4", "pubchem_id", "Why is {cell} resistant to {drug}?", "resistant", 1.5319,
     "Examine why MET-amplified COSMIC 908476 is resistant to tankyrase inhibitor CID 2984337 (WIKI4)."),
    ("nci-h1993", "name", "wiki4", "synonym", "Explain the response of {cell} to {drug}.", "resistant", 1.5319,
     "Explain lack of therapeutic efficacy of WIKI-4 in MET-dependent NCI-H1993."),

    # 6. NCI-H3122 (1240190) -> Sensitive: Crizotinib (1083), Resistant: Bortezomib (1191)
    ("nci-h3122", "name", "crizotinib", "synonym", "Is {cell} sensitive to {drug}?", "sensitive", -1.9777,
     "Assess high clinical sensitivity of EML4-ALK fusion line NCI-H3122 to Xalkori (Crizotinib)."),
    ("nci-h3122", "model_id", "crizotinib", "pubchem_id", "How does {cell} respond to {drug}?", "sensitive", -1.9777,
     "Evaluate response of ALK-rearranged SIDM00137 to CID 11626560 (Crizotinib)."),
    ("nci-h3122", "cosmic_id", "bortezomib", "name", "Why is {cell} resistant to {drug}?", "resistant", 1.8609,
     "Explain why ALK-dependent line COSMIC 1240190 shows relative resistance to proteasome inhibitor Bortezomib."),
    ("nci-h3122", "name", "bortezomib", "smiles", "Predict the anti-cancer drug response for the {cell}- {drug} pair.", "resistant", 1.8609,
     "Predict response of NCI-H3122 to raw chemical SMILES of Bortezomib."),

    # 7. EMC-BAC-1 (1503369) -> Sensitive: EPZ5676 (1563), Resistant: BX795 (1037)
    ("emc-bac-1", "name", "epz5676", "name", "Is {cell} sensitive to {drug}?", "sensitive", -2.7886,
     "Assess potent sensitivity of STK11/TSC2 mutant EMC-BAC-1 to DOT1L methyltransferase inhibitor EPZ5676."),
    ("emc-bac-1", "model_id", "epz5676", "synonym", "Explain the response of {cell} to {drug}.", "sensitive", -2.7886,
     "Explain response of LUAD model SIDM00048 to Pinometostat (EPZ5676)."),
    ("emc-bac-1", "cosmic_id", "bx795", "name", "Why is {cell} resistant to {drug}?", "resistant", 1.8433,
     "Examine intrinsic resistance of COSMIC 1503369 to PDK1/TBK1 inhibitor BX795."),
    ("emc-bac-1", "name", "bx795", "pubchem_id", "How does {cell} respond to {drug}?", "resistant", 1.8433,
     "Evaluate response of EMC-BAC-1 to CID 10077147 (BX795)."),

    # 8. EMC-BAC-2 (1503370) -> Sensitive: AZD5582 (1617), Resistant: VE821 (2111)
    ("emc-bac-2", "name", "azd5582", "name", "Predict the anti-cancer drug response for the {cell}- {drug} pair.", "sensitive", -2.3208,
     "Predict anti-cancer response of KRAS/MAP2K1 mutant EMC-BAC-2 to Smac mimetic AZD5582."),
    ("emc-bac-2", "model_id", "azd5582", "smiles", "Is {cell} sensitive to {drug}?", "sensitive", -2.3208,
     "Determine sensitivity of SIDM00047 to raw SMILES string of IAP antagonist AZD5582."),
    ("emc-bac-2", "cosmic_id", "ve821", "chembl_id", "Why is {cell} resistant to {drug}?", "resistant", 1.2643,
     "Investigate relative resistance of COSMIC 1503370 to ATR inhibitor CHEMBL1766779 (VE821)."),
    ("emc-bac-2", "name", "ve821", "synonym", "Explain the response of {cell} to {drug}.", "resistant", 1.2643,
     "Profile response of MAPK-driven line EMC-BAC-2 to ATR inhibitor VE-821.")
]

# -----------------------------------------------------------------------------
# TASK 2: COMPARATIVE SENSITIVITY & MECHANISTIC CONTRAST (16 Items: 2 per cell line)
# Strictly contrasts the paired sensitive drug against the resistant drug.
# Queries:
#   - Compare the response of {cell} to {drug1} and {drug2}, and explain why the responses might differ.
#   - Between {drug1} and {drug2}, which is more effective against {cell}?
# -----------------------------------------------------------------------------
task2_specs = [
    # 1. VMRC-LCD (713869): Alisertib (1051) vs Bortezomib (1191)
    ("vmrc-lcd", "name", "alisertib", "name", "bortezomib", "name",
     "Compare the response of {cell} to {drug1} and {drug2}, and explain why the responses might differ.",
     "Contrast mitotic spindle targeting via Alisertib (ln_ic50=-1.08) vs proteasomal inhibition via Bortezomib (ln_ic50=3.80) in CDK4-amplified VMRC-LCD."),
    ("vmrc-lcd", "model_id", "alisertib", "synonym", "bortezomib", "chembl_id",
     "Between {drug1} and {drug2}, which is more effective against {cell}?",
     "Compare MLN8237 against CHEMBL325041 in aggressive lung adenocarcinoma model SIDM00320."),

    # 2. SW1573 (724878): GW441756 (1023) vs Lapatinib (1558)
    ("sw1573", "name", "gw441756", "name", "lapatinib", "synonym",
     "Compare the response of {cell} to {drug1} and {drug2}, and explain why the responses might differ.",
     "Contrast TrkA inhibition via GW441756 (ln_ic50=-0.91) against Tykerb (ln_ic50=2.89) bypassed by KRAS G12C in SW1573."),
    ("sw1573", "cosmic_id", "gw441756", "chembl_id", "lapatinib", "name",
     "Between {drug1} and {drug2}, which is more effective against {cell}?",
     "Evaluate efficacy differential between CHEMBL5308477 and Lapatinib in KRAS-mutant COSMIC 724878."),

    # 3. KNS-62 (753569): Uprosertib (1553) vs Sabutoclax (1849)
    ("kns-62", "name", "uprosertib", "name", "sabutoclax", "name",
     "Compare the response of {cell} to {drug1} and {drug2}, and explain why the responses might differ.",
     "Contrast PI3K/Akt pathway addiction targeting via Uprosertib (ln_ic50=-1.73) vs Bcl-2 antagonism via Sabutoclax (ln_ic50=1.95) in KNS-62."),
    ("kns-62", "model_id", "uprosertib", "synonym", "sabutoclax", "pubchem_id",
     "Between {drug1} and {drug2}, which is more effective against {cell}?",
     "Compare Akt inhibitor GSK2141795 with pan-Bcl-2 antagonist CID 46236925 in PIK3CA-amplified LUSC model SIDM00606."),

    # 4. LC-2-ad (907786): Ruxolitinib (1507) vs Methotrexate (1008)
    ("lc-2-ad", "name", "ruxolitinib", "synonym", "methotrexate", "name",
     "Compare the response of {cell} to {drug1} and {drug2}, and explain why the responses might differ.",
     "Contrast JAK/STAT suppression via Jakafi (ln_ic50=-1.68) vs antifolate Methotrexate (ln_ic50=0.96) in RET-rearranged LC-2-ad."),
    ("lc-2-ad", "cosmic_id", "ruxolitinib", "chembl_id", "methotrexate", "synonym",
     "Between {drug1} and {drug2}, which is more effective against {cell}?",
     "Evaluate whether CHEMBL1789941 is more potent than Rheumatrex in RET/JAK2-altered COSMIC 907786."),

    # 5. NCI-H1993 (908476): Savolitinib (1936) vs WIKI4 (1940)
    ("nci-h1993", "name", "savolitinib", "name", "wiki4", "name",
     "Compare the response of {cell} to {drug1} and {drug2}, and explain why the responses might differ.",
     "Contrast on-target MET oncogene addiction targeting via Savolitinib (ln_ic50=-5.22) vs off-pathway tankyrase inhibition via WIKI4 (ln_ic50=1.53) in NCI-H1993."),
    ("nci-h1993", "model_id", "savolitinib", "chembl_id", "wiki4", "synonym",
     "Between {drug1} and {drug2}, which is more effective against {cell}?",
     "Compare selective MET inhibitor CHEMBL3334567 with tankyrase inhibitor WIKI-4 in MET-amplified SIDM00758."),

    # 6. NCI-H3122 (1240190): Crizotinib (1083) vs Bortezomib (1191)
    ("nci-h3122", "name", "crizotinib", "synonym", "bortezomib", "name",
     "Compare the response of {cell} to {drug1} and {drug2}, and explain why the responses might differ.",
     "Contrast targeted ALK fusion inhibition via Xalkori (ln_ic50=-1.98) vs proteasome inhibition via Bortezomib (ln_ic50=1.86) in NCI-H3122."),
    ("nci-h3122", "cosmic_id", "crizotinib", "name", "bortezomib", "synonym",
     "Between {drug1} and {drug2}, which is more effective against {cell}?",
     "Determine whether Crizotinib outperforms Velcade in EML4-ALK rearranged COSMIC 1240190."),

    # 7. EMC-BAC-1 (1503369): EPZ5676 (1563) vs BX795 (1037)
    ("emc-bac-1", "name", "epz5676", "name", "bx795", "name",
     "Compare the response of {cell} to {drug1} and {drug2}, and explain why the responses might differ.",
     "Contrast DOT1L epigenetic methyltransferase inhibition via EPZ5676 (ln_ic50=-2.79) vs kinase inhibitor BX795 (ln_ic50=1.84) in STK11-mutant EMC-BAC-1."),
    ("emc-bac-1", "model_id", "epz5676", "synonym", "bx795", "pubchem_id",
     "Between {drug1} and {drug2}, which is more effective against {cell}?",
     "Compare Pinometostat with PDK1/TBK1 inhibitor CID 10077147 in LUAD model SIDM00048."),

    # 8. EMC-BAC-2 (1503370): AZD5582 (1617) vs VE821 (2111)
    ("emc-bac-2", "name", "azd5582", "name", "ve821", "name",
     "Compare the response of {cell} to {drug1} and {drug2}, and explain why the responses might differ.",
     "Contrast IAP antagonism / apoptosis induction via AZD5582 (ln_ic50=-2.32) vs ATR kinase inhibition via VE821 (ln_ic50=1.26) in MAPK-driven EMC-BAC-2."),
    ("emc-bac-2", "cosmic_id", "azd5582", "chembl_id", "ve821", "synonym",
     "Between {drug1} and {drug2}, which is more effective against {cell}?",
     "Compare Smac mimetic CHEMBL3108827 against ATR inhibitor VE-821 in ERBB2-amplified COSMIC 1503370.")
]

# -----------------------------------------------------------------------------
# TASK 3: DRUG RECOMMENDATION / SCREENING (16 Items: 2 per cell line)
# Recommends therapies across all 8 cell lines, rotating representations.
# Queries:
#   - Recommend a drug for {cell}.
#   - Which drug is highly likely to work for {cell}?
# -----------------------------------------------------------------------------
task3_specs = [
    # Template 1: "Recommend a drug for {cell}."
    ("vmrc-lcd", "name", "Recommend a drug for {cell}.",
     "Screen catalog compounds for aggressive triple-mutant LUAD line VMRC-LCD (expected top candidate: Alisertib)."),
    ("sw1573", "name", "Recommend a drug for {cell}.",
     "Screen catalog compounds for KRAS G12C mutant LUAD line SW1573 (expected top candidate: GW441756)."),
    ("kns-62", "name", "Recommend a drug for {cell}.",
     "Screen catalog compounds for PIK3CA/EGFR amplified LUSC line KNS-62 (expected top candidate: Uprosertib)."),
    ("lc-2-ad", "name", "Recommend a drug for {cell}.",
     "Screen catalog compounds for CCDC6-RET rearranged LUAD line LC-2-ad (expected top candidate: Ruxolitinib)."),
    ("nci-h1993", "name", "Recommend a drug for {cell}.",
     "Screen catalog compounds for MET-amplified LUAD cell line NCI-H1993 (expected top candidate: Savolitinib)."),
    ("nci-h3122", "name", "Recommend a drug for {cell}.",
     "Screen catalog compounds for EML4-ALK fusion lung line NCI-H3122 (expected top candidate: Crizotinib)."),
    ("emc-bac-1", "model_id", "Recommend a drug for {cell}.",
     "Screen therapies for STK11/TSC2 mutated lung adenocarcinoma model SIDM00048 (expected top candidate: EPZ5676)."),
    ("emc-bac-2", "cosmic_id", "Recommend a drug for {cell}.",
     "Screen therapies for dual MAPK-driven lung carcinoma COSMIC 1503370 (expected top candidate: AZD5582)."),

    # Template 2: "Which drug is highly likely to work for {cell}?"
    ("vmrc-lcd", "cosmic_id", "Which drug is highly likely to work for {cell}?",
     "Identify most potent therapy for multidrug-resistant COSMIC 713869 (expected top candidate: Alisertib)."),
    ("sw1573", "cosmic_id", "Which drug is highly likely to work for {cell}?",
     "Identify top active compound for KRAS-mutant COSMIC 724878 (expected top candidate: GW441756)."),
    ("kns-62", "model_id", "Which drug is highly likely to work for {cell}?",
     "Identify most potent compound for squamous lung line SIDM00606 (expected top candidate: Uprosertib)."),
    ("lc-2-ad", "model_id", "Which drug is highly likely to work for {cell}?",
     "Identify top therapeutic option for RET-rearranged lung adenocarcinoma SIDM00297 (expected top candidate: Ruxolitinib)."),
    ("nci-h1993", "model_id", "Which drug is highly likely to work for {cell}?",
     "Identify top targeted agent for MET-amplified model SIDM00758 (expected top candidate: Savolitinib)."),
    ("nci-h3122", "model_id", "Which drug is highly likely to work for {cell}?",
     "Identify most likely therapeutic winner for ALK-dependent model SIDM00137 (expected top candidate: Crizotinib)."),
    ("emc-bac-1", "name", "Which drug is highly likely to work for {cell}?",
     "Identify highest potency compound for LKB1-deficient adenocarcinoma line EMC-BAC-1 (expected top candidate: EPZ5676)."),
    ("emc-bac-2", "name", "Which drug is highly likely to work for {cell}?",
     "Recommend most active drug candidate for MAPK-driven line EMC-BAC-2 (expected top candidate: AZD5582).")
]

# -----------------------------------------------------------------------------
# BUILD BENCHMARK ITEMS
# -----------------------------------------------------------------------------
benchmark_items = []
bench_id = 1

# 1. TASK 1 (Single Prediction)
for cell_key, cell_rep, drug_key, drug_rep, tmpl, pair_status, true_val, context in task1_specs:
    cell_obj = create_cell_rep(cell_key, cell_rep)
    drug_obj = create_drug_rep(drug_key, drug_rep)
    query_str = tmpl.format(cell=cell_obj["representation_value"], drug=drug_obj["representation_value"])

    item = {
        "benchmark_id": f"BENCH-{bench_id:03d}",
        "task_type": "single_prediction",
        "query": query_str,
        "query_template": tmpl,
        "cell_line": cell_obj,
        "drug_1": drug_obj,
        "drug_2": None,
        "expected_pipeline_action": {
            "pipeline_mode": "single_prediction",
            "target_cell_line": cell_obj["cell_line_name"],
            "target_drugs": [drug_obj["canonical_name"]],
            "requires_screening": False
        },
        "ground_truth_context": {
            "description": context,
            "cancer_type": cell_obj["cancer_type"],
            "tissue": cell_obj["tissue"],
            "pair_status": pair_status,
            "experimental_ln_ic50": true_val,
            "primary_target": drug_obj["primary_target"],
            "moa": drug_obj["moa"]
        }
    }
    benchmark_items.append(item)
    bench_id += 1

# 2. TASK 2 (Comparative Analysis)
for cell_key, cell_rep, d1_key, d1_rep, d2_key, d2_rep, tmpl, context in task2_specs:
    cell_obj = create_cell_rep(cell_key, cell_rep)
    d1_obj = create_drug_rep(d1_key, d1_rep)
    d2_obj = create_drug_rep(d2_key, d2_rep)
    query_str = tmpl.format(
        cell=cell_obj["representation_value"],
        drug1=d1_obj["representation_value"],
        drug2=d2_obj["representation_value"]
    )

    item = {
        "benchmark_id": f"BENCH-{bench_id:03d}",
        "task_type": "comparative",
        "query": query_str,
        "query_template": tmpl,
        "cell_line": cell_obj,
        "drug_1": d1_obj,
        "drug_2": d2_obj,
        "expected_pipeline_action": {
            "pipeline_mode": "comparative",
            "target_cell_line": cell_obj["cell_line_name"],
            "target_drugs": [d1_obj["canonical_name"], d2_obj["canonical_name"]],
            "requires_screening": False
        },
        "ground_truth_context": {
            "description": context,
            "cancer_type": cell_obj["cancer_type"],
            "tissue": cell_obj["tissue"],
            "sensitive_drug": cell_obj["sensitive_drug_key"],
            "sensitive_ln_ic50": cell_obj["sensitive_ln_ic50"],
            "resistant_drug": cell_obj["resistant_drug_key"],
            "resistant_ln_ic50": cell_obj["resistant_ln_ic50"],
            "mechanistic_contrast": f"{d1_obj['canonical_name']} ({d1_obj['moa']}) vs {d2_obj['canonical_name']} ({d2_obj['moa']})"
        }
    }
    benchmark_items.append(item)
    bench_id += 1

# 3. TASK 3 (Recommendation / Screening)
for cell_key, cell_rep, tmpl, context in task3_specs:
    cell_obj = create_cell_rep(cell_key, cell_rep)
    query_str = tmpl.format(cell=cell_obj["representation_value"])

    item = {
        "benchmark_id": f"BENCH-{bench_id:03d}",
        "task_type": "recommendation",
        "query": query_str,
        "query_template": tmpl,
        "cell_line": cell_obj,
        "drug_1": None,
        "drug_2": None,
        "expected_pipeline_action": {
            "pipeline_mode": "drug_recommendation",
            "target_cell_line": cell_obj["cell_line_name"],
            "target_drugs": ["ALL_CATALOG_DRUGS"],
            "requires_screening": True
        },
        "ground_truth_context": {
            "description": context,
            "cancer_type": cell_obj["cancer_type"],
            "tissue": cell_obj["tissue"],
            "expected_top_candidate": cell_obj["sensitive_drug_key"],
            "expected_top_ln_ic50": cell_obj["sensitive_ln_ic50"],
            "recommendation_goal": "Top 3 highest potency compounds (lowest predicted IC50)"
        }
    }
    benchmark_items.append(item)
    bench_id += 1


# -----------------------------------------------------------------------------
# EXPORT DATASETS (JSON & CSV)
# -----------------------------------------------------------------------------
os.makedirs(BENCHMARK_DIR, exist_ok=True)
json_out = os.path.join(BENCHMARK_DIR, "benchmark_dataset.json")
with open(json_out, "w") as f:
    json.dump(benchmark_items, f, indent=2)

print(f"Successfully generated {len(benchmark_items)} benchmark items in JSON: {json_out}")

# Build Flattened DataFrame for CSV
rows = []
for it in benchmark_items:
    c = it["cell_line"]
    d1 = it["drug_1"] or {}
    d2 = it["drug_2"] or {}
    rows.append({
        "benchmark_id": it["benchmark_id"],
        "task_type": it["task_type"],
        "query": it["query"],
        "query_template": it["query_template"],
        "cell_line_name": c["cell_line_name"],
        "cell_line_model_id": c["model_id"],
        "cell_line_cosmic_id": c["cosmic_id"],
        "cell_line_rep_type": c["representation_type"],
        "cell_line_rep_value": c["representation_value"],
        "tissue": c["tissue"],
        "cancer_type": c["cancer_type"],
        "drug1_name": d1.get("canonical_name", ""),
        "drug1_synonym": d1.get("generic_synonym", ""),
        "drug1_pubchem_cid": d1.get("pubchem_cid", ""),
        "drug1_chembl_id": d1.get("chembl_id", ""),
        "drug1_rep_type": d1.get("representation_type", ""),
        "drug1_rep_value": d1.get("representation_value", ""),
        "drug2_name": d2.get("canonical_name", ""),
        "drug2_synonym": d2.get("generic_synonym", ""),
        "drug2_pubchem_cid": d2.get("pubchem_cid", ""),
        "drug2_chembl_id": d2.get("chembl_id", ""),
        "drug2_rep_type": d2.get("representation_type", ""),
        "drug2_rep_value": d2.get("representation_value", ""),
        "ground_truth_context": it["ground_truth_context"].get("description", "")
    })

df_bench = pd.DataFrame(rows)
csv_out = os.path.join(BENCHMARK_DIR, "benchmark_dataset.csv")
df_bench.to_csv(csv_out, index=False)
print(f"Successfully exported flattened CSV: {csv_out}")
print("\nTask Type Distribution:")
print(df_bench["task_type"].value_counts())
print("\nCell Line Representation Distribution:")
print(df_bench["cell_line_rep_type"].value_counts())
print("\nDrug 1 Representation Distribution:")
print(df_bench[df_bench["drug1_rep_type"] != ""]["drug1_rep_type"].value_counts())

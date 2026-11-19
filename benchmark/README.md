# Precision Oncology Multi-Agent Benchmark Dataset (Lung Cancer Cohort)

## 1. Overview & Objective
This benchmark dataset is tailored specifically to evaluate the multi-agent precision oncology AI framework on **Lung Cancer (NSCLC: LUAD & LUSC)** cell models and **15 targeted/chemotherapeutic oncology compounds**. 

Crucially, every cell line in the benchmark is paired with its **most sensitive compound** (lowest $\ln(\text{IC}_{50})$) and **most resistant compound** (highest $\ln(\text{IC}_{50})$) directly derived from the GDSC/PathDSP experimental response matrix:

```
COSMIC ID   Cell Line   Tissue/Type   Most Sensitive Drug (ln_ic50)      Most Resistant Drug (ln_ic50)
713869      VMRC-LCD    LUAD          1051: Alisertib (-1.0755)          1191: Bortezomib (3.8022)
724878      SW1573      LUAD          1023: GW441756 (-0.9119)           1558: Lapatinib (2.8884)
753569      KNS-62      LUSC          1553: Uprosertib (-1.7290)         1849: Sabutoclax (1.9488)
907786      LC-2-ad     LUAD          1507: Ruxolitinib (-1.6773)        1008: Methotrexate (0.9595)
908476      NCI-H1993   LUAD          1936: Savolitinib (-5.2236)        1940: WIKI4 (1.5319)
1240190     NCI-H3122   LUAD          1083: Crizotinib (-1.9777)         1191: Bortezomib (1.8609)
1503369     EMC-BAC-1   LUAD          1563: EPZ5676 (-2.7886)            1037: BX795 (1.8433)
1503370     EMC-BAC-2   LUAD          1617: AZD5582 (-2.3208)            2111: VE821 (1.2643)
```

The benchmark evaluates three primary multi-agent tasks:
1. **Single Prediction & Biological Interpretation (32 items)**: Predicting sensitivity ($\ln(\text{IC}_{50})$) and synthesizing grounded biological explanations (XAI pathway/gene drivers, mechanism of action, baseline driver mutations). Strictly pairs each cell line with either its sensitive or resistant compound.
2. **Comparative Sensitivity & Mechanistic Contrast (16 items)**: Directly contrasts the assigned sensitive vs. resistant drug pair for each lung cancer line, detailing potency differentials and contrasting pharmacological targets.
3. **High-Throughput Drug Recommendation & Screening (16 items)**: Screening all candidate compounds in `data/drug_smiles.csv` against the cell line's multi-omics profile (`EXP`, `CNV`, `MUT`), identifying top therapeutic candidates, and grounding recommendations in genomic alterations and literature.

---

## 2. Dataset Distribution & Summary

| Task Type | Description | Count | Percentage |
| :--- | :--- | :---: | :---: |
| **Task 1: Single Prediction** | Individual cell line + paired drug response prediction & interpretation | **32** | 50.0% |
| **Task 2: Comparative Analysis** | Cellular response comparison contrasting assigned sensitive vs. resistant pair | **16** | 25.0% |
| **Task 3: Recommendation / Screening** | Screening all catalog compounds & ranking top candidate therapies across the 8 lines | **16** | 25.0% |
| **Total** | | **64** | **100.0%** |

### Entity Representation Diversity

#### Cell Line Representations (64 items across 8 Lung Cancer lines):
- **Standard Cell Line Name** (`KNS-62`, `NCI-H1993`, `NCI-H3122`, `SW1573`, `LC-2-ad`, `EMC-BAC-1`, `EMC-BAC-2`, `VMRC-LCD`): **32 items (50.0%)**
- **Sanger Model ID** (`SIDM00606`, `SIDM00758`, `SIDM00137`, `SIDM01163`, `SIDM00297`, `SIDM00048`, `SIDM00047`, `SIDM00320`): **17 items (26.6%)**
- **Numeric COSMIC ID** (`753569`, `908476`, `1240190`, `724878`, `907786`, `1503369`, `1503370`, `713869`): **15 items (23.4%)**

#### Drug 1 Representations across Tasks 1 & 2 (48 items across 15 compounds):
- **Canonical Drug Name** (`Savolitinib`, `Crizotinib`, `Lapatinib`, `Methotrexate`, `Bortezomib`, etc.): **17 items (35.4%)**
- **Generic / Trade Synonym** (`Orpathys`, `Xalkori`, `Tykerb`, `Velcade`, `Jakafi`, `Pinometostat`, `Rheumatrex`, `BI-97C1`, `MLN8237`, etc.): **13 items (27.1%)**
- **ChEMBL ID** (`CHEMBL3334567`, `CHEMBL601719`, `CHEMBL554`, `CHEMBL34259`, `CHEMBL325041`, `CHEMBL1789941`, etc.): **9 items (18.8%)**
- **PubChem CID** (`CID 68289010`, `CID 11626560`, `CID 208908`, `CID 126941`, `CID 51000408`, etc.): **5 items (10.4%)**
- **Canonical SMILES String** (Full raw chemical formula string from `data/drug_smiles.csv`): **4 items (8.3%)**

---

## 3. Biological & Clinical Cohort Details

### Lung Cancer Cell Lines (8 Verified Models):
1. **VMRC-LCD** (COSMIC: `713869`, Model: `SIDM00320`, Type: `LUAD`, Tissue: `lung`):
   - *Genomic Alterations*: Highly aggressive adenocarcinoma with *STK11*, *TP53*, *PIK3CA* mutations; high-copy *CDK4* (+2) amplification.
   - *Assigned Drug Pair*: Sensitive = **Alisertib** (ID 1051, $\ln(\text{IC}_{50})=-1.08$), Resistant = **Bortezomib** (ID 1191, $\ln(\text{IC}_{50})=3.80$).
2. **SW1573** (COSMIC: `724878`, Model: `SIDM01163`, Type: `LUAD`, Tissue: `lung`):
   - *Genomic Alterations*: Canonical *KRAS* G12C driver (VAF=0.85), *CTNNB1*, *ATM* mutations; homozygous *CDKN2A* (-2) and *SMAD4* (-2) loss.
   - *Assigned Drug Pair*: Sensitive = **GW441756** (ID 1023, $\ln(\text{IC}_{50})=-0.91$), Resistant = **Lapatinib** (ID 1558, $\ln(\text{IC}_{50})=2.89$).
3. **KNS-62** (COSMIC: `753569`, Model: `SIDM00606`, Type: `LUSC`, Tissue: `lung`):
   - *Genomic Alterations*: High-level amplifications in *EGFR* (+2) and *PIK3CA* (+2); homozygous mutations in *ATM*, *CDKN2A*, *RB1*, *CTNNB1*.
   - *Assigned Drug Pair*: Sensitive = **Uprosertib** (ID 1553, $\ln(\text{IC}_{50})=-1.73$), Resistant = **Sabutoclax** (ID 1849, $\ln(\text{IC}_{50})=1.95$).
4. **LC-2-ad** (COSMIC: `907786`, Model: `SIDM00297`, Type: `LUAD`, Tissue: `lung`):
   - *Genomic Alterations*: Oncogenic *CCDC6-RET* rearrangement; *ATM*, *JAK2*, *BRCA1* mutations; high-copy *MYC* (+2) and *EGFR* (+1) amplifications.
   - *Assigned Drug Pair*: Sensitive = **Ruxolitinib** (ID 1507, $\ln(\text{IC}_{50})=-1.68$), Resistant = **Methotrexate** (ID 1008, $\ln(\text{IC}_{50})=0.96$).
5. **NCI-H1993** (COSMIC: `908476`, Model: `SIDM00758`, Type: `LUAD`, Tissue: `lung`):
   - *Genomic Alterations*: Gold-standard high-level *MET* gene amplification (+2), *CDK4* (+2), *ATM* (+2); *STK11*, *JAK2*, *TP53* mutations.
   - *Assigned Drug Pair*: Sensitive = **Savolitinib** (ID 1936, $\ln(\text{IC}_{50})=-5.22$), Resistant = **WIKI4** (ID 1940, $\ln(\text{IC}_{50})=1.53$).
6. **NCI-H3122** (COSMIC: `1240190`, Model: `SIDM00137`, Type: `LUAD`, Tissue: `lung`):
   - *Genomic Alterations*: Canonical *EML4-ALK* variant 1 fusion; *ATM*, *TP53*, *NF1* mutations; *AKT1* (+1) and *EGFR* (+1) amplifications.
   - *Assigned Drug Pair*: Sensitive = **Crizotinib** (ID 1083, $\ln(\text{IC}_{50})=-1.98$), Resistant = **Bortezomib** (ID 1191, $\ln(\text{IC}_{50})=1.86$).
7. **EMC-BAC-1** (COSMIC: `1503369`, Model: `SIDM00048`, Type: `LUAD`, Tissue: `lung`):
   - *Genomic Alterations*: *TSC2*, *STK11* (LKB1), *SRC*, *JAK2* mutations; *CDK4* (+1) and *KRAS* (+1) gains; *CDKN2A* (-2) deletion.
   - *Assigned Drug Pair*: Sensitive = **EPZ5676** (ID 1563, $\ln(\text{IC}_{50})=-2.79$), Resistant = **BX795** (ID 1037, $\ln(\text{IC}_{50})=1.84$).
8. **EMC-BAC-2** (COSMIC: `1503370`, Model: `SIDM00047`, Type: `LUAD`, Tissue: `lung`):
   - *Genomic Alterations*: Dual MAPK pathway mutations (*KRAS* VAF=1.0, *MAP2K1* VAF=1.0, *STK11* VAF=1.0); *ERBB2* (HER2) (+2) and *BRCA1* (+2) amplifications.
   - *Assigned Drug Pair*: Sensitive = **AZD5582** (ID 1617, $\ln(\text{IC}_{50})=-2.32$), Resistant = **VE821** (ID 2111, $\ln(\text{IC}_{50})=1.26$).

### Targeted Oncology Drugs (15 Verified Compounds):
1. **Methotrexate** (ID: 1008, `Rheumatrex`, CID: 126941, CHEMBL34259) — Antifolate inhibiting DHFR.
2. **Crizotinib** (ID: 1083, `Xalkori`, CID: 11626560, CHEMBL601719) — ALK/ROS1/MET receptor tyrosine kinase inhibitor.
3. **Savolitinib** (ID: 1936, `Orpathys`, CID: 68289010, CHEMBL3334567) — Highly selective oral MET tyrosine kinase inhibitor.
4. **GW441756** (ID: 1023, `GW-441756`, CID: 73755109, CHEMBL5308477) — Potent, selective TrkA (NTRK1) inhibitor.
5. **WIKI4** (ID: 1940, `WIKI-4`, CID: 2984337, CHEMBL4303453) — Tankyrase 1/2 inhibitor blocking Wnt/beta-catenin signaling.
6. **BX795** (ID: 1037, `BX-795`, CID: 10077147, CHEMBL577784) — Dual PDK1 and TBK1 inhibitor.
7. **VE821** (ID: 2111, `VE-821`, CID: 51000408, CHEMBL1766779) — Selective ATP-competitive ATR kinase inhibitor.
8. **Sabutoclax** (ID: 1849, `BI-97C1`, CID: 46236925, CHEMBL6150362) — Pan-Bcl-2 family antagonist (Bcl-2, Bcl-xL, Mcl-1).
9. **Alisertib** (ID: 1051, `MLN8237`, CID: 24771867, CHEMBL483158) — Selective Aurora kinase A (AURKA) inhibitor.
10. **Bortezomib** (ID: 1191, `Velcade`, CID: 387447, CHEMBL325041) — Reversible 26S proteasome inhibitor.
11. **Lapatinib** (ID: 1558, `Tykerb`, CID: 208908, CHEMBL554) — Dual EGFR/HER2 tyrosine kinase inhibitor.
12. **AZD5582** (ID: 1617, `AZD-5582`, CID: 49847690, CHEMBL3108827) — Dimeric Smac mimetic / IAP antagonist.
13. **Ruxolitinib** (ID: 1507, `Jakafi`, CID: 25126798, CHEMBL1789941) — Selective JAK1/JAK2 inhibitor.
14. **Uprosertib** (ID: 1553, `GSK2141795`, CID: 51042438, CHEMBL3137336) — ATP-competitive pan-Akt kinase inhibitor.
15. **EPZ5676** (ID: 1563, `Pinometostat`, CID: 57345410, CHEMBL3414626) — Selective DOT1L histone methyltransferase inhibitor.

---

## 4. Query Templates Evaluated

### Task 1: Single Prediction & Interpretation
- `How does {cell line} respond to {drug}?`
- `Why is {cell line} resistant to {drug}?`
- `Is {cell line} sensitive to {drug}?`
- `Explain the response of {cell line} to {drug}.`
- `Predict the anti-cancer drug response for the {cell line}- {drug} pair.`

### Task 2: Comparative Sensitivity & Mechanistic Contrast
- `Compare the response of {cell line} to {drug 1} and {drug 2}, and explain why the responses might differ.`
- `Between {drug 1} and {drug 2}, which is more effective against {cell line}?`

### Task 3: Drug Recommendation & High-Throughput Screening
- `Recommend a drug for {cell line}.`
- `Which drug is highly likely to work for {cell line}?`

---

## 5. File Formats & Code References

- **[benchmark_dataset.json](file:///aul/homes/badhi008/Desktop/projects/demo/benchmark/benchmark_dataset.json)**: Hierarchical JSON containing all 64 items with complete ground truth annotations.
- **[benchmark_dataset.csv](file:///aul/homes/badhi008/Desktop/projects/demo/benchmark/benchmark_dataset.csv)**: Tabular representation with 64 rows for statistical analysis and spreadsheet review.
- **[build_benchmark_dataset.py](file:///aul/homes/badhi008/Desktop/projects/demo/benchmark/build_benchmark_dataset.py)**: Generator script validating catalog rows against `data/cell_lines.csv` and `data/drug_smiles.csv`.
- **[evaluator.py](file:///aul/homes/badhi008/Desktop/projects/demo/benchmark/evaluator.py)**: Automated evaluation harness executing benchmark queries through LangGraph and computing quantitative publication metrics.

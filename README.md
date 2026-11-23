# Transient atrial fibrillation during acute myocardial infarction and long-term outcomes after PCI

Analysis code for the manuscript *"Transient Atrial Fibrillation and Long-Term Outcomes After Percutaneous
Coronary Intervention for Acute Myocardial Infarction"* (Wonju Severance Christian Hospital PCI registry,
2013–2024; revision for *European Heart Journal: Acute Cardiovascular Care*, manuscript ACC-D-26-00801).

**Patient-level data are not included.** The registry master file, the ECG archive export, and the pharmacy
records contain identifiable information and cannot be shared under the institutional review board approval;
they are available from the corresponding author on reasonable request. The scripts are provided so that the
analytic decisions are fully transparent and the analysis can be reproduced by anyone with access to the data.

## Transparency statement

The analysis code was developed with the assistance of a large language model (Claude, Anthropic) under the
direction of the authors, who specified every analytic decision, reviewed the code, and verified the output
against the source data. All analyses were re-run from the raw registry data for the revision, and the primary
estimates were independently reproduced by a co-author not involved in code development (see
`VERIFICATION.md`).

## Environment

Python ≥ 3.11. Install dependencies with `pip install -r requirements.txt`
(pandas, numpy, scipy, statsmodels, lifelines, scikit-learn, matplotlib, openpyxl).

## Pipeline

Run the scripts in order from the repository root. Expected folders: `data/`, `raw/`, `raw2/`, `out/`
(created empty; populated by the scripts).

| Step | Script | Input | Output | Manuscript |
|---|---|---|---|---|
| 0 | `scripts/00_prepare_inputs.py <master.xlsx> <ecg_export.xlsx> <pharmacy.xlsx>` | three source files | `data/dataset_full.pkl`, `raw/ecg_fixed.pkl`, `raw2/anti_cat2.pkl` | — |
| 1 | `scripts/02_ecg_derive.py <ecg_export.xlsx>` | step 0 | `data/ecg_derived_per_patient.pkl` | Table 1 (rhythm surveillance), Table S6 |
| 2 | `scripts/01_build_dataset.py` | steps 0–1 | `data/analysis.pkl` (one row per patient) | Table 1, Figure 1 counts |
| 3 | `scripts/03_analysis_iptw.py` | `data/analysis.pkl` | `out/R1_Analysis_AF_AMI.xlsx` (all weighted analyses) | Table 3, Figure 4, Tables S1–S4, S6 |
| 4 | `scripts/04_supplementary_extra.py` | `data/analysis.pkl` | `out/supp_extra.pkl` | Tables S2–S4 (calendar year, weight diagnostics, PH tests, Aalen–Johansen) |
| 5 | `scripts/05_logistic_table4.py` | `data/analysis.pkl` | `out/table4.pkl`, Figure 3 | Table 4, Table S5, Figure 3 |
| 6 | `scripts/06_figures.py` | steps 3–4 | Figure 2, Figures S1, S3 | — |
| 7 | `scripts/07_figure4_forest.py` | step 3 | Figure 4 | — |
| 8 | `scripts/08_triple_therapy_duration.py` | steps 0, 2 | console output | Table 1 (triple-therapy duration), Results |
| 9 | `scripts/09_mitral_regurgitation.py` | steps 0, 2 | `out/mr_grade.pkl` | Reviewer Table R7 |
| 10 | `scripts/10_table1_check.py data/analysis.pkl data/dataset_full.pkl <tag>` | step 2 | `out/table1_<tag>.csv` | Table 1 reproduction |
| 11 | `scripts/11_figure1_flow.py` | — (counts hard-coded from step 2 output) | Figure 1 | — |

Note that step 1 (`02_ecg_derive.py`) must run before step 2 (`01_build_dataset.py`); the numbering of the
script files reflects the order in which they were written.

## Key analytic definitions (as implemented)

* **Groups** — rhythm during the index admission and at discharge, fixed at the index admission: sinus rhythm (SR);
  transient AF (new-onset AF/atrial flutter during admission, sinus rhythm at discharge); AF at discharge.
  Patients with a documented history of AF/atrial flutter are excluded (`Inclusion == 1` in the master file).
* **ECG-derived variables** (`02_ecg_derive.py`) — all 12-lead ECGs from the institutional MUSE archive from
  7 days before admission to the day of discharge; AF onset time = first AF ECG; number of ECGs, ECGs per day,
  time to first sinus-rhythm ECG after the last AF ECG.
* **Propensity score** (`03_analysis_iptw.py`) — logistic model for transient AF vs SR with 11 covariates (age,
  sex, STEMI, Killip ≥III, hypertension, diabetes, CKD, LVEF, LAVi, haemoglobin, LM/LAD culprit); stabilized
  ATE weights truncated at the 99th percentile within group; multiple imputation (10 data sets, Rubin's rules);
  doubly robust (covariate-adjusted weighted Cox) estimates; ATT and overlap weights, extended and admission-only
  propensity models, surveillance-adjusted model and calendar-year adjustment as sensitivity analyses;
  E-values; Schoenfeld tests; subgroup/interaction analyses (propensity strata, age, sex, STEMI, Killip,
  LVEF, CKD, diabetes, era).
* **Outcomes** — MACE (all-cause death, recurrent MI, stroke), all-cause and cause-specific death, any and
  ischaemic stroke, post-discharge AF; Aalen–Johansen cumulative incidence for stroke with death as a
  competing risk.
* **Factors associated with transient AF** (`05_logistic_table4.py`) — multivariable logistic regression, age
  continuous, LAVi with restricted cubic splines (Figure 3), bootstrap optimism-corrected C statistic and
  calibration slope.
* **Triple-therapy duration** (`08_triple_therapy_duration.py`) — pharmacy prescriptions chained from the
  discharge prescription using days supplied; a gap of >30 days ends coverage; triple therapy ends when the
  first component lapses.
* **Chart-review corrections** — two patients were reclassified after chart review during the revision (one
  reclassified from SR to transient AF on the basis of an index-admission ECG, one excluded for pre-existing
  AF) and one stroke date was corrected. These corrections are made in the registry master file (and, for the
  re-adjudicated ECG, in `data/ecg_readjudication.csv`, not distributed); no patient-level corrections are
  hard-coded in the scripts.

## Contact

Hosung Jeon, MD — Division of Cardiology, Yonsei University Wonju College of Medicine, Wonju Severance
Christian Hospital, Wonju, Republic of Korea.

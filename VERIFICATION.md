# Independent verification

Purpose: confirm that the results reported in the manuscript can be reproduced from the raw data by someone who
did not write the code.

1. Obtain the source files from the corresponding author (registry master `.xlsx`, ECG archive export `.xlsx`,
   pharmacy export `.xlsx`, and the three chart-review files described in the README) and place them anywhere
   on your computer.
2. Install Python ≥ 3.11 and run `pip install -r requirements.txt`.
3. From the repository root, create the folders `data`, `raw`, `raw2`, `out`, then run, in this order:
   ```
   python scripts/00_prepare_inputs.py <master.xlsx> <ecg_export.xlsx> <pharmacy.xlsx> \
          --prior-af-review <prior_af_review.xlsx> --dc-med-review <dc_med_review.xlsx> \
          --ecg-readjudication <ecg_readjudication.csv>
   python scripts/01_ecg_derive.py <ecg_export.xlsx>
   python scripts/02_build_dataset.py
   python scripts/03_mitral_regurgitation.py
   python scripts/04_analysis_iptw.py          # about 10 min (multiple imputation)
   python scripts/06_logistic_table4_rcs.py
   ```
4. Compare the following against the manuscript.

| Item | Where to look | Manuscript value | Repository output | Match |
|---|---|---|---|---|
| Cohort size by group | console output of `02_build_dataset.py` | SR 4,346 / transient AF 251 / AF at discharge 33 | 4,346 / 251 / 33 | Y |
| Patients with follow-up (SR / transient AF) | `out/R1_Analysis_AF_AMI.xlsx`, sheet `Table3_Primary` (column headers) | 4,330 / 249 | 4,330 / 249 | Y |
| MACE, events (transient AF vs SR) | same | 70 vs 811 | 70 vs 811 | Y |
| MACE, IPTW HR (95% CI) | same | 1.62 (1.17–2.22) | 1.62 (1.17–2.22) | Y |
| MACE, doubly robust HR | same | 1.51 (1.12–2.04) | 1.51 (1.12–2.04) | Y |
| All-cause death, IPTW HR | same | 1.60 (1.12–2.29) | 1.60 (1.12–2.29) | Y |
| Post-discharge AF, IPTW HR | same | 5.06 (3.32–7.71) | 5.06 (3.32–7.71) | Y |
| Any stroke, IPTW HR | same | 2.34 (1.03–5.28) | 2.34 (1.03–5.28) | Y |
| Ischaemic stroke, IPTW HR | same | 2.25 (0.93–5.44) | 2.25 (0.93–5.44) | Y |
| E-value for MACE (point / confidence limit) | same | 1.86 / 1.38 | 1.86 / 1.38 | Y |
| Maximum SMD after weighting | sheet `Balance_SMD` | 0.15 (three covariates >0.1) | 0.147 (three covariates >0.1) | Y |
| Effective sample size, transient AF | sheet `ESS_Weights` | 160 | 159.6 | Y |
| P for interaction, age (MACE) | sheet `Heterogeneity_MACE` | 0.004 | 0.004 | Y |
| P for interaction, propensity strata (MACE) | same | 0.032 | 0.032 | Y |
| Admission-only model, MACE HR | sheet `TableS_Sensitivity` | 1.78 (1.33–2.40) | 1.78 (1.33–2.40) | Y |
| Extended model, MACE HR | same | 1.38 (0.99–1.93) | 1.38 (0.99–1.93) | Y |
| Table 4: n / events | console output of `06_logistic_table4_rcs.py` | 4,198 / 236 | 4,198 / 236 | Y |
| Age per 10 y, aOR (Table 4) | same | 1.24 (1.08–1.42) | 1.24 (1.08–1.42) | Y |
| LAVi per 10 mL/m², aOR | same | 1.36 (1.20–1.54) | 1.36 (1.20–1.54) | Y |
| RCA culprit, aOR | same | 1.35 (1.01–1.80) | 1.35 (1.01–1.80) | Y |
| C statistic / optimism-corrected | same | 0.750 / 0.738 | 0.750 / 0.738 | Y |

Repository output generated on 2026-12-06 with Python 3.13, pandas 3.0, lifelines 0.30, statsmodels 0.15 and
scikit-learn 1.9. Point estimates and confidence intervals of the weighted Cox models are deterministic given
the seed (2026); small differences in the last decimal place of bootstrap-based quantities (optimism correction)
are possible with other library versions.

Verified by: Sang Jun Lee, MD (co-first author; not involved in developing the analysis code)      Date: 2026-12-05

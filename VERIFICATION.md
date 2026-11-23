# Independent verification — checklist for the verifying co-author

Purpose: confirm that the primary results reported in the manuscript can be reproduced from the raw data by
someone who did not write the code.

1. Obtain the three source files from the corresponding author (registry master `.xlsx`, ECG archive export
   `.xlsx`, pharmacy export `.xlsx`) and place them anywhere on your computer.
2. Install Python ≥ 3.11 and run `pip install -r requirements.txt`.
3. From the repository root, create the folders `data`, `raw`, `raw2`, `out`, then run, in this order:
   ```
   python scripts/00_prepare_inputs.py <master.xlsx> <ecg_export.xlsx> <pharmacy.xlsx>
   python scripts/02_ecg_derive.py <ecg_export.xlsx>
   python scripts/01_build_dataset.py
   python scripts/03_analysis_iptw.py          # ~15–30 min (multiple imputation × bootstrap)
   python scripts/05_logistic_table4.py
   ```
4. Compare the following against the submitted manuscript and record the result below.

| Item | Where to look | Submitted value | Reproduced value | Match (Y/N) |
|---|---|---|---|---|
| Cohort size by group | console output of `01_build_dataset.py` | SR 4,358 / transient AF 253 / AF at discharge 34 | | |
| MACE, IPTW HR (95% CI) | `out/R1_Analysis_AF_AMI.xlsx`, sheet `Table3_Primary` | 1.63 (1.18–2.23) | | |
| MACE, doubly robust HR | same | 1.52 (1.13–2.04) | | |
| All-cause death, IPTW HR | same | 1.59 (1.11–2.28) | | |
| Post-discharge AF, IPTW HR | same | 5.00 (3.28–7.60) | | |
| Any stroke, IPTW HR | same | 2.10 (0.93–4.74) | | |
| Max SMD after weighting | sheet `Balance_SMD` | all ≤0.15 | | |
| P for interaction, propensity strata (MACE) | sheet `Heterogeneity_MACE` | 0.032 | | |
| Age per 10 y, aOR (Table 4) | console output of `05_logistic_table4.py` | 1.25 (1.09–1.43) | | |
| LAVi per 10 mL/m², aOR | same | 1.38 (1.22–1.56) | | |
| Optimism-corrected C statistic | same | 0.734 | | |

Small differences in the last decimal place of bootstrap-based quantities (E-values, optimism correction)
are expected if the random seed or library versions differ; point estimates and confidence intervals of the
weighted Cox models are deterministic given the seed (2026) and should match exactly.

Verified by: ____________________ (name, role)      Date: ____________      Python / pandas / lifelines versions: ____________

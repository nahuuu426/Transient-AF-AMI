"""Step 9 — dataset for the analysis from admission (Reviewer Table R7): the study cohort plus patients who died
during the index admission (n = 234). Same variable derivations as step 2. Output: data/fromadm_base.pkl"""
import pandas as pd, numpy as np, warnings, re
warnings.filterwarnings('ignore')

d = pd.read_pickle('data/dataset_full.pkl')
# Source: registry master file (final version, including chart-review corrections)
c = d[(d.Inclusion == 1) | (d.Exclusion_reasion.astype(str) == 'Death_IH')].copy()
c = c.replace(9999, np.nan)
# AF documented on an archived ECG before the index admission and confirmed on independent ECG review (step 0)
import os
if os.path.exists('data/prior_af_confirmed.pkl'):
    c = c[~c.MRN.isin(pd.read_pickle('data/prior_af_confirmed.pkl').MRN)].copy()

for k in ['ADM_date', 'PCI_date', 'DC_Date', 'FU_date', 'Death_date', 'Stroke_Date', 'FUMI_Date', 'AF detection date', 'Echo_Date']:
    c[k] = pd.to_datetime(c[k], errors='coerce')

c['female'] = (c['SEX'] == 0).astype(int)
c['age'] = pd.to_numeric(c['Age'], errors='coerce')
c['age75'] = (c['age'] >= 75).astype(int)
c['stemi'] = c['STEMI'].astype(int)
c['killip3'] = (c['Killip'] >= 3).astype(int)
c['killip4'] = (c['Killip'] == 4).astype(int)
c['htn'] = (c['PH_HTN'] == 1).astype(int)

# Diabetes composite: history OR HbA1c>=6.5 OR admission/discharge diagnosis text
dx = c[[f'DC_Dx_{i}' for i in range(1, 6)]].astype(str).agg(' '.join, axis=1).str.lower()
dm_dx = dx.str.contains(r'diabetes mellitus|t2dm|\bdm\b')
c['dm'] = ((c['PH_DM'] == 1) | (c['HbA1c'] >= 6.5) | dm_dx).astype(int)
c['insulin'] = (c['PH_DM_Insulin'] == 1).astype(int)

# eGFR CKD-EPI 2021 (race-free)
cr = pd.to_numeric(c['Cr'], errors='coerce'); fem = c['female'] == 1
kappa = np.where(fem, 0.7, 0.9); alpha = np.where(fem, -0.241, -0.302)
egfr = 142 * np.minimum(cr / kappa, 1) ** alpha * np.maximum(cr / kappa, 1) ** (-1.200) * 0.9938 ** c['age'] * np.where(fem, 1.012, 1.0)
c['egfr'] = egfr
c['ckd'] = ((c['egfr'] < 60) | (c['PH_CKD'] == 1) | (c['PH_Dialysis'] == 1)).astype(int)
c['dialysis'] = (c['PH_Dialysis'] == 1).astype(int)

c['lvef'] = pd.to_numeric(c['LVEF'], errors='coerce')
lavi = pd.to_numeric(c['LAVi'], errors='coerce')
c['lavi_raw'] = lavi
c['lavi'] = lavi.where(lavi <= 100)  # prespecified rule: 3 values >100 set to missing
c['hb'] = pd.to_numeric(c['Hb'], errors='coerce')
c['crp'] = pd.to_numeric(c['CRP'], errors='coerce')
c['log_crp'] = np.log(c['crp'].where(c['crp'] > 0))

# Culprit territory: first lesion flagged as AMI culprit
terr = pd.Series(np.nan, index=c.index, dtype=object)
for i in [1, 2, 3, 4]:
    m = (c[f'L{i}_AMI_culprit'] == 1) & terr.isna()
    terr[m] = c.loc[m, f'L{i}_Territory']
# No fallback: patients without a lesion flagged as AMI culprit are missing (as in the original submission; n=4,328 of 4,612 in SR+transient AF)
c['culprit'] = terr
c['culprit_lm_lad'] = np.where(terr.isna(), np.nan, terr.isin(['LM', 'LAD']).astype(float))
c['culprit_rca'] = np.where(terr.isna(), np.nan, (terr == 'RCA').astype(float))

# Multivessel disease: >50% stenosis in >=2 of 4 territories (DS per lesion)
mv = pd.DataFrame(index=c.index)
for t in ['LM', 'LAD', 'LCX', 'RCA']:
    hit = pd.Series(False, index=c.index)
    for i in [1, 2, 3, 4]:
        hit |= (c[f'L{i}_Territory'] == t) & (pd.to_numeric(c[f'L{i}_DS'], errors='coerce') > 50)
    mv[t] = hit
c['mvd_angio'] = (mv.sum(axis=1) >= 2).astype(int)
c['mvd'] = (dx.str.contains(r'(?:2|3|two|three)\s*-?\s*(?:vd|vessel)') | (c['mvd_angio'] == 1)).astype(int)

c['prior_stroke'] = (c['PH_CVA'] == 1).astype(int)
c['ih_stroke'] = (c['Cx_CVA'] == 1).astype(int)
c['shock_ih'] = (c['Cx_shock'] == 1).astype(int)
c['aki'] = (c['Cx_AKI'] == 1).astype(int)
c['barc3'] = c['BARC_type'].isin(['Type 3a', 'Type 3b', 'Type 3c', 'Type 5a', 'Type 5b']).astype(int)
c['transfusion'] = (pd.to_numeric(c['TF_pRBC'], errors='coerce') > 0).astype(int)
# final TIMI flow of culprit lesion (lesion index of culprit)
ft = pd.Series(np.nan, index=c.index)
for i in [1, 2, 3, 4]:
    m = (c[f'L{i}_Territory'] == c['culprit']) & ft.isna()
    ft[m] = pd.to_numeric(c.loc[m, f'L{i}_Post_TIMI'], errors='coerce')
c['final_timi'] = ft
c['final_timi3'] = (c['final_timi'] == 3).astype(float).where(c['final_timi'].notna())
c['syntax'] = pd.to_numeric(c['SYNTAX_score'], errors='coerce')
c['sbp_adm'] = pd.to_numeric(c['SBP_Adm'], errors='coerce')
c['sbp90'] = (c['sbp_adm'] < 90).astype(int)
c['mcs'] = ((c['MCS_use'] == 1) | (c['IABP_use'] == 1) | (c['ECMO_use'] == 1)).astype(int)
c['year'] = c['PCI_date'].dt.year
c['era'] = pd.cut(c['year'], [2012, 2016, 2020, 2024], labels=['2013-2016', '2017-2020', '2021-2024'])

# Discharge antithrombotics
for k in ['DC_Aspirin', 'DC_P2Y12i', 'DC_OAC', 'DC_Antiarrhythmics', 'DC_BB', 'DC_Digoxin']:
    c[k] = pd.to_numeric(c[k], errors='coerce')
c['dc_oac'] = c['DC_OAC']
c['dc_regimen'] = np.select(
    [c.DC_OAC.isna() | c.DC_Aspirin.isna() | c.DC_P2Y12i.isna(),
     (c.DC_OAC == 1) & (c.DC_Aspirin == 1) & (c.DC_P2Y12i == 1),
     (c.DC_OAC == 1) & ((c.DC_Aspirin == 1) ^ (c.DC_P2Y12i == 1)),
     (c.DC_OAC == 1),
     (c.DC_Aspirin == 1) & (c.DC_P2Y12i == 1)],
    ['Unknown', 'OAC+DAPT (triple)', 'OAC+SAPT (dual)', 'OAC alone', 'DAPT'], default='SAPT/other')

# Outcomes (follow-up from discharge)
c['fu_dur'] = pd.to_numeric(c['FU_dur'], errors='coerce')
c['death'] = (c['Death'] == 1).astype(int)
c['death_dur'] = pd.to_numeric(c['Death_dur'], errors='coerce')
c['death_cv'] = ((c['Death'] == 1) & ((c['Death_CV'] == 1) | (c['Death_Unoberved'] == 1))).astype(int)
c['death_ncv'] = ((c['Death'] == 1) & (c['Death_NCV'] == 1) & (c['Death_Unoberved'] != 1)).astype(int)
c['stroke'] = (c['Stroke'] == 1).astype(int)
c['stroke_isch'] = ((c['Stroke'] == 1) & (c['Stroke_Type'] == 1)).astype(int)
# Source: registry master file (one stroke date corrected after chart review)
c['stroke_dur'] = (c['Stroke_Date'] - c['DC_Date']).dt.days
c['remi'] = (c['FUMI'] == 1).astype(int)
c['remi_dur'] = pd.to_numeric(c['FUMI_Dur'], errors='coerce')
c['af_post'] = (c['AF after discharge'] == 1).astype(int)
c['af_post_dur'] = (c['AF detection date'] - c['DC_Date']).dt.days
# per manuscript: AF detection before discharge -> not counted, censor at end of FU
bad = c['af_post'].eq(1) & (c['af_post_dur'] <= 0)
c.loc[bad, 'af_post'] = 0; c.loc[bad, 'af_post_dur'] = np.nan

def tte(ev, ev_dur):
    t = np.where(c[ev] == 1, c[ev_dur], c['fu_dur'])
    return pd.Series(t, index=c.index)
c['t_death'] = tte('death', 'death_dur')
c['t_stroke'] = tte('stroke', 'stroke_dur')
c['t_remi'] = tte('remi', 'remi_dur')
c['t_afpost'] = tte('af_post', 'af_post_dur')
# Database lock (last registry follow-up entry 2025-06-13): events dated after the lock are not counted and
# follow-up is censored at the lock (7 strokes in the SR group were entered with dates after the lock).
LOCK = pd.Timestamp('2025-06-30')
lock_days = (LOCK - c['DC_Date']).dt.days.fillna(10**6)  # no cap when discharge date is missing
c['fu_dur'] = np.minimum(c['fu_dur'], lock_days)
for ev, t in [('death', 't_death'), ('stroke', 't_stroke'), ('remi', 't_remi'), ('af_post', 't_afpost')]:
    late = (c[ev] == 1) & (pd.to_numeric(c[t], errors='coerce') > lock_days)
    c.loc[late, ev] = 0
    if ev == 'stroke': c.loc[late, 'stroke_isch'] = 0
    if ev == 'death': c.loc[late, ['death_cv', 'death_ncv']] = 0
    c[t] = np.where(late, c['fu_dur'], c[t]); c[t] = np.minimum(pd.to_numeric(c[t], errors='coerce'), lock_days)
print('events censored at database lock:', int(late.sum()) if False else '')
# MACE = first of death / any stroke / re-MI
ev = pd.concat([c['t_death'].where(c.death == 1), c['t_stroke'].where(c.stroke == 1), c['t_remi'].where(c.remi == 1)], axis=1)
c['mace'] = ev.notna().any(axis=1).astype(int)
c['t_mace'] = np.where(c['mace'] == 1, ev.min(axis=1), c['fu_dur'])
for k in ['t_death', 't_stroke', 't_remi', 't_afpost', 't_mace']:
    c[k] = pd.to_numeric(c[k], errors='coerce').clip(lower=0)


c['ih_death'] = (c['Inclusion'] != 1).astype(int)
c['group'] = pd.to_numeric(c['Group'], errors='coerce')
keep = ['MRN','ih_death','group','age','female','stemi','killip3','killip4','htn','dm','ckd','hb','culprit_lm_lad','sbp90','year','death','t_death','mace','t_mace','stroke','t_stroke','remi','t_remi','ADM_date','DC_Date','Death_date','lvef','lavi']
c['Death_date']=pd.to_datetime(c['Death_date'],errors='coerce')
a=c[keep].copy(); a.to_pickle('data/fromadm_base.pkl'); print('from-admission cohort', len(a), '| in-hospital deaths', int(a.ih_death.sum()))

"""Step 7 — Supplementary Table S8: factors associated with MACE and with AF detection after discharge
within the transient AF group (post hoc, exploratory).

Univariable Cox models for 16 candidate variables and parsimonious multivariable models (about one covariate per
7-10 events): MACE — age, STEMI, diabetes, CKD, LVEF, LAVi, haemoglobin; AF detection — age, sex, STEMI, CKD, LAVi,
moderate or severe mitral regurgitation. Multivariable models are fitted in patients with complete LVEF and LAVi.
OAC at discharge includes patients identified by chart review when data/dc_med_review.pkl is present (step 0).
Input: data/analysis.pkl, out/mr_grade.pkl. Output: out/taf_predictors.pkl
"""
import pandas as pd, numpy as np, warnings, pickle, os
from lifelines import CoxPHFitter
warnings.filterwarnings('ignore')
full = pd.read_pickle('data/analysis.pkl')
t = full[(full.group == 2) & full.fu_dur.notna() & (full.fu_dur > 0)].copy()
t['age10'] = t.age / 10; t['lavi10'] = t.lavi / 10; t['lvef10dec'] = -t.lvef / 10
t['onset_late'] = (t.af_onset_h_from_index > 24).astype(float)
mr = pd.read_pickle('out/mr_grade.pkl').mr
t['mr_modsev'] = t.MRN.map(mr).map({'none': 0, 'trivial': 0, 'mild': 0, 'moderate': 1, 'severe': 1})
if os.path.exists('data/dc_med_review.pkl'):
    rv = pd.read_pickle('data/dc_med_review.pkl').set_index('MRN').oac
    t['dc_oac'] = t.dc_oac.where(t.dc_oac.notna(), t.MRN.map(rv))
lab = {'age10': 'Age, per 10 years', 'female': 'Female sex', 'stemi': 'STEMI', 'killip3': 'Killip class ≥III', 'htn': 'Hypertension',
       'dm': 'Diabetes', 'ckd': 'Chronic kidney disease', 'lvef10dec': 'LVEF, per 10-point decrease', 'lavi10': 'LAVi, per 10 mL/m²',
       'mr_modsev': 'Moderate or severe mitral regurgitation', 'hb': 'Haemoglobin, per g/dL', 'culprit_lm_lad': 'LM or LAD culprit',
       'shock_ih': 'Cardiogenic shock (any time)', 'barc3': 'BARC ≥3a bleeding', 'onset_late': 'AF onset >24 h after presentation',
       'dc_oac': 'OAC at discharge'}
order = list(lab)
def fmt(s): return f"{s['exp(coef)']:.2f} ({s['exp(coef) lower 95%']:.2f}–{s['exp(coef) upper 95%']:.2f})"
FIT = dict(robust=True, fit_options={'step_size': 0.5})   # smaller Newton step: mitral regurgitation is a sparse covariate
def pf(p): return '<0.001' if p < 0.001 else f"{p:.3f}"
cc = t.lvef.notna() & t.lavi.notna()                       # complete LVEF and LAVi
res = {}
for ev, dur, mv in [('mace', 't_mace', ['age10', 'stemi', 'dm', 'ckd', 'lvef10dec', 'lavi10', 'hb']),
                    ('af_post', 't_afpost', ['age10', 'female', 'stemi', 'ckd', 'lavi10', 'mr_modsev'])]:
    rows = {}
    for v in order:
        d = t[[dur, ev, v]].dropna().astype(float); c = CoxPHFitter().fit(d, dur, ev, **FIT); s = c.summary.loc[v]
        rows[v] = [fmt(s), pf(s['p']), '', '', len(d)]
    d = t.loc[cc, [dur, ev] + mv].dropna().astype(float); c = CoxPHFitter().fit(d, dur, ev, **FIT)
    for v in mv:
        s = c.summary.loc[v]; rows[v][2] = fmt(s); rows[v][3] = pf(s['p'])
    res[ev] = (rows, len(d), int(d[ev].sum()), c.concordance_index_)
    print(ev, 'n =', len(d), 'events =', int(d[ev].sum()), 'C =', round(c.concordance_index_, 3), '| events among those with complete LVEF and LAVi:', int(t.loc[cc, ev].sum()), 'of', int(cc.sum()))
    for v in order: print(f"{lab[v]:42s}", rows[v])
pickle.dump((res, lab, order), open('out/taf_predictors.pkl', 'wb'))

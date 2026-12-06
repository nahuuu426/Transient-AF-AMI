"""Step 15 — reproduce Table 1 (baseline) by group from dataset_full.pkl + analysis.pkl and compare with the docx values.
Usage: python scripts/15_table1_check.py data/analysis.pkl data/dataset_full.pkl <tag> -> writes out/table1_<tag>.csv
Formats: mean±SD (1 dp), median (IQR) , n (%). Overall P: ANOVA / Kruskal / chi-square; pairwise vs SR and TAF vs AFDC with Bonferroni 0.0167.
"""
import pandas as pd, numpy as np, sys, re
from scipy import stats
apath, dpath, tag = sys.argv[1], sys.argv[2], sys.argv[3]
a = pd.read_pickle(apath); d = pd.read_pickle(dpath)
d = d[d.Inclusion == 1].copy(); d['MRN'] = d.MRN.astype(int)
x = a.merge(d, on='MRN', suffixes=('', '_raw'))
x['g'] = x['group']
G = [1, 2, 3]

def fnum(v, dp=1): return f'{v:,.{dp}f}'
def mean_sd(s, dp=1):
    s = pd.to_numeric(s, errors='coerce').dropna(); return f'{s.mean():.{dp}f}±{s.std():.{dp}f}'
def med_iqr(s, dp=1):
    s = pd.to_numeric(s, errors='coerce').dropna(); q = s.quantile([.25, .5, .75])
    return f'{fnum(q[.5],dp)} ({fnum(q[.25],dp)}–{fnum(q[.75],dp)})'
def n_pct(s, denom=None):
    s = pd.to_numeric(s, errors='coerce'); n = int((s == 1).sum()); dn = denom if denom is not None else int(s.notna().sum())
    return f'{n:,} ({100*n/dn:.1f})' if dn else 'NA'
def fp(p): return '<0.001' if p < 0.001 else f'{p:.3f}'
def row_cont(label, s, kind='mean', dp=1):
    s = pd.to_numeric(s, errors='coerce'); vals = [s[x.g == g].dropna() for g in G]
    cells = [mean_sd(v, dp) if kind == 'mean' else med_iqr(v, dp) for v in vals]
    try: p = stats.f_oneway(*vals).pvalue if kind == 'mean' else stats.kruskal(*vals).pvalue
    except Exception: p = np.nan
    def pw(i, j):
        try: return (stats.ttest_ind(vals[i], vals[j], equal_var=False).pvalue if kind == 'mean' else stats.mannwhitneyu(vals[i], vals[j]).pvalue)
        except Exception: return 1
    marks = ['', ('*' if pw(0, 1) < 0.0167 else ''), ('*' if pw(0, 2) < 0.0167 else '') + ('†' if pw(1, 2) < 0.0167 else '')]
    return [label] + [c + m for c, m in zip(cells, marks)] + [fp(p)]
def row_cat(label, s, denom_by_group=None):
    s = pd.to_numeric(s, errors='coerce'); vals = [s[x.g == g] for g in G]
    cells = [n_pct(v, denom_by_group[i] if denom_by_group else None) for i, v in enumerate(vals)]
    tab = np.array([[int((v == 1).sum()), int((v == 0).sum())] for v in vals])
    try: p = stats.chi2_contingency(tab)[1]
    except Exception: p = np.nan
    def pw(i, j):
        try: return stats.chi2_contingency(tab[[i, j]])[1]
        except Exception: return 1
    marks = ['', ('*' if pw(0, 1) < 0.0167 else ''), ('*' if pw(0, 2) < 0.0167 else '') + ('†' if pw(1, 2) < 0.0167 else '')]
    return [label] + [c + m for c, m in zip(cells, marks)] + [fp(p)]

def b(col): return (pd.to_numeric(x[col], errors='coerce') == 1).astype(float).where(x[col].notna())
x['killip_n'] = pd.to_numeric(x.Killip, errors='coerce').replace(9999, np.nan)
x['EA'] = pd.to_numeric(x.E_vel, errors='coerce') / pd.to_numeric(x.A_vel, errors='coerce')
x['e_prime'] = pd.to_numeric(x.E_vel, errors='coerce') / pd.to_numeric(x.EE1, errors='coerce')
x['svtvf'] = ((b('Cx_sVT') == 1) | (b('Cx_sVF') == 1)).astype(float)
x['ccb'] = ((b('DC_DHP_CCB') == 1) | (b('DC_NDHP_CCB') == 1)).astype(float).where(x.DC_DHP_CCB.notna() | x.DC_NDHP_CCB.notna())
x['barc3b'] = (x.BARC_type == 'Type 3b').astype(float)
x['ih_isch'] = ((b('Cx_CVA') == 1) & (x.Cx_CVA_type == 'Infarct')).astype(float)
x['ih_hem'] = ((b('Cx_CVA') == 1) & (x.Cx_CVA_type == 'Hemorrhage')).astype(float)
x['triple'] = (x.dc_regimen == 'OAC+DAPT (triple)').astype(float).where(x.dc_regimen.notna() & (x.dc_regimen != 'Unknown'))
x['oac_sapt'] = (x.dc_regimen == 'OAC+SAPT (dual)').astype(float).where(x.dc_regimen.notna() & (x.dc_regimen != 'Unknown'))
x['male'] = 1 - x.female
med_denoms = [int(x[(x.g == g) & x.DC_Aspirin.notna()].shape[0]) for g in G]
fu = x[x.fu_dur > 0]

rows = []
rows.append(row_cont('Age, y', x.age))
rows.append(row_cat('Male sex', x.male))
rows.append(row_cont('Body mass index, kg/m²', x.BMI))
rows.append(row_cont('Systolic blood pressure, mm Hg', x.SBP_Adm)); rows.append(row_cont('Diastolic blood pressure, mm Hg', x.DBP_Adm)); rows.append(row_cont('Heart rate, bpm', x.HR_Adm))
rows.append(row_cat('STEMI', x.stemi)); rows.append(row_cat('Killip class ≥III', x.killip3)); rows.append(row_cat(' Killip class IV', x.killip4))
rows.append(row_cat('Systolic blood pressure <90 mm Hg', x.sbp90)); rows.append(row_cat('Primary PCI', b('Primary_PCI'))); rows.append(row_cat('Multivessel disease', x.mvd))
rows.append(row_cat('Hypertension', x.htn)); rows.append(row_cat('Diabetes', x.dm)); rows.append(row_cat(' Insulin-treated', x.insulin))
rows.append(row_cat('Dyslipidaemia', b('PH_Lipid'))); rows.append(row_cat('Current smoker', b('PH_Smoking_Current')))
rows.append(row_cat('Chronic kidney disease', x.ckd)); rows.append(row_cat(' Dialysis', x.dialysis))
rows.append(row_cat('Prior myocardial infarction', b('PH_MI'))); rows.append(row_cat('Prior PCI', b('PH_PCI'))); rows.append(row_cat('Prior CABG', b('PH_CABG')))
rows.append(row_cat('Prior stroke', x.prior_stroke)); rows.append(row_cat('Peripheral artery disease', b('PH_PAD'))); rows.append(row_cat('COPD', b('PH_COPD')))
rows.append(row_cat('Any complication', b('General_Cx'))); rows.append(row_cat('Cardiogenic shock, any time during hospitalization§', x.shock_ih))
rows.append(row_cat('Acute kidney injury', x.aki)); rows.append(row_cat('New dialysis', b('Cx_Dialysis'))); rows.append(row_cat('Cardiac tamponade', b('Cx_Tamponade')))
rows.append(row_cat('Sustained VT/VF', x.svtvf)); rows.append(row_cat('Advanced atrioventricular block', b('Cx_AVB'))); rows.append(row_cat('Thrombocytopenia', b('Thrombocytopenia')))
rows.append(row_cat('Limb ischemia', b('Limb_ischemia'))); rows.append(row_cat('Stroke (any)', x.ih_stroke)); rows.append(row_cat('Ischaemic', x.ih_isch)); rows.append(row_cat('Hemorrhagic', x.ih_hem))
rows.append(row_cat('BARC type ≥3a', x.barc3)); rows.append(row_cat('BARC type 3b', x.barc3b)); rows.append(row_cat('Gastrointestinal', b('BC_GI'))); rows.append(row_cat('Genitourinary', b('BC_GU')))
rows.append(row_cat('Pulmonary', b('BC_Pul'))); rows.append(row_cat('Access site', b('BC_Access'))); rows.append(row_cat('Red blood cell transfusion', x.transfusion))
rows.append(row_cont('12-lead ECGs during admission, n', x.n_ecg_index, 'med', 0)); rows.append(row_cont('Length of stay, d', x.los, 'med', 0))
rows.append(row_cont('LVEF, %', x.lvef)); rows.append(row_cont('LVEDD, cm', x.LVEDD, 'med')); rows.append(row_cont('LVESD, cm', x.LVESD, 'med')); rows.append(row_cont('LA diameter, cm', x.LA_dia, 'med'))
rows.append(row_cont('LAVi, mL/m²', x.lavi, 'med')); rows.append(row_cont('E velocity,‡ m/s', x.E_vel, 'med', 2)); rows.append(row_cont('A velocity,‡ m/s', x.A_vel, 'med', 2))
rows.append(row_cont('E/A ratio‡', x.EA, 'med', 2)); rows.append(row_cont('e′ velocity,‡ m/s', x.e_prime, 'med', 2)); rows.append(row_cont('E/e′ ratio‡', x.EE1, 'med'))
rows.append(row_cont('Deceleration time,‡ ms', x.DT)); rows.append(row_cont('TR Vmax,‡ m/s', x.TR_Vmax, 'med', 2)); rows.append(row_cont('RVSP,‡ mm Hg', x.RVSP))
rows.append(row_cont('Haemoglobin, g/dL', x.hb)); rows.append(row_cont('Creatinine, mg/dL', x.Cr, 'med', 2)); rows.append(row_cont('eGFR, mL/min per 1.73 m²', x.egfr))
rows.append(row_cont('LDL cholesterol, mg/dL', x.LDL)); rows.append(row_cont('HDL cholesterol, mg/dL', x.HDL)); rows.append(row_cont('Triglycerides, mg/dL', x.TG, 'med'))
rows.append(row_cont('Haemoglobin A1c,‡ %', x.HbA1c, 'med')); rows.append(row_cont('hs-CRP, mg/dL', x.crp, 'med', 2)); rows.append(row_cont('BNP,‡ pg/mL', x.BNP, 'med')); rows.append(row_cont('NT-proBNP,‡ pg/mL', x.proBNP, 'med'))
for lab, col in [('Aspirin', 'DC_Aspirin'), ('P2Y12 inhibitor (any)', 'DC_P2Y12i'), (' Clopidogrel', 'DC_Clopidogrel'), (' Prasugrel', 'DC_Prasugrel'), (' Ticagrelor', 'DC_Ticagrelor'),
                 ('Oral anticoagulant (any)', 'DC_OAC'), (' Warfarin', 'DC_Warfarin'), (' DOAC', 'DC_DOAC')]:
    rows.append(row_cat(lab, b(col), med_denoms))
rows.append(row_cat(' OAC + dual antiplatelet therapy (triple therapy)', x.triple, med_denoms)); rows.append(row_cat(' OAC + single antiplatelet therapy', x.oac_sapt, med_denoms))
for lab, col in [('Statin', 'DC_Statin'), ('β-Blocker', 'DC_BB'), ('Antiarrhythmic drug', 'DC_Antiarrhythmics'), ('Digoxin', 'DC_Digoxin'), ('ACE inhibitor or ARB', 'DC_ACEi_ARB')]:
    rows.append(row_cat(lab, b(col), med_denoms))
rows.append(row_cat('Calcium channel blocker', x.ccb, med_denoms))
# follow-up AF
cells = []
for g in G:
    s = fu[fu.g == g]; n = int(s.af_post.sum()); cells.append(f'{n:,}/{len(s):,} ({100*n/len(s):.1f})')
rows.append(['AF detected after discharge‡'] + cells + [''])
out = pd.DataFrame(rows, columns=['Variable', 'SR', 'TAF', 'AFDC', 'P'])
out.to_csv(f'out/table1_{tag}.csv', index=False)
print(out.to_string())

"""Step 4 — outcome analyses: binary propensity score, stabilized ATE weights (primary) with doubly robust adjustment,
sensitivity estimands and models, subgroup and interaction analyses, descriptive tables.
Multiple imputation (10 data sets, Rubin's rules). Runtime about 10 minutes.
Output: out/R1_Analysis_AF_AMI.xlsx (Table 3, Supplementary Tables S2–S4 and S6, Figure S4 input), out/primary.pkl, out/het.pkl
"""
import pandas as pd, numpy as np, warnings, sys, datetime
from lifelines import CoxPHFitter, KaplanMeierFitter, AalenJohansenFitter
from lifelines.statistics import proportional_hazard_test
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from scipy.stats import norm, chi2_contingency, fisher_exact, mannwhitneyu, kruskal
import statsmodels.api as sm
warnings.filterwarnings('ignore')
np.random.seed(2026)
TODAY = datetime.date.today().isoformat()
OUT = 'out/R1_Analysis_AF_AMI.xlsx'  # read by steps 11 and 12
log = open('out/final.log', 'w')
def P(*x):
    s = ' '.join(str(i) for i in x); print(s); log.write(s + '\n'); log.flush()

full = pd.read_pickle('data/analysis.pkl')
a = full[full.group.isin([1, 2])].copy()
a = a[a.fu_dur.notna() & (a.fu_dur > 0)].copy().reset_index(drop=True)
P('Binary analysis cohort:', len(a), a.taf.value_counts().to_dict())

COV11 = ['age', 'female', 'stemi', 'killip3', 'htn', 'dm', 'ckd', 'lvef', 'lavi', 'hb', 'culprit_lm_lad']
EXT = COV11 + ['shock_ih', 'aki', 'barc3', 'transfusion', 'final_timi3', 'syntax', 'prior_stroke', 'ih_stroke', 'DC_Aspirin', 'DC_P2Y12i', 'dc_oac']
ADM = ['age', 'female', 'stemi', 'killip3', 'killip4', 'sbp90', 'htn', 'dm', 'ckd', 'hb', 'culprit_lm_lad', 'prior_stroke']
SURV = COV11 + ['n_ecg_index', 'los']
OUTCOMES = [('mace', 't_mace', 'MACE'), ('death', 't_death', 'All-cause death'), ('death_cv', 't_death', 'Cardiovascular death'),
            ('death_ncv', 't_death', 'Non-cardiovascular death'), ('stroke', 't_stroke', 'Any stroke'), ('stroke_isch', 't_stroke', 'Ischaemic stroke'),
            ('remi', 't_remi', 'Recurrent MI'), ('af_post', 't_afpost', 'Post-discharge AF')]
IMP_VARS = sorted(set(EXT + ADM + SURV + ['lavi_raw', 'crp']))
BIN = ['female', 'stemi', 'killip3', 'killip4', 'sbp90', 'htn', 'dm', 'ckd', 'culprit_lm_lad', 'shock_ih', 'aki', 'barc3', 'transfusion', 'final_timi3', 'prior_stroke', 'ih_stroke', 'DC_Aspirin', 'DC_P2Y12i', 'dc_oac']
M = 10

# ---------------- MI ----------------
X = a[IMP_VARS + ['taf', 'death', 'mace', 'stroke', 'year']].astype(float)
miss = X.isna().sum(); P('Missing before MI:', miss[miss > 0].to_dict())
imps = []
for m in range(M):
    imp = IterativeImputer(estimator=BayesianRidge(), sample_posterior=True, max_iter=10, random_state=100 + m)
    Xi = pd.DataFrame(imp.fit_transform(X), columns=X.columns, index=X.index)
    for b in BIN: Xi[b] = (Xi[b] > 0.5).astype(int)
    Xi['lvef'] = Xi['lvef'].clip(10, 85); Xi['lavi'] = Xi['lavi'].clip(8, 100); Xi['lavi_raw'] = Xi['lavi_raw'].clip(8, 300); Xi['syntax'] = Xi['syntax'].clip(0, 100)
    Xi['n_ecg_index'] = Xi['n_ecg_index'].clip(0, 100); Xi['los'] = Xi['los'].clip(0, 400)
    imps.append(Xi[IMP_VARS])
base_cols = ['MRN', 'taf', 'group', 'era', 'year'] + [c for o in OUTCOMES for c in o[:2]]
base_cols = list(dict.fromkeys(base_cols))

# ---------------- helpers ----------------
def fit_ps(df, cov):
    Xd = sm.add_constant(df[cov].astype(float))
    return sm.Logit(df['taf'], Xd).fit(disp=0, maxiter=300).predict(Xd).values

def weights(df, ps, kind='ate', cap='within99'):
    t = df['taf'].values; p = t.mean()
    if kind == 'ate': w = np.where(t == 1, p / ps, (1 - p) / (1 - ps))
    elif kind == 'att': w = np.where(t == 1, 1.0, ps / (1 - ps))
    elif kind == 'ato': w = np.where(t == 1, 1 - ps, ps)
    w = w.astype(float)
    if cap == 'within99' and kind == 'ate':
        for g in [0, 1]:
            m = t == g; h = np.quantile(w[m], 0.99); w[m] = np.minimum(w[m], h)
    elif cap == 'pooled1_99' and kind == 'ate':
        lo, hi = np.quantile(w, [0.01, 0.99]); w = np.clip(w, lo, hi)
    return w

def smd(df, cov, w=None):
    out = {}
    t = df['taf'].values == 1
    for c in cov:
        x = df[c].astype(float).values; x1, x0 = x[t], x[~t]
        if w is None: w1, w0 = np.ones(t.sum()), np.ones((~t).sum())
        else: w1, w0 = w[t], w[~t]
        m1, m0 = np.average(x1, weights=w1), np.average(x0, weights=w0)
        v1, v0 = np.average((x1 - m1) ** 2, weights=w1), np.average((x0 - m0) ** 2, weights=w0)
        out[c] = abs(m1 - m0) / np.sqrt((v1 + v0) / 2) if (v1 + v0) > 0 else 0
    return pd.Series(out)

def ess(w): return w.sum() ** 2 / (w ** 2).sum()

def cox(df, dur, ev, covs, w=None, term='taf'):
    d = df[[dur, ev] + covs].copy()
    if w is not None: d['_w'] = w
    d = d[d[dur] > 0]
    if d[ev].sum() < 2: return np.nan, np.nan
    try:
        cph = CoxPHFitter().fit(d, duration_col=dur, event_col=ev, weights_col='_w' if w is not None else None, robust=True)
    except Exception:
        return np.nan, np.nan
    return cph.params_[term], cph.standard_errors_[term]

def rubin(ests, ses):
    pairs = [(e, s) for e, s in zip(ests, ses) if not (np.isnan(e) or np.isnan(s))]
    if not pairs: return np.nan, np.nan
    ests, ses = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    q = ests.mean(); u = (ses ** 2).mean(); b = ests.var(ddof=1) if len(ests) > 1 else 0
    return q, np.sqrt(u + (1 + 1 / len(ests)) * b)

def hrtxt(q, s):
    if np.isnan(q): return 'NE', np.nan, np.nan, np.nan, np.nan
    hr, lo, hi = np.exp(q), np.exp(q - 1.96 * s), np.exp(q + 1.96 * s); p = 2 * (1 - norm.cdf(abs(q / s)))
    return f'{hr:.2f} ({lo:.2f}-{hi:.2f})', hr, lo, hi, p

def evalue(hr, lo, hi):
    # VanderWeele & Ding 2017; HR->RR approx via sqrt for common outcome
    def E(rr):
        if rr < 1: rr = 1 / rr
        return rr + np.sqrt(rr * (rr - 1))
    rr = np.sqrt(hr); e_pt = E(rr)
    if hr >= 1: e_ci = E(np.sqrt(lo)) if lo > 1 else 1.0
    else: e_ci = E(np.sqrt(hi)) if hi < 1 else 1.0
    return round(e_pt, 2), round(e_ci, 2)

def mi_frame(m, subset=None):
    df = a[base_cols].join(imps[m])
    if subset is not None: df = df[subset.values]
    return df.reset_index(drop=True)

import os, pickle
STAGE1='out/stage1_cache.pkl'
if os.path.exists(STAGE1):
    primary, balance, ess_df, wdist, ph_rows, sens, sens_bal = pickle.load(open(STAGE1,'rb')); P('Loaded stage-1 cache')
else:
  pass
# ---------------- 1. PRIMARY ----------------
if not os.path.exists(STAGE1):
    P('\n=== PRIMARY: binary ATE IPTW (within-group 99% cap) + doubly robust ===')
    prim_rows, bal_list, ess_list, wsum = [], [], [], []
    ph_rows = []
    for ev, dur, label in OUTCOMES:
        E0, S0, E1, S1, E2, S2 = [], [], [], [], [], []
        for m in range(M):
            df = mi_frame(m); ps = fit_ps(df, COV11); w = weights(df, ps, 'ate', 'within99')
            if ev == 'mace':
                bal_list.append(pd.DataFrame({'Unweighted': smd(df, COV11), 'IPTW': smd(df, COV11, w)}))
                ess_list.append({'ESS transient AF': ess(w[df.taf == 1]), 'ESS SR': ess(w[df.taf == 0]), 'n transient AF': int((df.taf == 1).sum()), 'n SR': int((df.taf == 0).sum())})
                wsum.append({'min': w.min(), 'p1': np.quantile(w, .01), 'median': np.median(w), 'p99': np.quantile(w, .99), 'max': w.max(), 'max TAF': w[df.taf == 1].max()})
                if m == 0:
                    for nm, ww, cv in [('Unadjusted', None, ['taf']), ('IPTW', w, ['taf']), ('IPTW + covariate-adjusted', w, ['taf'] + COV11)]:
                        d = df[[dur, ev] + cv].copy()
                        if ww is not None: d['_w'] = ww
                        d = d[d[dur] > 0]
                        c = CoxPHFitter().fit(d, dur, ev, weights_col='_w' if ww is not None else None, robust=True)
                        r = proportional_hazard_test(c, d, time_transform='rank').summary
                        ph_rows.append({'Model': nm, 'Term': 'taf', 'Schoenfeld P': round(float(r.loc['taf', 'p']), 3)})
            e, s = cox(df, dur, ev, ['taf']); E0.append(e); S0.append(s)
            e, s = cox(df, dur, ev, ['taf'], w); E1.append(e); S1.append(s)
            e, s = cox(df, dur, ev, ['taf'] + COV11, w); E2.append(e); S2.append(s)
        EV_T = f'Events transient AF (n={int((a.taf == 1).sum()):,})'; EV_S = f'Events SR (n={int((a.taf == 0).sum()):,})'
        r = {'Outcome': label, EV_T: int(a.loc[a.taf == 1, ev].sum()), EV_S: int(a.loc[a.taf == 0, ev].sum())}
        t0, h0, l0, u0, p0 = hrtxt(*rubin(E0, S0)); t1, h1, l1, u1, p1 = hrtxt(*rubin(E1, S1)); t2, h2, l2, u2, p2 = hrtxt(*rubin(E2, S2))
        ev_pt, ev_ci = evalue(h1, l1, u1)
        r.update({'Unadjusted HR (95% CI)': t0, 'P unadj': round(p0, 3), 'IPTW HR (95% CI)': t1, 'P IPTW': round(p1, 3),
                  'IPTW + covariate-adjusted HR (95% CI)': t2, 'P adj': round(p2, 3), 'E-value (point)': ev_pt, 'E-value (CI)': ev_ci,
                  '_hr_iptw': h1, '_lo': l1, '_hi': u1})
        prim_rows.append(r); P(f'{label:26s} {r[EV_T]}/{r[EV_S]}  unadj {t0}  IPTW {t1} p={p1:.3f}  DR {t2} p={p2:.3f}  E {ev_pt}/{ev_ci}')
    primary = pd.DataFrame(prim_rows)
    balance = (sum(bal_list) / len(bal_list)).round(3); balance.index.name = 'Covariate'
    P('Balance after IPTW: max SMD', balance['IPTW'].max(), '| n>0.1:', int((balance['IPTW'] > 0.1).sum()))
    ess_df = pd.DataFrame(ess_list).mean().round(1); wdist = pd.DataFrame(wsum).mean().round(2)
    P('ESS', ess_df.to_dict(), '| weights', wdist.to_dict())

    # ---------------- 2. SENSITIVITY ESTIMANDS / MODELS ----------------
    P('\n=== SENSITIVITY ===')
    sens_specs = [
        ('S1. ATE, uncapped weights', COV11, 'ate', 'none', None, 'lavi'),
        ('S2. ATE, pooled 1st-99th percentile cap (original approach)', COV11, 'ate', 'pooled1_99', None, 'lavi'),
        ('S3. ATT (average effect in patients who developed transient AF)', COV11, 'att', 'none', None, 'lavi'),
        ('S4. ATO (overlap weights)', COV11, 'ato', 'none', None, 'lavi'),
        ('S5. Extended propensity model (+ cardiogenic shock, AKI, BARC>=3a bleeding, transfusion, final TIMI 3 flow, SYNTAX, prior and in-hospital stroke, discharge aspirin/P2Y12 inhibitor/OAC)', EXT, 'ate', 'within99', None, 'lavi'),
        ('S6. Admission-only covariates (age, sex, STEMI, Killip III, Killip IV, SBP<90 mmHg, hypertension, diabetes, CKD, haemoglobin, LM/LAD culprit, prior stroke; no echocardiographic variables)', ADM, 'ate', 'within99', None, 'lavi'),
        ('S7. Surveillance-adjusted (+ number of in-hospital ECGs, length of stay)', SURV, 'ate', 'within99', None, 'lavi'),
        ('S8. Excluding patients with an AF-labelled ECG >7 days before the index admission that was not confirmed on review', COV11, 'ate', 'within99', (a.n_prior_af_ecg.fillna(0) == 0), 'lavi'),
        ('S9. Retaining three extreme LAVi values (>100 mL/m2)', [c if c != 'lavi' else 'lavi_raw' for c in COV11], 'ate', 'within99', None, 'lavi_raw'),
    ]
    sens_rows, sens_bal = [], []
    for name, cov, kind, cap, sub, _ in sens_specs:
        bal_m, ess_m = [], []
        for ev, dur, label in OUTCOMES:
            E1, S1 = [], []
            for m in range(M):
                df = mi_frame(m, sub); ps = fit_ps(df, cov); w = weights(df, ps, kind, cap)
                if ev == 'mace': bal_m.append(smd(df, cov, w)); ess_m.append(ess(w[df.taf == 1]))
                e, s = cox(df, dur, ev, ['taf'], w); E1.append(e); S1.append(s)
            t1, h1, l1, u1, p1 = hrtxt(*rubin(E1, S1))
            sens_rows.append({'Analysis': name, 'Outcome': label, 'HR (95% CI)': t1, 'P': round(p1, 3)})
        b = sum(bal_m) / len(bal_m)
        sens_bal.append({'Analysis': name, 'Max SMD after weighting': round(b.max(), 3), 'Covariates with SMD>0.1': int((b > 0.1).sum()), 'ESS transient AF': round(np.mean(ess_m), 1)})
        P(name[:60], '| MACE', sens_rows[-8]['HR (95% CI)'], '| death', sens_rows[-7]['HR (95% CI)'], '| stroke', sens_rows[-4]['HR (95% CI)'], '| postAF', sens_rows[-1]['HR (95% CI)'], '| maxSMD', round(b.max(), 3))
    sens = pd.DataFrame(sens_rows).pivot(index='Analysis', columns='Outcome', values='HR (95% CI)')[[o[2] for o in OUTCOMES]]
    sens = sens.reindex([s[0] for s in sens_specs]).reset_index()
    sens_bal = pd.DataFrame(sens_bal)

    pickle.dump((primary, balance, ess_df, wdist, ph_rows, sens, sens_bal), open(STAGE1,'wb'))
# ---------------- 3. HETEROGENEITY ----------------
P('\n=== HETEROGENEITY (MACE; covariate-adjusted Cox, pooled over MI) ===')
def subgroup_hr(mask_fn, label, group_label, cov_drop=None, outcome=('mace', 't_mace')):
    ev, dur = outcome; E, S = [], []; n_t = n_e = e_t = e_s = 0
    for m in range(M):
        df = mi_frame(m); msk = mask_fn(df); d = df[msk]
        cov = [c for c in COV11 if c != cov_drop]
        e, s = cox(d, dur, ev, ['taf'] + cov); E.append(e); S.append(s)
        if m == 0: n_t, e_t, e_s = int((d.taf == 1).sum()), int(d.loc[d.taf == 1, ev].sum()), int(d.loc[d.taf == 0, ev].sum()); n_s = int((d.taf == 0).sum())
    t, h, l, u, p = hrtxt(*rubin(E, S))
    return {'Subgroup': label, 'Level': group_label, 'Transient AF n (events)': f'{n_t} ({e_t})', 'SR n (events)': f'{n_s} ({e_s})', 'Adjusted HR (95% CI)': t, 'P': round(p, 3), '_hr': h, '_lo': l, '_hi': u}

def interaction_p(var_fn, cov_drop=None, outcome=('mace', 't_mace'), ps_mod=False):
    ev, dur = outcome; E, S = [], []
    for m in range(M):
        df = mi_frame(m); df['_mod'] = var_fn(df).astype(float); df['_int'] = df['taf'] * df['_mod']
        cov = [] if ps_mod else [c for c in COV11 if c != cov_drop]
        e, s = cox(df, dur, ev, ['taf', '_mod', '_int'] + cov, term='_int'); E.append(e); S.append(s)
    q, s = rubin(E, S); return 2 * (1 - norm.cdf(abs(q / s)))

def era_interaction_p(outcome=('mace', 't_mace')):
    """Calendar era as a three-level categorical modifier: joint Wald test of the two interaction terms,
    pooled across imputations (Rubin's rules for multivariate estimates, D1 statistic)."""
    from scipy.stats import chi2
    ev, dur = outcome; Q, U = [], []
    for m in range(M):
        df = mi_frame(m); df['_e2'] = (df.era == '2017-2020').astype(float); df['_e3'] = (df.era == '2021-2024').astype(float)
        df['_i2'] = df.taf * df._e2; df['_i3'] = df.taf * df._e3
        d = df[[dur, ev, 'taf', '_e2', '_e3', '_i2', '_i3'] + COV11]; d = d[d[dur] > 0]
        c = CoxPHFitter().fit(d, dur, ev, robust=True)
        Q.append(c.params_[['_i2', '_i3']].values); U.append(c.variance_matrix_.loc[['_i2', '_i3'], ['_i2', '_i3']].values)
    Q = np.array(Q); qb = Q.mean(0); Ub = np.mean(U, axis=0); B = np.cov(Q.T, ddof=1); k = 2
    r = (1 + 1 / len(Q)) * np.trace(B @ np.linalg.inv(Ub)) / k
    return float(chi2.sf(qb @ np.linalg.inv(Ub) @ qb / (1 + r), k))

het_rows = []
# PS strata (from primary PS, first imputation)
df0 = mi_frame(0); ps0 = fit_ps(df0, COV11); ps_cut = np.quantile(ps0, [0.5, 0.8, 0.95])
def ps_of(df): return fit_ps(df, COV11)
specs = [
    ('Propensity score stratum', 'PS', [('<50th percentile (lowest risk)', lambda d: ps_of(d) < ps_cut[0]), ('50th-80th', lambda d: (ps_of(d) >= ps_cut[0]) & (ps_of(d) < ps_cut[1])), ('80th-95th', lambda d: (ps_of(d) >= ps_cut[1]) & (ps_of(d) < ps_cut[2])), ('>=95th percentile (highest risk)', lambda d: ps_of(d) >= ps_cut[2])], None, lambda d: np.log(ps_of(d) / (1 - ps_of(d)))),
    ('Age', 'age', [('<65 years', lambda d: d.age < 65), ('65-74 years', lambda d: (d.age >= 65) & (d.age < 75)), ('>=75 years', lambda d: d.age >= 75)], None, lambda d: d.age),
    ('Sex', None, [('Male', lambda d: d.female == 0), ('Female', lambda d: d.female == 1)], 'female', lambda d: d.female),
    ('Presentation', None, [('STEMI', lambda d: d.stemi == 1), ('NSTEMI', lambda d: d.stemi == 0)], 'stemi', lambda d: d.stemi),
    ('Killip class', None, [('I-II', lambda d: d.killip3 == 0), ('III-IV', lambda d: d.killip3 == 1)], 'killip3', lambda d: d.killip3),
    ('LVEF', 'lvef', [('>=50%', lambda d: d.lvef >= 50), ('<50%', lambda d: d.lvef < 50)], None, lambda d: d.lvef),
    ('Chronic kidney disease', None, [('No', lambda d: d.ckd == 0), ('Yes', lambda d: d.ckd == 1)], 'ckd', lambda d: d.ckd),
    ('Diabetes', None, [('No', lambda d: d.dm == 0), ('Yes', lambda d: d.dm == 1)], 'dm', lambda d: d.dm),
    ('Calendar era', None, [('2013-2016', lambda d: d.era == '2013-2016'), ('2017-2020', lambda d: d.era == '2017-2020'), ('2021-2024', lambda d: d.era == '2021-2024')], None, lambda d: d.year),
]
for sg, idrop, levels, drop, modfn in specs:
    pint = interaction_p(modfn, ((idrop if idrop != 'PS' else None) or drop), ps_mod=(idrop == 'PS'))
    if sg == 'Calendar era': pint = era_interaction_p()      # era tested as a categorical variable
    for lab, fn in levels:
        r = subgroup_hr(fn, sg, lab, drop); r['P interaction'] = round(pint, 3); het_rows.append(r)
        P(f'{sg:25s} {lab:32s} {r["Adjusted HR (95% CI)"]}  p-int {pint:.3f}')
het = pd.DataFrame(het_rows)
# also interaction for death and post-AF with PS & age
extra_int = []
for ev, dur, label in [('death', 't_death', 'All-cause death'), ('stroke', 't_stroke', 'Any stroke'), ('af_post', 't_afpost', 'Post-discharge AF')]:
    extra_int.append({'Outcome': label, 'P interaction: transient AF x logit(PS)': round(interaction_p(lambda d: np.log(ps_of(d) / (1 - ps_of(d))), outcome=(ev, dur), ps_mod=True), 3),
                      'P interaction: transient AF x age': round(interaction_p(lambda d: d.age, 'age', outcome=(ev, dur)), 3),
                      'P interaction: transient AF x STEMI': round(interaction_p(lambda d: d.stemi, 'stemi', outcome=(ev, dur)), 3)})
extra_int = pd.DataFrame(extra_int); P(extra_int.to_string())

# ---------------- 4. DESCRIPTIVE TABLES ----------------
f3 = full.copy(); f3['gname'] = pd.Categorical(f3.gname, ['SR', 'Transient AF', 'AF at discharge'])
def pval_cat(col):
    ct = pd.crosstab(f3.gname, f3[col]);
    try: return chi2_contingency(ct)[1]
    except: return np.nan
def pval_cont(col):
    g = [f3.loc[f3.gname == k, col].dropna() for k in ['SR', 'Transient AF', 'AF at discharge']]
    return kruskal(*g)[1]
def cont_row(label, col, fmt='median'):
    r = {'Variable': label}
    for k in ['SR', 'Transient AF', 'AF at discharge']:
        s = f3.loc[f3.gname == k, col].dropna()
        r[k] = f'{s.median():.0f} [{s.quantile(.25):.0f}-{s.quantile(.75):.0f}]' if fmt == 'median' else f'{s.mean():.1f} ± {s.std():.1f}'
    r['P'] = round(pval_cont(col), 3); return r
def cat_row(label, col, val=1):
    r = {'Variable': label}
    for k in ['SR', 'Transient AF', 'AF at discharge']:
        s = f3.loc[f3.gname == k, col]; n = (s == val).sum(); d = s.notna().sum()
        r[k] = f'{n} ({100 * n / d:.1f})' if d else '-'
    r['P'] = round(pval_cat(col), 3); return r
ecg_tab = pd.DataFrame([
    cont_row('Number of 12-lead ECGs during index admission, median [IQR]', 'n_ecg_index'),
    cont_row('Length of stay, days, median [IQR]', 'los'),
    cont_row('ECGs per hospital day, median [IQR]', 'ecg_per_day') if 'ecg_per_day' in f3 else {'Variable': 'ECGs per hospital day'},
    cat_row('Beta-blocker at discharge', 'DC_BB'), cat_row('Antiarrhythmic drug at discharge', 'DC_Antiarrhythmics'), cat_row('Digoxin at discharge', 'DC_Digoxin'),
])
f3['ecg_per_day'] = f3.n_ecg_index / f3.los.clip(lower=1)
ecg_tab.iloc[2] = cont_row('ECGs per hospital day, median [IQR]', 'ecg_per_day')
t = full[full.taf == 1].copy()
tt = t[t.n_af_ecg > 0]
onset = tt.af_onset_h_from_index
af_timing = pd.DataFrame({'Characteristic (transient AF, n=252)': [
    'AF documented on 12-lead ECG in ECG archive', 'Time from presentation to first AF ECG, h, median [IQR]', '  <24 h', '  24-48 h', '  48-72 h', '  3-7 days', '  >7 days',
    'First AF ECG before PCI day', 'First AF ECG on PCI day', 'First AF ECG after PCI day', 'AF documented on a single ECG only', 'Interval first-last AF ECG (when >1), h, median [IQR]',
    'Number of AF ECGs, median [IQR]', 'Echocardiography before first AF ECG', 'Echocardiography on day of first AF ECG', 'Echocardiography after first AF ECG'],
    'Value': [f'{len(tt)} ({100 * len(tt) / len(t):.1f}%)', f'{onset.median():.1f} [{onset.quantile(.25):.1f}-{onset.quantile(.75):.1f}]',
              *[f'{v} ({100 * v / len(tt):.0f}%)' for v in pd.cut(onset, [-1, 24, 48, 72, 168, 1e5]).value_counts().sort_index()],
              *[f'{(tt.af_onset_timing == k).sum()} ({100 * (tt.af_onset_timing == k).mean():.0f}%)' for k in ['before PCI day', 'PCI day', 'after PCI day']],
              f'{(tt.n_af_ecg == 1).sum()} ({100 * (tt.n_af_ecg == 1).mean():.0f}%)', 'see ECG_derived file', f'{tt.n_af_ecg.median():.0f} [{tt.n_af_ecg.quantile(.25):.0f}-{tt.n_af_ecg.quantile(.75):.0f}]',
              *[f'{(t.echo_vs_af == k).sum()} ({100 * (t.echo_vs_af == k).sum() / t.echo_vs_af.notna().sum():.0f}%)' for k in ['before AF', 'same day', 'after AF']]]})

# OAC / antithrombotic regimen
reg = pd.crosstab(f3.gname, f3.dc_regimen).reindex(columns=['OAC+DAPT (triple)', 'OAC+SAPT (dual)', 'OAC alone', 'DAPT', 'SAPT/other', 'Unknown'], fill_value=0)
reg_pct = reg.copy().astype(object)
for k in reg.index:
    tot = reg.loc[k].drop('Unknown').sum()
    for cidx in reg.columns: reg_pct.loc[k, cidx] = f'{reg.loc[k, cidx]} ({100 * reg.loc[k, cidx] / tot:.1f})' if cidx != 'Unknown' else int(reg.loc[k, cidx])
reg_pct = reg_pct.reset_index()
# outcomes by OAC within transient AF (crude)
tw = t[t.fu_dur.notna() & (t.fu_dur > 0)]
oac_rows = []
for lab, msk in [('OAC at discharge', tw.dc_oac == 1), ('No OAC at discharge', tw.dc_oac == 0)]:
    s = tw[msk]; r = {'Transient AF subgroup': lab, 'n': len(s), 'CHA2DS2-VASc>=2 n': '-'}
    for ev, dur, label in [('stroke', 't_stroke', 'Any stroke'), ('stroke_isch', 't_stroke', 'Ischaemic stroke'), ('death', 't_death', 'All-cause death'), ('mace', 't_mace', 'MACE'), ('af_post', 't_afpost', 'Post-discharge AF')]:
        py = s[dur].sum() / 365.25; n = int(s[ev].sum())
        r[f'{label}: n (rate /100 PY)'] = f'{n} ({100 * n / py:.1f})' if py > 0 else '-'
    oac_rows.append(r)
oac_tab = pd.DataFrame(oac_rows)

# Stroke case listing (transient AF)
sc = t[t.stroke == 1][['MRN', 'age', 'female', 'stemi', 'killip3', 'lvef', 'lavi', 'dc_regimen', 'dc_oac', 'DC_Antiarrhythmics', 'stroke_isch', 't_stroke', 'af_post', 't_afpost', 'death', 't_death', 'n_af_ecg', 'af_onset_h_from_index']].copy()
sc['Stroke type'] = np.where(sc.stroke_isch == 1, 'Ischaemic', 'Haemorrhagic'); sc['Days from discharge to stroke'] = sc.t_stroke.round(0)
sc['AF documented after discharge (days from discharge)'] = np.where(sc.af_post == 1, sc.t_afpost.round(0).astype(str), 'No')
sc['Died (days from discharge)'] = np.where(sc.death == 1, sc.t_death.round(0).astype(str), 'No')
sc = sc.sort_values('t_stroke')
sc_out = sc[['MRN', 'age', 'female', 'stemi', 'killip3', 'lvef', 'lavi', 'dc_regimen', 'DC_Antiarrhythmics', 'Stroke type', 'Days from discharge to stroke', 'AF documented after discharge (days from discharge)', 'Died (days from discharge)']].copy()
sc_out['Anticoagulation at event'] = ''; sc_out['LV thrombus'] = ''; sc_out['Comment (chart review)'] = ''

# Cause of death
cod = pd.DataFrame({k: [int(f3.loc[f3.gname == k, 'death'].sum()), int(f3.loc[f3.gname == k, 'death_cv'].sum()), int(f3.loc[f3.gname == k, 'death_ncv'].sum())] for k in ['SR', 'Transient AF', 'AF at discharge']}, index=['All-cause death', 'Cardiovascular (incl. unobserved/unclassified)', 'Non-cardiovascular']).reset_index().rename(columns={'index': 'Cause'})

# Follow-up completeness
lock = pd.Timestamp('2025-06-30'); fu_rows = []
for k in ['SR', 'Transient AF', 'AF at discharge']:
    s = f3[f3.gname == k]; alive = s[s.death == 0]; last = alive.DC_Date + pd.to_timedelta(alive.fu_dur, 'D'); gap = (lock - last).dt.days
    fu_rows.append({'Group': k, 'n': len(s), 'Median follow-up, years': round(s.fu_dur.median() / 365.25, 2), 'Deaths': int(s.death.sum()),
                    'Survivors with last contact within 1 y of database lock (%)': f'{100 * (gap <= 365).mean():.1f}', 'within 2 y (%)': f'{100 * (gap <= 730).mean():.1f}', 'No follow-up after discharge': int((s.fu_dur.isna() | (s.fu_dur <= 0)).sum())})
fu_tab = pd.DataFrame(fu_rows)

# Competing risk: stroke with death as competing event (transient AF vs SR), unweighted + Gray-type comparison by IPTW not implemented; report AJ cumulative incidence at 1/3/5 y
aj_rows = []
for g, lab in [(0, 'SR'), (1, 'Transient AF')]:
    s = a[a.taf == g]; ev = np.where(s.stroke == 1, 1, np.where(s.death == 1, 2, 0)); tt_ = np.where(s.stroke == 1, s.t_stroke, s.t_death)
    tt_ = np.maximum(tt_, 0.5)
    aj = AalenJohansenFitter(calculate_variance=False).fit(tt_, ev, event_of_interest=1)
    ci = aj.cumulative_density_
    def at(y):
        v = ci[ci.index <= y * 365.25]; return float(v.iloc[-1, 0]) * 100 if len(v) else 0
    aj_rows.append({'Group': lab, '1-year (%)': round(at(1), 2), '3-year (%)': round(at(3), 2), '5-year (%)': round(at(5), 2)})
aj_tab = pd.DataFrame(aj_rows)

# ---------------- SAVE ----------------
readme = pd.DataFrame({'Sheet': ['Table3_Primary', 'Balance_SMD', 'ESS_Weights', 'PH_test', 'TableS_Sensitivity', 'Sensitivity_balance', 'Heterogeneity_MACE', 'Interaction_other', 'ECG_AAD_by_group', 'AF_timing', 'DC_regimen', 'OAC_outcomes_TAF', 'Stroke_cases_TAF', 'Cause_of_death', 'FU_completeness', 'CompetingRisk_stroke'],
                       'Content': ['Primary binary IPTW (ATE, stabilized, within-group 99% cap) + doubly robust, MI x10 pooled by Rubin', 'SMD before/after weighting (mean over imputations)', 'Effective sample size and weight distribution', 'Schoenfeld residual test (first imputation)', 'Sensitivity estimands/models S1-S9', 'Balance diagnostics per sensitivity analysis', 'Subgroup covariate-adjusted HRs for MACE with interaction P', 'Interaction P for death/stroke/post-AF', 'ECG counts, LOS, rate/rhythm drugs at discharge', 'Timing of AF relative to presentation/PCI and echo', 'Discharge antithrombotic regimen by group', 'Crude outcome rates by OAC status within transient AF', 'Individual listing of 8 strokes in transient AF (chart-review columns blank)', 'CV vs non-CV death', 'Follow-up completeness by group', 'Aalen-Johansen cumulative incidence of stroke with death as competing risk']})
with pd.ExcelWriter(OUT, engine='openpyxl') as w:
    readme.to_excel(w, 'README', index=False)
    primary.drop(columns=[c for c in primary.columns if c.startswith('_')]).to_excel(w, 'Table3_Primary', index=False)
    balance.to_excel(w, 'Balance_SMD'); pd.concat([ess_df, wdist]).to_frame('value').to_excel(w, 'ESS_Weights'); pd.DataFrame(ph_rows).to_excel(w, 'PH_test', index=False)
    sens.to_excel(w, 'TableS_Sensitivity', index=False); sens_bal.to_excel(w, 'Sensitivity_balance', index=False)
    het.drop(columns=[c for c in het.columns if c.startswith('_')]).to_excel(w, 'Heterogeneity_MACE', index=False); extra_int.to_excel(w, 'Interaction_other', index=False)
    ecg_tab.to_excel(w, 'ECG_AAD_by_group', index=False); af_timing.to_excel(w, 'AF_timing', index=False)
    reg_pct.to_excel(w, 'DC_regimen', index=False); oac_tab.to_excel(w, 'OAC_outcomes_TAF', index=False); sc_out.to_excel(w, 'Stroke_cases_TAF', index=False)
    cod.to_excel(w, 'Cause_of_death', index=False); fu_tab.to_excel(w, 'FU_completeness', index=False); aj_tab.to_excel(w, 'CompetingRisk_stroke', index=False)
primary.to_pickle('out/primary.pkl'); het.to_pickle('out/het.pkl')
P('SAVED', OUT)

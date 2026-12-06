"""Step 5 — additional supplementary estimates: calendar-year sensitivity model, weight diagnostics,
Aalen–Johansen cumulative incidence of stroke with confidence intervals (Supplementary Table S4), and
proportional-hazards tests for all outcomes (Supplementary Table S6). Output: out/supp_extra.pkl"""
import pandas as pd, numpy as np, warnings
from lifelines import CoxPHFitter, KaplanMeierFitter, AalenJohansenFitter
from lifelines.statistics import proportional_hazard_test
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from scipy.stats import norm
import statsmodels.api as sm
warnings.filterwarnings('ignore'); np.random.seed(2026)

a = pd.read_pickle('data/analysis.pkl'); a = a[a.group.isin([1, 2]) & a.fu_dur.notna() & (a.fu_dur > 0)].reset_index(drop=True)
COV11 = ['age', 'female', 'stemi', 'killip3', 'htn', 'dm', 'ckd', 'lvef', 'lavi', 'hb', 'culprit_lm_lad']
OUT = [('mace', 't_mace', 'MACE'), ('death', 't_death', 'All-cause death'), ('death_cv', 't_death', 'Cardiovascular death'), ('death_ncv', 't_death', 'Non-cardiovascular death'),
       ('stroke', 't_stroke', 'Any stroke'), ('stroke_isch', 't_stroke', 'Ischaemic stroke'), ('remi', 't_remi', 'Recurrent MI'), ('af_post', 't_afpost', 'Post-discharge AF')]
M = 10
X = a[COV11 + ['year', 'taf', 'death', 'mace', 'stroke']].astype(float)
imps = []
for m in range(M):
    Xi = pd.DataFrame(IterativeImputer(estimator=BayesianRidge(), sample_posterior=True, max_iter=10, random_state=100 + m).fit_transform(X), columns=X.columns, index=X.index)
    for b in ['female', 'stemi', 'killip3', 'htn', 'dm', 'ckd', 'culprit_lm_lad']: Xi[b] = (Xi[b] > 0.5).astype(int)
    Xi['lvef'] = Xi['lvef'].clip(10, 85); Xi['lavi'] = Xi['lavi'].clip(8, 100); imps.append(Xi)
def ps_w(df, cov):
    Xd = sm.add_constant(df[cov].astype(float)); ps = sm.Logit(df.taf, Xd).fit(disp=0, maxiter=300).predict(Xd).values; p = df.taf.mean()
    w = np.where(df.taf == 1, p / ps, (1 - p) / (1 - ps)).astype(float); raw = w.copy()
    for g in [0, 1]:
        mk = (df.taf == g).values; w[mk] = np.minimum(w[mk], np.quantile(w[mk], 0.99))
    return w, raw
def cox(df, dur, ev, covs, w=None):
    d = df[[dur, ev] + covs].copy()
    if w is not None: d['_w'] = w
    d = d[d[dur] > 0]
    try: c = CoxPHFitter().fit(d, dur, ev, weights_col='_w' if w is not None else None, robust=True); return c.params_['taf'], c.standard_errors_['taf'], c, d
    except Exception: return np.nan, np.nan, None, None
def rubin(E, S):
    pr = [(e, s) for e, s in zip(E, S) if not np.isnan(e)]; E = np.array([p[0] for p in pr]); S = np.array([p[1] for p in pr])
    q = E.mean(); t = (S ** 2).mean() + (1 + 1 / len(E)) * E.var(ddof=1); return q, np.sqrt(t)
def txt(q, s):
    p = 2 * (1 - norm.cdf(abs(q / s))); return f'{np.exp(q):.2f} ({np.exp(q - 1.96 * s):.2f}–{np.exp(q + 1.96 * s):.2f})', ('<0.001' if p < 0.001 else f'{p:.3f}')

# ---- calendar-year sensitivity + weight diagnostics ----
rows = []; diag = []
for ev, dur, label in OUT:
    E, S = [], []
    for m in range(M):
        df = a[['taf', dur, ev, 'year']].join(imps[m][COV11]); w, raw = ps_w(df, COV11 + ['year'])
        e, s, _, _ = cox(df, dur, ev, ['taf'], w); E.append(e); S.append(s)
        if ev == 'mace':
            w0, raw0 = ps_w(df, COV11)
            diag.append({'ESS_taf': w0[df.taf == 1].sum() ** 2 / (w0[df.taf == 1] ** 2).sum(), 'ESS_sr': w0[df.taf == 0].sum() ** 2 / (w0[df.taf == 0] ** 2).sum(),
                         'raw_min': raw0.min(), 'raw_max': raw0.max(), 'cap_min': w0.min(), 'cap_max': w0.max(), 'n_capped': int((raw0 != w0).sum()),
                         'cap_taf': np.quantile(raw0[df.taf == 1], .99), 'cap_sr': np.quantile(raw0[df.taf == 0], .99)})
    h, p = txt(*rubin(E, S)); rows.append({'Outcome': label, 'Calendar year added, HR (95% CI)': h, 'P': p}); print('year', label, h, p)
year_tab = pd.DataFrame(rows); diag = pd.DataFrame(diag).mean(); print(diag.round(2).to_dict())

# ---- PH tests (first imputation) for all outcomes, 3 models ----
df0 = a[list(dict.fromkeys(['taf'] + [c for o in OUT for c in o[:2]]))].join(imps[0][COV11]); w0, _ = ps_w(df0, COV11)
ph_rows = []
for ev, dur, label in OUT:
    r = {'Outcome': label}
    for name, ww, cv in [('Unadjusted', None, ['taf']), ('IPTW', w0, ['taf']), ('Covariate-adjusted weighted', w0, ['taf'] + COV11)]:
        e, s, c, d = cox(df0, dur, ev, cv, ww)
        if c is None: r[name] = 'NE'; continue
        try: r[name] = f"{float(proportional_hazard_test(c, d, time_transform='rank').summary.loc['taf', 'p']):.3f}"
        except Exception: r[name] = 'NE'
    ph_rows.append(r)
ph_tab = pd.DataFrame(ph_rows); print(ph_tab.to_string())

# ---- Aalen-Johansen with CIs; 1-KM at 5y; at risk at 5y ----
aj_rows = []
for g, lab in [(0, 'Sinus rhythm'), (1, 'Transient AF')]:
    s = a[a.taf == g]; evv = np.where(s.stroke == 1, 1, np.where(s.death == 1, 2, 0)); tt = np.maximum(np.where(s.stroke == 1, s.t_stroke, s.t_death), 0.5)
    aj = AalenJohansenFitter(calculate_variance=True, seed=1).fit(tt, evv, event_of_interest=1)
    ci = aj.cumulative_density_; lo = aj.confidence_interval_.iloc[:, 0]; hi = aj.confidence_interval_.iloc[:, 1]
    def at(y):
        idx = ci.index[ci.index <= y * 365.25]
        if len(idx) == 0: return '0.0 (0.0–0.0)'
        i = idx[-1]; return f'{100 * ci.loc[i].iloc[0]:.1f} ({100 * lo.loc[i]:.1f}–{100 * hi.loc[i]:.1f})'
    km = KaplanMeierFitter().fit(s.t_stroke.clip(lower=0.5), s.stroke); sf5 = km.survival_function_at_times(5 * 365.25).iloc[0]
    aj_rows.append({'Group': lab, 'n': f'{len(s):,}', 'Cumulative incidence at 1 y, % (95% CI)': at(1), 'At 3 y, % (95% CI)': at(3), 'At 5 y, % (95% CI)': at(5),
                    '1 − Kaplan–Meier at 5 y, %': f'{100 * (1 - sf5):.2f}', 'At risk at 5 y': f'{int((s.t_stroke >= 5 * 365.25).sum()):,}'})
aj_tab = pd.DataFrame(aj_rows); print(aj_tab.to_string())
pd.to_pickle({'year': year_tab, 'diag': diag, 'ph': ph_tab, 'aj': aj_tab}, 'out/supp_extra.pkl'); print('saved')

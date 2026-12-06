"""Step 6 — Table 4 (factors associated with transient AF), Supplementary Table S7 (sensitivity and internal
validation) and Figure 3 (restricted cubic spline for LAVi).

Multivariable logistic regression, transient AF vs sinus rhythm, complete cases. Thirteen variables: age (per 10 years),
sex, STEMI, Killip class >=III, RCA culprit, multivessel disease, hypertension, diabetes, chronic kidney disease,
LVEF, LAVi, haemoglobin, and moderate or severe mitral regurgitation (from step 3). hs-CRP is not included because
values below the assay reporting limit were recorded as 0.40 mg/dL from mid-2018.
Input: data/analysis.pkl, out/mr_grade.pkl. Output: out/table4.pkl, out/Figure3_RCS_LAVi.tif"""
import pandas as pd, numpy as np, warnings
import statsmodels.api as sm
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore'); np.random.seed(2026)

a = pd.read_pickle('data/analysis.pkl')
x = a[a.group.isin([1, 2])].copy()
x['age10'] = x.age / 10; x['age75'] = (x.age >= 75).astype(int)
mr = pd.read_pickle('out/mr_grade.pkl').mr      # indexed by MRN; None = no report, 'unspecified' = grade not stated
x['mr_modsev'] = x.MRN.map(mr).map({'none': 0, 'trivial': 0, 'mild': 0, 'moderate': 1, 'severe': 1})
x['lvef10dec'] = -x.lvef / 10; x['lavi10'] = x.lavi / 10; x['lavi10_raw'] = x.lavi_raw / 10; x['hb_dec'] = -x.hb
LAB = {'age10': 'Age, per 10-y increase', 'age75': 'Age ≥75 y', 'female': 'Female sex', 'stemi': 'STEMI', 'killip3': 'Killip class ≥III', 'culprit_rca': 'RCA culprit', 'mvd': 'Multivessel disease',
       'htn': 'Hypertension', 'dm': 'Diabetes', 'ckd': 'Chronic kidney disease', 'lvef10dec': 'LVEF, per 10-percentage-point decrease', 'lavi10': 'LAVi, per 10-mL/m² increase', 'lavi10_raw': 'LAVi, per 10-mL/m² increase',
       'hb_dec': 'Haemoglobin, per 1-g/dL decrease', 'mr_modsev': 'Moderate or severe mitral regurgitation'}
SECTION = {'age10': 'Demographics', 'age75': 'Demographics', 'female': 'Demographics', 'stemi': 'AMI presentation', 'killip3': 'AMI presentation', 'culprit_rca': 'Coronary anatomy', 'mvd': 'Coronary anatomy',
           'htn': 'Comorbidities', 'dm': 'Comorbidities', 'ckd': 'Comorbidities', 'lvef10dec': 'Echocardiography', 'lavi10': 'Echocardiography', 'lavi10_raw': 'Echocardiography', 'hb_dec': 'Laboratory', 'mr_modsev': 'Echocardiography'}
BASE = ['female', 'stemi', 'killip3', 'culprit_rca', 'mvd', 'htn', 'dm', 'ckd', 'lvef10dec', 'lavi10', 'mr_modsev', 'hb_dec']

def fmt(or_, lo, hi): return f'{or_:.2f} ({lo:.2f}–{hi:.2f})'
def fp(p): return '<0.001' if p < 0.001 else f'{p:.3f}'
def hl_test(y, p, g=10):
    q = pd.qcut(p, g, labels=False, duplicates='drop'); obs = pd.Series(y).groupby(q).sum(); exp = pd.Series(p).groupby(q).sum(); n = pd.Series(y).groupby(q).size()
    stat = (((obs - exp) ** 2) / (exp * (1 - exp / n))).sum(); return 1 - chi2.cdf(stat, len(obs) - 2)

def fit(cols):
    dd = x[cols + ['taf']].dropna(); X = sm.add_constant(dd[cols]); m = sm.Logit(dd.taf, X).fit(disp=0); return m, dd

def bootstrap_optimism(cols, B=200):
    dd = x[cols + ['taf']].dropna(); X = sm.add_constant(dd[cols]); y = dd.taf.values
    m0 = sm.Logit(y, X).fit(disp=0); c_app = roc_auc_score(y, m0.predict(X)); opt = []; slopes = []
    for b in range(B):
        idx = np.random.randint(0, len(dd), len(dd)); Xb, yb = X.iloc[idx], y[idx]
        try: mb = sm.Logit(yb, Xb).fit(disp=0)
        except: continue
        c_boot = roc_auc_score(yb, mb.predict(Xb)); c_orig = roc_auc_score(y, mb.predict(X)); opt.append(c_boot - c_orig)
        lp = np.log(mb.predict(X) / (1 - mb.predict(X))); slopes.append(sm.Logit(y, sm.add_constant(lp)).fit(disp=0).params.iloc[1])
    return c_app, c_app - np.mean(opt), np.mean(slopes)

# ---------- primary model: age continuous ----------
cols = ['age10'] + BASE
m, dd = fit(cols); ci = np.exp(m.conf_int())
rows = []
for v in cols:
    u_dd = x[[v, 'taf']].dropna(); um = sm.Logit(u_dd.taf, sm.add_constant(u_dd[[v]])).fit(disp=0); uci = np.exp(um.conf_int())
    rows.append({'Section': SECTION[v], 'Variable': LAB[v], 'n': f'{len(u_dd):,}', 'Univariable OR (95% CI)': fmt(np.exp(um.params[v]), uci.loc[v, 0], uci.loc[v, 1]), 'P value': fp(um.pvalues[v]),
                 'Multivariable aOR (95% CI)': fmt(np.exp(m.params[v]), ci.loc[v, 0], ci.loc[v, 1]), 'P value ': fp(m.pvalues[v])})
t4 = pd.DataFrame(rows)
c_app, c_corr, slope = bootstrap_optimism(cols); hl = hl_test(dd.taf.values, m.predict(sm.add_constant(dd[cols])).values)
meta = {'n': len(dd), 'events': int(dd.taf.sum()), 'C': round(c_app, 3), 'C_corrected': round(c_corr, 3), 'slope': round(slope, 2), 'HL_p': round(hl, 2)}
print('Table 4 (age continuous):', meta); print(t4.to_string())

# ---------- sensitivity (Supplementary Table S7) ----------
sens = []
def sens_row(label, cols_, lavi_key='lavi10', age_key='age10'):
    m_, dd_ = fit(cols_); ci_ = np.exp(m_.conf_int())
    sens.append({'Analysis': label, 'n': f'{len(dd_):,}', 'Age, aOR (95% CI)': fmt(np.exp(m_.params[age_key]), ci_.loc[age_key, 0], ci_.loc[age_key, 1]) + (' per 10 y' if age_key == 'age10' else ' (≥75 y)'),
                 'LAVi per 10 mL/m², aOR (95% CI)': fmt(np.exp(m_.params[lavi_key]), ci_.loc[lavi_key, 0], ci_.loc[lavi_key, 1]),
                 'RCA culprit, aOR (95% CI)': fmt(np.exp(m_.params['culprit_rca']), ci_.loc['culprit_rca', 0], ci_.loc['culprit_rca', 1]), 'P (RCA)': fp(m_.pvalues['culprit_rca']),
                 'STEMI, aOR (95% CI)': fmt(np.exp(m_.params['stemi']), ci_.loc['stemi', 0], ci_.loc['stemi', 1])})
sens_row('Primary: age continuous; 3 extreme LAVi values set to missing', cols)
sens_row('Age dichotomized at 75 y', ['age75'] + BASE, age_key='age75')
sens_row('Extreme LAVi values retained (age continuous)', ['age10'] + [c if c != 'lavi10' else 'lavi10_raw' for c in BASE], lavi_key='lavi10_raw')
sens_row('Without mitral regurgitation (12 variables)', ['age10'] + [c for c in BASE if c != 'mr_modsev'])
s6 = pd.DataFrame(sens)
s6.loc[len(s6)] = {'Analysis': 'Internal validation (primary model)', 'n': f"{meta['n']:,}", 'Age, aOR (95% CI)': f"C statistic {meta['C']}; optimism-corrected {meta['C_corrected']}", 'LAVi per 10 mL/m², aOR (95% CI)': f"bootstrap calibration slope {meta['slope']}", 'RCA culprit, aOR (95% CI)': f"Hosmer–Lemeshow P = {meta['HL_p']}", 'P (RCA)': '', 'STEMI, aOR (95% CI)': ''}
print(s6.to_string())

# ---------- Figure 3: RCS for LAVi (4 knots), adjusted for other 12 variables, reference 30 mL/m2 ----------
def rcs_basis(v, knots):
    k = np.asarray(knots); K = len(k); out = [v]
    for j in range(K - 2):
        t = lambda z: np.maximum(z, 0) ** 3
        out.append((t(v - k[j]) - t(v - k[K - 2]) * (k[K - 1] - k[j]) / (k[K - 1] - k[K - 2]) + t(v - k[K - 1]) * (k[K - 2] - k[j]) / (k[K - 1] - k[K - 2])) / (k[K - 1] - k[0]) ** 2)
    return np.column_stack(out)
dd3 = x[['lavi', 'age10'] + [c for c in BASE if c != 'lavi10'] + ['taf']].dropna()
knots = np.percentile(dd3.lavi, [5, 35, 65, 95]); Bs = rcs_basis(dd3.lavi.values, knots)
others = ['age10'] + [c for c in BASE if c != 'lavi10']
X3 = np.column_stack([np.ones(len(dd3)), Bs, dd3[others].values]); m3 = sm.Logit(dd3.taf.values, X3).fit(disp=0)
grid = np.linspace(np.percentile(dd3.lavi, 1), np.percentile(dd3.lavi, 99), 200); Bg = rcs_basis(grid, knots); Bref = rcs_basis(np.array([30.0]), knots)
nb = Bs.shape[1]; beta = m3.params[1:1 + nb]; V = m3.cov_params()[1:1 + nb, 1:1 + nb]
D = Bg - Bref; lor = D @ beta; se = np.sqrt(np.einsum('ij,jk,ik->i', D, V, D))
# non-linearity test: joint Wald on nonlinear terms
wald = m3.wald_test(np.eye(len(m3.params))[2:1 + nb], scalar=True); p_nl = float(wald.pvalue)
or30 = lambda v: float(np.exp((rcs_basis(np.array([v]), knots) - Bref) @ beta)[0])
print('RCS: n', len(dd3), 'knots', knots.round(1), 'P non-linearity', round(p_nl, 3), 'OR at 40:', round(or30(40), 2), 'at 50:', round(or30(50), 2))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(5.2, 3.8))
ax.fill_between(grid, np.exp(lor - 1.96 * se), np.exp(lor + 1.96 * se), color='#E69F00', alpha=0.18, lw=0)
ax.plot(grid, np.exp(lor), color='#E69F00', lw=2); ax.axhline(1, color='#888', lw=0.8, ls='--'); ax.axvline(30, color='#bbb', lw=0.8, ls=':')
ax.set_yscale('log'); ax.set_yticks([0.5, 1, 2, 4, 8]); ax.set_yticklabels(['0.5', '1', '2', '4', '8']); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel('Left atrial volume index (mL/m²)'); ax.set_ylabel('Adjusted odds ratio for transient AF\n(reference 30 mL/m²)')
ax.text(0.03, 0.95, f'$\\mathit{{P}}$ for non-linearity = {p_nl:.3f}' if p_nl >= 0.001 else '$\\mathit{{P}}$ for non-linearity < 0.001', transform=ax.transAxes, va='top', fontsize=8)
ax.set_ylim(0.3, 10)
ax2 = ax.twinx(); ax2.hist(dd3.lavi, bins=np.arange(10, 76, 2.5), color='#1F4E78', alpha=0.18, lw=0); ax2.set_ylim(0, dd3.shape[0] * 0.8); ax.set_xlim(10, 75); ax2.set_yticks([]); ax2.spines['right'].set_visible(False); ax2.spines['top'].set_visible(False)
ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
for k_ in knots: ax.plot(k_, 0.3, marker='|', color='#555', ms=8, clip_on=False, zorder=5)
ax.grid(axis='y', color='#eee', lw=0.6)
fig.savefig('out/Figure3_RCS_LAVi.tif', dpi=600, bbox_inches='tight', pil_kwargs={'compression': 'tiff_lzw'}); fig.savefig('out/Figure3_RCS_LAVi.png', dpi=150, bbox_inches='tight')
pd.to_pickle({'t4': t4, 'meta': meta, 's6': s6, 'rcs': {'n': len(dd3), 'knots': knots, 'p_nl': p_nl, 'or40': or30(40), 'or50': or30(50)}}, 'out/table4.pkl')
print('saved')

"""R1 figures: IPTW KM (binary), crude KM, heterogeneity forest, SMD love plot. 300 dpi LZW TIFF + PNG preview."""
import pandas as pd, numpy as np, warnings
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from lifelines import KaplanMeierFitter, CoxPHFitter
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
import statsmodels.api as sm
warnings.filterwarnings('ignore')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8})
C_SR, C_TAF = '#1F4E78', '#E69F00'
SAVE = dict(dpi=300, bbox_inches='tight', pil_kwargs={'compression': 'tiff_lzw'})

a = pd.read_pickle('data/analysis.pkl'); a = a[a.group.isin([1, 2]) & a.fu_dur.notna() & (a.fu_dur > 0)].reset_index(drop=True)
COV11 = ['age', 'female', 'stemi', 'killip3', 'htn', 'dm', 'ckd', 'lvef', 'lavi', 'hb', 'culprit_lm_lad']
# imputation 0 (same seed as analysis) -> PS -> ATE weights, within-group 99% cap
IMP_VARS = sorted(set(COV11 + ['shock_ih', 'aki', 'barc3', 'transfusion', 'final_timi3', 'syntax', 'prior_stroke', 'ih_stroke', 'DC_Aspirin', 'DC_P2Y12i', 'dc_oac', 'killip4', 'sbp90', 'n_ecg_index', 'los', 'lavi_raw', 'crp']))
X = a[IMP_VARS + ['taf', 'death', 'mace', 'stroke', 'year']].astype(float)
Xi = pd.DataFrame(IterativeImputer(estimator=BayesianRidge(), sample_posterior=True, max_iter=10, random_state=100).fit_transform(X), columns=X.columns, index=X.index)
for b in ['female', 'stemi', 'killip3', 'htn', 'dm', 'ckd', 'culprit_lm_lad']: Xi[b] = (Xi[b] > 0.5).astype(int)
Xi['lvef'] = Xi['lvef'].clip(10, 85); Xi['lavi'] = Xi['lavi'].clip(8, 100)
d = a.copy()
for c in COV11: d[c] = Xi[c]
Xd = sm.add_constant(d[COV11].astype(float)); ps = sm.Logit(d.taf, Xd).fit(disp=0).predict(Xd).values; p = d.taf.mean()
w = np.where(d.taf == 1, p / ps, (1 - p) / (1 - ps)).astype(float)
for g in [0, 1]:
    m = (d.taf == g).values; w[m] = np.minimum(w[m], np.quantile(w[m], 0.99))
d['w'] = w

PANELS = [('mace', 't_mace', 'A  MACE'), ('death', 't_death', 'B  All-cause death'), ('stroke', 't_stroke', 'C  Any stroke'), ('af_post', 't_afpost', 'D  Post-discharge AF')]
YMAX = {'mace': 40, 'death': 30, 'stroke': 8, 'af_post': 25}
TMAX = 5  # years

def km_figure(weighted, fname, title_note):
    fig = plt.figure(figsize=(8.0, 7.4))
    outer = GridSpec(2, 2, figure=fig, hspace=0.22, wspace=0.55)
    for i, (ev, dur, label) in enumerate(PANELS):
        inner = outer[i].subgridspec(2, 1, height_ratios=[4, 1.05], hspace=0.22)
        ax = fig.add_subplot(inner[0]); axr = fig.add_subplot(inner[1]); axr.axis('off')
        dd = d[d[dur] > 0].copy(); dd['t'] = dd[dur] / 365.25
        for g, col, name in [(0, C_SR, 'Sinus rhythm'), (1, C_TAF, 'Transient AF')]:
            s = dd[dd.taf == g]
            kmf = KaplanMeierFitter().fit(s.t, s[ev], weights=s.w if weighted else None, label=name)
            sf = kmf.survival_function_; sf = sf[sf.index <= TMAX]
            ax.step(sf.index, (1 - sf.iloc[:, 0]) * 100, where='post', color=col, lw=1.8, label=name)
            if True:
                ci = kmf.confidence_interval_; ci = ci[ci.index <= TMAX]
                ax.fill_between(ci.index, (1 - ci.iloc[:, 1]) * 100, (1 - ci.iloc[:, 0]) * 100, step='post', color=col, alpha=0.12, lw=0)
        # HR annotation
        # pooled estimates from Table 3 (R1_Analysis Table3_Primary), so figure and table agree exactly
        t3 = pd.read_excel('out/R1_Analysis_AF_AMI.xlsx', sheet_name='Table3_Primary').set_index('Outcome')
        key = {'mace': 'MACE', 'death': 'All-cause death', 'stroke': 'Any stroke', 'af_post': 'Post-discharge AF'}[ev]
        col_ = 'IPTW HR (95% CI)' if weighted else 'Unadjusted HR (95% CI)'
        hr_s = str(t3.loc[key, col_]).replace('-', '–')
        txt = f"{'IPTW ' if weighted else 'Unadjusted '}HR {hr_s.replace(' (', ' (95% CI ')}"
        ax.text(0.03, 0.95, txt, transform=ax.transAxes, va='top', fontsize=8)
        ax.set_xlim(0, TMAX); ax.set_ylim(0, YMAX[ev]); ax.set_xticks(range(0, TMAX + 1, 1))
        ax.set_ylabel('Cumulative incidence (%)'); ax.set_xlabel('Years after discharge', labelpad=2)
        ax.set_title(label, loc='left', fontsize=10, fontweight='bold'); ax.grid(axis='y', color='#e6e6e6', lw=0.6)
        if i == 0: ax.legend(loc='lower right', frameon=False, fontsize=8)
        # number at risk (unweighted counts)
        ts = np.arange(0, TMAX + 1, 1); axr.set_xlim(0, TMAX); axr.set_ylim(0, 2.6)
        axr.text(-0.32, 2.4, 'No. at risk', transform=axr.get_yaxis_transform(), fontsize=7.5, ha='left', va='center', clip_on=False, color='#444')
        for j, (g, col, name) in enumerate([(0, C_SR, 'SR'), (1, C_TAF, 'Transient AF')]):
            s = dd[dd.taf == g]
            axr.text(-0.09, 1.5 - j * 0.9, name, transform=axr.get_yaxis_transform(), fontsize=7.5, ha='right', va='center', color=col, clip_on=False)
            for t in ts:
                n = int(((s.t >= t)).sum()); axr.text(t, 1.5 - j * 0.9, f'{n:,}', fontsize=7.5, ha='center', va='center', color='#222')
    pass  # footnote removed (information is in the figure legend)
    fig.savefig(f'out/{fname}.tif', **SAVE); fig.savefig(f'out/{fname}.png', dpi=150, bbox_inches='tight'); plt.close(fig)
    print('saved', fname)

km_figure(True, 'Figure2_IPTW_KM_TransientAF_vs_SR', 'Inverse probability of treatment-weighted Kaplan–Meier estimates with 95% confidence bands (binary propensity score, first imputed dataset). Hazard ratios are pooled over 10 imputed datasets (Table 3). Numbers at risk are unweighted.')
km_figure(False, 'FigureS_Crude_KM_TransientAF_vs_SR', 'Unadjusted Kaplan–Meier estimates with 95% confidence bands; hazard ratios as in Table 3.')

import sys; sys.exit(0)
# ---------------- Heterogeneity forest ----------------
het = pd.read_pickle('out/het.pkl')
order = ['Propensity score stratum', 'Age', 'Sex', 'Presentation', 'Killip class', 'LVEF', 'Chronic kidney disease', 'Diabetes', 'Calendar era']
rows = []
for sg in order:
    sub = het[het.Subgroup == sg]
    rows.append({'type': 'head', 'label': sg, 'pint': sub['P interaction'].iloc[0]})
    for _, r in sub.iterrows(): rows.append({'type': 'row', 'label': '   ' + r.Level.replace('>=', '≥'), 'hr': r._hr, 'lo': r._lo, 'hi': r._hi, 'n': r['Transient AF n (events)'], 'nsr': r['SR n (events)'], 'txt': r['Adjusted HR (95% CI)']})
rows.append({'type': 'blank'})
fig, ax = plt.subplots(figsize=(8.6, 0.27 * len(rows) + 1.2))
y = np.arange(len(rows))[::-1]
for yi, r in zip(y, rows):
    if r['type'] == 'head':
        ax.text(-0.01, yi, r['label'], transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=8.5, fontweight='bold')
        ax.text(1.02, yi, f"P interaction = {r['pint']:.3f}" if r['pint'] >= 0.001 else 'P interaction < 0.001', transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=7.5, color='#333')
    elif r['type'] == 'row':
        col = C_SR
        ax.plot([r['lo'], r['hi']], [yi, yi], color=col, lw=1.4, solid_capstyle='round')
        ax.plot(r['hr'], yi, 's', color=col, ms=6, mec='white', mew=0.8)
        ax.text(-0.01, yi, r['label'], transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=8)
        ax.text(1.02, yi, f"{r['txt']}", transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=7.5, family='DejaVu Sans Mono')
        ax.text(1.36, yi, f"{r['n']} / {r['nsr']}", transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=7.5, color='#333')
ax.axvline(1, color='#888', lw=0.8, ls='--'); ax.set_xscale('log'); ax.set_xlim(0.25, 6)
ax.set_xticks([0.25, 0.5, 1, 2, 4]); ax.set_xticklabels(['0.25', '0.5', '1', '2', '4']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.tick_params(axis='x', which='minor', length=0)
ax.set_yticks([]); ax.set_ylim(-0.6, len(rows) - 0.4); ax.spines['left'].set_visible(False)
ax.set_xlabel('Adjusted hazard ratio for MACE, transient AF vs sinus rhythm (log scale)', fontsize=8.5, labelpad=4)
ax.text(1.02, len(rows) + 0.1, 'Adjusted HR (95% CI)', transform=ax.get_yaxis_transform(), ha='left', va='bottom', fontsize=8, fontweight='bold')
ax.text(1.36, len(rows) + 0.1, 'Transient AF n (events) / SR n (events)', transform=ax.get_yaxis_transform(), ha='left', va='bottom', fontsize=8, fontweight='bold')
ax.text(0.95, -2.6, 'Lower hazard with transient AF  ←', fontsize=7.5, color='#555', va='top', ha='right', clip_on=False); ax.text(1.05, -2.6, '→  Higher hazard with transient AF', fontsize=7.5, color='#555', va='top', ha='left', clip_on=False)
fig.savefig('out/Figure_Heterogeneity_Forest_MACE.tif', **SAVE); fig.savefig('out/Figure_Heterogeneity_Forest_MACE.png', dpi=150, bbox_inches='tight'); plt.close(fig)
print('saved forest')

# ---------------- SMD love plot ----------------
bal = pd.read_excel('out/R1_Analysis_AF_AMI.xlsx', sheet_name='Balance_SMD', index_col=0)
names = {'age': 'Age', 'female': 'Female sex', 'stemi': 'STEMI', 'killip3': 'Killip class ≥III', 'htn': 'Hypertension', 'dm': 'Diabetes', 'ckd': 'Chronic kidney disease', 'lvef': 'LVEF', 'lavi': 'LAVi', 'hb': 'Haemoglobin', 'culprit_lm_lad': 'LM/LAD culprit'}
bal = bal.sort_values('Unweighted'); fig, ax = plt.subplots(figsize=(5.2, 3.8))
yy = np.arange(len(bal))
ax.plot(bal['Unweighted'], yy, 'o', color='#999', ms=6, label='Unweighted', mec='white')
ax.plot(bal['IPTW'], yy, 'o', color=C_TAF, ms=6, label='IPTW', mec='white')
for yi, (u, v) in enumerate(zip(bal['Unweighted'], bal['IPTW'])): ax.plot([u, v], [yi, yi], color='#ddd', lw=1, zorder=0)
ax.axvline(0.1, color='#888', ls='--', lw=0.8); ax.set_yticks(yy); ax.set_yticklabels([names[i] for i in bal.index]); ax.set_xlabel('Absolute standardized mean difference')
ax.set_xlim(0, 0.6); ax.legend(frameon=False, loc='lower right', fontsize=8); ax.grid(axis='x', color='#eee', lw=0.6)
fig.savefig('out/FigureS1_SMD_binary.tif', **SAVE); fig.savefig('out/FigureS1_SMD_binary.png', dpi=150, bbox_inches='tight'); plt.close(fig)
print('saved love plot')

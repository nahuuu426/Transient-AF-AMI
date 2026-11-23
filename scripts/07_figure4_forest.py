"""Figure 4 (R1): effect heterogeneity forest plot, table-style layout (incl. propensity-score strata).
Columns: Subgroup | Transient AF n (events) | SR n (events) | forest | Adjusted HR (95% CI) | P for interaction
"""
import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8})
C = '#1F4E78'
SAVE = dict(dpi=300, bbox_inches='tight', pil_kwargs={'compression': 'tiff_lzw'})

het = pd.read_excel('out/R1_Analysis_AF_AMI.xlsx', sheet_name='Heterogeneity_MACE')
order = ['Propensity score stratum', 'Age', 'Sex', 'Presentation', 'Killip class', 'LVEF', 'Chronic kidney disease', 'Diabetes', 'Calendar era']
nice = {'Presentation': 'Presentation', 'Calendar era': 'Calendar era', 'Chronic kidney disease': 'Chronic kidney disease'}
import re
def fmt(v):
    v=str(v); return re.sub(r'^(\d+)', lambda m: f'{int(m.group(1)):,}', v)
rows = []
for sg in order:
    sub = het[het.Subgroup == sg]
    rows.append({'type': 'head', 'label': 'Predicted risk of transient AF (propensity score)' if sg == 'Propensity score stratum' else sg, 'pint': float(sub['P interaction'].iloc[0])})
    for _, r in sub.iterrows():
        lo, hi = [float(v) for v in r['Adjusted HR (95% CI)'].split('(')[1].rstrip(')').split('-')]
        hr = float(r['Adjusted HR (95% CI)'].split(' ')[0])
        lvl = str(r.Level).replace('>=', '≥').replace('-', '–')
        lvl = {'<50th percentile (lowest risk)': 'Lowest 50%', '50th–80th': '50–80%', '80th–95th': '80–95%', '≥95th percentile (highest risk)': 'Highest 5%'}.get(lvl, lvl)
        rows.append({'type': 'row', 'label': lvl, 'hr': hr, 'lo': lo, 'hi': hi,
                     'n': fmt(r['Transient AF n (events)']), 'nsr': fmt(r['SR n (events)']),
                     'txt': r['Adjusted HR (95% CI)'].replace('-', '–')})

n = len(rows)
fig = plt.figure(figsize=(9.2, 0.26 * n + 1.5))
# axes for forest occupies the middle; text columns placed in figure coordinates
ax = fig.add_axes([0.49, 0.11, 0.22, 0.80])
y = np.arange(n)[::-1]
ax.set_ylim(-0.6, n - 0.4)
# column x positions (figure fraction)
X_SUB, X_NTAF, X_NSR, X_HR, X_PINT = 0.02, 0.305, 0.405, 0.725, 0.90
fs = 8.2
def fy(yi):  # data y -> figure fraction
    return ax.transData.transform((1, yi))[1] / fig.bbox.height
for yi, r in zip(y, rows):
    yy = fy(yi)
    if r['type'] == 'head':
        fig.text(X_SUB, yy, r['label'], ha='left', va='center', fontsize=fs, fontweight='bold')
        pt = f"{r['pint']:.3f}" if r['pint'] >= 0.001 else '<0.001'
        fig.text(X_PINT, yy, pt, ha='center', va='center', fontsize=fs)
    else:
        fig.text(X_SUB + 0.02, yy, r['label'], ha='left', va='center', fontsize=fs)
        fig.text(X_NTAF, yy, r['n'], ha='center', va='center', fontsize=fs)
        fig.text(X_NSR, yy, r['nsr'], ha='center', va='center', fontsize=fs)
        fig.text(X_HR, yy, r['txt'], ha='left', va='center', fontsize=fs)
        ax.plot([r['lo'], r['hi']], [yi, yi], color=C, lw=1.4, solid_capstyle='round')
        ax.plot(r['hr'], yi, 's', color=C, ms=5.5, mec='white', mew=0.8)
# headers
yh = fy(n - 0.4) + 0.012
hdr = dict(ha='center', va='bottom', fontsize=fs, fontweight='bold')
fig.text(X_SUB, yh, 'Subgroup', ha='left', va='bottom', fontsize=fs, fontweight='bold')
fig.text(X_NTAF, yh, 'Transient AF\nn (events)', **hdr)
fig.text(X_NSR, yh, 'Sinus rhythm\nn (events)', **hdr)
fig.text(X_HR, yh, 'Adjusted HR\n(95% CI)', ha='left', va='bottom', fontsize=fs, fontweight='bold')
fig.text(X_PINT, yh, 'P for\ninteraction', **hdr)
# rule under header
fig.add_artist(plt.Line2D([0.02, 0.97], [yh - 0.004, yh - 0.004], color='#333', lw=0.8, transform=fig.transFigure))
# forest axis
ax.axvline(1, color='#888', lw=0.8, ls='--'); ax.set_xscale('log'); ax.set_xlim(0.3, 4.5)
ax.set_xticks([0.5, 1, 2, 4]); ax.set_xticklabels(['0.5', '1', '2', '4'])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.tick_params(axis='x', which='minor', length=0)
ax.set_yticks([]); ax.spines['left'].set_visible(False)
ax.set_xlabel('Adjusted HR for MACE (log scale)\n← lower risk with transient AF   higher risk with transient AF →', fontsize=7.6, labelpad=3)
fig.savefig('out/Figure4_Heterogeneity_Forest_MACE.tif', **SAVE)
fig.savefig('out/Figure4_Heterogeneity_Forest_MACE.png', dpi=150, bbox_inches='tight')
print('saved')

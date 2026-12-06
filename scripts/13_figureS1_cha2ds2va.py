"""Step 13 — CHA2DS2-VA score (Table 1) and Supplementary Figure S1 (score distribution by rhythm group).

CHA2DS2-VA (2024 ESC guideline; no sex criterion): chronic heart failure 1, hypertension 1, age >=75 years 2,
diabetes 1, prior stroke 2, vascular disease 1 (all patients, on the basis of the index AMI), age 65-74 years 1.
Hypertension, diabetes, prior stroke and chronic heart failure are taken from the registry history fields.
Input: data/dataset_full.pkl, data/analysis.pkl. Output: out/cha_scores.pkl, out/FigureS1_CHA2DS2VA.tif"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
a = pd.read_pickle('data/analysis.pkl').set_index('MRN')
d = pd.read_pickle('data/dataset_full.pkl').drop_duplicates('MRN').set_index('MRN').loc[a.index].replace(9999, np.nan)
chf = ((d.PH_CHF == 1) | d.HF_status.isin(['Compensated Ch HF', 'Decompensated Ch HF'])).astype(int)
va = chf + (d.PH_HTN == 1).astype(int) + 2 * (a.age >= 75) + (d.PH_DM == 1).astype(int) + 2 * (d.PH_CVA == 1).astype(int) + 1 + ((a.age >= 65) & (a.age < 75)).astype(int)
o = pd.DataFrame({'va': va, 'gname': a.gname}); o.to_pickle('out/cha_scores.pkl')
for g in ['SR', 'Transient AF', 'AF at discharge']:
    v = o.loc[o.gname == g, 'va']; print(f'{g:16s} n={len(v):,}  median {v.median():.1f} (IQR {v.quantile(.25):.1f}-{v.quantile(.75):.1f})  score>=2: {(v >= 2).sum():,} ({100 * (v >= 2).mean():.1f}%)')
grp = [('Sinus rhythm', 'SR', '#1F4E79'), ('Transient AF', 'Transient AF', '#E0A000'), ('AF at discharge', 'AF at discharge', '#C00000')]
scores = np.arange(1, 9)
fig, axes = plt.subplots(3, 1, figsize=(6.4, 5.8), sharex=True)
for ax, (lab, g, col) in zip(axes, grp):
    v = o.loc[o.gname == g, 'va']; n = len(v)
    pct = np.array([100 * (v == s).mean() for s in scores])
    ax.bar(scores, pct, width=0.78, color=col)
    med = v.median(); q1, q3 = v.quantile(.25), v.quantile(.75)
    ax.plot([med, med], [0, 43], ls='--', lw=1.1, color='black'); ax.plot([med], [43], marker='v', ms=6, color='black', clip_on=False)
    for x in (1.5,): ax.axvline(x, color='#999', ls=':', lw=0.9)
    ax.set_ylim(0, 45); ax.set_yticks([0, 20, 40]); ax.set_xlim(0.4, 8.6)
    q3s = f'{q3:g}'
    fig.text(0.02, 0.5, f'{lab}\n(n={n:,})\nMedian {med:g} (IQR, {q1:g}–{q3s})\nScore ≥2: {100*(v>=2).mean():.1f}%', ha='left', va='center', color=col, fontweight='bold', fontsize=9, transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, ax.transAxes))

axes[0].text(1, 47, 'Score 1', ha='center', va='bottom', color='#555', fontsize=8.5)
axes[0].text(5, 47, 'Score ≥2 (OAC recommended)', ha='center', va='bottom', color='#555', fontsize=8.5)
axes[-1].set_xticks(scores); axes[-1].set_xlabel('CHA$_2$DS$_2$-VA score')
fig.text(0.335, 0.5, 'Patients, %', rotation=90, va='center', ha='center')
fig.subplots_adjust(left=0.40, right=0.98, top=0.90, bottom=0.10, hspace=0.25)
SAVE = dict(dpi=600, pil_kwargs={'compression': 'tiff_lzw'}, bbox_inches='tight')
fig.savefig('out/FigureS1_CHA2DS2VA.tif', **SAVE); fig.savefig('out/FigureS1_CHA2DS2VA.png', dpi=130, bbox_inches='tight')

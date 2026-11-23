"""Step 2 — per-patient ECG-derived variables from the MUSE archive export.

Cohort (MRN, group, admission/PCI/discharge dates) is taken from the registry master (Inclusion == 1).
The 'Datetime' column of the archive export is unreliable in ~10% of rows (AcquisitionTime parsed as a date);
the acquisition time (dt_fix) is reconstructed in 00_prepare_inputs.py from AcquisitionDate + the HHMMSS
stamp in the XML file name. Optional data/ecg_readjudication.csv (FileName, AF, AFL) applies manual
re-adjudications of individual ECGs made during chart review (not distributed)."""
import pandas as pd, numpy as np, os, sys
DT = 'dt_fix'
e = pd.read_pickle('raw/ecg_fixed.pkl')
if os.path.exists('data/ecg_readjudication.csv'):
    adj = pd.read_csv('data/ecg_readjudication.csv')
    for r in adj.itertuples(index=False): e.loc[e.FileName == r.FileName, ['AF', 'AFL']] = [r.AF, r.AFL]
e = e.dropna(subset=[DT]); e = e[(e[DT].dt.year >= 2000) & (e[DT].dt.year <= 2026)].copy()
vr = pd.read_excel(sys.argv[1], usecols=['FileName', 'VentricularRate', 'SR'])   # the ECG archive export (for rate / SR flags)
e = e.merge(vr, on='FileName', how='left')
d = pd.read_pickle('data/dataset_full.pkl')
a = d[d.Inclusion == 1][['MRN', 'Group', 'ADM_date', 'PCI_date', 'DC_Date']].copy()
a['Group'] = a.Group.astype(int); a['G'] = a.Group.map({1: 'SR', 2: 'TransientAF', 3: 'AF at DC'})
for c in ['ADM_date', 'PCI_date', 'DC_Date']: a[c] = pd.to_datetime(a[c], errors='coerce')
a['LOS'] = (a.DC_Date - a.ADM_date).dt.days
e = e[e.PatientID.isin(a.MRN)]
rows = []
for r in a.itertuples(index=False):
    s = e[e.PatientID == r.MRN].sort_values(DT)
    adm, dc, pci = r.ADM_date, r.DC_Date, r.PCI_date
    pre = s[(s[DT] >= adm - pd.Timedelta(days=7)) & (s[DT] < adm)]
    start = min(adm, pre[DT].min()) if len(pre) else adm
    w = s[(s[DT] >= start) & (s[DT] < dc + pd.Timedelta(days=1))]
    af = w[w.AF.fillna(0) == 1]; afl = w[w.AFL.fillna(0) == 1]
    d = dict(MRN=r.MRN, Group=r.Group, G=r.G, ADM_date=adm, PCI_date=pci, DC_Date=dc, LOS=r.LOS,
             n_ecg_index=len(w), n_af_ecg=len(af), n_afl_ecg=len(afl),
             first_ecg_dt=w[DT].min() if len(w) else pd.NaT,
             first_af_dt=af[DT].min() if len(af) else pd.NaT, last_af_dt=af[DT].max() if len(af) else pd.NaT,
             first_sr_after_af_dt=pd.NaT, max_vent_rate_af=af.VentricularRate.max() if len(af) else np.nan,
             index_start=start)
    d['LOS_from_first_ecg'] = (dc - start).days
    if len(af):
        fa = d['first_af_dt']
        sr_after = w[(w[DT] > d['last_af_dt']) & (w.SR.fillna(0) == 1)]
        d['first_sr_after_af_dt'] = sr_after[DT].min() if len(sr_after) else pd.NaT
        d['af_onset_h_from_index'] = round((fa - start).total_seconds() / 3600, 1)
        d['af_onset_d_from_pci'] = (fa.normalize() - pci.normalize()).days if pd.notna(pci) else np.nan
        d['af_onset_timing'] = (np.nan if pd.isna(pci) else 'before PCI day' if d['af_onset_d_from_pci'] < 0 else 'PCI day' if d['af_onset_d_from_pci'] == 0 else 'after PCI day')
        d['af_span_h'] = round((d['last_af_dt'] - fa).total_seconds() / 3600, 1)
        d['af_to_first_sr_h'] = round((d['first_sr_after_af_dt'] - fa).total_seconds() / 3600, 1) if pd.notna(d['first_sr_after_af_dt']) else np.nan
    else:
        for k in ['af_onset_h_from_index', 'af_onset_d_from_pci', 'af_onset_timing', 'af_span_h', 'af_to_first_sr_h']: d[k] = np.nan
    d['ecg_per_day'] = round(len(w) / max(d['LOS_from_first_ecg'], 1), 2)
    prior = s[(s[DT] < adm - pd.Timedelta(days=7)) & (s.AF.fillna(0) == 1)]
    d['n_prior_af_ecg'] = len(prior); d['last_prior_af_dt'] = prior[DT].max() if len(prior) else pd.NaT
    rows.append(d)
pp = pd.DataFrame(rows)
pp.to_pickle('data/ecg_derived_per_patient.pkl')
print(DT, pp.shape)

"""Step 0 — prepare analysis inputs from the source files (not distributed; see README).

Usage:
  python scripts/00_prepare_inputs.py <master.xlsx> <ecg_export.xlsx> <pharmacy.xlsx>
         [--prior-af-review <xlsx>] [--dc-med-review <xlsx>] [--ecg-readjudication <csv>]


  data/DataSet_<version>.xlsx            registry master file (sheet 'DataSet')      -> data/dataset_full.pkl
  raw/ECG_summary_<version>.xlsx         MUSE ECG archive export, one row per ECG     -> raw/ecg_fixed.pkl
  raw/Antithrombotics_<version>.xlsx     pharmacy prescription records                -> raw2/anti_cat2.pkl

Optional chart-review files (each is used by later steps only if supplied here):
  --prior-af-review     ECG review of patients with an AF-labelled ECG before the index admission; the last column is
                        1 when prior AF was confirmed by both readers -> data/prior_af_confirmed.pkl (excluded in step 2)
  --dc-med-review       chart review of discharge medication for patients with transient AF and no registry
                        medication record; column 'OAC at discharge ...' starting with Y/N -> data/dc_med_review.pkl
  --ecg-readjudication  CSV (FileName, AF, AFL) with manual re-adjudications of individual ECGs
                        -> data/ecg_readjudication.csv (applied in step 1)

The ECG export's 'Datetime' column is unreliable in ~10% of rows (AcquisitionTime parsed as a date by the
exporting software); the acquisition time is therefore reconstructed as AcquisitionDate + the HHMMSS stamp
embedded in the XML file name (<PatientID>_<date>_<HHMMSS>.xml).
"""
import sys, re, pandas as pd, numpy as np
import argparse, shutil
ap = argparse.ArgumentParser(); ap.add_argument('master'); ap.add_argument('ecg'); ap.add_argument('rx')
ap.add_argument('--prior-af-review'); ap.add_argument('--dc-med-review'); ap.add_argument('--ecg-readjudication')
A = ap.parse_args(); MASTER, ECG, RX = A.master, A.ecg, A.rx

# ---- registry master
d = pd.read_excel(MASTER, sheet_name='DataSet')
d.to_pickle('data/dataset_full.pkl'); print('dataset_full', d.shape)

# ---- ECG archive
e = pd.read_excel(ECG, usecols=['FileName', 'AMI patients', 'PatientID', 'AcquisitionDate', 'AcquisitionTime', 'Datetime', 'AF', 'AFL'])
e['dt_old'] = pd.to_datetime(e.Datetime, errors='coerce')
# Date: AcquisitionDate (reliable; checked against admission windows). Time: HHMMSS stamp of the XML file name
# (the file-name DATE is NOT used: in ~9% of files the exporter wrote it with day and month transposed).
hms = e.FileName.str.extract(r'_\d{8}_(\d{6})\.xml$')[0]
e['dt_fix'] = pd.to_datetime(pd.to_datetime(e.AcquisitionDate).dt.strftime('%Y-%m-%d') + ' ' + hms.str.replace(r'(\d\d)(\d\d)(\d\d)', r'\1:\2:\3', regex=True), errors='coerce')
e['dt_fix'] = e.dt_fix.fillna(e.dt_old)
e.to_pickle('raw/ecg_fixed.pkl'); print('ecg_fixed', e.shape, 'datetime corrected in', int((e.dt_fix != e.dt_old).sum()))

# ---- pharmacy records: classify each prescription line
x = pd.read_excel(RX, dtype={'pt_no': str})
desc = x.prcp_desc.str.lower()
OAC = r'lixiana|edoxaban|eliquis|apixaban|xarelto|rivaroxaban|rivoxaban|riroxban|pradaxa|dabigatran|warfarin|coumadin|kufarin'
P2Y12 = r'platless|plavix|brilinta|ticagrelor|effient|prasugrel|plavitor|pregrel|clopina|closone|clogrel|clopidogrel|pidogul|trombix|tagrel'
ASA = r'aspirin|astrix|superpirin'
x['cat'] = np.select([desc.str.contains('clopirin'), desc.str.contains(OAC), desc.str.contains(P2Y12), desc.str.contains(ASA)],
                     ['ASA+P2Y12', 'OAC', 'P2Y12', 'ASA'], default=None)
x = x[x.cat.notna()].copy()
x['date'] = pd.to_datetime(x.med_ymd.astype(str), format='%Y%m%d', errors='coerce')
x['stat'] = x.prcp_detail.str.contains(r'\[stat\]', case=False, na=False)   # single administration order
x['days'] = x.prcp_detail.str.extract(r'x\s*(\d+)\s*days?', flags=re.I)[0].astype(float)  # days supplied
x.to_pickle('raw2/anti_cat2.pkl'); print('anti_cat2', x.shape, x.cat.value_counts().to_dict())

# ---- optional chart-review files
if A.prior_af_review:
    r = pd.read_excel(A.prior_af_review, sheet_name=0); flag = r.columns[-1]
    r.loc[r[flag] == 1, ['MRN']].to_pickle('data/prior_af_confirmed.pkl'); print('prior AF confirmed on ECG review:', int((r[flag] == 1).sum()), 'of', len(r))
if A.dc_med_review:
    r = pd.read_excel(A.dc_med_review, sheet_name=0); col = [c for c in r.columns if str(c).startswith('OAC at discharge')][0]
    pd.DataFrame({'MRN': r.MRN, 'oac': r[col].astype(str).str.strip().str.upper().str.startswith('Y').astype(int)}).to_pickle('data/dc_med_review.pkl')
    print('discharge-medication chart review:', len(r), 'patients, OAC in', int(r[col].astype(str).str.strip().str.upper().str.startswith('Y').sum()))
if A.ecg_readjudication:
    shutil.copy(A.ecg_readjudication, 'data/ecg_readjudication.csv'); print('ECG re-adjudications:', len(pd.read_csv(A.ecg_readjudication)))

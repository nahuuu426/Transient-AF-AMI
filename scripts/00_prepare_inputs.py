"""Step 0 — prepare analysis inputs from the three source files (not distributed; see README).

  data/DataSet_<version>.xlsx            registry master file (sheet 'DataSet')      -> data/dataset_full.pkl
  raw/ECG_summary_<version>.xlsx         MUSE ECG archive export, one row per ECG     -> raw/ecg_fixed.pkl
  raw/Antithrombotics_<version>.xlsx     pharmacy prescription records                -> raw2/anti_cat2.pkl

The ECG export's 'Datetime' column is unreliable in ~10% of rows (AcquisitionTime parsed as a date by the
exporting software); the acquisition time is therefore reconstructed as AcquisitionDate + the HHMMSS stamp
embedded in the XML file name (<PatientID>_<date>_<HHMMSS>.xml).
"""
import sys, re, pandas as pd, numpy as np
MASTER, ECG, RX = sys.argv[1:4]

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

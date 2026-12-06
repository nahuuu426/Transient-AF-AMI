"""Step 8 — duration of triple therapy after discharge, reconstructed from pharmacy records (pharmacy export prepared by 00_prepare_inputs.py).
Coverage per component (aspirin, P2Y12 inhibitor, OAC): prescriptions chained from the discharge prescription using days supplied
(inpatient daily orders count as 1 day); a gap of >30 days ends coverage. Triple therapy ends when the first component lapses."""
import pandas as pd, numpy as np, re
x=pd.read_pickle('raw2/anti_cat2.pkl'); x['pt']=x.pt_no.astype(str).str.strip().str.lstrip('0')   # patient number as text without leading zeros
a=pd.read_pickle('data/analysis.pkl'); a['DC_Date']=pd.to_datetime(a.DC_Date)
GRACE=30
def comp_cov(s, comp):
    d=s[s.cat.str.contains(comp)].copy(); d['days']=d.days.fillna(1.0); d=d.sort_values('date')
    if len(d)==0: return None
    end=None
    for r in d.itertuples():
        if end is None or r.date<=end+pd.Timedelta(days=GRACE): end=max(end if end is not None else r.date, r.date+pd.Timedelta(days=r.days))
        else: break
    return end
rows=[]
for r in a[a.dc_regimen=='OAC+DAPT (triple)'].itertuples():
    s=x[(x.pt==str(r.MRN).lstrip('0'))&(x.date>=r.DC_Date)]
    ends={c:comp_cov(s,c) for c in ['ASA','P2Y12','OAC']}
    if any(v is None for v in ends.values()): rows.append(dict(MRN=r.MRN,group=r.group,triple_days=np.nan,stopped_first='no record')); continue
    first=min(ends,key=ends.get)
    rows.append(dict(MRN=r.MRN,group=r.group,triple_days=(ends[first]-r.DC_Date).days,stopped_first=first,
                     no_further_rx=(ends['ASA']==ends['P2Y12']==ends['OAC']),OAC_d=(ends['OAC']-r.DC_Date).days,fu=r.fu_dur))
df=pd.DataFrame(rows); df.to_csv('out/triple_duration_allgroups.csv',index=False)
for g,s in df.groupby('group'):
    d=s.triple_days.dropna()
    print(f"group {g}: n={len(s)} with data {len(d)}; median {d.median():.0f} [IQR {d.quantile(.25):.0f}-{d.quantile(.75):.0f}]; <=30d {(d<=30).sum()} ({100*(d<=30).mean():.0f}%); >90d {(d>90).sum()}; stopped first {s.stopped_first.value_counts().to_dict()}; no further rx {int(s.no_further_rx.sum())}")

from scipy.stats import mannwhitneyu
g1=df[df.group==1].triple_days.dropna(); g2=df[df.group==2].triple_days.dropna()
print('transient AF vs SR, Mann-Whitney P =', round(mannwhitneyu(g2,g1,alternative='two-sided').pvalue,3))
t=df[(df.group==2)&df.triple_days.notna()]; cont=t[(t.stopped_first!='OAC')&(~t.no_further_rx.astype(bool))]
print('transient AF: OAC withdrawn first', int((t.stopped_first=='OAC').sum()), '(within 30 d:', int(((t.stopped_first=='OAC')&(t.triple_days<=30)).sum()), '); OAC continued after de-escalation', len(cont), ', of whom covered >=365 d:', int((cont.OAC_d>=365).sum()))

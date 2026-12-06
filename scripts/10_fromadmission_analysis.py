"""Step 10 — Reviewer Table R7: analysis from admission including in-hospital deaths. Exposure = any AF documented during the index admission
(registry classification for survivors [transient AF or AF at discharge]; ECG archive for in-hospital deaths). Time origin = admission."""
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm
from lifelines import CoxPHFitter
from scipy.stats import fisher_exact
a=pd.read_pickle('data/fromadm_base.pkl'); e=pd.read_pickle('raw/ecg_fixed.pkl')
D7=pd.Timedelta(days=7); D1=pd.Timedelta(days=1)
# exposure
a['af_adm']=np.nan
a.loc[a.ih_death==0,'af_adm']=a.loc[a.ih_death==0,'group'].isin([2,3]).astype(float)
ih=a[a.ih_death==1]; ee=e[e.PatientID.astype(str).isin(ih.MRN.astype(str))]
for i,r in ih.iterrows():
    s=ee[ee.PatientID.astype(str)==str(r.MRN)]; end=r.Death_date if pd.notna(r.Death_date) else r.DC_Date
    w=s[(s.dt_fix>=r.ADM_date-D7)&(s.dt_fix<=end+D1)]
    a.loc[i,'af_adm']=float((w.AF.fillna(0)==1).any())
a['af_adm']=a.af_adm.astype(int)
# time from admission
los=(a.DC_Date-a.ADM_date).dt.days.clip(lower=0)
for ev,t in [('death','t_death'),('mace','t_mace')]:
    tt=np.where(a.ih_death==1,(a.Death_date.fillna(a.DC_Date)-a.ADM_date).dt.days.clip(lower=0), los+a[t].fillna(0))
    a['T_'+ev]=np.maximum(tt,0.5)/365.25; a['E_'+ev]=a[ev].astype(int)
print('N',len(a),'exposed',a.af_adm.sum(),'| IH death by AF:',a[a.af_adm==1].ih_death.sum(),'/',(a.af_adm==1).sum(),'vs',a[a.af_adm==0].ih_death.sum(),'/',(a.af_adm==0).sum())
ct=pd.crosstab(a.af_adm,a.ih_death); print('Fisher P',fisher_exact(ct)[1])
# covariates (admission-only), complete case
COV=['age','female','stemi','killip3','htn','dm','ckd','hb','culprit_lm_lad','sbp90']
cc=a.dropna(subset=COV).copy(); print('complete cases',len(cc),'exposed',cc.af_adm.sum())
X=sm.add_constant(cc[COV]); ps=sm.Logit(cc.af_adm,X).fit(disp=0).predict(X); p1=cc.af_adm.mean()
w=np.where(cc.af_adm==1,p1/ps,(1-p1)/(1-ps)); cc['w']=w
for g in (0,1):
    m=cc.af_adm==g; cap=np.quantile(cc.loc[m,'w'],0.99); cc.loc[m,'w']=np.minimum(cc.loc[m,'w'],cap)
# SMD after weighting
def smd(v):
    x1,x0=cc.loc[cc.af_adm==1,v],cc.loc[cc.af_adm==0,v]; w1,w0=cc.loc[cc.af_adm==1,'w'],cc.loc[cc.af_adm==0,'w']
    m1,m0=np.average(x1,weights=w1),np.average(x0,weights=w0); s=np.sqrt((np.average((x1-m1)**2,weights=w1)+np.average((x0-m0)**2,weights=w0))/2); return abs(m1-m0)/s
print('max weighted SMD',round(max(smd(v) for v in COV),3))
rows=[]
for ev,lab in [('death','All-cause death'),('mace','MACE')]:
    d=cc[['T_'+ev,'E_'+ev,'af_adm','w']+COV]
    cr=CoxPHFitter().fit(d[['T_'+ev,'E_'+ev,'af_adm']],'T_'+ev,'E_'+ev)
    ip=CoxPHFitter().fit(d[['T_'+ev,'E_'+ev,'af_adm','w']],'T_'+ev,'E_'+ev,weights_col='w',robust=True)
    dr=CoxPHFitter().fit(d,'T_'+ev,'E_'+ev,weights_col='w',robust=True)
    f=lambda m:(np.exp(m.params_['af_adm']),*np.exp(m.confidence_intervals_.loc['af_adm']))
    rows.append(dict(outcome=lab,events_af=int(d.loc[d.af_adm==1,'E_'+ev].sum()),n_af=int((d.af_adm==1).sum()),events_no=int(d.loc[d.af_adm==0,'E_'+ev].sum()),n_no=int((d.af_adm==0).sum()),crude=f(cr),iptw=f(ip),dr=f(dr)))
    # landmark: from discharge among survivors with same exposure definition (for comparison)
    s=cc[cc.ih_death==0]; ds=s[['T_'+ev,'E_'+ev,'af_adm','w']].copy(); ds['T_'+ev]=np.maximum((s['T_'+ev]*365.25-(s.DC_Date-s.ADM_date).dt.days.clip(lower=0)),0.5)/365.25
    lm=CoxPHFitter().fit(ds,'T_'+ev,'E_'+ev,weights_col='w',robust=True); rows[-1]['post_dc']=f(lm)
for r in rows:
    print(r['outcome'],f"{r['events_af']}/{r['n_af']} vs {r['events_no']}/{r['n_no']}",'crude %.2f (%.2f–%.2f)'%r['crude'],'IPTW %.2f (%.2f–%.2f)'%r['iptw'],'DR %.2f (%.2f–%.2f)'%r['dr'],'post-DC same exposure %.2f (%.2f–%.2f)'%r['post_dc'])
# adjusted in-hospital death
lg=sm.Logit(cc.ih_death,sm.add_constant(cc[['af_adm']+COV])).fit(disp=0); print('IH death aOR',round(np.exp(lg.params['af_adm']),2),np.exp(lg.conf_int().loc['af_adm']).round(2).tolist())
pd.to_pickle(dict(rows=rows,n=len(cc),ih=ct,aor=(np.exp(lg.params['af_adm']),*np.exp(lg.conf_int().loc['af_adm'])),N=len(a),exp=int(a.af_adm.sum())),'out/fromadm.pkl')

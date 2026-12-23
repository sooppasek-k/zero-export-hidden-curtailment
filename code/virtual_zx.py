"""Virtual zero-export validation, baseline/ablation and threshold sensitivity of the curtailment estimator."""
import pandas as pd, numpy as np
import fleet as F
d5=pd.read_pickle('data/fivemin_export_sites.pkl'); H=pd.read_pickle('data/fleet_hourly.pkl'); S=pd.read_csv('data/fleet_summary.csv').set_index('code')
pid={c:p for c,_,p,*r in F.PL}; inv={c:i for c,*_,i in F.PL}
LREF=0.7588519842680674; KDEF=0.86/LREF
def virtual(code,target=0.0):
    x=d5[d5.plant==pid[code]].dropna(subset=['pv','load']).copy()
    x=x[(x.pv>=0)&(x.load>=0)&(x.pv<=1.3*inv[code])]
    pv_v=np.minimum(x.pv, np.maximum(x.load-target,0)); x['pv_v']=pv_v; x['tc']=x.pv-pv_v; x['m_v']=x.load-pv_v
    x['hour']=x.time.dt.ceil('h').dt.tz_localize('Asia/Bangkok')
    g=x.groupby('hour').agg(pv_v=('pv_v','mean'),tc=('tc','mean'),mmin=('m_v','min'),mmean=('m_v','mean'),n=('pv','size'))
    g=g[g.n>=9]
    h=H[H.code==code][['pot','pot_lo','pot_hi','pot_cs','state','load']]
    return g.join(h,how='inner')
def estimate(g,code,thr=0.5,potcol='pot',k=1.0,adjust=True,mode='min'):
    day=g.state!='night'; out=g.state=='outage'
    pot=g[potcol]*k
    flag=day&~out&((g.mmin if mode=='min' else g.mmean)<thr) if mode!='naive' else day&~out
    fn=S.loc[code,'f_nc'] if adjust else 1.0
    gap=(fn*pot-g.pv_v)
    if mode=='naive': gap=gap.clip(lower=0)
    est=gap.where(flag,0.0)
    return est,flag
rows=[];hourly=[]
VAR=[('Proposed method',dict()),
     ('No non-curtailment separation',dict(adjust=False)),
     ('Default PVWatts losses, no calibration',dict(k=KDEF)),
     ('Clear-sky potential',dict(potcol='pot_cs')),
     ('Hourly-mean meter instead of 5-min minimum',dict(mode='mean')),
     ('No meter: model gap in all daylight hours',dict(mode='naive')),
     ('Orientation lower bound',dict(potcol='pot_lo')),
     ('Orientation upper bound',dict(potcol='pot_hi'))]
SITES=['F1','R9','R6','R11']
G={c:virtual(c) for c in SITES}
for c in SITES:
    g=G[c]; day=g.state!='night'; P=g.pot[day].sum(); truth=g.tc[day].sum()
    for name,kw in VAR:
        est,flag=estimate(g,c,**kw)
        th=g.tc>0.02*inv[c]
        rec=(flag&th).sum()/max(th[day].sum(),1); prec=(flag&th).sum()/max(flag.sum(),1)
        e=est[day]; t=g.tc[day]
        rmse=np.sqrt(((e-t)**2)[flag|th].mean())/t[th].mean()*100
        rows.append(dict(site=c,variant=name,truth_pct=truth/P*100,est_pct=est.sum()/P*100,err_pts=(est.sum()-truth)/P*100,rel_err=(est.sum()-truth)/truth*100,recall=rec*100,precision=prec*100,hourly_nrmse=rmse))
R=pd.DataFrame(rows); R.to_csv('results/virtual_zx.csv',index=False)
pd.set_option('display.width',220)
print(R[R.variant=='Proposed method'].round(1).to_string())
A=R.groupby('variant',sort=False).agg(truth=('truth_pct','mean'),est=('est_pct','mean'),mae_pts=('err_pts',lambda v: v.abs().mean()),bias_pts=('err_pts','mean'),recall=('recall','mean'),precision=('precision','mean'),nrmse=('hourly_nrmse','mean'))
print(A.round(1).to_string()); A.to_csv('results/ablation_summary.csv')
# threshold and controller-target sensitivity on virtual data
T=[]
for tgt in [0.0,0.1,0.3]:
    for c in SITES:
        g=virtual(c,tgt) if tgt else G[c]; day=g.state!='night'; P=g.pot[day].sum(); truth=g.tc[day].sum()
        for thr in [0.2,0.5,1.0]:
            est,flag=estimate(g,c,thr=thr); T.append(dict(target=tgt,thr=thr,site=c,err_pts=(est.sum()-truth)/P*100))
T=pd.DataFrame(T); print(T.groupby(['target','thr']).err_pts.agg(lambda v: f"{v.abs().mean():.2f} (bias {v.mean():+.2f})").unstack())
T.to_csv('results/threshold_virtual.csv',index=False)
# threshold sensitivity on the real zero-export fleet: unadjusted curtailment at homes
ze=[c for c in S.index if S.loc[c,'export_share']<=0.10 and S.loc[c,'has_meter']]
FL=[]
for thr in [0.2,0.5,1.0]:
    for c in ze:
        h=H[H.code==c]; day=h.state!='night'; ex=day&(h.meter<-0.5); out=h.state=='outage'
        cur=day&~ex&~out&(h.meter_min<thr); lc=(h.pot-h.pv).where(cur,0).sum()
        FL.append(dict(thr=thr,code=c,type=S.loc[c,'type'],curt_pct=lc/h.pot[day].sum()*100))
FL=pd.DataFrame(FL); print(FL[FL.type=='Residential'].groupby('thr').curt_pct.agg(['median','min','max']).round(1)); print(FL.groupby('thr').curt_pct.median().round(1))
FL.to_csv('results/threshold_fleet.csv',index=False)
# export-share threshold: group membership
es=S.export_share.dropna().sort_values(); print(es.round(3).to_string())

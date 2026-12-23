"""5-min consistency check of the hourly curtailment classification and 5-min test of the 50% export cap."""
import pandas as pd, numpy as np
import fleet as F
d=F.load_5min(); h=pd.read_pickle('data/fleet_hourly.pkl'); S=pd.read_csv('data/fleet_summary.csv').set_index('code')
pid={c:p for c,_,p,*r in F.PL}; inv={c:i for c,*_,i in F.PL}; typ={c:t for c,t,*r in F.PL}
# consistency check: share of 5-min intervals at the zero-export set point in each curtailed hour
out=[]
for c in [c for c in S.index if S.loc[c,'export_share']<=0.10 and S.loc[c,'has_meter']]:
    x=d[d.plant==pid[c]].copy(); x['hour']=x.time.dt.ceil('h').dt.tz_localize('Asia/Bangkok')
    hc=h[(h.code==c)&(h.state=='curtailed')]; x=x[x.hour.isin(hc.index)]; x['tgt']=x.meter<0.5
    g=x.groupby('hour').agg(f=('tgt','mean')).join(hc[['lc']])
    g['cls']=np.where(g.f>=0.5,'consistent',np.where(g.f<=2/12,'contradictory','undetermined')); g['code']=c; g['type']=typ[c]; out.append(g)
G=pd.concat(out); print(G.groupby('cls').agg(hours=('f','size'),energy=('lc','sum')))
# 50% export cap at 5-min versus hourly resolution at the export systems
for c in ['C2','F1','R6','R9','R11']:
    x=d[d.plant==pid[c]].dropna(subset=['meter']).copy(); cap=0.5*inv[c]; x=x[(-x.meter)<=1.2*inv[c]]
    ex=(-x.meter).clip(lower=0); w5=1-(ex-cap).clip(lower=0).sum()/ex.sum()
    x['hour']=x.time.dt.ceil('h'); hx=(-x.groupby('hour').meter.mean()).clip(lower=0); wh=1-(hx-cap).clip(lower=0).sum()/hx.sum()
    print(c, round(w5*100,2), round(wh*100,2))

import numpy as np, pandas as pd
import fleet as F  # run from this folder
from pvmodel import solar_geometry, simulate
W=F.load_weather(); D5=F.load_5min(); H=F.to_hourly(D5)
S=pd.read_csv('data/fleet_summary.csv').set_index('code')
hourly=pd.read_pickle('data/fleet_hourly.pkl')
rows=[]
for code,typ,pid,ws,lat,lon,kwp,inv in F.PL:
    if code not in S.index: continue
    dfh=hourly[hourly.code==code]
    if code in ('C1','C2'):
        rows.append(dict(code=code,**{f'o{i}':S.loc[code,'meas']/S.loc[code,'pot']*100 for i in range(9)})); continue
    w=W[W.site==ws].set_index('time').drop(columns='site').dropna(subset=['ghi','dni','dhi'])
    w=w.reindex(dfh.index).dropna(subset=['ghi'])
    g=solar_geometry(w,lat,lon)
    r={'code':code}
    for i,(t,a) in enumerate(F.ENSEMBLE):
        e=simulate(w,g,kwp,inv,t,a,F.LREF)['pac_kw']
        r[f'o{i}']=dfh.pv.loc[e.index].sum()/e.sum()*100
    rows.append(r); print(code, round(r['o0'],1), round(S.loc[code,'realised_pct'],1))
O=pd.DataFrame(rows).set_index('code')
O['grp']=np.where(S.loc[O.index,'export_share']>0.10,'exp','ze')
O.to_csv('data/realised_by_orientation.csv')
# 5-min data save for later


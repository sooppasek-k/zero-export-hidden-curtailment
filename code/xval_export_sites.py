import pandas as pd, numpy as np, json
h=pd.read_pickle('data/fleet_hourly.pkl')
S=pd.read_csv('data/fleet_summary.csv')
LREF=0.7588519842680674
out=[]
for code in ['F1','R9','R6','R11','C2']:
    d=h[h.code==code].copy()
    m=d.state.isin(['normal','exporting'])&(d.pot>0.05*S.set_index('code').inv[code])
    d=d[m]
    dry=d.index.month.isin([11,12,1,2,3,4])
    for lab,sel in [('all',slice(None)),('dry',dry),('wet',~dry)]:
        x=d[sel] if lab!='all' else d
        mbe=(x.pot.sum()-x.pv.sum())/x.pv.sum()
        dd=x[['pot','pv']].resample('D').sum(); dd=dd[dd.pv>0]
        nrmse=np.sqrt(((dd.pot-dd.pv)**2).mean())/dd.pv.mean()
        ratio=x.pv.sum()/x.pot.sum()
        out.append(dict(code=code,season=lab,hours=len(x),days=len(dd),pv_over_pot=ratio,nMBE=mbe,daily_nRMSE=nrmse,eta_implied=LREF*ratio))
o=pd.DataFrame(out); print(o.round(3).to_string())
o.to_csv('results/xval_export_sites.csv',index=False)

import pandas as pd, numpy as np, json
from pvmodel import solar_geometry, simulate
W=pd.read_csv('data/weather_sat_era5.csv',parse_dates=['time'])
H=pd.read_pickle('data/results_hourly.pkl')
S={"O1":(13.8,100.5,46.4,1486,0.812),"R1":(13.7,100.5,4.64,1511,0.813),"R2":(13.8,100.4,5.55,1500,0.812)}
t0,t1=pd.Timestamp('2026-01-01 01:00',tz='Asia/Bangkok'),pd.Timestamp('2026-11-15 00:00',tz='Asia/Bangkok')
rows=[]
for k,(lat,lon,kwp,pvs,pr) in S.items():
    w=W[W.site==k].drop(columns='site').set_index('time'); w.index=w.index.tz_localize('Asia/Bangkok')
    w=w[(w.index>=t0)&(w.index<=t1)]
    g=solar_geometry(w,lat,lon)
    unc=simulate(w,g,1.0,1/1.024,10,180,0.88)['pac_kw'].sum()
    cal=simulate(w,g,1.0,1/1.024,10,180,0.759)['pac_kw'].sum()
    ghi=w.ghi.sum()/1000; poa=simulate(w,g,1,1,10,180)['poa'].sum()/1000
    h=H[H.plant==k]; h=h[(h.index>=t0)&(h.index<=t1)]
    rows.append(dict(plant=k,ghi_kwh_m2=ghi,poa_kwh_m2=poa,pvsyst_kwh_kwp=pvs,pvsyst_PR=pr,
        pvlib_uncal_kwh_kwp=unc,pvlib_cal_kwh_kwp=cal,potential_ens_kwh_kwp=h.pot.sum()/kwp,
        measured_kwh_kwp=h.pv.sum()/kwp))
d=pd.DataFrame(rows); d['pvsyst_over_cal']=d.pvsyst_kwh_kwp/d.pvlib_cal_kwh_kwp
d['realized_vs_pvsyst']=d.measured_kwh_kwp/d.pvsyst_kwh_kwp
d['realized_vs_cal']=d.measured_kwh_kwp/d.pvlib_cal_kwh_kwp
pd.set_option('display.width',250); print(d.round(3)); d.to_csv('data/pvsyst_3plants_2026.csv',index=False)

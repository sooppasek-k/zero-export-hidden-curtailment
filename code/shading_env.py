"""Upper-envelope shading index (robust to curtailment and to selection bias).
Uses ALL clear-sky 5-min samples (any grid state). Per sun-position bin: envelope = 95th percentile
of measured / clear-sky-model ratio (n>=15). Curtailment lowers typical values but not the best
(high-load) days; shading lowers every day at that sun position.
SI = envelope / REF, REF = 0.95 (envelope level at the unconstrained reference systems near noon).
"""
import numpy as np, pandas as pd, pvlib
from prep import parse_compact
from shading import SITES, clear_model, AZ_BINS, EL_BINS
REF = 0.95
d5 = pd.concat([parse_compact("data/o1_5min_raw.txt.gz", "O1"),
                parse_compact("data/others_5min_raw.txt.gz")], ignore_index=True)
d5 = d5[d5.time >= "2025-08-01"].dropna(subset=["pv"])
W = pd.read_csv("data/weather_sat_era5.csv", parse_dates=["time"])
maps, summ, allu = [], [], []
for pid, s in SITES.items():
    d = d5[d5.plant == pid].copy(); d["t"] = d.time.dt.tz_localize("Asia/Bangkok")
    mid = d.t - pd.Timedelta(minutes=2.5)
    w = W[W.site == s["wsite"]].set_index("time"); w.index = w.index.tz_localize("Asia/Bangkok")
    loc = pvlib.location.Location(s["lat"], s["lon"], "Asia/Bangkok")
    cs_h = loc.get_clearsky(w.index - pd.Timedelta(minutes=30), model="ineichen").ghi.values
    kt = pd.Series(np.where(cs_h > 50, w.ghi.values / np.maximum(cs_h, 1), np.nan), index=w.index)
    kt_ok = (kt >= 0.8) & (kt.shift(1) >= 0.8) & (kt.shift(-1) >= 0.8)
    he = d.t.dt.ceil("h"); d["clear"] = kt_ok.reindex(he).fillna(False).values
    m = clear_model(pd.DatetimeIndex(mid), s, pd.Series(w.temp.reindex(he).fillna(28).values, index=pd.DatetimeIndex(mid)))
    d["pot_cs"], d["elev"], d["az"] = m.pot_cs.values, m.elev.values, m.az.values
    u = d[d.clear & (d.elev > 5) & (d.pot_cs > 0.03 * s["inv"])].copy()
    u["ratio"] = (u.pv / u.pot_cs).clip(0, 1.5)
    u["azb"] = pd.cut(u.az, AZ_BINS, labels=AZ_BINS[:-1] + 5).astype(float)
    u["elb"] = pd.cut(u.elev, EL_BINS, labels=EL_BINS[:-1] + 2.5).astype(float)
    g = u.groupby(["azb", "elb"]).ratio.agg(env=lambda x: x.quantile(0.95), n="count").reset_index()
    g = g[g.n >= 15]; g["SI"] = (g.env / REF).clip(upper=1.0); g["plant"] = pid
    maps.append(g); u["plant"] = pid; allu.append(u[["plant", "t", "pv", "pot_cs", "meter", "elev", "az", "ratio", "azb", "elb"]])
    yt = pd.date_range("2025-11-15", "2026-11-14 23:55", freq="5min", tz="Asia/Bangkok")
    ym = clear_model(yt, s, pd.Series(28.0, index=yt)); ym = ym[ym.elev > 0]
    ym["azb"] = pd.cut(ym.az, AZ_BINS, labels=AZ_BINS[:-1] + 5).astype(float)
    ym["elb"] = pd.cut(ym.elev, EL_BINS, labels=EL_BINS[:-1] + 2.5).astype(float)
    lut = g.set_index(["azb", "elb"]).SI
    si = pd.Series(lut.reindex(pd.MultiIndex.from_arrays([ym.azb, ym.elb])).values, index=ym.index)
    cov = ym.pot_cs[si.notna()].sum() / ym.pot_cs.sum()
    loss_cov = 1 - (ym.pot_cs[si.notna()] * si.dropna()).sum() / ym.pot_cs[si.notna()].sum()
    # split low sun (elev<30) vs high sun
    low = si.notna() & (ym.elev < 30); high = si.notna() & (ym.elev >= 30)
    lo_loss = 1 - (ym.pot_cs[low] * si[low]).sum() / ym.pot_cs[low].sum() if low.any() else np.nan
    hi_loss = 1 - (ym.pot_cs[high] * si[high]).sum() / ym.pot_cs[high].sum() if high.any() else np.nan
    summ.append(dict(plant=pid, clear_samples=len(u), bins=len(g), bins_SI_below_0_85=int((g.SI < 0.85).sum()),
                     energy_coverage=cov, shading_loss_covered=loss_cov, loss_low_sun_lt30=lo_loss, loss_high_sun_ge30=hi_loss,
                     noon_envelope=g[g.elb >= 60].env.median()))
M = pd.concat(maps); S = pd.DataFrame(summ)
M.to_csv("data/shading_env_bins.csv", index=False); S.to_csv("data/shading_env_summary.csv", index=False)
pd.concat(allu).to_pickle("data/shading_env_samples.pkl")
print(S.round(3).to_string())

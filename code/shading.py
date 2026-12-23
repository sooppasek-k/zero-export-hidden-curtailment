"""Data-driven shading detection from 5-min FusionSolar data.

Idea: on clear-sky intervals where the plant is NOT export-limited (grid import >= 1 kW in that
5-min sample, or exporting), measured PV should follow a smooth clear-sky model. A recurrent
shortfall at the same sun position (azimuth, elevation) across many days is a shading signature;
random shortfalls are clouds.

Steps per plant
 1. 5-min clear-sky potential: pvlib Ineichen clear sky (climatological Linke turbidity) at the
    sample midpoint -> same model chain as pvmodel.simulate (loss = 1).
 2. Keep samples in hours whose satellite clearness index kt >= 0.8 (hour itself and both
    neighbours), sun elevation > 5 deg, and not curtailed.
 3. ratio = measured / clear-sky model. Normalise by the site's reference ratio (median ratio
    at elevation >= 45 deg, i.e. near noon, where obstacles rarely reach) -> shading index SI.
 4. Bin SI by sun azimuth (10 deg) x elevation (5 deg); median per bin, n >= 8 samples.
    SI < 0.85 in a bin = shading suspected.
 5. Annual shading loss = 1 - sum(pot_clear * SI_bin) / sum(pot_clear) over all daytime 5-min
    steps in a year of clear-sky potential (bins without data assumed unshaded -> lower bound),
    reported with coverage.
"""
import numpy as np
import pandas as pd
import pvlib
from prep import parse_compact
from pvmodel import GAMMA_PDC, ETA_INV, ALBEDO

SITES = {
    "C1": dict(wsite="W_C12", lat=13.8, lon=100.7, kwp=51.2, inv=50.0, tilt=8, az=100),
    "C2": dict(wsite="W_C12", lat=13.8, lon=100.6, kwp=51.6, inv=50.0, tilt=7, az=90),
    "O1": dict(wsite="O1", lat=13.8, lon=100.5, kwp=46.4, inv=40.0, tilt=10, az=180),
    "R1": dict(wsite="R1", lat=13.7, lon=100.5, kwp=4.64, inv=5.0, tilt=10, az=180),
    "R2": dict(wsite="R2", lat=13.8, lon=100.4, kwp=5.55, inv=5.0, tilt=10, az=180),
}
AZ_BINS = np.arange(40, 330, 10)
EL_BINS = np.arange(5, 95, 5)


def clear_model(times, s, temp_air):
    loc = pvlib.location.Location(s["lat"], s["lon"], "Asia/Bangkok", altitude=5)
    sp = loc.get_solarposition(times)
    cs = loc.get_clearsky(times, model="ineichen", solar_position=sp)
    poa = pvlib.irradiance.get_total_irradiance(s["tilt"], s["az"], sp.apparent_zenith, sp.azimuth,
                                                cs.dni, cs.ghi, cs.dhi, albedo=ALBEDO,
                                                dni_extra=pvlib.irradiance.get_extra_radiation(times),
                                                airmass=pvlib.atmosphere.get_relative_airmass(sp.apparent_zenith),
                                                model="perez")
    aoi = pvlib.irradiance.aoi(s["tilt"], s["az"], sp.apparent_zenith, sp.azimuth)
    eff = (poa.poa_direct * pvlib.iam.ashrae(aoi, b=0.05) + poa.poa_diffuse).clip(lower=0).fillna(0)
    tc = pvlib.temperature.pvsyst_cell(poa.poa_global.fillna(0), temp_air, wind_speed=1.5, u_c=20, u_v=0)
    pdc = pvlib.pvsystem.pvwatts_dc(eff, tc, s["kwp"] * 1000, GAMMA_PDC)
    pac = pvlib.inverter.pvwatts(pdc, s["inv"] * 1000 / ETA_INV, eta_inv_nom=ETA_INV).clip(0, s["inv"] * 1000)
    return pd.DataFrame({"pot_cs": pac.fillna(0) / 1000, "elev": sp.apparent_elevation, "az": sp.azimuth})


def main():
    d5 = pd.concat([parse_compact("data/o1_5min_raw.txt.gz", "O1"),
                    parse_compact("data/others_5min_raw.txt.gz")], ignore_index=True)
    d5 = d5[d5.time >= "2025-08-01"].dropna(subset=["pv"])
    W = pd.read_csv("data/weather_sat_era5.csv", parse_dates=["time"])
    maps, summ, samples = [], [], []
    for pid, s in SITES.items():
        d = d5[d5.plant == pid].copy()
        d["t"] = d.time.dt.tz_localize("Asia/Bangkok")
        mid = d.t - pd.Timedelta(minutes=2.5)
        w = W[W.site == s["wsite"]].set_index("time")
        w.index = w.index.tz_localize("Asia/Bangkok")
        # clear-sky index per hour (satellite), hour ending convention
        loc = pvlib.location.Location(s["lat"], s["lon"], "Asia/Bangkok")
        cs_h = loc.get_clearsky(w.index - pd.Timedelta(minutes=30), model="ineichen").ghi.values
        kt = pd.Series(np.where(cs_h > 50, w.ghi.values / np.maximum(cs_h, 1), np.nan), index=w.index)
        kt_ok = (kt >= 0.8) & (kt.shift(1) >= 0.8) & (kt.shift(-1) >= 0.8)
        hour_end = d.t.dt.ceil("h")
        d["clear"] = kt_ok.reindex(hour_end).fillna(False).values
        d["temp"] = w.temp.reindex(hour_end).values
        m = clear_model(pd.DatetimeIndex(mid), s, pd.Series(d.temp.fillna(28).values, index=pd.DatetimeIndex(mid)))
        d["pot_cs"], d["elev"], d["az"] = m.pot_cs.values, m.elev.values, m.az.values
        free = (d.meter >= 1.0) | (d.meter <= -0.3)        # importing, or exporting freely
        use = d.clear & free & (d.elev > 5) & (d.pot_cs > 0.03 * s["inv"]) & (d.pv > 0)
        u = d[use].copy()
        u["ratio"] = u.pv / u.pot_cs
        ref = u.loc[u.elev >= 45, "ratio"].median()
        if np.isnan(ref):
            ref = u.ratio.quantile(0.8)
        u["SI"] = (u.ratio / ref).clip(0, 1.3)
        u["azb"] = pd.cut(u.az, AZ_BINS, labels=AZ_BINS[:-1] + 5)
        u["elb"] = pd.cut(u.elev, EL_BINS, labels=EL_BINS[:-1] + 2.5)
        g = u.groupby(["azb", "elb"], observed=True).SI.agg(["median", "count"]).reset_index()
        g = g[g["count"] >= 8]
        g["plant"] = pid
        maps.append(g)
        u["plant"] = pid
        samples.append(u[["plant", "t", "pv", "pot_cs", "meter", "elev", "az", "ratio", "SI"]])
        # annual loss estimate using a full year of clear-sky potential at 5-min
        yt = pd.date_range("2025-11-15", "2026-11-14 23:55", freq="5min", tz="Asia/Bangkok")
        ym = clear_model(yt, s, pd.Series(28.0, index=yt))
        ym = ym[ym.elev > 0]
        ym["azb"] = pd.cut(ym.az, AZ_BINS, labels=AZ_BINS[:-1] + 5).astype(float)
        ym["elb"] = pd.cut(ym.elev, EL_BINS, labels=EL_BINS[:-1] + 2.5).astype(float)
        lut = g.assign(azb=g.azb.astype(float), elb=g.elb.astype(float)).set_index(["azb", "elb"])["median"]
        si = pd.Series(lut.reindex(pd.MultiIndex.from_arrays([ym.azb, ym.elb])).values, index=ym.index)
        covered = si.notna()
        si_lb = si.fillna(1.0).clip(upper=1.0)
        loss_lb = 1 - (ym.pot_cs * si_lb).sum() / ym.pot_cs.sum()
        cov = ym.pot_cs[covered].sum() / ym.pot_cs.sum()
        loss_cov = 1 - (ym.pot_cs[covered] * si[covered].clip(upper=1.0)).sum() / ym.pot_cs[covered].sum() if covered.any() else np.nan
        summ.append(dict(plant=pid, samples=len(u), ref_ratio=ref, bins=len(g),
                         bins_shaded=int((g["median"] < 0.85).sum()),
                         energy_coverage=cov, shading_loss_lower=loss_lb, shading_loss_covered=loss_cov))
    M = pd.concat(maps); S = pd.DataFrame(summ)
    M.to_csv("data/shading_bins.csv", index=False); S.to_csv("data/shading_summary.csv", index=False)
    pd.concat(samples).to_pickle("data/shading_samples.pkl")
    print(S.round(3).to_string())


if __name__ == "__main__":
    main()

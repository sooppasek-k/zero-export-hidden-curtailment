"""Fleet-wide zero-export curtailment analysis (all plants in the FusionSolar account)."""
import json, gzip, re
import numpy as np
import pandas as pd
import pvlib
from prep import parse_compact, to_hourly
from pvmodel import solar_geometry, simulate

END = "2026-11-14 23:00"
ENSEMBLE = [(t, a) for t in (5, 10, 15) for a in (135, 180, 225)]
CAL = json.load(open("data/results_calibration.json"))
LREF, LLO, LHI = CAL["loss_ref"]["mean"], CAL["loss_ref"]["min"], CAL["loss_ref"]["max"]

# code, type, dn/source id, weather site, lat, lon, kWp, inverter kW
PL = [
 ("C1", "Commercial", "C1", "W_C12", 13.8, 100.7, 51.2, 50.0),
 ("C2", "Commercial", "C2", "W_C12", 13.8, 100.6, 51.6, 50.0),
 ("C3", "Commercial office", "C3", "W_C3", 13.8, 100.6, 58.0, 50.0),
 ("O1", "Office", "O1", "O1", 13.8, 100.5, 46.4, 40.0),
 ("O2", "Office", "O2", "W_O2", 14.0, 100.6, 6.12, 5.0),
 ("M1", "Market", "M1", "W_M1", 13.6, 100.9, 58.0, 50.0),
 ("F1", "Factory", "F1", "W_F1", 12.7, 101.8, 10.8, 10.0),
 ("R1", "Residential", "R1", "R1", 13.7, 100.5, 4.64, 5.0),
 ("R2", "Residential", "R2", "R2", 13.8, 100.4, 5.55, 5.0),
 ("R3", "Residential", "R3", "W_R3", 13.8, 100.4, 5.85, 5.0),
 ("R4", "Residential", "R4", "W_R4", 13.6, 100.3, 3.33, 3.0),
 ("R5", "Residential", "R5", "W_R5", 13.8, 100.4, 5.8, 5.0),
 ("R6", "Residential", "R6", "W_R6", 13.8, 100.4, 6.76, 5.0),
 ("R7", "Residential", "R7", "W_R7", 13.8, 100.6, 5.5, 5.0),
 ("R8", "Residential", "R8", "W_R8", 13.8, 100.5, 5.7, 5.0),
 ("R9", "Residential", "R9", "W_R9", 14.0, 100.7, 5.55, 5.0),
 ("R10", "Residential", "R10", "W_R10", 12.9, 101.2, 5.5, 5.0),
 ("R11", "Residential", "R11", "W_R11", 13.8, 100.7, 3.33, 3.0),
]


def load_weather():
    w = pd.concat([pd.read_csv("data/weather_sat_era5.csv"), pd.read_csv("data/weather_fleet13.csv")])
    w["time"] = pd.to_datetime(w.time).dt.tz_localize("Asia/Bangkok")
    return w


def load_5min():
    fr = [parse_compact("data/o1_5min_raw.txt.gz", "O1"),
          parse_compact("data/others_5min_raw.txt.gz"),
          parse_compact("data/fleet13_5min.txt.gz")]
    d = pd.concat(fr, ignore_index=True)
    d = d.drop_duplicates(["plant", "time"])
    return d[d.time >= "2025-08-01"]


def clear_pot(index, lat, lon, kwp, inv, temp):
    loc = pvlib.location.Location(lat, lon, "Asia/Bangkok")
    mid = index - pd.Timedelta(minutes=30)
    cs = loc.get_clearsky(mid, model="ineichen"); cs.index = index
    w = pd.DataFrame({"ghi": cs.ghi, "dni": cs.dni, "dhi": cs.dhi, "temp": temp.reindex(index).fillna(28).values, "wind": 5.0}, index=index)
    g = solar_geometry(w, lat, lon)
    return simulate(w, g, kwp, inv, 10, 180, LREF)["pac_kw"], g[0]


def main():
    W = load_weather(); H = to_hourly(load_5min())
    rows, hourly = [], []
    for code, typ, pid, ws, lat, lon, kwp, inv in PL:
        h = H[H.plant == pid].set_index("hour")
        if h.empty:
            print(code, "no data"); continue
        w = W[W.site == ws].set_index("time").drop(columns="site").dropna(subset=["ghi", "dni", "dhi"])
        w = w[(w.index >= h.index.min()) & (w.index <= pd.Timestamp(END, tz="Asia/Bangkok"))]
        geom = solar_geometry(w, lat, lon)
        if code in ("C1", "C2"):
            c = CAL["calibration"]["C1" if code == "C1" else "C2"]
            E = pd.concat([simulate(w, geom, kwp, inv, c["tilt"], c["azimuth"], c["loss"])["pac_kw"]], axis=1); flo = fhi = 1
        else:
            E = pd.concat([simulate(w, geom, kwp, inv, t, a, LREF)["pac_kw"] for t, a in ENSEMBLE], axis=1)
            flo, fhi = LLO / LREF, LHI / LREF
        hh = h.reindex(w.index)
        df = pd.DataFrame({"pv": hh.pv, "load": hh["load"], "meter": hh.meter, "meter_min": hh.meter_min,
                           "pot": E.mean(axis=1), "pot_lo": E.min(axis=1) * flo, "pot_hi": E.max(axis=1) * fhi}).dropna(subset=["pv"])
        if len(df) < 24 * 40:
            print(code, "too short", len(df)); continue
        cs, sp = clear_pot(df.index, lat, lon, kwp, inv, w.temp)
        df["pot_cs"] = cs
        day = df.pot > 0.02 * inv
        has_meter = df.meter[day].notna().mean() > 0.5
        exp_share = float((df.meter[day] < -0.5).mean()) if has_meter else np.nan
        exporting = day & (df.meter < -0.5)
        curt = day & ~exporting & (df.meter_min < 0.5) if has_meter else day & False
        outage = day & (df.pv < 0.05 * df.pot) & (df.pot > 0.10 * inv) & ((df.meter_min >= 1.0) if has_meter else True)
        df["state"] = np.select([~day, outage, curt, exporting], ["night", "outage", "curtailed", "exporting"], "normal")
        for s in ("", "_lo", "_hi"):
            gap = df["pot" + s] - df.pv
            df["lc" + s] = gap.where(df.state == "curtailed", 0.0)
            df["lo" + s] = gap.where(df.state == "outage", 0.0)
        # load-sufficient non-curtailment ratio
        ls = day & (df["load"] >= 1.2 * df.pot_cs) & (df.pot > 0.25 * inv) & (df.state != "outage")
        r = (df.pv / df.pot)[ls]
        med = float(r.median()) if len(r) >= 20 else np.nan
        bs = [np.median(np.random.default_rng(i).choice(r.values, len(r))) for i in range(300)] if len(r) >= 20 else [np.nan]
        df["code"] = code; df["dow"] = df.index.dayofweek; hourly.append(df)
        nd = df.index.normalize().nunique()
        Ep = df.pot.sum()
        rows.append(dict(code=code, type=typ, kwp=kwp, inv=inv, lat=lat, lon=lon, days=nd,
            start=str(df.index.min().date()), end=str(df.index.max().date()), has_meter=bool(has_meter),
            export_share=exp_share, meas=df.pv.sum(), pot=Ep, pot_lo=df.pot_lo.sum(), pot_hi=df.pot_hi.sum(),
            curt=df.lc.sum(), pot_curt=df.pot[df.state == 'curtailed'].sum(), pot_out=df.pot[df.state == 'outage'].sum(), curt_lo=df.lc_lo.sum(), curt_hi=df.lc_hi.sum(), out=df.lo.sum(),
            load_day=df["load"][day].sum(), load_all=df["load"].sum(),
            n_ls=int(ls.sum()), ls_med=med, ls_ci_lo=float(np.nanpercentile(bs, 2.5)), ls_ci_hi=float(np.nanpercentile(bs, 97.5)),
            real_wd=df.pv[df.dow < 5].sum() / df.pot[df.dow < 5].sum() * 100,
            real_sun=df.pv[df.dow == 6].sum() / df.pot[df.dow == 6].sum() * 100,
            curt_hours=float((df.state == "curtailed").sum() / max(1, day.sum())),
            yield_meas=df.pv.sum() / kwp / nd * 365, yield_pot=Ep / kwp / nd * 365))
        print(code, nd, "days meter", has_meter, "realised %.1f" % (df.pv.sum() / Ep * 100))
    S = pd.DataFrame(rows)
    ref = S.loc[S.code.isin(["C2", "F1"]), "ls_med"].mean()
    S.loc[S.n_ls < 40, "ls_med"] = np.nan
    S["f_nc"] = (S.ls_med / ref).clip(upper=1.0)
    S.loc[S.code.isin(["C1", "C2"]), "f_nc"] = 1.0
    S["realised_pct"] = S.meas / S.pot * 100
    S["curt_unadj_pct"] = S.curt / S.pot * 100
    S["curt_lo_pct"] = S.curt_lo / S.pot_lo * 100
    S["curt_hi_pct"] = S.curt_hi / S.pot_hi * 100
    S["out_pct"] = S.out / S.pot * 100
    S["nc_pct"] = (1 - S.f_nc.fillna(1)) * 100
    fn = S.f_nc.fillna(1)
    S["curt_adj_pct"] = (S.curt - (1 - fn) * S.pot_curt) / S.pot * 100
    S["out_adj_pct"] = (S.out - (1 - fn) * S.pot_out) / S.pot * 100
    S["resid_pct"] = 100 - S.realised_pct - S.curt_adj_pct - S.out_adj_pct - S.nc_pct
    S.loc[~S.has_meter, ["curt_unadj_pct", "curt_adj_pct", "curt_lo_pct", "curt_hi_pct"]] = np.nan
    S["pv_to_dayload"] = S.pot / S.load_day
    S.to_csv("data/fleet_summary.csv", index=False)
    pd.concat(hourly).to_pickle("data/fleet_hourly.pkl")
    pd.set_option("display.width", 250)
    print(S[["code", "type", "kwp", "days", "has_meter", "export_share", "yield_pot", "yield_meas", "realised_pct", "curt_unadj_pct",
             "curt_adj_pct", "nc_pct", "out_pct", "n_ls", "pv_to_dayload", "real_wd", "real_sun"]].round(2).to_string())


if __name__ == "__main__":
    main()

"""Curtailment / outage loss analysis for 5 FusionSolar plants.

Step 1  Calibrate the satellite + pvlib chain on the two reference buildings C1 and C2, which are not
        export-limited (B1 always imports; B2 exports freely). Fit tilt/azimuth/loss there.
Step 2  For every plant, simulate hourly potential AC output with
        loss = mean reference calibration factor and a roof-orientation ensemble
        (tilt 5-15 deg, azimuth 135-225 deg) -> central estimate + range.
Step 3  Classify each daytime hour:
          curtailed : export controller active (min 5-min grid import in hour < 0.5 kW)
          outage    : PV < 5% of potential while importing (>1 kW min) and potential > 10% inverter
          normal    : otherwise
        Loss = max(potential - measured, 0) in curtailed/outage hours.
Outputs : data/results_*.csv/pkl used by report.py
"""
import json
import numpy as np
import pandas as pd
from prep import parse_compact, to_hourly
from pvmodel import load_weather, solar_geometry, simulate, fit_orientation

PLANTS = {
    "C1":     dict(wsite="W_C12", lat=13.8, lon=100.7, kwp=51.2, inv=50.0, start="2026-09-21"),
    "C2":     dict(wsite="W_C12", lat=13.8, lon=100.6, kwp=51.6, inv=50.0, start="2026-08-30"),
    "O1": dict(wsite="O1", lat=13.8, lon=100.5, kwp=46.4, inv=40.0, start="2025-08-01"),
    "R1":     dict(wsite="R1", lat=13.7, lon=100.5, kwp=4.64, inv=5.0, start="2025-08-01"),
    "R2":         dict(wsite="R2", lat=13.8, lon=100.4, kwp=5.55, inv=5.0, start="2025-08-01"),
}
END = "2026-11-14 23:00"
ENSEMBLE = [(t, a) for t in (5, 10, 15) for a in (135, 180, 225)]

W = load_weather("data/weather_sat_era5.csv")


def weather_for(site):
    w = W[W.site == site].drop(columns="site").dropna(subset=["ghi", "dni", "dhi"])
    return w


def load_hourly():
    frames = [parse_compact("data/o1_5min_raw.txt.gz", "O1"),
              parse_compact("data/others_5min_raw.txt.gz")]
    d5 = pd.concat(frames, ignore_index=True)
    return to_hourly(d5)


def main():
    H = load_hourly()
    out = {}
    # ---------- Step 1: calibration at C1 and C2 ----------
    calib = {}
    for pid in ("C1", "C2"):
        p = PLANTS[pid]
        w = weather_for(p["wsite"])
        w = w[(w.index >= pd.Timestamp(p["start"], tz="Asia/Bangkok")) & (w.index <= pd.Timestamp(END, tz="Asia/Bangkok"))]
        geom = solar_geometry(w, p["lat"], p["lon"])
        hh = H[H.plant == pid].set_index("hour").reindex(w.index)
        dsum = hh.pv.groupby(hh.index.date).transform("sum")
        mask = ((geom[0]["apparent_zenith"] < 80) & hh.pv.notna() & (dsum > 0.05 * p["kwp"] * 3)).fillna(False)
        if pid == "C1":  # also require import (never export-limited, but be strict)
            mask &= (hh.meter_min > 0.5).fillna(False)
        fit = fit_orientation(w, geom, hh.pv.fillna(0), mask, p["kwp"], p["inv"],
                              tilts=range(0, 31, 1), azis=range(90, 271, 5))
        sim = simulate(w, geom, p["kwp"], p["inv"], fit["tilt"], fit["azimuth"], fit["loss"])["pac_kw"]
        y, s = hh.pv[mask], sim[mask]
        mean_y = y.mean()
        stats = dict(n_hours=int(mask.sum()),
                     nRMSE_hourly=float(np.sqrt(((s - y) ** 2).mean()) / mean_y),
                     nMBE_hourly=float((s - y).mean() / mean_y),
                     r2_hourly=float(np.corrcoef(s, y)[0, 1] ** 2))
        dy = y.groupby(y.index.date).sum(); ds = s.groupby(s.index.date).sum()
        stats["nRMSE_daily"] = float(np.sqrt(((ds - dy) ** 2).mean()) / dy.mean())
        # loss factor at a fixed reference orientation (10 deg, south) for transfer to other sites
        ref = simulate(w, geom, p["kwp"], p["inv"], 10, 180, 1.0)["pac_kw"][mask]
        ok = ref > 0.05 * p["inv"]
        stats["loss_at_10S"] = float((ref[ok] * y[ok]).sum() / (ref[ok] ** 2).sum())
        calib[pid] = {**fit, **stats}
    loss_ref = float(np.mean([calib[k]["loss_at_10S"] for k in calib]))
    loss_lo = float(min(calib[k]["loss_at_10S"] for k in calib))
    loss_hi = float(max(calib[k]["loss_at_10S"] for k in calib))
    out["calibration"] = calib
    out["loss_ref"] = dict(mean=loss_ref, min=loss_lo, max=loss_hi)

    # ---------- Step 2+3: potential and loss classification ----------
    hourly_all, summary = [], []
    for pid, p in PLANTS.items():
        w = weather_for(p["wsite"])
        w = w[(w.index >= pd.Timestamp(p["start"], tz="Asia/Bangkok")) & (w.index <= pd.Timestamp(END, tz="Asia/Bangkok"))]
        geom = solar_geometry(w, p["lat"], p["lon"])
        if pid in calib:  # use the fitted orientation for the calibration plants
            c = calib[pid]
            ens = [simulate(w, geom, p["kwp"], p["inv"], c["tilt"], c["azimuth"], c["loss"])["pac_kw"]]
        else:
            ens = [simulate(w, geom, p["kwp"], p["inv"], t, a, loss_ref)["pac_kw"] for t, a in ENSEMBLE]
        E = pd.concat(ens, axis=1)
        pot = E.mean(axis=1)
        pot_lo = E.min(axis=1) * (loss_lo / loss_ref if pid not in calib else 1)
        pot_hi = E.max(axis=1) * (loss_hi / loss_ref if pid not in calib else 1)
        hh = H[H.plant == pid].set_index("hour").reindex(w.index)
        df = pd.DataFrame({"pv": hh.pv, "load": hh["load"], "meter": hh.meter, "meter_min": hh.meter_min,
                           "pot": pot, "pot_lo": pot_lo, "pot_hi": pot_hi, "ghi": w.ghi})
        df = df[df.pv.notna()]
        day = df.pot > 0.02 * p["inv"]
        exporting = day & (df.meter < -0.5)
        # export controller holding grid exchange at ~0 at some point in the hour
        curt = day & ~exporting & (df.meter_min < 0.5)
        outage = day & (df.pv < 0.05 * df.pot) & (df.meter_min >= 1.0) & (df.pot > 0.10 * p["inv"])
        df["state"] = np.where(outage, "outage", np.where(curt, "curtailed",
                               np.where(exporting, "exporting", np.where(day, "normal", "night"))))
        for sfx in ("", "_lo", "_hi"):
            gap_signed = df["pot" + sfx] - df.pv          # unbiased: model error averages out
            gap_clip = gap_signed.clip(lower=0)            # upper bound
            df["loss_curt" + sfx] = gap_signed.where(df.state == "curtailed", 0.0)
            df["loss_curt_clip" + sfx] = gap_clip.where(df.state == "curtailed", 0.0)
            df["loss_out" + sfx] = gap_signed.where(df.state == "outage", 0.0)
        df["plant"] = pid
        df["weekday"] = df.index.dayofweek
        hourly_all.append(df)
        E_meas = df.pv.sum(); E_pot = df.pot.sum()
        summary.append(dict(
            plant=pid, kwp=p["kwp"], inv_kw=p["inv"], days=int(df.index.normalize().nunique()),
            start=str(df.index.min().date()), end=str(df.index.max().date()),
            measured_kwh=E_meas, potential_kwh=E_pot,
            potential_lo_kwh=df.pot_lo.sum(), potential_hi_kwh=df.pot_hi.sum(),
            curtailed_kwh=df.loss_curt.sum(), curtailed_lo_kwh=df.loss_curt_lo.sum(), curtailed_hi_kwh=df.loss_curt_hi.sum(),
            curtailed_clip_upper_kwh=df.loss_curt_clip_hi.sum(),
            outage_kwh=df.loss_out.sum(),
            curt_kwh_weekday=df.loss_curt[df.weekday < 5].sum(), curt_kwh_sat=df.loss_curt[df.weekday == 5].sum(),
            curt_kwh_sun=df.loss_curt[df.weekday == 6].sum(),
            realized_weekday_pct=df.pv[df.weekday < 5].sum() / df.pot[df.weekday < 5].sum() * 100,
            realized_sun_pct=df.pv[df.weekday == 6].sum() / df.pot[df.weekday == 6].sum() * 100,
            hours_curtailed_share=float((df.state == "curtailed").sum() / max(1, (df.state != "night").sum())),
            measured_kwh_per_kwp_yr=E_meas / p["kwp"] / df.index.normalize().nunique() * 365,
            potential_kwh_per_kwp_yr=E_pot / p["kwp"] / df.index.normalize().nunique() * 365,
        ))
    S = pd.DataFrame(summary)
    S["curtailed_pct_of_potential"] = S.curtailed_kwh / S.potential_kwh * 100
    S["outage_pct_of_potential"] = S.outage_kwh / S.potential_kwh * 100
    S["realized_pct"] = S.measured_kwh / S.potential_kwh * 100
    S.to_csv("data/results_summary.csv", index=False)
    pd.concat(hourly_all).to_pickle("data/results_hourly.pkl")
    json.dump(out, open("data/results_calibration.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
    print(S.round(1).to_string())


if __name__ == "__main__":
    main()

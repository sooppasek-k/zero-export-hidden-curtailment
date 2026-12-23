"""Write hourly meteo files that PVsyst can import (Databases > Import ASCII meteo file).

Format per file: one header line, then
  Date (dd/MM/yyyy HH:mm, local time, Asia/Bangkok, value = mean of the hour ENDING at stamp
  -> in PVsyst set 'Time shift' so the stamp is interval end), GlobHor W/m2, DiffHor W/m2,
  T_Amb C, WindVel m/s.
"""
import os
import pandas as pd

W = pd.read_csv("data/weather_sat_era5.csv", parse_dates=["time"])
os.makedirs("out/pvsyst_meteo", exist_ok=True)
for site, g in W.groupby("site"):
    g = g.sort_values("time").copy()
    g = g[(g.time >= "2025-08-01") & (g.time < "2026-11-15")]
    o = pd.DataFrame({
        "Date": g.time.dt.strftime("%d/%m/%Y %H:%M"),
        "GlobHor": g.ghi.round(1),
        "DiffHor": g.dhi.round(1),
        "T_Amb": g.temp.round(1),
        "WindVel": (g.wind / 3.6).round(2),
    })
    num = ["GlobHor", "DiffHor", "T_Amb", "WindVel"]
    o[num] = o[num].interpolate(limit=3).fillna(0)
    o.to_csv(f"out/pvsyst_meteo/{site}_hourly_2025-08_2026-11.csv", index=False)
    print(site, len(o))

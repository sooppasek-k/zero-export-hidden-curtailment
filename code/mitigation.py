"""Mitigation scenarios for zero-export sites: export allowance, export cap, battery storage.
Uses fleet_hourly.pkl (hour-ending kW means = kWh per hour) and fleet_summary.csv (f_nc)."""
import numpy as np
import pandas as pd

H = pd.read_pickle("data/fleet_hourly.pkl")
S = pd.read_csv("data/fleet_summary.csv").set_index("code")
RETAIL, BUYBACK = 4.2, 2.2          # THB/kWh, illustrative
BAT_COST = 12000                     # THB per kWh installed, illustrative
ETA = 0.9                            # round-trip efficiency


def battery(surplus, deficit, cap):
    """surplus: recoverable PV kWh per hour; deficit: grid import kWh per hour."""
    soc, served = 0.0, 0.0
    p = cap / 2.0
    for s, d in zip(surplus, deficit):
        ch = min(s, p, cap - soc); soc += ch * np.sqrt(ETA)
        dis = min(d, p, soc * np.sqrt(ETA)); soc -= dis / np.sqrt(ETA); served += dis
    return served


rows = []
for code, df in H.groupby("code"):
    s = S.loc[code]
    if not s.has_meter or s.export_share > 0.1:
        continue
    f = s.f_nc if pd.notna(s.f_nc) else 1.0
    years = s.days / 365
    rec = ((df.pot * f - df.pv).clip(lower=0)).where(df.state == "curtailed", 0.0)   # recoverable, shading removed
    deficit = (df["load"] - df.pv).clip(lower=0).fillna(0)
    cap_kw = 0.5 * s.inv
    rec_cap = rec.clip(upper=cap_kw)
    row = dict(code=code, type=s.type, kwp=s.kwp, recoverable_kwh_yr=rec.sum() / years,
               recoverable_kwh_per_kwp_yr=rec.sum() / years / s.kwp,
               value_full_export_thb_yr=rec.sum() / years * BUYBACK,
               share_recovered_cap50=rec_cap.sum() / max(rec.sum(), 1e-9))
    for kwh_per_kwp in (0.5, 1.0, 2.0):
        cap = kwh_per_kwp * s.kwp
        served = battery(rec.fillna(0).values, deficit.values, cap) / years
        row[f"bat{kwh_per_kwp}_kwh_yr"] = served
        row[f"bat{kwh_per_kwp}_share"] = served / max(rec.sum() / years, 1e-9)
        row[f"bat{kwh_per_kwp}_payback_yr"] = cap * BAT_COST / max(served * RETAIL, 1e-9)
    rows.append(row)
M = pd.DataFrame(rows)
M.to_csv("data/mitigation.csv", index=False)
pd.set_option("display.width", 250)
print(M.round(2).to_string())

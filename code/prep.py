"""Turn compact 5-min dumps into hourly frames aligned with the weather convention
(value at hour t = mean over the 12 samples in (t-1h, t])."""
import gzip
import numpy as np
import pandas as pd


def parse_compact(path, default_id=None):
    """Lines: '#ID YYYY-MM-DD' or '#YYYY-MM-DD' headers, then 'HH:MM,pv,meter,use' in W (x1000)."""
    op = gzip.open if path.endswith(".gz") else open
    recs = []
    pid, day = default_id, None
    with op(path, "rt") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                parts = line[1:].split()
                if len(parts) == 2:
                    pid, day = parts
                else:
                    day = parts[0]
                continue
            t, pv, mt, us = line.split(",")
            recs.append((pid, day + " " + t,
                         float(pv) / 1000 if pv else np.nan,
                         float(mt) / 1000 if mt else np.nan,
                         float(us) / 1000 if us else np.nan))
    df = pd.DataFrame(recs, columns=["plant", "time", "pv", "meter", "load"])
    df["time"] = pd.to_datetime(df["time"])
    return df


def to_hourly(df5):
    d = df5.dropna(subset=["pv", "load"], how="all").copy()
    # 5-min stamp t belongs to the hour ending at ceil(t)
    d["hour"] = d["time"].dt.ceil("h")
    g = d.groupby(["plant", "hour"])
    h = g.agg(pv=("pv", "mean"), load=("load", "mean"), meter=("meter", "mean"),
              meter_min=("meter", "min"), n=("pv", "count")).reset_index()
    h = h[h["n"] >= 9]  # need most of the hour present
    h["hour"] = h["hour"].dt.tz_localize("Asia/Bangkok")
    return h

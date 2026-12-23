"""Convert the shared hourly data (CSV) to the pickle that the analysis scripts read."""
import pandas as pd
h = pd.read_csv("data/fleet_hourly.csv.gz")
h["time"] = pd.to_datetime(h["time"])
h.set_index("time").to_pickle("data/fleet_hourly.pkl")
print("data/fleet_hourly.pkl written:", h.shape)

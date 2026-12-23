# Data dictionary

All times are local time, Asia/Bangkok (UTC+07:00). Hourly values are labeled at the end of the hour. Power in kW, energy in kWh.

## fleet_hourly.csv.gz

| Column | Description |
|---|---|
| time | End of the hour |
| code | System code, Table I |
| pv | Measured PV AC power, hourly mean of 5-min records |
| load | Site load, PV output plus net grid import |
| meter | Net grid import, hourly mean (negative = export) |
| meter_min | Minimum 5-min net import within the hour |
| pot | Modeled unconstrained PV AC power, mean of nine orientations with the calibrated loss factor |
| pot_lo, pot_hi | Lower and upper bounds of the potential, Section III-E |
| pot_cs | Clear-sky potential, Section III-D |
| state | night, normal (unconstrained), curtailed, exporting or outage, Section III-C |
| lc, lc_lo, lc_hi | Curtailed power in curtailed hours, potential minus measured PV, with the potential and its bounds |
| lo, lo_lo, lo_hi | Lost power in outage hours, with the potential and its bounds |
| dow | Day of week, 0 = Monday |

## fleet_summary.csv

One row per system. kwp = DC capacity, inv = inverter rating (kW), lat/lon rounded to 0.1°, days = days of record, export_share = share of daylight hours with net export above 0.5 kW, meas/pot = measured and potential energy (kWh), curt = unadjusted curtailed energy, f_nc = non-curtailment factor, and *_pct columns are the percentages of Table V.

## Weather files

site, time, ghi, dni, dhi (W/m², period average ending at time), temp (°C, 2 m), wind (km/h, 10 m). Site keys map to systems through `PL` in `code/fleet.py`.

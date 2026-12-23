"""PV potential model for FusionSolar plants (pvlib, PVWatts-style).

Inputs : hourly satellite irradiance (GHI/DNI/DHI, W/m2, period-average ending at timestamp,
         Asia/Bangkok), ERA5 air temperature (C) and 10 m wind speed (km/h).
Model  : solar position at interval midpoint -> Perez transposition -> IAM (ASHRAE)
         -> PVsyst cell temperature (semi-integrated rooftop, Uc=20, Uv=0)
         -> PVWatts DC (gamma_pdc) x loss factor -> PVWatts inverter, AC clipping.
Free parameters per plant (fitted on unconstrained hours): tilt, azimuth, loss factor.
"""
import numpy as np
import pandas as pd
import pvlib

GAMMA_PDC = -0.0035   # 1/C, typical mono PERC
ETA_INV = 0.98        # nominal inverter efficiency
ALBEDO = 0.20


def load_weather(path):
    w = pd.read_csv(path, parse_dates=["time"])
    w = w.set_index("time")
    w.index = w.index.tz_localize("Asia/Bangkok")
    return w


def solar_geometry(weather, lat, lon, alt=5.0):
    # Open-Meteo radiation is the mean over the preceding hour: use midpoint for sun position
    mid = weather.index - pd.Timedelta(minutes=30)
    sp = pvlib.solarposition.get_solarposition(mid, lat, lon, altitude=alt)
    sp.index = weather.index
    dni_extra = pvlib.irradiance.get_extra_radiation(weather.index)
    am = pvlib.atmosphere.get_relative_airmass(sp["apparent_zenith"])
    return sp, dni_extra, am


def simulate(weather, geom, kwp, inv_kw, tilt, azimuth, loss=0.88):
    sp, dni_extra, am = geom
    poa = pvlib.irradiance.get_total_irradiance(
        tilt, azimuth, sp["apparent_zenith"], sp["azimuth"],
        weather["dni"], weather["ghi"], weather["dhi"],
        dni_extra=dni_extra, airmass=am, albedo=ALBEDO, model="perez")
    aoi = pvlib.irradiance.aoi(tilt, azimuth, sp["apparent_zenith"], sp["azimuth"])
    iam = pvlib.iam.ashrae(aoi, b=0.05)
    eff = (poa["poa_direct"] * iam + poa["poa_diffuse"]).clip(lower=0).fillna(0)
    tcell = pvlib.temperature.pvsyst_cell(poa["poa_global"].fillna(0), weather["temp"],
                                          wind_speed=weather["wind"] / 3.6, u_c=20.0, u_v=0.0)
    pdc = pvlib.pvsystem.pvwatts_dc(eff, tcell, kwp * 1000, GAMMA_PDC) * loss
    pac = pvlib.inverter.pvwatts(pdc, inv_kw * 1000 / ETA_INV, eta_inv_nom=ETA_INV)
    pac = pac.clip(lower=0, upper=inv_kw * 1000).fillna(0)
    return pd.DataFrame({"poa": poa["poa_global"].fillna(0), "tcell": tcell, "pac_kw": pac / 1000})


def fit_orientation(weather, geom, meas_kw, mask, kwp, inv_kw,
                    tilts=range(0, 31, 2), azis=range(90, 271, 10)):
    """Grid-search tilt/azimuth; loss factor solved in closed form (least squares) per pair.
    meas_kw: hourly mean measured PV kW; mask: hours treated as unconstrained."""
    best = None
    y = meas_kw[mask]
    for t in tilts:
        for a in (azis if t > 0 else [180]):
            sim = simulate(weather, geom, kwp, inv_kw, t, a, loss=1.0)["pac_kw"][mask]
            ok = sim > 0.05 * inv_kw
            if ok.sum() < 50:
                continue
            k = float((sim[ok] * y[ok]).sum() / (sim[ok] ** 2).sum())
            rmse = float(np.sqrt(((k * sim[ok] - y[ok]) ** 2).mean()))
            if best is None or rmse < best[0]:
                best = (rmse, t, a, k)
    rmse, t, a, k = best
    return {"tilt": t, "azimuth": a, "loss": k, "rmse_kw": rmse}

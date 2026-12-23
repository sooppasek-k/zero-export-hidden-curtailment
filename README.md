# Monitoring-Based Estimation of Hidden Curtailment Losses in Zero-Export Rooftop Photovoltaic Systems: Evidence from an 18-System Fleet

Code and data for the article

> S. Katruksa and S. Jiriwibhakorn, "Monitoring-Based Estimation of Hidden Curtailment Losses in Zero-Export Rooftop Photovoltaic Systems: Evidence from an 18-System Fleet," submitted to *IEEE Access*, 2026.

**Dataset and code DOI:** [10.5281/zenodo.XXXXXXX](https://doi.org/10.5281/zenodo.XXXXXXX) <!-- replace after the first Zenodo release -->

The repository contains the hourly monitoring and weather data of the 18 rooftop photovoltaic (PV) systems analyzed in the article, the Python code that reconstructs the unconstrained PV potential, classifies each hour and estimates curtailment, and the results of the validation tests.

## Contents

| Folder / file | Content |
|---|---|
| `data/fleet_hourly.csv.gz` | Hourly measured and modeled power of the 18 systems, 1 Aug 2025 to 14 Nov 2026 (162,358 rows) |
| `data/fleet_summary.csv` | One row per system: size, group, energy balance and the values of Table V |
| `data/weather_sat_era5.csv`, `data/weather_fleet13.csv` | Hourly global, direct and diffuse irradiance (Open-Meteo satellite archive) and 2 m air temperature and 10 m wind speed (ERA5) at each site |
| `data/results_calibration.json` | Calibrated lumped loss factor, Table II |
| `code/` | Python scripts, listed below |
| `results/` | Results of the virtual zero-export validation, baseline and ablation study and threshold sensitivity, Tables III and IV and Section IV-D |

The column definitions are given in [`data/README.md`](data/README.md).

## Code

| Script | Purpose | Runs on the shared data |
|---|---|---|
| `make_pickle.py` | Converts `fleet_hourly.csv.gz` to the pickle read by the other scripts | yes |
| `pvmodel.py` | pvlib model chain: solar position, Perez transposition, PVsyst cell temperature, PVWatts DC and inverter models | yes (module) |
| `fleet.py` | Fleet analysis: potential, hourly states, curtailment, non-curtailment factor, Table V | needs 5-min records |
| `xval_export_sites.py` | Independent check of the loss factor at F1 and R9, Section IV-A | yes |
| `mitigation.py` | 50% export cap and battery scenarios, Table VI | yes |
| `fig_fleet.py` | Figures 2 and 4 | yes |
| `virtual_zx.py` | Virtual zero-export validation, baselines, ablations and thresholds, Tables III and IV | needs 5-min records |
| `robust_orientation.py` | Group contrast across orientations, loss factors and leave-one-out tests, Section V-B | needs 5-min records |
| `check_5min.py` | 5-min consistency check of the hour classification, Section IV-B | needs 5-min records |
| `analyze.py`, `prep.py`, `shading.py`, `shading_env.py` | Calibration on the reference systems and preprocessing of the 5-min records | need 5-min records |
| `pvsyst_export.py`, `pvsyst_cmp.py` | Weather export to PVsyst 8.1.7 and comparison with its results, Section VI-C | need PVsyst output |

Run every script from the repository root, for example:

```bash
pip install -r requirements.txt
PYTHONPATH=code python code/make_pickle.py
PYTHONPATH=code python code/xval_export_sites.py
PYTHONPATH=code python code/mitigation.py
PYTHONPATH=code python code/fig_fleet.py
```

The 5-min monitoring records are not included because of their size and because they reveal the daily routine of the households in more detail. They are available from the corresponding author on reasonable request. The results that depend on them are provided in `results/`.

## Privacy

Site names are replaced by codes (C = commercial, O = office, M = market, F = factory, R = residential), coordinates are rounded to 0.1°, and no owner or address information is included. The data are shared with the consent of the system owners.

## Citation

Please cite the article and this dataset; the citation of the dataset is given in [`CITATION.cff`](CITATION.cff).

## License

Code: MIT License, see [`LICENSE`](LICENSE). Data: Creative Commons Attribution 4.0 International (CC BY 4.0), see [`data/LICENSE`](data/LICENSE).

## Contact

Somchat Jiriwibhakorn, Department of Electrical Engineering, School of Engineering, King Mongkut's Institute of Technology Ladkrabang, Bangkok 10520, Thailand (somchat.ji@kmitl.ac.th).

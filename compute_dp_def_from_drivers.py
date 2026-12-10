#!/usr/bin/env python3
"""
Compute Dp_def from its space-weather drivers with the trained HistGBM model.

Dp_def is the production Dp reconstruction. Besides F10.7 and ap (the only drivers of
Dp_est, see compute_dp_est_from_drivers.py) it uses the Dst index, the Mg II core-to-wing
index and four solar radio fluxes. The model is trained by compute_dp_index.py (step 1 of
the pipeline), which saves it to models/dp_def_histgbm.pkl and checks that this script
reproduces its own Dp_def exactly.

Input CSV columns (other columns are ignored)
---------------------------------------------
    time      UTC timestamp, ISO 8601 (e.g. 2024-05-10T03:00:00)
    f107      observed (not 1-AU adjusted) daily F10.7 [sfu]
    ap        3-hourly ap index (hourly values, e.g. from OMNI, also work)
    dst       hourly Dst index [nT]
    mgii      daily Mg II index (Bremen composite)
    f30, f15, f8, f3_2
              optional daily solar radio fluxes [sfu] at 30, 15, 8 and 3.2 cm
              (1, 2, 3.75 and 9.4 GHz; Bremen / Nobeyama). Missing values, or a missing
              column, are estimated from F10.7 with the linear fits used in training.
    ap_daily  optional daily Ap; if omitted, the daily mean of ap rounded to the nearest
              integer is used (equal to CelesTrak's daily Ap on ~94% of days)

Each column has its own cadence: a value applies from its timestamp for one sampling
interval of that column (a day for daily indices, an hour for Dst). Leave cells blank
between values, as in examples/drivers_2024.csv. A missing value gives NaN output, never an
extrapolated one (except for the radio fluxes, see above). Dp_def is computed every hour
from the first to the last input time.

The model uses 27- and 81-day averages of the solar indices, so the first 81 days after the
first row are a spin-up period and are left out of the output (keep them with
--include-spinup).

Usage
-----
    python compute_dp_def_from_drivers.py examples/drivers_2024.csv   # -> examples/drivers_2024_dp_def.csv
    python compute_dp_def_from_drivers.py my_drivers.csv -o my_dp_def.csv

From Python:
    from compute_dp_def_from_drivers import compute_dp_def
    dp = compute_dp_def(f107, ap, dst, mgii, radio_fluxes={"f30": f30, ...})

AI assistance disclosure: Claude (Anthropic) was used to help write, refactor, and document
this script. All technical content has been reviewed by the author.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from compute_dp_est_from_drivers import (
    LAGS_H, f107_ap_features, hold, hourly_grid, load_model, parse_args, predict,
    read_drivers_csv, solar_averages, write_output,
)

MODEL_PATH = Path(__file__).resolve().parent / "models" / "dp_def_histgbm.pkl"
# Input column -> model feature name (radio flux features are named by frequency).
RADIO_FLUX_COLUMNS = {"f30": "f1ghz", "f15": "f2ghz", "f8": "f3_75ghz", "f3_2": "f9_4ghz"}


def compute_dp_def(f107, ap, dst, mgii, radio_fluxes=None, ap_daily=None, times=None, model=None):
    """Hourly Dp_def (pandas Series) from its drivers; NaN where a driver is missing.

    All drivers are pandas Series indexed by UTC time, each at its own cadence.
    radio_fluxes maps any of 'f30', 'f15', 'f8', 'f3_2' to a Series; missing values
    and fluxes are estimated from F10.7 as in training. times is the output grid (default:
    every hour from the first to the last input time). The first 81 days of the grid are
    spin-up (partial moving averages): give at least that much history.
    """
    bundle = model if model is not None else load_model(MODEL_PATH)
    radio_fluxes = radio_fluxes or {}
    unknown = set(radio_fluxes) - set(RADIO_FLUX_COLUMNS)
    if unknown:
        raise ValueError(f"unknown radio flux(es) {sorted(unknown)}; expected {list(RADIO_FLUX_COLUMNS)}")
    times = hourly_grid(f107, ap, dst, mgii) if times is None else pd.DatetimeIndex(times)

    features = f107_ap_features(f107, ap, ap_daily, times)
    f107_h = features["f107"].to_numpy()

    for column, name in RADIO_FLUX_COLUMNS.items():
        flux = (hold(radio_fluxes[column], times).to_numpy(dtype=float, copy=True) if column in radio_fluxes
                else np.full(len(times), np.nan))
        fill = np.isnan(flux) & ~np.isnan(f107_h)
        if fill.any():
            flux[fill] = bundle["radio_flux_fill"][name].predict(f107_h[fill].reshape(-1, 1))
        flux_h = pd.Series(flux, index=times)
        features[name] = flux_h
        features.update(solar_averages(flux_h, name))

    mgii_h = hold(mgii, times)
    features["mgii_index"] = mgii_h
    features.update(solar_averages(mgii_h, "mgii_index"))

    dst_h = hold(dst, times)
    features["dst"] = dst_h
    features["dst_min_24h"] = dst_h.rolling(window=24, min_periods=1).min()
    features["dst_min_48h"] = dst_h.rolling(window=48, min_periods=1).min()
    for lag in LAGS_H:
        features[f"dst_lag_{lag}h"] = dst_h.shift(lag)

    return predict(bundle, features, times).rename("dp_def")


def main():
    args = parse_args(__doc__, MODEL_PATH, "time, f107, ap, dst, mgii[, f30, f15, f8, f3_2, ap_daily]")
    d = read_drivers_csv(args.input, ["time", "f107", "ap", "dst", "mgii"],
                         [*RADIO_FLUX_COLUMNS, "ap_daily"])
    absent = [c for c in RADIO_FLUX_COLUMNS if c not in d]
    if absent:
        print(f"Note: no {', '.join(absent)} column(s); estimating them from F10.7.")
    dp = compute_dp_def(d["f107"], d["ap"], d["dst"], d["mgii"],
                        radio_fluxes={c: d[c] for c in RADIO_FLUX_COLUMNS if c in d},
                        ap_daily=d.get("ap_daily"), model=load_model(args.model))
    write_output(dp, args.input, args.output, args.include_spinup)


if __name__ == "__main__":
    main()

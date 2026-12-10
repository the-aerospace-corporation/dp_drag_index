#!/usr/bin/env python3
"""
Compute Dp_est from its space-weather drivers (F10.7 and ap) with the trained HistGBM model.

A minimal, standalone example of using the Dp_est reconstruction: its only drivers are the
observed daily F10.7 solar radio flux and the 3-hourly ap geomagnetic index. The model is
trained by compute_dp_index.py (step 1 of the pipeline), which saves it to
models/dp_est_histgbm.pkl and checks that this script reproduces its own Dp_est exactly.
compute_dp_def_from_drivers.py does the same for Dp_def, which needs more drivers.

Input CSV columns (other columns are ignored)
---------------------------------------------
    time      UTC timestamp, ISO 8601 (e.g. 2024-05-10T03:00:00)
    f107      observed (not 1-AU adjusted) daily F10.7 [sfu]
    ap        3-hourly ap index (hourly values, e.g. from OMNI, also work)
    ap_daily  optional daily Ap; if omitted, the daily mean of ap rounded to the nearest
              integer is used (equal to CelesTrak's daily Ap on ~94% of days)

Each column has its own cadence: a value applies from its timestamp for one sampling
interval of that column (a day for f107, 3 h for 3-hourly ap). Leave cells blank between
values, as in examples/drivers_2024.csv. A missing value (or a blank where a value is due)
gives NaN output, never an extrapolated one. Dp_est is computed every hour from the first to
the last input time.

The model uses 27- and 81-day averages of F10.7, so the first 81 days after the first row
are a spin-up period and are left out of the output (keep them with --include-spinup).

Usage
-----
    python compute_dp_est_from_drivers.py examples/drivers_2024.csv   # -> examples/drivers_2024_dp_est.csv
    python compute_dp_est_from_drivers.py my_drivers.csv -o my_dp_est.csv

From Python:
    from compute_dp_est_from_drivers import compute_dp_est
    dp = compute_dp_est(f107, ap)   # pandas Series indexed by UTC time -> hourly Dp_est Series

AI assistance disclosure: Claude (Anthropic) was used to help write, refactor, and document
this script. All technical content has been reviewed by the author.
"""

import argparse
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

MODEL_PATH = Path(__file__).resolve().parent / "models" / "dp_est_histgbm.pkl"
SPINUP = pd.Timedelta(days=81)  # longest moving average in the feature sets
EWMA_HALFLIFES_H = (8, 24)
LAGS_H = (3, 6, 12, 24)


def load_model(path=MODEL_PATH):
    """Load a model bundle saved by compute_dp_index.py (model, feature names, metadata)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run compute_dp_index.py (step 1) to train and save it.")
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    if bundle["sklearn_version"] != sklearn.__version__:
        warnings.warn(f"Model was saved with scikit-learn {bundle['sklearn_version']} but "
                      f"{sklearn.__version__} is installed; predictions may differ or fail.")
    return bundle


def hourly_grid(*series):
    """Every hour from the first to the last time in any of the series."""
    start = min(s.index[0] for s in series).floor("h")
    end = max(s.index[-1] for s in series)
    return pd.date_range(start, end, freq="h")


def hold(series, times):
    """Put a driver series onto the output times.

    Each value applies from its timestamp for one sampling interval of the series (its
    median spacing). Times not covered by a value -- before the first one, after the last
    one, or in a gap -- are NaN.
    """
    s = series.astype(float).dropna().sort_index()
    if len(s) < 2:
        raise ValueError(f"'{series.name}' needs at least two values")
    interval = s.index.to_series().diff().median()
    times = pd.DatetimeIndex(times)
    held = s.reindex(times, method="ffill")
    last_time = pd.Series(s.index, index=s.index).reindex(times, method="ffill")
    age = pd.Series(times, index=times) - last_time
    return held.where(age < interval)


def solar_averages(daily_h, name):
    """Trailing 27- and 81-day means of an hourly-held daily solar index."""
    return {
        f"{name}_27day": daily_h.rolling(window=27 * 24, min_periods=1).mean(),
        f"{name}_81day": daily_h.rolling(window=81 * 24, min_periods=1).mean(),
    }


def f107_ap_features(f107, ap, ap_daily, times):
    """F10.7 and ap features on the hourly times, computed exactly as compute_dp_index.py does."""
    f107_h = hold(f107, times)
    ap_h = hold(ap, times)
    if ap_daily is None:
        ap_daily_h = np.floor(ap_h.groupby(ap_h.index.normalize()).transform("mean") + 0.5)
    else:
        ap_daily_h = hold(ap_daily, times)

    features = {"f107": f107_h, **solar_averages(f107_h, "f107"), "ap": ap_daily_h, "ap_hourly": ap_h}
    for hl in EWMA_HALFLIFES_H:
        features[f"ap_ewma_{hl}h"] = ap_h.ewm(halflife=hl, min_periods=1).mean()
    for lag in LAGS_H:
        features[f"ap_hourly_lag_{lag}h"] = ap_h.shift(lag)
    return features


def predict(bundle, features, times):
    """Apply a model bundle to a dict of hourly features; NaN wherever a feature is missing."""
    X = np.column_stack([np.asarray(features[name], dtype=float) for name in bundle["feature_names"]])
    dp = np.full(len(X), np.nan)
    valid = ~np.isnan(X).any(axis=1)
    dp[valid] = bundle["model"].predict(X[valid])
    return pd.Series(dp, index=pd.DatetimeIndex(times))


def compute_dp_est(f107, ap, ap_daily=None, times=None, model=None):
    """Hourly Dp_est (pandas Series) from F10.7 and ap; NaN where a driver is missing.

    f107, ap and ap_daily are pandas Series indexed by UTC time, each at its own cadence.
    times is the output grid (default: every hour from the first to the last input time).
    The first 81 days of the grid are spin-up (partial moving averages): give at least
    that much history before the period of interest.
    """
    bundle = model if model is not None else load_model()
    times = hourly_grid(f107, ap) if times is None else pd.DatetimeIndex(times)
    return predict(bundle, f107_ap_features(f107, ap, ap_daily, times), times).rename("dp_est")


def read_drivers_csv(path, required, optional=()):
    """Read the driver columns of a CSV into a dict of Series (blank cells dropped per column)."""
    df = pd.read_csv(path, comment="#")
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing column(s) {sorted(missing)}; "
                         f"expected time, {', '.join(c for c in required if c != 'time')}")
    df.index = pd.to_datetime(df["time"])
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    return {col: df[col].dropna() for col in [*required, *optional] if col in df.columns and col != "time"}


def write_output(dp, input_path, output, include_spinup):
    """Drop the spin-up period (unless asked not to) and write dp to CSV."""
    if not include_spinup:
        dp = dp[dp.index >= dp.index[0] + SPINUP]
        if dp.empty:
            raise SystemExit("Input spans less than the 81-day spin-up; give more history "
                             "or use --include-spinup.")
    out = Path(output) if output else Path(input_path).with_name(f"{Path(input_path).stem}_{dp.name}.csv")
    dp.to_frame().to_csv(out, index_label="time", float_format="%.4f", date_format="%Y-%m-%dT%H:%M:%S")
    print(f"Wrote {len(dp)} hourly {dp.name} values ({dp.index[0]} to {dp.index[-1]}; "
          f"{int(dp.isna().sum())} NaN, max {dp.max():.2f}) to {out}")


def parse_args(doc, model_path, columns):
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", help=f"CSV with columns {columns}")
    parser.add_argument("-o", "--output", help="output CSV (default: <input>_<index>.csv)")
    parser.add_argument("--model", default=str(model_path), help=f"model file (default: {model_path.relative_to(model_path.parents[1])})")
    parser.add_argument("--include-spinup", action="store_true", help="also write the first 81 days")
    return parser.parse_args()


def main():
    args = parse_args(__doc__, MODEL_PATH, "time, f107, ap[, ap_daily]")
    d = read_drivers_csv(args.input, ["time", "f107", "ap"], ["ap_daily"])
    dp = compute_dp_est(d["f107"], d["ap"], ap_daily=d.get("ap_daily"), model=load_model(args.model))
    write_output(dp, args.input, args.output, args.include_spinup)


if __name__ == "__main__":
    main()

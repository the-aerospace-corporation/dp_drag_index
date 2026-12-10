"""
Step 1 of the Dp pipeline: compute the Planetary Satellite Drag Index.

Builds Dp_sat from the orbital decay of the solarcycle_tles population, fits the
HistGBM space-weather reconstructions Dp_def and Dp_est, writes
dp_timeseries_longterm.csv.gz, validates the index against the independent
random_debris_2024 population, and produces the core paper figures. Also provides the
shared functions (TLE loading, SMA correction, consensus, scale-factor fit) that the
later pipeline steps import.

Intermediate results are cached on disk in cache/ (see the README, "Caching"), so
repeated runs skip expensive upstream computation.

AI assistance disclosure: Claude (Anthropic) was used to help write, refactor, and document
this script. All technical content has been reviewed by the author.

Dp PIPELINE
===========
0. Correct raw TLE-derived SMA for storm-time tracking/OD errors (see ENABLE_SMA_CORRECTION):
   isotonic regression (PAVA) + linear interpolation across flagged violation blocks. Passive
   objects' SMA must be non-increasing; naive positive-da/dt filtering keeps a spurious dip but
   discards its compensating correction, overstating storm-time decay. This instead only
   modifies points inside an actual monotonicity violation, leaving genuine (even sharp,
   storm-time) decay completely untouched -- see isotonic_correct_with_interpolation for the
   full rationale.
1. a_dot = d(alt)/dt [km/day], decay-only (a_dot<0), filtered by dt (10min-10d) and
   |a_dot|<1 km/day (see ENABLE_QUALITY_FILTERS). Computed from the corrected SMA (step 0).
2. a_dot_n = a_dot / (density * sqrt(sma*mu))  -- removes altitude dependence. Time units
   are made consistent (a_dot converted from km/day to km/s; sqrt(sma*mu) is in km^2/s), so
   a_dot_n is in km^2/kg: an effective ballistic coefficient C_D*A/m scaled by rho/rho_ref.
3. a_dot_ns = a_dot_n / s, where s_i(t) is the per-satellite scale factor mapping the
   Dp index onto that satellite's own trajectory response:

       a_dot_n_i(t) ~= s_i(t) * Dp(t)

   s_i is NEGATIVE by construction. a_dot_n < 0 for a decaying object, so dividing by a
   negative s makes a_dot_ns positive and puts it on the same (positive) scale as Dp.
   |s_i| is the satellite's drag sensitivity in a_dot_n units per Dp unit and absorbs
   its ballistic coefficient; the sign just records that the object loses altitude as
   Dp rises. How s_i is obtained depends on NORMALIZATION_MODE:
     iterative : s_i(t) fit (log-space) against the evolving cross-satellite Dp
                 consensus -- see calibrate_scale_factors_iterative. Production mode.
     rolling   : 30-day rolling geometric mean of |a_dot_n| (per satellite, local)
     global    : geometric mean of |a_dot_n| over the satellite's own full history
   The rolling/global modes scale each satellite in isolation with a positive scale, so
   their consensus is negative and carries no absolute scale; rescale_c_to_dp flips its
   sign and maps it onto 0-10 after the fact. The iterative mode yields Dp directly.
4. Dp_sat = weighted median (or mean, see CONSENSUS_MODE) of a_dot_ns across satellites,
   clipped at 0 (drag cannot accelerate a passive object). With s_i < 0 the consensus of
   a_dot_ns IS the index -- there is no sign flip or rescaling left to apply.
5. The overall level of Dp_sat is pinned by DP_ANCHOR_PERCENTILE / DP_ANCHOR_VALUE: the
   99.9th percentile of Dp_sat is exactly 10. The fit determines s_i only up to one
   common multiplicative factor, and this anchor is the gauge choice that fixes it, so
   it is the only place the 0-10 scale is set. Because s_i is fit against the anchored
   Dp, no conversion constant is exported: a_dot_n is recovered as s_i * Dp.
6. Dp_def / Dp_est = HistGBM(space weather features) fit to Dp_sat, using the 'combined' or
   'minimal' feature set respectively -- see DP_MODEL_TYPE for which is "production". HistGBM
   was selected over linear/polynomial candidates on held-out storm/quiet data. Both
   models are saved to models/ and applied to new driver data by
   compute_dp_est_from_drivers.py and compute_dp_def_from_drivers.py.
"""

import os
import gzip
import io
import json
import math
import pickle
import hashlib
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from sklearn.linear_model import LinearRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import r2_score
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from multiprocessing import Pool, cpu_count

import plotly.graph_objects as go
from plotly.subplots import make_subplots


plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.axisbelow'] = True

MU = 398600.4418
R_E = 6378.15
SECONDS_PER_DAY = 86400.0
KM2_TO_M2 = 1e6  # a_dot_n is computed in km^2/kg; figures show m^2/kg

NORMALIZATION_MODE = 'iterative'  # 'rolling' | 'global' | 'iterative'
USE_LOG_NORMALIZATION = True
ITERATIVE_MAX_ITER = 10
ITERATIVE_TOL = 1e-4

CONSENSUS_MODE = 'weighted_median'  # 'weighted_median' | 'weighted_mean'

# The 0-10 Dp scale is defined by a single anchor: the DP_ANCHOR_PERCENTILE-th percentile
# of Dp equals DP_ANCHOR_VALUE. Per-satellite scale factors are fit against the anchored
# Dp, so this is the only place the absolute scale of the index is set.
DP_ANCHOR_PERCENTILE = 99.9
DP_ANCHOR_VALUE = 10.0

DP_MODEL_TYPE = 'Dp_def'  # 'Dp_def' (HistGBM combined feature set) | 'Dp_est' (HistGBM minimal feature set)

ENABLE_TIME_VARYING_BC = True
TIME_VARYING_BC_WINDOW_DAYS = 60

ENABLE_SMA_CORRECTION = True
SMA_CORRECTION_ATOL_KM = 1e-6

MIN_ALTITUDE_KM = 300
ENABLE_QUALITY_FILTERS = True
MIN_DT_MINUTES = 10.0
MAX_DT_DAYS = 10.0
MAX_DECAY_RATE_KM_PER_DAY = 1.0

ANALYSIS_WINDOW_START = None
ANALYSIS_WINDOW_END = None
MIN_POINTS_IN_WINDOW = 50

PLOT_INDIVIDUAL_SATELLITES = False
SAMPLE_SATELLITE_ID = "39452"

# If True, permanently delete TLE files in data/tles/solarcycle_tles/ for objects that do
# not pass the filters above. This is a one-off data-curation step (the shipped population
# has already been pruned), so it is off by default to keep runs free of side effects.
PRUNE_UNUSED_TLES = False

# -----------------------------------------------------------------------------
# CACHE SETTINGS
# -----------------------------------------------------------------------------

CACHE_VERSION = "v6"  # v6: gzipped TLE files, loaded in sorted order; v5: SW-All.csv century fix, no extrapolation
# Check for environment variable to disable caching
REBUILD_CACHE = os.environ.get('DISABLE_CACHE', '').lower() in ('1', 'true', 'yes')
SKIP_SLOW_PERMUTATION_IMPORTANCE = False

# -----------------------------------------------------------------------------
# CACHE HELPERS
# -----------------------------------------------------------------------------

def _json_default(obj):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return {'__ndarray__': True, 'shape': obj.shape, 'dtype': str(obj.dtype)}
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    return str(obj)


def _file_signature(path):
    path = Path(path)
    if not path.exists():
        return {'path': str(path), 'exists': False}
    stat = path.stat()
    return {
        'path': str(path),
        'exists': True,
        'size': stat.st_size,
        'mtime_ns': stat.st_mtime_ns,
    }


def make_cache_key(name, payload):
    blob = json.dumps(
        {'name': name, 'version': CACHE_VERSION, 'payload': payload},
        sort_keys=True,
        default=_json_default,
    ).encode("utf-8")
    digest = hashlib.sha256(blob).hexdigest()[:16]
    return f"{name}_{digest}.pkl"


def get_cache_dir():
    cache_dir = Path(__file__).parent / "cache"
    cache_dir.mkdir(exist_ok=True)
    return cache_dir


def cache_load(name, payload):
    if REBUILD_CACHE:
        print(f"  [cache bypass] {name}")
        return None
    path = get_cache_dir() / make_cache_key(name, payload)
    if path.exists():
        print(f"  [cache hit] {name}")
        with open(path, "rb") as f:
            return pickle.load(f)
    print(f"  [cache miss] {name}")
    return None


def cache_save(name, payload, obj):
    if REBUILD_CACHE:
        # When caching is disabled, don't save
        return obj
    path = get_cache_dir() / make_cache_key(name, payload)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    return obj


def cached(name, payload, compute_fn):
    obj = cache_load(name, payload)
    if obj is not None:
        return obj
    obj = compute_fn()
    return cache_save(name, payload, obj)


def pipeline_config_signature():
    return {
        'NORMALIZATION_MODE': NORMALIZATION_MODE,
        'USE_LOG_NORMALIZATION': USE_LOG_NORMALIZATION,
        'ITERATIVE_MAX_ITER': ITERATIVE_MAX_ITER,
        'ITERATIVE_TOL': ITERATIVE_TOL,
        'CONSENSUS_MODE': CONSENSUS_MODE,
        'DP_ANCHOR_PERCENTILE': DP_ANCHOR_PERCENTILE,
        'DP_ANCHOR_VALUE': DP_ANCHOR_VALUE,
        'DP_MODEL_TYPE': DP_MODEL_TYPE,
        'ENABLE_TIME_VARYING_BC': ENABLE_TIME_VARYING_BC,
        'TIME_VARYING_BC_WINDOW_DAYS': TIME_VARYING_BC_WINDOW_DAYS,
        'ENABLE_SMA_CORRECTION': ENABLE_SMA_CORRECTION,
        'SMA_CORRECTION_ATOL_KM': SMA_CORRECTION_ATOL_KM,
        'MIN_ALTITUDE_KM': MIN_ALTITUDE_KM,
        'ENABLE_QUALITY_FILTERS': ENABLE_QUALITY_FILTERS,
        'MIN_DT_MINUTES': MIN_DT_MINUTES,
        'MAX_DT_DAYS': MAX_DT_DAYS,
        'MAX_DECAY_RATE_KM_PER_DAY': MAX_DECAY_RATE_KM_PER_DAY,
        'ANALYSIS_WINDOW_START': ANALYSIS_WINDOW_START.isoformat() if ANALYSIS_WINDOW_START else None,
        'ANALYSIS_WINDOW_END': ANALYSIS_WINDOW_END.isoformat() if ANALYSIS_WINDOW_END else None,
        'MIN_POINTS_IN_WINDOW': MIN_POINTS_IN_WINDOW,
    }


def array_hash(arr):
    arr = np.asarray(arr)
    arr = np.nan_to_num(arr, nan=9.87654321e123)
    return hashlib.sha256(arr.astype(np.float64).tobytes()).hexdigest()[:16]

# ============================================================================
# DATA LOADING
# ============================================================================

# CelesTrak F10.7_DATA_TYPE codes kept as observations: OBS (observed) and INT (interpolated
# across short gaps in the observed record). PRD / PRM rows are daily / monthly predictions.
SW_OBSERVED_DATA_TYPES = ('OBS', 'INT')
SW_RECORD_START_YEAR = 1957  # SW-All.csv starts on 1957-10-01


def read_sw_all_csv(sw_file, observed_only=True):
    """Read CelesTrak SW-All.csv with a correct 'datetime' column, in chronological order.

    Dates may be ISO (YYYY-MM-DD, as CelesTrak publishes them) or m/d/yy (as in the copy
    shipped here). Two-digit years are resolved against the start of the record: 57-99 are
    19xx and 00-56 are 20xx. (Python's %y instead maps 00-68 to 2000-2068, which would move
    the 1957-1968 observations to 2057-2068.) The rows must then be strictly increasing in
    time, which is checked.

    With observed_only=True (the default) prediction rows (PRD/PRM) are dropped, so no
    forecast values can enter the features. All pipeline steps read the file through here.
    """
    df = pd.read_csv(sw_file)
    df.columns = [str(c).replace("﻿", "").strip() for c in df.columns]
    dates = df['DATE'].astype(str).str.strip()
    if dates.str.contains('-').all():
        df['datetime'] = pd.to_datetime(dates, format='%Y-%m-%d')
    else:
        mdy = dates.str.split('/', expand=True).astype(int)
        pivot = SW_RECORD_START_YEAR % 100
        year = np.where(mdy[2] >= pivot, 1900 + mdy[2], 2000 + mdy[2])
        df['datetime'] = pd.to_datetime(pd.DataFrame({'year': year, 'month': mdy[0], 'day': mdy[1]}))

    if not (df['datetime'].diff().dropna() > pd.Timedelta(0)).all():
        raise ValueError(f"{sw_file}: dates are not strictly increasing after parsing; "
                         f"check the DATE column format")

    if observed_only:
        df = df[df['F10.7_DATA_TYPE'].isin(SW_OBSERVED_DATA_TYPES)]
    return df.reset_index(drop=True)


def load_sw_data(sw_file):
    print(f"  Loading: {sw_file}")
    sw_df = read_sw_all_csv(sw_file)
    sw_df.set_index('datetime', inplace=True)
    sw_df = sw_df.rename(columns={
        'F10.7_OBS': 'f107', 'F10.7_ADJ': 'f10.7_adj',
        'F10.7_OBS_CENTER81': 'f107_81day', 'AP_AVG': 'ap'
    })
    print(f"  [ok] Loaded {len(sw_df)} daily records from {sw_df.index[0].date()} to {sw_df.index[-1].date()}")
    return sw_df


def load_sw_data_3hour(sw_file):
    print(f"  Loading: {sw_file}")
    sw_df = read_sw_all_csv(sw_file).rename(columns={'datetime': 'date'})

    ap_records, f107_records = [], []
    for _, row in sw_df.iterrows():
        date = row['date']
        for i in range(1, 9):
            dt = date + pd.Timedelta(hours=(i - 1) * 3 + 1.5)
            ap_records.append({'datetime': dt, 'ap': row[f'AP{i}']})
            f107_records.append({
                'datetime': dt,
                'f10.7_obs': row.get('F10.7_OBS', np.nan),
                'f107_81day': row.get('F10.7_OBS_CENTER81', np.nan)
            })

    ap_df = pd.DataFrame(ap_records).set_index('datetime')
    f107_df = pd.DataFrame(f107_records).set_index('datetime')
    sw_timeseries = ap_df.join(f107_df)
    sw_timeseries.sort_index(inplace=True)
    print(f"  [ok] Loaded {len(sw_timeseries)} 3-hourly records")
    return sw_timeseries


def load_bremen_solar_flux(bremen_file='solar_flux_history_bremen.txt'):
    df = pd.read_csv(
        bremen_file, sep=r'\s+', skiprows=10, header=None,
        names=['frac_year', 'month', 'day', 'f1ghz', 'f2ghz', 'f3_75ghz', 'f9_4ghz']
    )
    df['year'] = df['frac_year'].astype(int)
    df['datetime'] = pd.to_datetime(df[['year', 'month', 'day']])
    df.set_index('datetime', inplace=True)
    df.sort_index(inplace=True)
    df.replace(0, np.nan, inplace=True)
    print(f"  [ok] Loaded Bremen: {len(df)} records")
    return df


def load_mgii_index(mgii_file='MgII_composite_bremen.txt'):
    df = pd.read_csv(
        mgii_file, sep=r'\s+', comment=';', header=None,
        names=['frac_year', 'month', 'day', 'mgii_index', 'uncertainty', 'source_id']
    )
    df['year'] = df['frac_year'].astype(int)
    df['datetime'] = pd.to_datetime(df[['year', 'month', 'day']])
    df.set_index('datetime', inplace=True)
    df.sort_index(inplace=True)
    print(f"  [ok] Loaded Mg II: {len(df)} records")
    return df


TLE_SUFFIXES = ('.txt.gz', '.txt')  # gzip-compressed (as distributed) or plain TLE text


def tle_files(tle_dir):
    """The TLE files in tle_dir as {sat_id: path}, sorted by sat_id.

    Files are named <NORAD id>.txt.gz (as distributed) or <NORAD id>.txt; if both exist
    for an object, the plain .txt is used. The fixed order keeps results independent of
    the order in which the filesystem lists the files.
    """
    files = {}
    for path in sorted(Path(tle_dir).iterdir()):
        for suffix in TLE_SUFFIXES:
            if path.name.endswith(suffix):
                sat_id = path.name[:-len(suffix)]
                if sat_id not in files or suffix == '.txt':
                    files[sat_id] = path
                break
    return dict(sorted(files.items()))


def tle_file(tle_dir, sat_id):
    """Path of sat_id's TLE file in tle_dir (.txt or .txt.gz), or None if there is none."""
    for suffix in reversed(TLE_SUFFIXES):
        path = Path(tle_dir) / f"{sat_id}{suffix}"
        if path.exists():
            return path
    return None


def open_text(path):
    """Open a text file for reading, decompressing it if its name ends in .gz."""
    return gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path, 'r')


def uncompressed_size(path):
    """Size in bytes of a file's contents, read from the gzip trailer for .gz files."""
    path = Path(path)
    if not path.name.endswith('.gz'):
        return path.stat().st_size
    with open(path, 'rb') as f:
        f.seek(-4, io.SEEK_END)
        return int.from_bytes(f.read(4), 'little')  # ISIZE: size mod 2**32


def _parse_tle_file(tle_file, min_points=50):
    """Parse one TLE file (.txt or .txt.gz) into a {times, sma, ecc, inc} dict, or None if
    it has fewer than min_points usable (strictly increasing epoch) records."""
    try:
        with open_text(tle_file) as f:
            lines = [line.strip() for line in f.readlines()]
    except OSError:
        return None

    times, smas, eccs, incs = [], [], [], []
    i = 0
    while i < len(lines) - 1:
        line1, line2 = lines[i], lines[i + 1]
        if line1.startswith('1 ') and line2.startswith('2 '):
            epoch_str = line1[18:32].strip()
            year = int(epoch_str[0:2]) + (1900 if int(epoch_str[0:2]) >= 57 else 2000)
            day_of_year = float(epoch_str[2:])
            times.append(datetime(year, 1, 1) + timedelta(days=day_of_year - 1))

            n = float(line2[52:63].strip()) * 2 * math.pi / 86400.0
            smas.append((MU / (n * n)) ** (1.0 / 3.0))
            eccs.append(float('0.' + line2[26:33].strip()))
            incs.append(float(line2[8:16].strip()))
            i += 2
        else:
            i += 1

    if len(times) < min_points:
        return None

    order = np.argsort(times)
    times_sorted = [times[j] for j in order]
    smas_sorted = np.array(smas)[order]
    eccs_sorted = np.array(eccs)[order]
    incs_sorted = np.array(incs)[order]

    keep = np.concatenate([[True], np.diff([t.timestamp() for t in times_sorted]) > 0])
    if np.sum(keep) < min_points:
        return None

    return {
        'times': [t for t, k in zip(times_sorted, keep) if k],
        'sma': smas_sorted[keep],
        'ecc': eccs_sorted[keep],
        'inc': incs_sorted[keep],
    }


def load_satellites(tle_dir, min_points=50):
    satellites = {}
    for sat_id, path in tle_files(tle_dir).items():
        data = _parse_tle_file(path, min_points=min_points)
        if data is not None:
            satellites[sat_id] = data

    print(f"  [ok] Loaded {len(satellites)} satellites")
    return satellites


def load_satellite_from_dirs(sat_id, tle_dirs, min_points=50):
    """Look up a single satellite's TLE data by id, trying each directory in tle_dirs in
    order (e.g. the main solarcycle_tles population, then a query_tles fallback for
    satellites of interest that were queried separately and never joined the main corpus)."""
    for tle_dir in tle_dirs:
        path = tle_file(tle_dir, sat_id)
        if path is not None:
            data = _parse_tle_file(path, min_points=min_points)
            if data is not None:
                print(f"  [ok] Loaded satellite {sat_id} from {tle_dir}")
                return data
    return None


def restrict_satellites_to_window(satellites, window_start, window_end, min_points=50):
    if window_start is None and window_end is None:
        return satellites

    trimmed = {}
    for sat_id, data in satellites.items():
        times = np.array(data['times'])
        mask = np.ones(len(times), dtype=bool)
        if window_start is not None:
            mask &= (times >= window_start)
        if window_end is not None:
            mask &= (times <= window_end)
        if np.sum(mask) < min_points:
            continue
        trimmed[sat_id] = {
            'times': [t for t, m in zip(data['times'], mask) if m],
            'sma': data['sma'][mask],
            'ecc': data['ecc'][mask],
            'inc': data['inc'][mask],
        }

    print(f"  Restricted to window [{window_start}, {window_end}]: "
          f"{len(trimmed)}/{len(satellites)} satellites retain >= {min_points} TLEs")
    return trimmed

# ============================================================================
# SMA CORRECTION
# ============================================================================

def _time_weights(t_seconds):
    n = len(t_seconds)
    gaps = np.diff(t_seconds)
    weights = np.empty(n)
    weights[0], weights[-1] = gaps[0], gaps[-1]
    weights[1:-1] = (gaps[:-1] + gaps[1:]) / 2
    return weights


def isotonic_correct_with_interpolation(times, smas, atol_km=SMA_CORRECTION_ATOL_KM):
    t_seconds = np.array([(t - times[0]).total_seconds() for t in times])
    n = len(t_seconds)
    if n < 2:
        return np.asarray(smas, dtype=float).copy()

    weights = _time_weights(t_seconds)
    iso = IsotonicRegression(increasing=False, out_of_bounds='clip')
    fitted = iso.fit_transform(t_seconds, smas, sample_weight=weights)

    corrected = fitted.copy()
    i = 0
    while i < n - 1:
        if abs(fitted[i + 1] - fitted[i]) <= atol_km:
            j = i
            while j < n - 1 and abs(fitted[j + 1] - fitted[j]) <= atol_km:
                j += 1
            before, after = i - 1, j + 1
            if before >= 0 and after < n:
                t0, v0 = t_seconds[before], corrected[before]
                t1, v1 = t_seconds[after], corrected[after]
                if t1 > t0:
                    frac = (t_seconds[i:j + 1] - t0) / (t1 - t0)
                    corrected[i:j + 1] = v0 + frac * (v1 - v0)
            i = j + 1
        else:
            i += 1

    return corrected


def correct_satellites_sma(satellites, atol_km=SMA_CORRECTION_ATOL_KM):
    n_touched_total, n_points_total = 0, 0
    for sat_id, data in satellites.items():
        smas = data['sma']
        corrected = isotonic_correct_with_interpolation(data['times'], smas, atol_km=atol_km)
        n_touched_total += int(np.sum(np.abs(corrected - smas) > atol_km))
        n_points_total += len(smas)
        data['sma'] = corrected

    pct = 100 * n_touched_total / n_points_total if n_points_total else 0.0
    print(f"  [ok] SMA correction applied: {n_touched_total}/{n_points_total} points modified "
          f"({pct:.2f}%) across {len(satellites)} satellites")
    return satellites

# ============================================================================
# CORE COMPUTATION
# ============================================================================

def dens_expo(h):
    """Reference density [kg/m^3] at altitude h [km] from the piecewise-exponential
    US Standard Atmosphere 1976 table (Vallado). Accepts a scalar or an ndarray.

    This is the single source of the reference density: prop_with_dp.py imports it so the
    Dp drag surrogate uses exactly the normalization the scale factors were fit with.
    """
    params = [
        (0,25,0,1.225,7.249),(25,30,25,3.899e-2,6.349),(30,40,30,1.774e-2,6.682),
        (40,50,40,3.972e-3,7.554),(50,60,50,1.057e-3,8.382),(60,70,60,3.206e-4,7.714),
        (70,80,70,8.77e-5,6.549),(80,90,80,1.905e-5,5.799),(90,100,90,3.396e-6,5.382),
        (100,110,100,5.297e-7,5.877),(110,120,110,9.661e-8,7.263),(120,130,120,2.438e-8,9.473),
        (130,140,130,8.484e-9,12.636),(140,150,140,3.845e-9,16.149),(150,180,150,2.07e-9,22.523),
        (180,200,180,5.464e-10,29.74),(200,250,200,2.789e-10,37.105),(250,300,250,7.248e-11,45.546),
        (300,350,300,2.418e-11,53.628),(350,400,350,9.518e-12,53.298),(400,450,400,3.725e-12,58.515),
        (450,500,450,1.585e-12,60.828),(500,600,500,6.967e-13,63.822),(600,700,600,1.454e-13,71.835),
        (700,800,700,3.614e-14,88.667),(800,900,800,1.17e-14,124.64),(900,1000,900,5.245e-15,181.05),
        (1000,np.inf,1000,3.019e-15,268.0)
    ]

    if isinstance(h, np.ndarray):
        rho = np.zeros_like(h)
        for h_base, h_top, h0, rho0, H in params:
            mask = (h >= h_base) & (h < h_top)
            rho[mask] = rho0 * np.exp(-(h[mask] - h0) / H)
        return rho
    # Scalar path (called once per force evaluation by the propagator): math.exp is much
    # cheaper than np.exp on a Python float.
    for h_base, h_top, h0, rho0, H in params:
        if h_base <= h < h_top:
            return rho0 * math.exp(-(h - h0) / H)
    return params[-1][3] * math.exp(-(h - params[-1][2]) / params[-1][4])


def _decay_norm_factor(altitudes):
    smas = altitudes + R_E
    d_ref = dens_expo(altitudes) * 1e9         # kg/m^3 -> kg/km^3
    norm_factor = d_ref * np.sqrt(smas * MU)   # kg/km^3 * km^2/s = kg/(km s)
    norm_factor[norm_factor == 0] = 1.0
    return norm_factor


def _compute_a_dot_n_raw(times, smas):
    raw_rates, rate_times, rate_altitudes = [], [], []
    altitudes = smas - R_E

    for i in range(len(times) - 1):
        dt_days = (times[i + 1] - times[i]).total_seconds() / 86400
        if dt_days <= 0:
            continue
        if ENABLE_QUALITY_FILTERS and not ((MIN_DT_MINUTES / 1440.0) < dt_days < MAX_DT_DAYS):
            continue
        rate = (altitudes[i + 1] - altitudes[i]) / dt_days
        if rate >= 0:
            continue
        if ENABLE_QUALITY_FILTERS and not (np.abs(rate) < MAX_DECAY_RATE_KM_PER_DAY and altitudes[i] >= MIN_ALTITUDE_KM):
            continue
        rate_times.append(times[i] + (times[i + 1] - times[i]) / 2)
        raw_rates.append(rate)
        rate_altitudes.append(altitudes[i])

    if len(raw_rates) < 10:
        return [], np.array([]), np.array([]), np.array([])

    raw_rates = np.array(raw_rates)
    rate_altitudes = np.array(rate_altitudes)
    norm_factor = _decay_norm_factor(rate_altitudes)
    a_dot_n = (raw_rates / SECONDS_PER_DAY) / norm_factor   # (km/s) / (kg/(km s)) = km^2/kg

    return rate_times, raw_rates, a_dot_n, rate_altitudes


def compute_satellite_a_dot_ns(times, smas, use_rolling=True, window_days=30):
    rate_times, _, a_dot_n, _ = _compute_a_dot_n_raw(times, smas)
    if len(a_dot_n) == 0:
        return [], np.array([])

    if USE_LOG_NORMALIZATION:
        if use_rolling:
            df = pd.DataFrame(
                {'a_dot_n': a_dot_n},
                index=pd.to_datetime([t.timestamp() for t in rate_times], unit='s')
            )
            df['log_abs'] = np.log(np.abs(df['a_dot_n']) + 1e-20)
            rolling_scale = np.exp(df['log_abs'].rolling(
                window=f'{window_days}D', center=True, min_periods=1).mean().values)
            a_dot_ns = a_dot_n / rolling_scale
        else:
            global_scale = np.exp(np.mean(np.log(np.abs(a_dot_n[a_dot_n < 0]) + 1e-20)))
            a_dot_ns = a_dot_n / global_scale
    else:
        global_mean = np.mean(a_dot_n[a_dot_n < 0])
        global_std = np.std(a_dot_n[a_dot_n < 0])
        a_dot_ns = (a_dot_n - global_mean) / max(global_std, 1e-10)

    return rate_times, a_dot_ns


def _interp_and_weight(rate_times, values, t_grid):
    t_seconds = np.array([(t - t_grid[0]).total_seconds() for t in rate_times])
    grid_seconds = np.array([(t - t_grid[0]).total_seconds() for t in t_grid])
    interp = np.interp(grid_seconds, t_seconds, values, left=np.nan, right=np.nan)

    idx_after = np.searchsorted(t_seconds, grid_seconds)
    idx_clip = np.clip(idx_after, 1, len(t_seconds) - 1)
    gap_hours = np.where(
        idx_after == 0, np.abs(grid_seconds - t_seconds[0]) / 3600.0,
        np.where(
            idx_after >= len(t_seconds), np.abs(grid_seconds - t_seconds[-1]) / 3600.0,
            (t_seconds[idx_clip] - t_seconds[idx_clip - 1]) / 3600.0
        )
    )
    weights = 1.0 / (gap_hours + 0.1)
    return interp, weights


def _process_satellite(args):
    sat_id, data, t_grid, use_rolling = args
    rate_times, a_dot_ns = compute_satellite_a_dot_ns(data['times'], data['sma'], use_rolling=use_rolling)
    if len(a_dot_ns) < 10:
        return None
    interp, weights = _interp_and_weight(rate_times, a_dot_ns, t_grid)
    return sat_id, interp, weights


def _process_satellite_raw(args):
    sat_id, data, t_grid = args
    rate_times, _, a_dot_n, _ = _compute_a_dot_n_raw(data['times'], data['sma'])
    if len(a_dot_n) < 10:
        return None
    interp, weights = _interp_and_weight(rate_times, a_dot_n, t_grid)
    return sat_id, interp, weights


def _weighted_median(values, weights):
    """Weighted median, averaging the two central values when the cumulative weight
    lands exactly on half.

    Taking only the lower weighted median -- the first index whose prefix weight reaches
    half -- makes the estimator depend on sort direction: with an even number of equally
    weighted contributors the crossing is exact, and then median(-x) != -median(x). That
    matters here because the consensus is formed from per-satellite signals whose sign
    convention is a choice, so averaging the straddling pair keeps the index independent
    of it. Where the crossing is strict (the generic case, including any irregular TLE
    cadence) the two indices coincide and this is the plain lower weighted median.
    """
    order = np.argsort(values)
    values_sorted, weights_sorted = values[order], weights[order]
    cum_weights = np.cumsum(weights_sorted)
    half = 0.5 * cum_weights[-1]
    last = len(values_sorted) - 1
    # The crossing has to be compared with a tolerance, not exactly. With equally
    # weighted contributors the prefix sum reaches half exactly in real arithmetic, but
    # np.cumsum lands an ulp or two off, which is enough to push searchsorted one index
    # over and pick a different order statistic depending on sort direction. A few ulps
    # of the total weight is far below any real weight difference, so this is inert
    # whenever the crossing is genuinely strict.
    tol = 4.0 * np.finfo(float).eps * np.abs(cum_weights[-1])
    lo = min(int(np.searchsorted(cum_weights, half - tol, side='left')), last)
    hi = min(int(np.searchsorted(cum_weights, half + tol, side='right')), last)
    return 0.5 * (values_sorted[lo] + values_sorted[hi])


def _weighted_consensus(data_matrix, weight_matrix, mode=None):
    mode = mode or CONSENSUS_MODE
    valid_cols = ~np.all(np.isnan(data_matrix), axis=0)
    data_clean = data_matrix[:, valid_cols]
    weights_clean = weight_matrix[:, valid_cols]

    row_means = np.nanmean(data_clean, axis=1, keepdims=True)
    data_filled = np.where(np.isnan(data_clean), row_means, data_clean)

    if mode == 'weighted_mean':
        weight_sums = np.sum(weights_clean, axis=0)
        with np.errstate(invalid='ignore', divide='ignore'):
            consensus_clean = np.sum(data_filled * weights_clean, axis=0) / weight_sums
        zero_weight = weight_sums <= 0
        if np.any(zero_weight):
            consensus_clean[zero_weight] = np.mean(data_filled[:, zero_weight], axis=0)
    elif mode == 'weighted_median':
        consensus_clean = np.zeros(data_filled.shape[1])
        for t_idx in range(data_filled.shape[1]):
            time_weights = weights_clean[:, t_idx]
            weight_sum = np.sum(time_weights)
            consensus_clean[t_idx] = (
                _weighted_median(data_filled[:, t_idx], time_weights)
                if weight_sum > 0 else np.median(data_filled[:, t_idx])
            )
    else:
        raise ValueError(f"Unknown CONSENSUS_MODE: {mode!r}")

    consensus = np.full(data_matrix.shape[1], np.nan)
    consensus[valid_cols] = consensus_clean
    return consensus


def _centered_moving_sum(matrix, half_window):
    n_time = matrix.shape[1]
    csum = np.cumsum(matrix, axis=1)
    csum_pad = np.concatenate([np.zeros((matrix.shape[0], 1)), csum], axis=1)
    idx = np.arange(n_time)
    left = np.maximum(0, idx - half_window)
    right = np.minimum(n_time - 1, idx + half_window)
    return csum_pad[:, right + 1] - csum_pad[:, left]


def _dp_anchor_factor(dp):
    """Common factor that puts `dp` onto the published 0-10 scale.

    After dividing by the returned factor, the DP_ANCHOR_PERCENTILE-th percentile of
    `dp` is exactly DP_ANCHOR_VALUE. This is the single place the absolute level of the
    index is fixed; everything upstream is determined only up to a common factor.
    """
    valid = dp[~np.isnan(dp)]
    if len(valid) == 0:
        return 1.0
    anchor = np.percentile(valid, DP_ANCHOR_PERCENTILE)
    return (anchor / DP_ANCHOR_VALUE) if anchor > 0 else 1.0


def report_dp_range(dp, label="Dp"):
    """Print the range of a Dp series and how much of it the Dp = 0 floor absorbed."""
    dp = np.asarray(dp, dtype=float)
    valid = ~np.isnan(dp)
    n_total = int(np.sum(valid))
    if n_total == 0:
        print(f"\n  {label}: no valid samples")
        return
    anchor = np.percentile(dp[valid], DP_ANCHOR_PERCENTILE)
    n_zero = int(np.sum((dp == 0) & valid))
    print(f"\n  {label} on the 0-{DP_ANCHOR_VALUE:.0f} scale:")
    print(f"    Dp = 0: no net decay; Dp = {DP_ANCHOR_VALUE:.0f}: "
          f"{DP_ANCHOR_PERCENTILE}th percentile drag (anchor = {anchor:.3f})")
    print(f"    Range: [{np.nanmin(dp):.2f}, {np.nanmax(dp):.2f}]")
    if n_zero > 0:
        print(f"    [warn] {n_zero}/{n_total} ({100 * n_zero / n_total:.2f}%) samples sit at "
              f"the Dp = 0 floor (consensus showed no net decay)")
    else:
        print(f"    [ok] No samples clipped at the Dp = 0 floor")


def _dp_from_scales(data_matrix, weight_matrix, scale_matrix, mode=None):
    """Combine per-satellite a_dot_n and scale factors into an anchored Dp series.

    s_i(t) is defined by  a_dot_n_i(t) ~= s_i(t) * Dp(t)  with s_i < 0, so each
    satellite's scaled signal a_dot_ns_i = a_dot_n_i / s_i is positive and already on
    the Dp scale. The consensus of those signals therefore IS the index: no sign flip
    and no rescaling remain.

    Negative consensus values are clipped to 0: drag cannot accelerate a passive object,
    so a negative drag index is not a meaningful quantity.

    Returns (Dp, a_dot_ns, scale_matrix), with the common level rescaled so that
    percentile(Dp, DP_ANCHOR_PERCENTILE) == DP_ANCHOR_VALUE. scale_matrix carries the
    matching factor, which keeps a_dot_n = s * a_dot_ns exact.
    """
    a_dot_ns = data_matrix / scale_matrix  # positive: a_dot_n < 0 and s < 0
    dp = _weighted_consensus(a_dot_ns, weight_matrix, mode=mode)
    dp = np.where(dp < 0, 0.0, dp)  # NaN-preserving: NaN < 0 is False
    factor = _dp_anchor_factor(dp)
    return dp / factor, a_dot_ns / factor, scale_matrix * factor


def calibrate_scale_factors_iterative(
    sat_a_dot_n, sat_time_weights,
    max_iter=ITERATIVE_MAX_ITER, tol=ITERATIVE_TOL,
    enable_time_varying=ENABLE_TIME_VARYING_BC,
    window_days=TIME_VARYING_BC_WINDOW_DAYS
):
    """Fit per-satellite scale factors s_i(t) against the cross-satellite Dp consensus.

    Alternates two steps until the scale factors stop moving:
      1. Dp = anchored consensus of the scaled signals a_dot_ns_i = a_dot_n_i / s_i.
      2. |s_i(t)| = weighted geometric mean of |a_dot_n_i| / Dp over a centered window.

    s_i is negative throughout (see _dp_from_scales), which keeps a_dot_ns and Dp on the
    same positive scale. |s_i(t)| is that satellite's drag sensitivity in a_dot_n per Dp
    unit, and its trajectory response is recovered as s_i * Dp -- no sign flip and no
    consensus-to-index conversion constant.

    Returns (Dp, sat_a_dot_ns, scale_factor_dict).
    """
    sat_ids = list(sat_a_dot_n.keys())
    data_matrix = np.array([sat_a_dot_n[sid] for sid in sat_ids])
    weight_matrix = np.array([sat_time_weights[sid] for sid in sat_ids])
    n_sats, n_time = data_matrix.shape
    inrange = ~np.isnan(data_matrix)

    if enable_time_varying:
        half_window = max(1, round(window_days * 24)) // 2
    else:
        half_window = n_time

    # Bootstrap each satellite from the geometric mean of its own |a_dot_n|. Only the
    # relative spread between satellites matters: the common level is reset immediately
    # by the Dp anchor, which is what leaves the anchor as the sole definition of scale.
    bootstrap_magnitude = np.ones(n_sats)
    for i in range(n_sats):
        neg_vals = data_matrix[i][data_matrix[i] < 0]
        if len(neg_vals) > 0:
            bootstrap_magnitude[i] = np.exp(np.mean(np.log(np.abs(neg_vals) + 1e-20)))

    # s_i < 0: a_dot_n is negative for a decaying object, so a negative scale is what
    # puts a_dot_ns = a_dot_n / s_i on the same positive scale as Dp.
    scale_matrix = np.tile(-bootstrap_magnitude[:, None], (1, n_time))
    Dp, sat_a_dot_ns, scale_matrix = _dp_from_scales(data_matrix, weight_matrix, scale_matrix)

    mode_str = f"time-varying, {window_days}d window" if enable_time_varying else "constant per satellite"
    print(f"  Calibrating {n_sats} per-satellite scale factors against Dp "
          f"(iterative, log-space fit, {mode_str}, max_iter={max_iter}, tol={tol:.1e})...")

    for iteration in range(max_iter):
        # |s_i(t)| = |a_dot_n_i| / Dp, fit in log space over a centered window.
        valid = (~np.isnan(data_matrix) & ~np.isnan(Dp)[None, :]
                 & (data_matrix < 0) & (Dp > 0)[None, :])

        # No epsilon on Dp: the mask already guarantees Dp > 0, and Dp is order 1-10.
        # |a_dot_n| keeps its epsilon because it can be genuinely tiny (order 1e-6 km^2/kg
        # down, and smaller still for high-altitude objects).
        log_dp = np.log(np.where(Dp > 0, Dp, 1.0))
        log_ratio = np.where(
            valid,
            np.log(np.abs(data_matrix) + 1e-20) - log_dp[None, :],
            0.0
        )
        weight_masked = np.where(valid, weight_matrix, 0.0)

        count_sum = _centered_moving_sum(valid.astype(float), half_window)
        weight_sum = _centered_moving_sum(weight_masked, half_window)
        numer_sum = _centered_moving_sum(weight_masked * log_ratio, half_window)

        guard_ok = (count_sum >= 10) & (weight_sum > 1e-30)
        with np.errstate(invalid='ignore', divide='ignore'):
            s_magnitude = np.exp(numer_sum / np.where(weight_sum > 0, weight_sum, 1.0))
        update_mask = guard_ok & np.isfinite(s_magnitude) & (s_magnitude > 0)
        # The log-space fit recovers |s_i|; the sign is fixed at negative by convention.
        new_scale_matrix = np.where(update_mask, -s_magnitude, scale_matrix)

        Dp_new, sat_a_dot_ns_new, new_scale_matrix = _dp_from_scales(
            data_matrix, weight_matrix, new_scale_matrix
        )

        max_rel_change = (
            np.max(np.abs(new_scale_matrix - scale_matrix)[inrange] /
                   np.maximum(np.abs(scale_matrix)[inrange], 1e-30))
            if np.any(inrange) else 0.0
        )
        both_valid = ~np.isnan(Dp) & ~np.isnan(Dp_new)
        max_dp_change = np.max(np.abs(Dp_new - Dp)[both_valid]) if np.any(both_valid) else 0.0

        scale_matrix, Dp, sat_a_dot_ns = new_scale_matrix, Dp_new, sat_a_dot_ns_new

        n_sats_updated = np.sum(np.any(update_mask & inrange, axis=1))
        print(f"    Iteration {iteration + 1}/{max_iter}: {n_sats_updated}/{n_sats} satellites "
              f"recalibrated, max relative d_scale = {max_rel_change:.2e}, "
              f"max |d_Dp| = {max_dp_change:.2e}")

        if max_rel_change < tol:
            print(f"  [ok] Converged after {iteration + 1} iteration(s) (tol={tol:.1e})")
            break
    else:
        print(f"  [warn] Reached max_iter={max_iter} without converging below tol={tol:.1e}")

    if np.any(inrange):
        abs_scale = np.abs(scale_matrix[inrange])
        print(f"  Scale factor magnitude |s| [a_dot_n per Dp unit]: "
              f"min={np.min(abs_scale):.3e}, "
              f"median={np.median(abs_scale):.3e}, "
              f"max={np.max(abs_scale):.3e}  (s itself is negative)")

    if enable_time_varying:
        drift_ratios = [np.max(vals) / np.min(vals) for i in range(n_sats)
                        if len(vals := np.abs(scale_matrix[i, inrange[i]])) > 0]
        if drift_ratios:
            print(f"  Time-varying BC drift: median max/min scale ratio per satellite = "
                  f"{np.median(drift_ratios):.3f} (1.0 = no drift captured)")

    sat_a_dot_ns_dict = {sid: sat_a_dot_ns[i] for i, sid in enumerate(sat_ids)}
    scale_factor_dict = {sid: scale_matrix[i] for i, sid in enumerate(sat_ids)}
    return Dp, sat_a_dot_ns_dict, scale_factor_dict


def precompute_satellite_interpolants(satellites, t_grid, n_processes=None):
    n_processes = n_processes or max(1, cpu_count() - 1)
    print(f"  Processing {len(satellites)} satellites into cached interpolants using {n_processes} processes...")
    args_list = [(sat_id, data, t_grid) for sat_id, data in satellites.items()]
    with Pool(processes=n_processes) as pool:
        results = pool.map(_process_satellite_raw, args_list)

    sat_a_dot_n, sat_time_weights = {}, {}
    for result in results:
        if result is not None:
            sat_id, a_dot_n_interp, time_weights = result
            sat_a_dot_n[sat_id] = a_dot_n_interp
            sat_time_weights[sat_id] = time_weights
    print(f"  [ok] Prepared raw interpolants for {len(sat_a_dot_n)} satellites")
    return sat_a_dot_n, sat_time_weights


def compute_dp_from_satellites(satellites, t_grid, return_individual=False, n_processes=None, mode=NORMALIZATION_MODE):
    """Compute Dp_sat on t_grid from a satellite population.

    Always returns Dp on the anchored 0-10 scale, whichever NORMALIZATION_MODE is in use.
    With return_individual=True, also returns each satellite's scaled signal
    a_dot_ns = a_dot_n / s -- positive, on the Dp scale -- and its scale factor s(t) < 0,
    so that a_dot_n = s * a_dot_ns and a_dot_n ~= s * Dp. The legacy 'rolling'/'global'
    modes do not expose a per-satellite s, and return None for it.
    """
    n_processes = n_processes or max(1, cpu_count() - 1)
    print(f"  Processing {len(satellites)} satellites using {n_processes} processes...")

    if mode == 'iterative':
        args_list = [(sat_id, data, t_grid) for sat_id, data in satellites.items()]
        with Pool(processes=n_processes) as pool:
            results = pool.map(_process_satellite_raw, args_list)

        sat_a_dot_n, sat_time_weights = {}, {}
        for result in results:
            if result is not None:
                sat_id, a_dot_n_interp, time_weights = result
                sat_a_dot_n[sat_id] = a_dot_n_interp
                sat_time_weights[sat_id] = time_weights
        print(f"  [ok] Processed {len(sat_a_dot_n)} satellites with valid data")

        Dp, sat_a_dot_ns, scale_factors = calibrate_scale_factors_iterative(
            sat_a_dot_n, sat_time_weights)
        return (Dp, sat_a_dot_ns, scale_factors) if return_individual else Dp

    # Legacy 'rolling'/'global': each satellite's scale is fit in isolation, so the
    # consensus carries no absolute scale and has to be mapped onto 0-10 afterwards.
    use_rolling = (mode == 'rolling')
    args_list = [(sat_id, data, t_grid, use_rolling) for sat_id, data in satellites.items()]
    with Pool(processes=n_processes) as pool:
        results = pool.map(_process_satellite, args_list)

    # These legacy scales are positive, so the signals here are still decay-signed
    # (negative). rescale_c_to_dp flips the sign; the returned per-satellite signals are
    # flipped to match, so a_dot_ns is positive in every mode.
    sat_decay_signal, sat_time_weights = {}, {}
    for result in results:
        if result is not None:
            sat_id, decay_signal_interp, time_weights = result
            sat_decay_signal[sat_id] = decay_signal_interp
            sat_time_weights[sat_id] = time_weights
    print(f"  [ok] Processed {len(sat_decay_signal)} satellites with valid data")

    sat_ids = list(sat_decay_signal.keys())
    data_matrix = np.array([sat_decay_signal[sid] for sid in sat_ids])
    weight_matrix = np.array([sat_time_weights[sid] for sid in sat_ids])
    c = _weighted_consensus(data_matrix, weight_matrix)
    Dp, factor = rescale_c_to_dp(c)
    sat_a_dot_ns = {sid: -vals / factor for sid, vals in sat_decay_signal.items()}

    return (Dp, sat_a_dot_ns, None) if return_individual else Dp

# ============================================================================
# SPACE WEATHER / FEATURES
# ============================================================================

DAILY_RECORD_SPAN = pd.Timedelta(days=1)
HOURLY_RECORD_SPAN = pd.Timedelta(hours=1)


def reindex_within_record(series, t_grid, method, record_span):
    """Put a time-indexed input series onto t_grid, NaN outside the series' own record.

    pandas' reindex(method=...) extrapolates past the ends of the data: 'nearest' repeats
    the first record before it and the last record after it, and 'ffill' repeats the last
    record indefinitely. That would silently drive the models with made-up inputs (for
    example, a whole year of a single repeated OMNI hour before OMNI starts). Here each
    record covers record_span from its timestamp ('ffill', daily files) or +-record_span/2
    around it ('nearest', hourly files); grid points outside the record are set to NaN.
    Inside the record the result is exactly series.reindex(t_grid, method=method).
    """
    aligned = series.reindex(t_grid, method=method)
    grid = pd.DatetimeIndex(t_grid)
    first, last = series.index[0], series.index[-1]
    if method == 'nearest':
        half = record_span / 2
        outside = (grid < first - half) | (grid > last + half)
    elif method == 'ffill':
        outside = (grid < first) | (grid >= last + record_span)
    else:
        raise ValueError(f"Unsupported method: {method!r}")
    return aligned.where(~np.asarray(outside))


def align_space_weather_to_grid(sw_df, bremen_df, mgii_df, t_grid, bremen_models=None):
    sw_aligned = {}
    for col in ['f107', 'ap', 'f107_81day']:
        if col in sw_df.columns:
            sw_aligned[col] = reindex_within_record(sw_df[col], t_grid, 'ffill', DAILY_RECORD_SPAN).values
    for col in ['f1ghz', 'f2ghz', 'f3_75ghz', 'f9_4ghz']:
        if col in bremen_df.columns:
            sw_aligned[col] = reindex_within_record(bremen_df[col], t_grid, 'ffill', DAILY_RECORD_SPAN).values
    if 'mgii_index' in mgii_df.columns:
        sw_aligned['mgii_index'] = reindex_within_record(
            mgii_df['mgii_index'], t_grid, 'ffill', DAILY_RECORD_SPAN).values

    fitted_models = {}
    if 'f107' in sw_aligned:
        for bremen_col in ['f1ghz', 'f2ghz', 'f3_75ghz', 'f9_4ghz']:
            if bremen_col not in sw_aligned:
                continue
            bremen_vals = sw_aligned[bremen_col].copy()
            f107_vals = sw_aligned['f107']

            if bremen_models and bremen_col in bremen_models:
                model = bremen_models[bremen_col]
            else:
                valid_mask = ~(np.isnan(bremen_vals) | np.isnan(f107_vals))
                if np.sum(valid_mask) > 100:
                    model = LinearRegression()
                    model.fit(f107_vals[valid_mask].reshape(-1, 1), bremen_vals[valid_mask])
                    fitted_models[bremen_col] = model
                else:
                    model = None

            if model is not None:
                missing_mask = np.isnan(bremen_vals) & ~np.isnan(f107_vals)
                if np.sum(missing_mask) > 0:
                    bremen_vals[missing_mask] = model.predict(f107_vals[missing_mask].reshape(-1, 1))
                    sw_aligned[bremen_col] = bremen_vals

    for col in ['f107', 'mgii_index', 'f1ghz', 'f2ghz', 'f3_75ghz', 'f9_4ghz']:
        if col in sw_aligned:
            series = pd.Series(sw_aligned[col], index=t_grid)
            sw_aligned[f'{col}_27day'] = series.rolling(window=27 * 24, min_periods=1).mean().values
            sw_aligned[f'{col}_81day'] = series.rolling(window=81 * 24, min_periods=1).mean().values

    return sw_aligned, (fitted_models if not bremen_models else None)


OMNI_FILE = Path(__file__).parent / "data" / "space_weather" / "omni2_hourly_longterm.lst"
OMNI_FILL_VALUES = {'dst': 99999, 'ap': 999, 'f107': 999.9}
GEOMAG_LAG_HOURS = [3, 6, 12, 24]


def load_omni2_data(omni_file=OMNI_FILE):
    col_names = ['year', 'doy', 'hour', 'dst', 'ap', 'f107', 'ae', 'lyman_alpha']
    df = pd.read_csv(omni_file, sep=r'\s+', names=col_names, header=None)
    for col, fill in OMNI_FILL_VALUES.items():
        df.loc[df[col] >= fill, col] = np.nan
    df['datetime'] = (
        pd.to_datetime(df['year'] * 1000 + df['doy'], format='%Y%j')
        + pd.to_timedelta(df['hour'], unit='h')
    )
    df.set_index('datetime', inplace=True)
    df.sort_index(inplace=True)
    return df


def build_geomag_features(omni_df, t_grid):
    dst_series = reindex_within_record(omni_df['dst'], t_grid, 'nearest', HOURLY_RECORD_SPAN)
    ap_series = reindex_within_record(omni_df['ap'], t_grid, 'nearest', HOURLY_RECORD_SPAN)

    features = {
        'dst': dst_series.values,
        'dst_min_24h': dst_series.rolling(window=24, min_periods=1).min().values,
        'dst_min_48h': dst_series.rolling(window=48, min_periods=1).min().values,
        'ap_hourly': ap_series.values,
        'ap_ewma_8h': ap_series.ewm(halflife=8, min_periods=1).mean().values,
        'ap_ewma_24h': ap_series.ewm(halflife=24, min_periods=1).mean().values,
    }
    for lag_h in GEOMAG_LAG_HOURS:
        features[f'dst_lag_{lag_h}h'] = dst_series.shift(lag_h).values
        features[f'ap_hourly_lag_{lag_h}h'] = ap_series.shift(lag_h).values
    return features


def precompute_feature_dicts(sw_df, bremen_df, mgii_df, omni_df, t_grid, bremen_models=None):
    sw_aligned, fitted_bremen_models = align_space_weather_to_grid(
        sw_df, bremen_df, mgii_df, t_grid, bremen_models=bremen_models
    )
    geomag = build_geomag_features(omni_df, t_grid)
    feature_dict = {**sw_aligned, **geomag}
    return feature_dict, fitted_bremen_models


HISTGBM_MINIMAL_FEATURES = (
    ['f107', 'f107_27day', 'f107_81day']
    + ['ap', 'ap_hourly', 'ap_ewma_8h', 'ap_ewma_24h']
    + [f'ap_hourly_lag_{h}h' for h in GEOMAG_LAG_HOURS]
)

FEATURE_TO_STREAM = {
    'f107': 'F10.7', 'f107_27day': 'F10.7', 'f107_81day': 'F10.7',
    'ap': 'ap', 'ap_hourly': 'ap', 'ap_ewma_8h': 'ap', 'ap_ewma_24h': 'ap',
    'dst': 'Dst', 'dst_min_24h': 'Dst', 'dst_min_48h': 'Dst',
    'mgii_index': 'Mg_II', 'mgii_index_27day': 'Mg_II', 'mgii_index_81day': 'Mg_II',
    'f1ghz': 'F30', 'f1ghz_27day': 'F30', 'f1ghz_81day': 'F30',
    'f2ghz': 'F15', 'f2ghz_27day': 'F15', 'f2ghz_81day': 'F15',
    'f3_75ghz': 'F8', 'f3_75ghz_27day': 'F8', 'f3_75ghz_81day': 'F8',
    'f9_4ghz': 'F3.19', 'f9_4ghz_27day': 'F3.19', 'f9_4ghz_81day': 'F3.19',
}
for _lag_h in GEOMAG_LAG_HOURS:
    FEATURE_TO_STREAM[f'dst_lag_{_lag_h}h'] = 'Dst'
    FEATURE_TO_STREAM[f'ap_hourly_lag_{_lag_h}h'] = 'ap'


def count_input_streams(feature_names):
    return len({FEATURE_TO_STREAM.get(name, name) for name in feature_names})


def fit_histgbm_from_feature_dict(feature_dict, t_grid, dp_target, feature_set='combined', compute_importance=True):
    if feature_set == 'minimal':
        feature_names = list(HISTGBM_MINIMAL_FEATURES)
    else:
        sw_feature_names = [name for name in [
            'f107', 'f107_27day', 'f107_81day', 'ap',
            'f1ghz', 'f1ghz_27day', 'f1ghz_81day',
            'f2ghz', 'f2ghz_27day', 'f2ghz_81day',
            'f3_75ghz', 'f3_75ghz_27day', 'f3_75ghz_81day',
            'f9_4ghz', 'f9_4ghz_27day', 'f9_4ghz_81day',
            'mgii_index', 'mgii_index_27day', 'mgii_index_81day'
        ] if name in feature_dict]
        feature_names = (
            sw_feature_names
            + ['dst', 'dst_min_24h', 'dst_min_48h', 'ap_ewma_8h', 'ap_ewma_24h']
            + [f'dst_lag_{h}h' for h in GEOMAG_LAG_HOURS]
            + [f'ap_hourly_lag_{h}h' for h in GEOMAG_LAG_HOURS]
        )

    X = np.column_stack([feature_dict[name] for name in feature_names])
    valid = ~(np.isnan(dp_target) | np.any(np.isnan(X), axis=1))

    model = HistGradientBoostingRegressor(
        max_depth=4, max_iter=300, learning_rate=0.05,
        l2_regularization=1.0, random_state=0
    )
    model.fit(X[valid], dp_target[valid])

    dp_pred = np.full(len(t_grid), np.nan)
    valid_pred = ~np.any(np.isnan(X), axis=1)
    dp_pred[valid_pred] = model.predict(X[valid_pred])
    r2 = r2_score(dp_target[valid], model.predict(X[valid]))

    feature_importances = None
    if compute_importance:
        importances = permutation_importance(
            model, X[valid], dp_target[valid],
            n_repeats=5, random_state=0, scoring='r2', n_jobs=-1
        ).importances_mean
        feature_importances = dict(zip(feature_names, importances))

    return dp_pred, feature_importances, r2, model, feature_names


def rescale_c_to_dp(c):
    """Map a consensus signal in arbitrary units onto the anchored 0-10 Dp scale.

    Only the legacy 'rolling'/'global' normalization modes need this: they scale each
    satellite in isolation with a positive scale, so their consensus is decay-signed and
    carries no absolute scale of its own. The production 'iterative' mode uses a negative
    s_i fit against Dp directly, so its consensus already IS the index and there is
    nothing to flip or convert.

    Returns (Dp_sat, factor), where factor is the divisor applied. factor stays internal
    to this module: downstream code recovers a trajectory response as s * Dp rather than
    by undoing this rescaling.
    """
    drag = -np.asarray(c, dtype=float)
    valid_mask = ~np.isnan(drag)
    n_negative = int(np.sum((drag < 0) & valid_mask))
    n_total = int(np.sum(valid_mask))

    drag = np.where(drag < 0, 0.0, drag)
    factor = _dp_anchor_factor(drag)
    Dp_sat = drag / factor

    print(f"\n  Scaling consensus c onto Dp_sat (0-{DP_ANCHOR_VALUE:.0f}):")
    print(f"    Anchor: {DP_ANCHOR_PERCENTILE}th percentile of clip(-c, 0) = "
          f"{factor * DP_ANCHOR_VALUE:.6e}")
    if n_negative > 0:
        print(f"    [warn] Clipped {n_negative}/{n_total} ({100 * n_negative / n_total:.2f}%) "
              f"negative values to Dp = 0")

    return Dp_sat, factor

# ============================================================================
# SAMPLE SATELLITE LEAVE-ONE-OUT VALIDATION
# ============================================================================

def _fit_single_satellite_scale_against_dp(
    a_dot_n, weights, dp,
    enable_time_varying=ENABLE_TIME_VARYING_BC,
    window_days=TIME_VARYING_BC_WINDOW_DAYS
):
    """Fit one satellite's scale factor s(t) against an existing, fixed Dp series.

    Same log-space fit as calibrate_scale_factors_iterative, for a single satellite:
    |s| = |a_dot_n| / Dp averaged over a centered window, so that a_dot_n ~= s * Dp.
    The returned s is negative, matching the sign convention in _dp_from_scales. Window
    positions with too little data fall back to the globally-fit magnitude.
    """
    n_time = len(a_dot_n)
    dp = np.asarray(dp, dtype=float)
    valid = ~np.isnan(a_dot_n) & ~np.isnan(dp) & (a_dot_n < 0) & (dp > 0)
    log_dp = np.log(np.where(dp > 0, dp, 1.0))
    log_ratio = np.where(valid, np.log(np.abs(a_dot_n) + 1e-20) - log_dp, 0.0)
    weight_masked = np.where(valid, weights, 0.0)

    weight_sum_global = np.sum(weight_masked)
    global_magnitude = (np.exp(np.sum(weight_masked * log_ratio) / weight_sum_global)
                        if weight_sum_global > 0 else 1.0)

    half_window = (max(1, round(window_days * 24)) // 2) if enable_time_varying else n_time
    count_sum = _centered_moving_sum(valid.astype(float)[None, :], half_window)[0]
    weight_sum = _centered_moving_sum(weight_masked[None, :], half_window)[0]
    numer_sum = _centered_moving_sum((weight_masked * log_ratio)[None, :], half_window)[0]

    guard_ok = (count_sum >= 10) & (weight_sum > 1e-30)
    with np.errstate(invalid='ignore', divide='ignore'):
        s_magnitude = np.exp(numer_sum / np.where(weight_sum > 0, weight_sum, 1.0))

    usable = guard_ok & np.isfinite(s_magnitude) & (s_magnitude > 0)
    return -np.where(usable, s_magnitude, global_magnitude)


def run_sample_satellite_validation(satellites, t_grid, sat_id, mode=NORMALIZATION_MODE):
    if mode != 'iterative':
        print(f"  [warn] Sample satellite validation only supported for mode='iterative' (got {mode!r}); skipping")
        return None
    if sat_id not in satellites:
        print(f"  [warn] Sample satellite {sat_id!r} not found among loaded satellites; skipping")
        return None

    holdout_satellites = {sid: data for sid, data in satellites.items() if sid != sat_id}

    # Extend the grid to cover sat_id's own time range (it may run later -- or earlier -- than
    # the main population), so the held-out Dp / interpolation below aren't clamped to a
    # stale boundary value outside the main t_grid.
    _, _, t_grid = build_t_grid_from_satellites({**holdout_satellites, sat_id: satellites[sat_id]})

    print(f"  Recomputing consensus Dp with {sat_id} excluded from the fit "
          f"({len(holdout_satellites)}/{len(satellites)} satellites)...")
    Dp_loo = compute_dp_from_satellites(holdout_satellites, t_grid, return_individual=False, mode='iterative')

    data = satellites[sat_id]
    rate_times, raw_rates, a_dot_n, rate_altitudes = _compute_a_dot_n_raw(data['times'], data['sma'])
    if len(a_dot_n) < 10:
        print(f"  [warn] Sample satellite {sat_id} has too few valid decay-rate samples; skipping")
        return None

    a_dot_n_grid, weights_grid = _interp_and_weight(rate_times, a_dot_n, t_grid)
    scale_grid = _fit_single_satellite_scale_against_dp(a_dot_n_grid, weights_grid, Dp_loo)

    grid_seconds = np.array([(t - t_grid[0]).total_seconds() for t in t_grid])
    rate_seconds = np.array([(t - t_grid[0]).total_seconds() for t in rate_times])
    dp_at_rates = np.interp(rate_seconds, grid_seconds, Dp_loo, left=np.nan, right=np.nan)
    scale_at_rates = np.interp(rate_seconds, grid_seconds, scale_grid, left=np.nan, right=np.nan)

    # a_dot_n = s * Dp with s < 0, then back out of the altitude normalization into km/day.
    norm_factor = _decay_norm_factor(rate_altitudes)
    a_dot_pred = dp_at_rates * scale_at_rates * norm_factor * SECONDS_PER_DAY   # km/s -> km/day

    n_valid = int(np.sum(~np.isnan(a_dot_pred)))
    print(f"  [ok] Sample satellite validation ({sat_id}): {n_valid}/{len(rate_times)} points "
          f"with a valid Dp-based prediction")

    return {
        'sat_id': sat_id,
        'times': rate_times,
        'a_dot_actual': raw_rates,
        'a_dot_predicted': a_dot_pred,
        'scale_factor': scale_at_rates,
    }

# ============================================================================
# PLOTTING
# ============================================================================

def sma_to_altitude(sma_km):
    return sma_km - R_E


def _median_signal(sat_a_dot_ns):
    return np.nanmedian(np.array(list(sat_a_dot_ns.values())), axis=0)


def compute_satellite_a_dot_ns_with_stats(times, smas, use_rolling=False, use_log_norm=True, window_days=30):
    rate_times, raw_rates, a_dot_n, _ = _compute_a_dot_n_raw(times, smas)
    if len(a_dot_n) == 0:
        return [], np.array([]), np.array([]), np.array([]), np.array([]), np.array([])

    if use_log_norm:
        global_scale = np.exp(np.mean(np.log(np.abs(a_dot_n[a_dot_n < 0]) + 1e-20)))
        a_dot_ns = a_dot_n / global_scale
        rolling_mean = np.full(len(a_dot_n), global_scale)
        rolling_std = np.ones(len(a_dot_n))
    elif use_rolling:
        df = pd.DataFrame(
            {'a_dot_n': a_dot_n},
            index=pd.to_datetime([t.timestamp() for t in rate_times], unit='s')
        )
        window_str = f'{window_days}D'
        rolling_mean = df['a_dot_n'].rolling(window=window_str, center=True, min_periods=1).mean().values
        rolling_std = df['a_dot_n'].rolling(window=window_str, center=True, min_periods=1).std().values
        rolling_std = np.where(rolling_std < 1e-10, 1e-10, rolling_std)
        a_dot_ns = (a_dot_n - rolling_mean) / rolling_std
    else:
        filtered_values = a_dot_n[a_dot_n < 0]
        if len(filtered_values) > 0:
            global_mean = np.mean(filtered_values)
            global_std = np.std(filtered_values) if len(filtered_values) > 1 else 1e-10
        else:
            global_mean = np.mean(a_dot_n)
            global_std = np.std(a_dot_n) if len(a_dot_n) > 1 else 1e-10
        global_std = max(global_std, 1e-10)
        a_dot_ns = (a_dot_n - global_mean) / global_std
        rolling_mean = np.full(len(a_dot_n), global_mean)
        rolling_std = np.full(len(a_dot_n), global_std)

    return rate_times, raw_rates, a_dot_n, a_dot_ns, rolling_mean, rolling_std


def select_satellites_by_filesize(satellites, tle_dir, n=5, offset=0):
    # Uncompressed size, so the choice does not depend on whether the files are gzipped.
    paths = {sat_id: tle_file(tle_dir, sat_id) for sat_id in satellites}
    file_sizes = [(sat_id, uncompressed_size(path)) for sat_id, path in paths.items() if path is not None]
    file_sizes.sort(key=lambda x: x[1], reverse=True)
    return [sat_id for sat_id, _ in file_sizes[offset:offset + n]]


def plot_four_panel_orbits(satellites, sat_ids, date_start, date_end,
                           mode=NORMALIZATION_MODE, scale_factors=None, t_grid=None, dp=None):
    colors = ['steelblue', 'firebrick', 'darkorange', 'darkgreen', 'purple',
              'teal', 'saddlebrown', 'deeppink', 'goldenrod', 'slategray']
    fig, axes = plt.subplots(2, 2, figsize=(7, 6))
    all_raw_rates, all_a_dot_n, all_panel_signal = [], [], []

    ax = axes[0, 0]
    for i, sat_id in enumerate(sat_ids):
        times = satellites[sat_id]['times']
        altitudes = sma_to_altitude(satellites[sat_id]['sma'])
        mask = np.array([(date_start <= t <= date_end) for t in times])
        times_f = [t for t, m in zip(times, mask) if m]
        if times_f:
            ax.plot(times_f, altitudes[mask], color=colors[i % len(colors)], linewidth=1.0, alpha=0.5)
    ax.set_ylabel('Altitude [km]')
    ax.set_xlim(date_start, date_end)
    ax.yaxis.set_major_locator(plt.MultipleLocator(50))
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelbottom=False)

    ax = axes[0, 1]
    for i, sat_id in enumerate(sat_ids):
        times, smas = satellites[sat_id]['times'], satellites[sat_id]['sma']
        rate_times, raw_rates, _, _, _, _ = compute_satellite_a_dot_ns_with_stats(
            times, smas, use_rolling=(mode == 'rolling'), use_log_norm=USE_LOG_NORMALIZATION)
        mask = np.array([(date_start <= t <= date_end) for t in rate_times])
        times_f = [t for t, m in zip(rate_times, mask) if m]
        if times_f:
            rates_f = raw_rates[mask]
            ax.plot(times_f, rates_f, color=colors[i % len(colors)], linewidth=1.0, alpha=0.6)
            all_raw_rates.extend(rates_f)
    ax.set_ylabel(r'$\dot{a}$ [km/day]')
    ax.set_xlim(date_start, date_end)
    ax.set_yscale('symlog', linthresh=0.01)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelbottom=False)
    if all_raw_rates:
        ax.set_ylim(*np.percentile(all_raw_rates, [0.5, 99.5]))

    ax = axes[1, 0]
    for i, sat_id in enumerate(sat_ids):
        times, smas = satellites[sat_id]['times'], satellites[sat_id]['sma']
        rate_times, _, a_dot_n, _, _, _ = compute_satellite_a_dot_ns_with_stats(
            times, smas, use_rolling=(mode == 'rolling'), use_log_norm=USE_LOG_NORMALIZATION)
        mask = np.array([(date_start <= t <= date_end) for t in rate_times])
        times_f = [t for t, m in zip(rate_times, mask) if m]
        if times_f:
            vals_f = a_dot_n[mask] * KM2_TO_M2
            ax.plot(times_f, vals_f, color=colors[i % len(colors)], linewidth=1.0, alpha=0.6)
            all_a_dot_n.extend(vals_f)
    ax.set_ylabel(r'$\dot{a}_n$ [m$^2$/kg]')
    ax.set_xlabel('Date (2024)')
    ax.set_xlim(date_start, date_end)
    ax.set_ylim(-2, -1e-2)
    ax.set_yscale('symlog', linthresh=1e-5)
    ax.set_yticks([-1, -1e-1, -1e-2])
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))

    ax = axes[1, 1]
    # a_dot_ns = a_dot_n / s is positive in every mode, so these per-satellite signals
    # share a single axis with the Dp overlay. Under the iterative mode s is the fitted,
    # Dp-anchored (negative) scale, so a_dot_ns lands directly on the 0-10 scale; the
    # legacy modes use a positive local scale, so their signals are flipped here and
    # their amplitude stays arbitrary.
    use_fitted_s = (mode == 'iterative' and scale_factors is not None and t_grid is not None)
    panel_label = r'$\dot{a}_{ns}$'

    for i, sat_id in enumerate(sat_ids):
        times, smas = satellites[sat_id]['times'], satellites[sat_id]['sma']
        if use_fitted_s and sat_id in scale_factors:
            rate_times, _, a_dot_n_raw, _ = _compute_a_dot_n_raw(times, smas)
            if len(a_dot_n_raw) == 0:
                continue
            grid_seconds = np.array([(t - t_grid[0]).total_seconds() for t in t_grid])
            rate_seconds = np.array([(t - t_grid[0]).total_seconds() for t in rate_times])
            s_i = np.interp(rate_seconds, grid_seconds, scale_factors[sat_id])
            panel_signal = a_dot_n_raw / s_i  # positive: a_dot_n < 0 and s_i < 0
        else:
            rate_times, _, _, decay_signal, _, _ = compute_satellite_a_dot_ns_with_stats(
                times, smas, use_rolling=(mode == 'rolling'), use_log_norm=USE_LOG_NORMALIZATION)
            panel_signal = -decay_signal

        mask = np.array([(date_start <= t <= date_end) for t in rate_times])
        times_f = [t for t, m in zip(rate_times, mask) if m]
        if times_f:
            vals_f = panel_signal[mask]
            ax.plot(times_f, vals_f, color=colors[i % len(colors)], linewidth=1.0, alpha=0.5)
            all_panel_signal.extend(vals_f)

    if dp is not None and t_grid is not None and mode == 'iterative':
        mask = np.array([(date_start <= t <= date_end) for t in t_grid])
        times_f = [t for t, m in zip(t_grid, mask) if m]
        if times_f:
            ax.plot(times_f, np.asarray(dp)[mask], color='black', linewidth=1.5, alpha=1,
                    label=r'$D_p^{\mathrm{sat}}$ (consensus)')
            # upper left: the storm-time spikes crowd the upper right of this panel
            # ax.legend(loc='upper left', fontsize=8, frameon=False)

    ax.set_ylabel(panel_label)
    ax.set_xlabel('Date (2024)')
    ax.set_xlim(date_start, date_end)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    if all_panel_signal:
        ax.set_ylim(*np.percentile(all_panel_signal, [0.5, 99.5]))

    for ax in axes.flat:
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('black')

    plt.tight_layout(h_pad=3)
    fig.savefig('fig/fig1_four_panel_orbits.pdf', bbox_inches='tight')
    print(f"  Saved: fig/fig1_four_panel_orbits.pdf")
    plt.close(fig)
    return fig


def plot_dp_comparison(t_grid, Dp_sat, dp_approaches, date_zoom_start, date_zoom_end,
                        out_path='fig/fig_dp_comparison.pdf'):
    """Row 0 = full time series (all curves overlaid), row 1 = zoomed time series
    (date_zoom_start..date_zoom_end, all curves overlaid), row 2 = one 2D histogram
    (point density, log-scaled) per HistGBM feature set (Dp_est, Dp_def) of Dp_sat vs
    Dp_index, with a y=x line."""
    t_arr = np.asarray(t_grid)
    Dp_sat_arr = np.asarray(Dp_sat)

    approach_colors = {'Dp_est': 'firebrick', 'Dp_def': 'lightseagreen'}
    approach_labels = {'Dp_est': r'$D_p^{est}$', 'Dp_def': r'$D_p^{def}$'}
    ordered_labels = [l for l in ['Dp_est', 'Dp_def'] if l in dp_approaches]

    zoom_mask = (t_arr >= date_zoom_start) & (t_arr <= date_zoom_end)

    fig = plt.figure(figsize=(7, 8))
    gs = fig.add_gridspec(3, 2)
    ax_full = fig.add_subplot(gs[0, :])
    ax_zoom = fig.add_subplot(gs[1, :])
    hist_axes = [fig.add_subplot(gs[2, col]) for col in range(len(ordered_labels))]

    ax_full.plot(t_arr, Dp_sat_arr, color='black', alpha=0.8, linewidth=1.5, label=r'$D_p^{sat}$')
    ax_zoom.plot(t_arr[zoom_mask], Dp_sat_arr[zoom_mask], color='black', alpha=0.8, linewidth=1.5,
                 label=r'$D_p^{sat}$')

    for col, label in enumerate(ordered_labels):
        Dp_index = np.asarray(dp_approaches[label])
        color = approach_colors.get(label, 'darkcyan')

        ax_full.plot(t_arr, Dp_index, color=color, alpha=0.9, linewidth=1.5,
                     label=approach_labels.get(label, label))
        ax_zoom.plot(t_arr[zoom_mask], Dp_index[zoom_mask], color=color, alpha=0.9, linewidth=1.5,
                     label=approach_labels.get(label, label))

        ax = hist_axes[col]
        valid = ~(np.isnan(Dp_sat_arr) | np.isnan(Dp_index))
        h, xedges, yedges = np.histogram2d(Dp_sat_arr[valid], Dp_index[valid], bins=50)
        ax.pcolormesh(xedges, yedges, h.T, cmap='gray_r', norm=matplotlib.colors.LogNorm(vmin=1))
        lim = [0, max(xedges[-1], yedges[-1])]
        ax.plot(lim, lim, color='k', linestyle=':', linewidth=1.5)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel(r'$D_p^{sat}$')
        ax.set_ylabel(approach_labels.get(label, label))

    ax_full.set_ylim(bottom=0)
    ax_full.set_xlabel('Date')
    ax_full.set_ylabel(r'$D_p$')

    ax_zoom.set_ylim(bottom=0)
    ax_zoom.set_xlim(date_zoom_start, date_zoom_end)
    ax_zoom.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax_zoom.set_xlabel('Date')
    ax_zoom.set_ylabel(r'$D_p$')

    for ax in [ax_full, ax_zoom] + hist_axes:
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('black')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    print(f"  Saved: {out_path}")
    plt.close(fig)

def plot_dp_def_vs_a_dot_n_heatmap(satellites, t_grid, Dp_def, sat_id, bins=60, out_path=None):
    """Heatmap (2D histogram, log-normalized color scale) of Dp_def (x-axis / bottom)
    vs. the candidate satellite's raw a_dot_n (y-axis), visualizing how the satellite's
    own drag response tracks the modeled drag index. A black dotted line of best
    fit (least-squares, degree 1) is drawn for reference."""
    if sat_id not in satellites:
        print(f"  [warn] Candidate satellite {sat_id!r} not found among loaded satellites; skipping heatmap")
        return None

    data = satellites[sat_id]
    rate_times, raw_rates, a_dot_n, rate_altitudes = _compute_a_dot_n_raw(data['times'], data['sma'])
    if len(a_dot_n) < 10:
        print(f"  [warn] Candidate satellite {sat_id} has too few valid decay-rate samples; skipping heatmap")
        return None

    grid_seconds = np.array([(t - t_grid[0]).total_seconds() for t in t_grid])
    rate_seconds = np.array([(t - t_grid[0]).total_seconds() for t in rate_times])
    Dp_def_arr = np.asarray(Dp_def)
    Dp_at_rates = np.interp(rate_seconds, grid_seconds, Dp_def_arr, left=np.nan, right=np.nan)

    valid = ~(np.isnan(Dp_at_rates) | np.isnan(a_dot_n))
    x = Dp_at_rates[valid]
    y = a_dot_n[valid] * KM2_TO_M2

    if len(x) < 10:
        print(f"  [warn] Not enough overlapping Dp_def/a_dot_n samples for {sat_id}; skipping heatmap")
        return None

    fig, ax = plt.subplots(figsize=(4, 3))
    xlim = (0, 14.14)
    ylim = (-0.05, 0)
    h, xedges, yedges = np.histogram2d(x, y, bins=bins, range=[xlim, ylim])

    # Check if histogram has data
    if h.max() == 0:
        print(f"  [warn] No data in histogram bins for {sat_id}; skipping heatmap")
        plt.close(fig)
        return None

    mesh = ax.pcolormesh(
        xedges, yedges, h.T,
        cmap='viridis',
        norm=matplotlib.colors.LogNorm(vmin=1, vmax=h.max())
    )
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label('Sample Count')

    slope, intercept = np.polyfit(x, y, deg=1)
    fit_x = np.array(xlim)
    fit_y = slope * fit_x + intercept
    ax.plot(fit_x, fit_y, color='k', linestyle=':', linewidth=1.5, label='Best fit')

    # Compute and print correlation coefficient
    r = np.corrcoef(x, y)[0, 1]
    print(f"  Correlation coefficient (r) for {sat_id}: {r:.4f}")

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect('auto')

    ax.set_xlabel(r'$D_p^{def}$')
    ax.set_ylabel(r'$\dot{a}_n$ [m$^2$/kg]')

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis='both', which='both', length=0)
    cbar.ax.tick_params(length=0)
    ax.grid(True, alpha=0.3)

    out_path = out_path or f'fig/fig_dp_def_vs_a_dot_n_heatmap_{sat_id}.pdf'
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    print(f"  Saved: {out_path}")
    plt.close(fig)
    return fig


def plot_individual_signals(t_grid, sat_a_dot_ns, satellites):
    print(f"  Plotting {len(sat_a_dot_ns)} individual signals (full time resolution)...")
    fig, ax = plt.subplots(1, 1, figsize=(12, 5))

    sat_avg_ecc = {
        sid: (np.mean(satellites[sid]['ecc']) if sid in satellites and 'ecc' in satellites[sid] else np.nan)
        for sid in sat_a_dot_ns
    }
    valid_ecc = [e for e in sat_avg_ecc.values() if not np.isnan(e)]

    if valid_ecc:
        ecc_min, ecc_max = min(valid_ecc), max(valid_ecc)
        print(f"    Eccentricity range: {ecc_min:.6f} to {ecc_max:.6f}")
        import matplotlib.cm as cm
        cmap, norm = cm.viridis, plt.Normalize(vmin=ecc_min, vmax=ecc_max)
        for sat_id, a_dot_ns in sat_a_dot_ns.items():
            ecc = sat_avg_ecc[sat_id]
            color = cmap(norm(ecc)) if not np.isnan(ecc) else 'gray'
            ax.plot(t_grid, a_dot_ns, color=color, linewidth=0.3, alpha=0.3, rasterized=True)
        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_label('Average Eccentricity', rotation=270, labelpad=20)
    else:
        for a_dot_ns in sat_a_dot_ns.values():
            ax.plot(t_grid, a_dot_ns, color='steelblue', linewidth=0.3, alpha=0.3, rasterized=True)

    median_signal = _median_signal(sat_a_dot_ns)
    ax.plot(t_grid, median_signal, color='darkred', linewidth=2, alpha=0.9, label='Median', zorder=10)
    ax.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)

    median_min, median_max = np.nanmin(median_signal), np.nanmax(median_signal)
    pad = 0.1 * (median_max - median_min)
    ax.set_ylim(median_min - pad, median_max + pad)

    ax.set_ylabel(r'$\dot{a}_{ns}$')
    ax.set_xlabel('Date')
    ax.set_title(f'Individual Satellite Signals (n={len(sat_a_dot_ns)}) - Colored by Eccentricity')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig('fig/fig_individual_satellites.pdf', bbox_inches='tight')
    print(f"  Saved: fig/fig_individual_satellites.pdf")
    plt.close(fig)


def plot_individual_signals_interactive(t_grid, sat_a_dot_ns, satellites, n_random=10, seed=0):
    print(f"  Creating interactive individual satellite signals plot "
          f"({n_random} random satellites + median, full time resolution)...")

    median_signal = _median_signal(sat_a_dot_ns)
    rng = np.random.default_rng(seed)
    all_sat_ids = list(sat_a_dot_ns.keys())
    n_random = min(n_random, len(all_sat_ids))
    random_sat_ids = set(rng.choice(all_sat_ids, size=n_random, replace=False))

    sat_ecc_map = {
        sid: np.mean(satellites[sid]['ecc']) for sid in random_sat_ids
        if sid in satellites and 'ecc' in satellites[sid]
    }

    fig = go.Figure()
    if sat_ecc_map:
        ecc_min, ecc_max = min(sat_ecc_map.values()), max(sat_ecc_map.values())
        for sat_id in random_sat_ids:
            if sat_id not in sat_ecc_map:
                continue
            ecc = sat_ecc_map[sat_id]
            ecc_norm = (ecc - ecc_min) / (ecc_max - ecc_min) if ecc_max > ecc_min else 0.5
            color_val = int(ecc_norm * 255)
            color = f'rgb({color_val}, {100 + color_val//2}, {255 - color_val})'
            fig.add_trace(go.Scattergl(
                x=t_grid, y=sat_a_dot_ns[sat_id], mode='lines', name=f'{sat_id} (ecc={ecc:.6f})',
                line=dict(color=color, width=0.8), opacity=0.6,
                hovertemplate=f'<b>{sat_id}</b><br>ecc: {ecc:.6f}<br>a_dot_ns: %{{y:.3f}}<extra></extra>'
            ))

    fig.add_trace(go.Scattergl(
        x=t_grid, y=median_signal, mode='lines', name='Median',
        line=dict(color='darkred', width=3), opacity=0.9,
        hovertemplate='<b>Median</b><br>a_dot_ns: %{y:.3f}<extra></extra>'
    ))
    fig.add_hline(y=0, line_dash="dash", line_color="black", opacity=0.5)
    fig.update_layout(
        title=f'Individual Satellite Signals ({n_random} random of {len(sat_a_dot_ns)}) - Colored by Eccentricity',
        xaxis_title='Date', yaxis_title='a_dot_ns',
        hovermode='x unified', template='plotly_white', height=600
    )

    fig.write_html('fig/fig_individual_satellites.html')
    print(f"  Saved: fig/fig_individual_satellites.html")




def plot_residual_diagnostics(t_grid, sat_a_dot_ns, satellites):
    median_signal = _median_signal(sat_a_dot_ns)
    sat_median_residual = {sid: np.nanmedian(sat_a_dot_ns[sid] - median_signal) for sid in sat_a_dot_ns}

    sat_params = {}
    for sat_id in sat_a_dot_ns:
        if sat_id in satellites:
            times = satellites[sat_id]['times']
            sat_params[sat_id] = {
                'ecc': np.mean(satellites[sat_id].get('ecc', np.nan)),
                'inc': np.mean(satellites[sat_id].get('inc', np.nan)),
                'alt': np.mean(satellites[sat_id]['sma'] - R_E),
                'dataset_length': (max(times) - min(times)).total_seconds() / 86400.0,
            }
        else:
            sat_params[sat_id] = {'ecc': np.nan, 'inc': np.nan, 'alt': np.nan, 'dataset_length': np.nan}

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    median_residuals = np.array([sat_median_residual[sid] for sid in sat_a_dot_ns])
    eccs = np.array([sat_params[sid]['ecc'] for sid in sat_a_dot_ns])
    alts = np.array([sat_params[sid]['alt'] for sid in sat_a_dot_ns])
    dataset_lengths = np.array([sat_params[sid]['dataset_length'] for sid in sat_a_dot_ns])

    ax = axes[0, 0]
    ax.hist(median_residuals, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax.set_xlabel('Median Residual (bias)')
    ax.set_ylabel('Number of Satellites')
    ax.set_title('Distribution of Satellite Biases')
    ax.axvline(0, color='red', linestyle='--', linewidth=2, label='Zero bias')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.text(0.98, 0.98,
            f'Median: {np.nanmedian(median_residuals):.3f}\nStd: {np.nanstd(median_residuals):.3f}',
            transform=ax.transAxes, va='top', ha='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    def _scatter_panel(ax, x, xlabel, title):
        valid = ~np.isnan(x)
        ax.scatter(x[valid], median_residuals[valid], alpha=0.5, s=20, c='steelblue')
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Median Residual (bias)')
        ax.set_title(title)
        ax.axhline(0, color='red', linestyle='--', linewidth=1)
        ax.grid(True, alpha=0.3)
        if np.sum(valid) > 10:
            corr = np.corrcoef(x[valid], median_residuals[valid])[0, 1]
            ax.text(0.98, 0.98, f'Corr: {corr:.3f}', transform=ax.transAxes, va='top', ha='right',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    _scatter_panel(axes[0, 1], alts, 'Mean Altitude [km]', 'Bias vs Altitude')
    _scatter_panel(axes[1, 0], eccs, 'Mean Eccentricity', 'Bias vs Eccentricity')
    _scatter_panel(axes[1, 1], dataset_lengths, 'Dataset Length [days]', 'Bias vs Dataset Length')

    plt.tight_layout()
    fig.savefig('fig/fig_residual_diagnostics.pdf', bbox_inches='tight')
    print(f"  Saved: fig/fig_residual_diagnostics.pdf")
    plt.close(fig)

    # a_dot_ns is positive now, so a *higher* value means more drag. That inverts the sign
    # convention of the old decay-signed residuals: positive bias = decays faster.
    sorted_sats = sorted(sat_median_residual.items(), key=lambda x: x[1], reverse=True)
    print("\n  Satellites with largest positive bias (decaying faster than average):")
    for sat_id, bias in sorted_sats[:10]:
        p = sat_params[sat_id]
        print(f"    {sat_id}: bias={bias:.3f}, alt={p['alt']:.1f}km, ecc={p['ecc']:.6f}, inc={p['inc']:.2f} deg")
    print("\n  Satellites with largest negative bias (decaying slower than average):")
    for sat_id, bias in sorted_sats[-10:]:
        p = sat_params[sat_id]
        print(f"    {sat_id}: bias={bias:.3f}, alt={p['alt']:.1f}km, ecc={p['ecc']:.6f}, inc={p['inc']:.2f} deg")

    return fig


def plot_dp_longterm_reconstructed(t_grid, Dp_index):
    print(f"  Plotting long-term reconstructed Dp (full time resolution)...")
    fig, (ax, ax_hist) = plt.subplots(
        1, 2, figsize=(8, 3), gridspec_kw={'width_ratios': [3, 2]}, sharey=True
    )
    ax.plot(t_grid, Dp_index, linewidth=1, color='darkcyan')
    ax.set_ylabel(r'$D_p^{def}$')
    ax.set_xlabel('Year')
    ax.set_ylim([0,13])
    ax.grid(True, alpha=0.3)

    bins = np.arange(0, 13 + 0.2, 0.2)
    counts, bin_edges = np.histogram(Dp_index, bins=bins)
    pct = 100 * counts / counts.sum()
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    colors = np.where(bin_centers >= 10, 'firebrick', 'darkgray')
    ax_hist.barh(bin_centers, pct, height=0.2, color=colors, align='center')
    ax_hist.set_xscale('log')
    ax_hist.set_xlabel('%')
    ax_hist.tick_params(axis='y', labelleft=False)
    ax_hist.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig('fig/fig_dp_longterm_reconstructed.pdf', bbox_inches='tight')
    print(f"  Saved: fig/fig_dp_longterm_reconstructed.pdf")
    plt.close(fig)


def plot_dp_longterm(t_grid, Dp_sat):
    print(f"  Plotting long-term Dp (full time resolution)...")
    fig, ax = plt.subplots(1, 1, figsize=(12, 4))
    ax.plot(t_grid, Dp_sat, linewidth=1, color='firebrick', alpha=0.8, rasterized=True)
    ax.set_ylabel(r'$D_p$ (0-10 scale)')
    ax.set_xlabel('Year')
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3)
    ax.axhline(y=10, color='gray', linestyle='--', alpha=0.3)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig('fig/fig_dp_longterm.pdf', bbox_inches='tight')
    print(f"  Saved: fig/fig_dp_longterm.pdf")
    plt.close(fig)


def plot_space_weather_panel(sw_df_3hour, t_grid, Dp_sat, date_start, date_end):
    fig, axes = plt.subplots(2, 1, figsize=(7, 4))

    ax = axes[0]
    mask = (np.array(t_grid) >= date_start) & (np.array(t_grid) <= date_end)
    t_filtered = [t for i, t in enumerate(t_grid) if mask[i]]
    ax.plot(t_filtered, Dp_sat[mask], linewidth=1.5, color='k', alpha=0.8)
    ax.set_ylabel(r'$D_p^{sat}$')
    ax.set_xlim(date_start, date_end)
    ax.set_xticklabels([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    sw_filtered = sw_df_3hour[(sw_df_3hour.index >= date_start) & (sw_df_3hour.index <= date_end)]
    ax_ap = ax.twinx()
    if 'f10.7_obs' in sw_filtered.columns:
        ax.plot(sw_filtered.index, sw_filtered['f10.7_obs'], color='firebrick', linewidth=1.5, alpha=0.6)
    if 'ap' in sw_filtered.columns:
        ax_ap.plot(sw_filtered.index, sw_filtered['ap'], color='darkcyan', linewidth=1.5, alpha=0.6)
    ax.set_xlabel('Date (2024)')
    ax.set_ylabel(r'$F_{10.7}$ [sfu]', color='firebrick')
    ax_ap.set_ylabel(r'$a_p$', color='darkcyan')
    ax.tick_params(axis='y', labelcolor='firebrick')
    ax_ap.tick_params(axis='y', labelcolor='darkcyan')
    ax.set_xlim(date_start, date_end)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    for a in (ax, ax_ap):
        for spine in a.spines.values():
            spine.set_visible(False)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig('fig/fig_space_weather_panel.pdf', bbox_inches='tight')
    print(f"  Saved: fig/fig_space_weather_panel.pdf")
    plt.close(fig)


def plot_sample_satellite_validation(validation, date_start=None, date_end=None):
    sat_id = validation['sat_id']
    times = np.array(validation['times'])
    actual = np.asarray(validation['a_dot_actual'])
    predicted = np.asarray(validation['a_dot_predicted'])

    mask = np.ones(len(times), dtype=bool)
    if date_start is not None:
        mask &= (times >= date_start)
    if date_end is not None:
        mask &= (times <= date_end)
    mask &= ~np.isnan(predicted)

    times_f, actual_f, predicted_f = times[mask], actual[mask], predicted[mask]

    fig, ax = plt.subplots(figsize=(6, 3))

    ax.plot(times_f, actual_f, color='black', alpha=0.85, zorder=2)
    ax.plot(times_f, predicted_f, color='firebrick', alpha=0.85, zorder=2)

    # ax.set_title(f'Leave-one-out Dp validation: {sat_id}')
    ax.set_xlabel('Date')
    ax.set_ylabel(r'$\dot{a}$ [km/day]')
    ax.set_xlim(times_f[0], times_f[-1])
    ax.set_ylim(-0.3, 0.03)
    ax.tick_params(axis='x', rotation=45, length=0)
    ax.tick_params(axis='y', length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(True, alpha=0.3)

    out_path = f'fig/fig_sample_satellite_validation_{sat_id}.pdf'
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    print(f"  Saved: {out_path}")
    plt.close(fig)
    return fig

# ============================================================================
# GRID HELPERS
# ============================================================================

def build_t_grid_from_satellites(satellites):
    all_times = [t for sat in satellites.values() for t in sat['times']]
    t_start, t_end = min(all_times), max(all_times)
    t_start = t_start.replace(minute=0, second=0, microsecond=0)
    t_end = t_end.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    n_hours = int((t_end - t_start).total_seconds() / 3600) + 1
    t_grid = [t_start + timedelta(hours=i) for i in range(n_hours)]
    return t_start, t_end, t_grid


def build_long_t_grid(sw_df):
    t_start_long = sw_df.index[0].replace(hour=0, minute=0, second=0, microsecond=0)
    t_end_long = sw_df.index[-1].replace(hour=23, minute=0, second=0, microsecond=0)
    n_hours_long = int((t_end_long - t_start_long).total_seconds() / 3600) + 1
    t_grid_long = [t_start_long + timedelta(hours=i) for i in range(n_hours_long)]
    return t_start_long, t_end_long, t_grid_long


def top_n_events(t_grid, values, n=10, window_days=3, minimize=False):
    """Greedy peak-declustering: repeatedly take the most extreme remaining value (most negative
    if minimize=True, else most positive), then exclude a +-window_days/2 window around it so
    only one maxima can be reported per window_days-long period, and repeat until n events are
    found (or the data runs out).

    Returns a list of (datetime, value) tuples, most extreme first.
    """
    t_arr = np.asarray(t_grid)
    v_arr = np.asarray(values, dtype=float)
    valid = ~np.isnan(v_arr)

    half_window = timedelta(days=window_days / 2)
    events = []
    remaining = valid.copy()

    for _ in range(n):
        if not np.any(remaining):
            break
        candidate_vals = np.where(remaining, v_arr, np.nan)
        idx = np.nanargmin(candidate_vals) if minimize else np.nanargmax(candidate_vals)
        events.append((t_arr[idx], v_arr[idx]))
        exclude = (t_arr >= t_arr[idx] - half_window) & (t_arr <= t_arr[idx] + half_window)
        remaining &= ~exclude

    return events


def print_top_events_table(title, events, value_label):
    print(f"\n  {title}")
    print(f"  {'Rank':<6}{'Date':<14}{value_label}")
    for rank, (t, v) in enumerate(events, start=1):
        t_rounded = (t + timedelta(hours=12)).replace(hour=0, minute=0, second=0, microsecond=0)
        print(f"  {rank:<6}{t_rounded.strftime('%Y-%m-%d'):<14}{v:.2f}")


def compute_validation_correlations(validation_satellites, consensus_satellites, t_grid, Dp_def):
    """
    Compute correlation coefficients between a_dot_n and Dp_def for validation satellites.

    validation_satellites: dict of satellites NOT in consensus
    consensus_satellites: set of satellite IDs used in consensus (for exclusion check)
    t_grid: time grid for Dp_def
    Dp_def: Planetary Satellite Drag Index values

    Returns: dict mapping sat_id -> (correlation coefficient, mean eccentricity)
    """
    print(f"\n  Computing correlations for {len(validation_satellites)} validation satellites...")

    correlations = {}
    valid_count = 0
    skipped_count = 0

    for sat_id, data in validation_satellites.items():
        # Double-check not in consensus
        if sat_id in consensus_satellites:
            continue

        # Compute a_dot_n for this satellite
        rate_times, raw_rates, a_dot_n, rate_altitudes = _compute_a_dot_n_raw(data['times'], data['sma'])

        if len(a_dot_n) < 200:  # Require at least 200 points
            skipped_count += 1
            continue

        # Interpolate Dp_def to rate_times
        grid_seconds = np.array([(t - t_grid[0]).total_seconds() for t in t_grid])
        rate_seconds = np.array([(t - t_grid[0]).total_seconds() for t in rate_times])
        Dp_def_arr = np.asarray(Dp_def)
        Dp_at_rates = np.interp(rate_seconds, grid_seconds, Dp_def_arr, left=np.nan, right=np.nan)

        # Compute correlation
        valid = ~(np.isnan(Dp_at_rates) | np.isnan(a_dot_n))
        if np.sum(valid) < 200:  # Require at least 200 valid points
            skipped_count += 1
            continue

        x = Dp_at_rates[valid]
        y = a_dot_n[valid]

        # Pearson correlation
        r = np.corrcoef(x, y)[0, 1]

        # Compute mean eccentricity
        mean_ecc = np.mean(data['ecc']) if 'ecc' in data else np.nan

        if not np.isnan(r):
            correlations[sat_id] = (r, mean_ecc)
            valid_count += 1
        else:
            skipped_count += 1

    print(f"  [ok] Computed {valid_count} correlations (skipped {skipped_count} satellites with insufficient data)")

    return correlations


def plot_correlation_histogram(correlations, output_path='fig/fig_validation_correlation_histogram.pdf'):
    """
    Plot histogram of correlation coefficients for validation satellites.
    """
    print(f"\n  Creating correlation histogram for {len(correlations)} satellites...")

    # Extract r values (correlations now contains tuples of (r, mean_ecc))
    r_values = [r for r, ecc in correlations.values()]

    print(f"  Number of satellites included in histogram: {len(r_values)}")

    fig, ax = plt.subplots(1, 1, figsize=(8, 4))

    # Histogram
    counts, bins, patches = ax.hist(r_values, bins=30, color='darkcyan',
                                     alpha=0.5, edgecolor='white', linewidth=0.5)

    ax.set_xlabel('Correlation Coefficient (r)', fontsize=11, fontname='Arial')
    ax.set_ylabel('Number of Satellites', fontsize=11, fontname='Arial')

    ax.grid(True, alpha=0.3, axis='y')

    # Remove all spines
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Remove tick marks but keep labels
    ax.tick_params(axis='both', which='both', length=0)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', dpi=300)
    print(f"  Saved: {output_path}")
    plt.close(fig)

    # Print summary
    print(f"\n  Correlation Statistics:")
    print(f"    Mean:   {np.mean(r_values):.4f}")
    print(f"    Median: {np.median(r_values):.4f}")
    print(f"    Std:    {np.std(r_values):.4f}")
    print(f"    Min:    {np.min(r_values):.4f}")
    print(f"    Max:    {np.max(r_values):.4f}")

    # Count positive correlations
    positive_count = sum(1 for r in r_values if r > 0)
    print(f"    Positive correlations: {positive_count}/{len(r_values)} ({100*positive_count/len(r_values):.1f}%)")

    return fig


def plot_combined_heatmap_and_scatter(satellites, t_grid, Dp_def, sat_id, correlations, 
                                      output_path='fig/fig_combined_heatmap_scatter.pdf'):
    """
    Create a 3x1 figure with heatmap for one satellite (rows 1-2) and 
    correlation vs eccentricity scatter plot (row 3).
    """
    print(f"\n  Creating combined figure: heatmap for {sat_id} + correlation vs eccentricity...")
    
    # Check if satellite exists
    if sat_id not in satellites:
        print(f"  [warn] Satellite {sat_id} not found; skipping combined figure")
        return None
    
    # Prepare heatmap data
    data = satellites[sat_id]
    rate_times, raw_rates, a_dot_n, rate_altitudes = _compute_a_dot_n_raw(data['times'], data['sma'])
    if len(a_dot_n) < 10:
        print(f"  [warn] Satellite {sat_id} has too few valid samples; skipping combined figure")
        return None
    
    grid_seconds = np.array([(t - t_grid[0]).total_seconds() for t in t_grid])
    rate_seconds = np.array([(t - t_grid[0]).total_seconds() for t in rate_times])
    Dp_def_arr = np.asarray(Dp_def)
    Dp_at_rates = np.interp(rate_seconds, grid_seconds, Dp_def_arr, left=np.nan, right=np.nan)
    
    valid = ~(np.isnan(Dp_at_rates) | np.isnan(a_dot_n))
    x = Dp_at_rates[valid]
    y = a_dot_n[valid] * KM2_TO_M2
    
    if len(x) < 10:
        print(f"  [warn] Not enough overlapping data for {sat_id}; skipping combined figure")
        return None
    
    # Prepare scatter data
    r_values = []
    ecc_values = []
    for r, ecc in correlations.values():
        if not np.isnan(ecc):
            r_values.append(r)
            ecc_values.append(ecc)
    
    # Create figure with 2 sections
    fig = plt.figure(figsize=(5, 6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.3)

    # Top 50%: Heatmap for one satellite
    ax_heat = fig.add_subplot(gs[0, 0])
    
    bins = 60
    xlim = (0, 14.14)
    ylim = (-0.05, 0)
    h, xedges, yedges = np.histogram2d(x, y, bins=bins, range=[xlim, ylim])
    
    if h.max() == 0:
        print(f"  [warn] No data in histogram bins for {sat_id}; skipping combined figure")
        plt.close(fig)
        return None
    
    mesh = ax_heat.pcolormesh(
        xedges, yedges, h.T,
        cmap='viridis',
        norm=matplotlib.colors.LogNorm(vmin=1, vmax=h.max())
    )
    cbar = fig.colorbar(mesh, ax=ax_heat)
    cbar.set_label('Sample Count')
    cbar.ax.tick_params(length=0)
    
    slope, intercept = np.polyfit(x, y, deg=1)
    fit_x = np.array(xlim)
    fit_y = slope * fit_x + intercept
    ax_heat.plot(fit_x, fit_y, color='k', linestyle=':', linewidth=1.5, label='Best fit')
    
    r = np.corrcoef(x, y)[0, 1]
    print(f"  Correlation coefficient (r) for {sat_id}: {r:.4f}")
    
    ax_heat.set_xlim(xlim)
    ax_heat.set_ylim(ylim)
    ax_heat.set_aspect('auto')
    ax_heat.set_xlabel(r'$D_p^{def}$')
    ax_heat.set_ylabel(r'$\dot{a}_n$ [m$^2$/kg]')
    
    for spine in ax_heat.spines.values():
        spine.set_visible(False)
    ax_heat.tick_params(axis='both', which='both', length=0)
    ax_heat.grid(True, alpha=0.3)
    
    # Bottom 50%: Scatter plot of correlation vs eccentricity
    ax_scatter = fig.add_subplot(gs[1, 0])

    ax_scatter.scatter(ecc_values, r_values, s=10, color='darkcyan', alpha=0.5, edgecolors='none')
    ax_scatter.axhline(0, color='gray', linestyle=':', linewidth=1, alpha=0.7)
    ax_scatter.set_xlabel('Average Eccentricity', fontsize=11, fontname='Arial')
    ax_scatter.set_ylabel('Correlation Coefficient (r)', fontsize=11, fontname='Arial')
    ax_scatter.set_xscale('log')
    ax_scatter.grid(True, alpha=0.3)

    for spine in ax_scatter.spines.values():
        spine.set_visible(False)
    ax_scatter.tick_params(axis='both', which='both', length=0)
    
    print(f"  Number of satellites in scatter plot: {len(r_values)}")
    
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', dpi=300)
    print(f"  Saved: {output_path}")
    plt.close(fig)
    
    return fig


HISTGBM_FEATURE_SETS = {'Dp_def': 'combined', 'Dp_est': 'minimal'}


def save_histgbm_models(histgbm_results, t_grid, Dp_sat, model_dir):
    """Save each fitted HistGBM model as models/<key>_histgbm.pkl for standalone use.

    Each file is a dict with the model, its feature names (in column order) and the
    training metadata; the Dp_def file also holds the linear F10.7 fits that fill gaps in
    the radio fluxes. compute_dp_est_from_drivers.py and compute_dp_def_from_drivers.py
    load them. The pickles are tied to the scikit-learn version recorded in them (see
    requirements.txt).
    """
    import sklearn
    model_dir = Path(model_dir)
    model_dir.mkdir(exist_ok=True)
    trained = np.asarray(t_grid)[~np.isnan(np.asarray(Dp_sat))]
    bundles = {}
    for model_key, res in histgbm_results.items():
        bundle = {
            'model_key': model_key,
            'feature_set': HISTGBM_FEATURE_SETS[model_key],
            'model': res['model'],
            'feature_names': list(res['feature_names']),
            'train_r2': float(res['r2']),
            'train_period': (trained[0].isoformat(), trained[-1].isoformat()),
            'target': f"Dp_sat (Q{DP_ANCHOR_PERCENTILE:g} = {DP_ANCHOR_VALUE:g})",
            'sklearn_version': sklearn.__version__,
            'created': datetime.now().isoformat(timespec='seconds'),
        }
        if any(name.startswith(('f1ghz', 'f2ghz', 'f3_75ghz', 'f9_4ghz')) for name in bundle['feature_names']):
            bundle['radio_flux_fill'] = dict(res['bremen_models'])
        path = model_dir / f"{model_key.lower()}_histgbm.pkl"
        with open(path, 'wb') as f:
            pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Saved model: {path}")
        bundles[model_key] = bundle
    return bundles


def check_standalone_scripts(bundles, histgbm_results, sw_df, bremen_df, mgii_df, omni_df, t_grid):
    """Check that the compute_dp_*_from_drivers.py scripts reproduce this script's Dp exactly.

    Their inputs are the raw driver records step 1 uses: daily F10.7 and Ap from SW-All.csv,
    hourly ap and Dst from OMNI (OMNI ap is identical to SW-All.csv's 3-hourly ap), daily
    Mg II and the Bremen radio fluxes. Any mismatch means the feature computations have
    drifted apart.
    """
    from compute_dp_est_from_drivers import compute_dp_est
    from compute_dp_def_from_drivers import compute_dp_def, RADIO_FLUX_COLUMNS
    standalone = {
        'Dp_est': lambda b: compute_dp_est(sw_df['f107'], omni_df['ap'], ap_daily=sw_df['ap'],
                                           times=t_grid, model=b),
        'Dp_def': lambda b: compute_dp_def(
            sw_df['f107'], omni_df['ap'], omni_df['dst'], mgii_df['mgii_index'],
            radio_fluxes={col: bremen_df[name] for col, name in RADIO_FLUX_COLUMNS.items()},
            ap_daily=sw_df['ap'], times=t_grid, model=b),
    }
    for model_key, run in standalone.items():
        script = f"compute_{model_key.lower()}_from_drivers.py"
        dp_check = run(bundles[model_key]).to_numpy()
        dp_main = np.asarray(histgbm_results[model_key]['dp_index'])
        same_nan = np.array_equal(np.isnan(dp_check), np.isnan(dp_main))
        both = ~np.isnan(dp_check) & ~np.isnan(dp_main)
        max_diff = float(np.max(np.abs(dp_check[both] - dp_main[both]))) if np.any(both) else 0.0
        if same_nan and max_diff == 0.0:
            print(f"  [ok] {script} reproduces {model_key} exactly ({int(both.sum())} hours)")
        else:
            raise RuntimeError(f"{script} disagrees with step 1's {model_key} "
                               f"(max |diff| = {max_diff:.3g}, same NaN pattern: {same_nan}); "
                               f"its feature computation must match precompute_feature_dicts")


def _predict_long_grid(model, feature_names, feature_dict_long, t_grid_long):
    features_long = [feature_dict_long.get(name, np.full(len(t_grid_long), np.nan)) for name in feature_names]
    X_long = np.column_stack(features_long)
    dp_long_index = np.full(len(t_grid_long), np.nan)
    valid_mask_long = ~np.any(np.isnan(X_long), axis=1)
    dp_long_index[valid_mask_long] = model.predict(X_long[valid_mask_long])
    return dp_long_index

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("PLANETARY SATELLITE DRAG INDEX (Dp) - STEP 1: COMPUTE Dp INDEX")
    print("=" * 70)
    print(f"\nDensity model: US Standard Atmosphere 1976")
    print(f"SMA correction (storm-time tracking-error fix): {'enabled' if ENABLE_SMA_CORRECTION else 'disabled'}")
    print(f"Normalization mode: {NORMALIZATION_MODE}")
    print(f"Consensus mode: {CONSENSUS_MODE}")
    print(f"Production Dp_index model: {DP_MODEL_TYPE}")
    print(f"Cache version: {CACHE_VERSION} ({'rebuild forced' if REBUILD_CACHE else 'reuse enabled'})")
    if ENABLE_QUALITY_FILTERS:
        print(f"Quality filters: enabled (dt {MIN_DT_MINUTES:.0f}min-{MAX_DT_DAYS:.0f}d, "
              f"|rate|<{MAX_DECAY_RATE_KM_PER_DAY:.0f}km/day, alt>={MIN_ALTITUDE_KM:.0f}km)")
    else:
        print("Quality filters: DISABLED (only dt>0 and decay-only always apply)")
    if NORMALIZATION_MODE == 'iterative':
        bc_str = f"enabled ({TIME_VARYING_BC_WINDOW_DAYS}d window)" if ENABLE_TIME_VARYING_BC else "disabled"
        print(f"Time-varying BC correction: {bc_str}")
    if ANALYSIS_WINDOW_START is not None or ANALYSIS_WINDOW_END is not None:
        print(f"Analysis window: {ANALYSIS_WINDOW_START} to {ANALYSIS_WINDOW_END}")

    script_dir = Path(__file__).parent
    os.chdir(script_dir)
    print(f"\nOutput directory: {script_dir}")

    fig_dir = script_dir / "fig"
    fig_dir.mkdir(exist_ok=True)
    print(f"Figure output directory: {fig_dir}")

    TLE_DIR = str(script_dir / "data" / "tles" / "solarcycle_tles") + "/"
    QUERY_TLE_DIR = str(script_dir / "data" / "tles" / "query_tles") + "/"
    SW_FILE = str(script_dir / "data" / "space_weather" / "SW-All.csv")
    BREMEN_FILE = script_dir / "data" / "space_weather" / "solar_flux_history_bremen.txt"
    MGII_FILE = script_dir / "data" / "space_weather" / "MgII_composite_bremen.txt"

    tle_sig = [_file_signature(path) for path in tle_files(TLE_DIR).values()]
    sw_sig = _file_signature(SW_FILE)
    bremen_sig = _file_signature(BREMEN_FILE)
    mgii_sig = _file_signature(MGII_FILE)
    omni_sig = _file_signature(OMNI_FILE)

    print("\n[1/5] Loading data...")
    satellites = cached(
        "satellites_loaded",
        {
            'tle_dir': TLE_DIR,
            'tle_sig': tle_sig,
            'min_points': 50,
        },
        lambda: load_satellites(TLE_DIR, min_points=50)
    )

    if ENABLE_SMA_CORRECTION:
        satellites = cached(
            "satellites_sma_corrected",
            {
                'tle_sig': tle_sig,
                'min_points': 50,
                'sma_atol_km': SMA_CORRECTION_ATOL_KM,
            },
            lambda: correct_satellites_sma(
                {sid: {
                    'times': data['times'][:],
                    'sma': data['sma'].copy(),
                    'ecc': data['ecc'].copy(),
                    'inc': data['inc'].copy(),
                } for sid, data in satellites.items()},
                atol_km=SMA_CORRECTION_ATOL_KM
            )
        )

    satellites = cached(
        "satellites_windowed",
        {
            'tle_sig': tle_sig,
            'pipeline': pipeline_config_signature(),
        },
        lambda: restrict_satellites_to_window(
            satellites, ANALYSIS_WINDOW_START, ANALYSIS_WINDOW_END, min_points=MIN_POINTS_IN_WINDOW
        )
    )



    sw_df = cached("sw_daily", {'sw_sig': sw_sig}, lambda: load_sw_data(SW_FILE))
    sw_df_3hour = cached("sw_3hour", {'sw_sig': sw_sig}, lambda: load_sw_data_3hour(SW_FILE))
    bremen_df = cached("bremen", {'bremen_sig': bremen_sig}, lambda: load_bremen_solar_flux(str(BREMEN_FILE)))
    mgii_df = cached("mgii", {'mgii_sig': mgii_sig}, lambda: load_mgii_index(str(MGII_FILE)))
    omni_df = cached("omni2", {'omni_sig': omni_sig}, lambda: load_omni2_data())

    print("\n[2/5] Computing Dp_sat from satellite orbital decay (full solar cycle)...")
    t_start, t_end, t_grid = cached(
        "t_grid",
        {
            'tle_sig': tle_sig,
            'pipeline': pipeline_config_signature(),
            'n_sats': len(satellites),
        },
        lambda: build_t_grid_from_satellites(satellites)
    )
    print(f"  TLE data range: {t_start.date()} to {t_end.date()}")

    if NORMALIZATION_MODE == 'iterative':
        sat_a_dot_n, sat_time_weights = cached(
            "satellite_interpolants_raw",
            {
                'tle_sig': tle_sig,
                'pipeline_subset': {
                    'ENABLE_SMA_CORRECTION': ENABLE_SMA_CORRECTION,
                    'SMA_CORRECTION_ATOL_KM': SMA_CORRECTION_ATOL_KM,
                    'MIN_ALTITUDE_KM': MIN_ALTITUDE_KM,
                    'ENABLE_QUALITY_FILTERS': ENABLE_QUALITY_FILTERS,
                    'MIN_DT_MINUTES': MIN_DT_MINUTES,
                    'MAX_DT_DAYS': MAX_DT_DAYS,
                    'MAX_DECAY_RATE_KM_PER_DAY': MAX_DECAY_RATE_KM_PER_DAY,
                    'ANALYSIS_WINDOW_START': ANALYSIS_WINDOW_START.isoformat() if ANALYSIS_WINDOW_START else None,
                    'ANALYSIS_WINDOW_END': ANALYSIS_WINDOW_END.isoformat() if ANALYSIS_WINDOW_END else None,
                    'MIN_POINTS_IN_WINDOW': MIN_POINTS_IN_WINDOW,
                },
                't_grid_start': t_grid[0].isoformat(),
                't_grid_end': t_grid[-1].isoformat(),
                't_grid_len': len(t_grid),
            },
            lambda: precompute_satellite_interpolants(satellites, t_grid)
        )

        Dp_sat, sat_a_dot_ns, scale_factors = cached(
            "dp_from_satellite_interpolants_iterative",
            {
                'tle_sig': tle_sig,
                'pipeline': pipeline_config_signature(),
                'interpolant_sat_ids': sorted(list(sat_a_dot_n.keys())),
                't_grid_start': t_grid[0].isoformat(),
                't_grid_end': t_grid[-1].isoformat(),
                't_grid_len': len(t_grid),
            },
            lambda: calibrate_scale_factors_iterative(sat_a_dot_n, sat_time_weights)
        )
    else:
        Dp_sat, sat_a_dot_ns, scale_factors = cached(
            "dp_from_satellites",
            {
                'tle_sig': tle_sig,
                'pipeline': pipeline_config_signature(),
                't_grid_start': t_grid[0].isoformat(),
                't_grid_end': t_grid[-1].isoformat(),
                't_grid_len': len(t_grid),
            },
            lambda: compute_dp_from_satellites(
                satellites, t_grid, return_individual=True, mode=NORMALIZATION_MODE
            )
        )

    # No c -> Dp conversion step here: the per-satellite scale factors are fit against the
    # anchored Dp directly, so Dp_sat comes straight out of the calibration above and
    # a_dot_n is recovered anywhere downstream as s * Dp.
    report_dp_range(Dp_sat, label="Dp_sat")

    print("\n[3/5] Fitting HistGBM space weather models to Dp_sat...")
    feature_dict, bremen_models_fit = cached(
        "feature_dict_main_grid",
        {
            'sw_sig': sw_sig,
            'bremen_sig': bremen_sig,
            'mgii_sig': mgii_sig,
            'omni_sig': omni_sig,
            't_grid_start': t_grid[0].isoformat(),
            't_grid_end': t_grid[-1].isoformat(),
            't_grid_len': len(t_grid),
        },
        lambda: precompute_feature_dicts(sw_df, bremen_df, mgii_df, omni_df, t_grid)
    )

    histgbm_results = {}
    for model_key, feature_set in HISTGBM_FEATURE_SETS.items():
        print(f"  Fitting HistGBM ({feature_set} feature set) to Dp_sat...")
        result = cached(
            f"{model_key}_fit",
            {
                'feature_set': feature_set,
                'sw_sig': sw_sig,
                'bremen_sig': bremen_sig,
                'mgii_sig': mgii_sig,
                'omni_sig': omni_sig,
                't_grid_start': t_grid[0].isoformat(),
                't_grid_end': t_grid[-1].isoformat(),
                't_grid_len': len(t_grid),
                'dp_target_hash': array_hash(Dp_sat),
                'compute_importance': not SKIP_SLOW_PERMUTATION_IMPORTANCE,
            },
            lambda fs=feature_set: fit_histgbm_from_feature_dict(
                feature_dict, t_grid, Dp_sat, feature_set=fs,
                compute_importance=(not SKIP_SLOW_PERMUTATION_IMPORTANCE)
            )
        )
        dp_pred_fs, importances_fs, r2_fs, model_fs, feature_names_fs = result
        print(f"    R^2={r2_fs:.3f} ({len(feature_names_fs)} features, "
              f"{count_input_streams(feature_names_fs)} input streams)")
        if importances_fs is not None:
            print(f"    Top feature importances:")
            for fname, imp in sorted(importances_fs.items(), key=lambda kv: -kv[1])[:8]:
                print(f"      {fname:20s}: {imp:+.4f}")
        else:
            print("    Permutation importance skipped")

        histgbm_results[model_key] = {
            'dp_index': dp_pred_fs,
            'importances': importances_fs,
            'r2': r2_fs,
            'bremen_models': bremen_models_fit,
            'model': model_fs,
            'feature_names': feature_names_fs,
        }

    model_bundles = save_histgbm_models(histgbm_results, t_grid, Dp_sat, script_dir / "models")
    check_standalone_scripts(model_bundles, histgbm_results, sw_df, bremen_df, mgii_df, omni_df, t_grid)

    production = histgbm_results[DP_MODEL_TYPE]
    Dp_index = production['dp_index']
    r2 = production['r2']
    bremen_models = production['bremen_models']
    histgbm_model = production['model']
    histgbm_feature_names = production['feature_names']

    valid = ~(np.isnan(Dp_sat) | np.isnan(Dp_index))
    corr = np.corrcoef(Dp_sat[valid], Dp_index[valid])[0, 1]
    print(f"\n[ok] Correlation (Dp_sat vs Dp_index, production model = {DP_MODEL_TYPE}): {corr:.3f}")
    print(f"[ok] R^2: {r2:.3f}")

    n_negative = np.sum((Dp_index < 0) & ~np.isnan(Dp_index))
    n_total = np.sum(~np.isnan(Dp_index))
    print(f"\n  Dp_index range check: Min: {np.nanmin(Dp_index):.2f}, Max: {np.nanmax(Dp_index):.2f}")
    if n_negative > 0:
        print(f"    [warn] {n_negative}/{n_total} ({100 * n_negative / n_total:.2f}%) values < 0")
    else:
        print(f"    [ok] All values >= 0")

    print("\n[4/5] Reconstructing Dp from earliest space weather records...")
    print(f"  SW data available from: {sw_df.index[0].date()}")

    t_start_long, t_end_long, t_grid_long = cached(
        "t_grid_long",
        {'sw_sig': sw_sig},
        lambda: build_long_t_grid(sw_df)
    )
    print(f"  Reconstructing Dp from {t_start_long.date()} to {t_end_long.date()}")

    feature_dict_long, _ = cached(
        "feature_dict_long_grid",
        {
            'sw_sig': sw_sig,
            'bremen_sig': bremen_sig,
            'mgii_sig': mgii_sig,
            'omni_sig': omni_sig,
            't_grid_start': t_grid_long[0].isoformat(),
            't_grid_end': t_grid_long[-1].isoformat(),
            't_grid_len': len(t_grid_long),
        },
        lambda: precompute_feature_dicts(sw_df, bremen_df, mgii_df, omni_df, t_grid_long, bremen_models)
    )

    # Compute long-term predictions for both Dp_def and Dp_est
    histgbm_results_long = {}
    for model_key in ['Dp_def', 'Dp_est']:
        print(f"  Predicting long-term {model_key}...")
        model_obj = histgbm_results[model_key]['model']
        feature_names_fs = histgbm_results[model_key]['feature_names']

        dp_long_pred = cached(
            f"{model_key}_long_prediction",
            {
                'sw_sig': sw_sig,
                'bremen_sig': bremen_sig,
                'mgii_sig': mgii_sig,
                'omni_sig': omni_sig,
                'feature_names': feature_names_fs,
                't_grid_long_start': t_grid_long[0].isoformat(),
                't_grid_long_end': t_grid_long[-1].isoformat(),
                't_grid_long_len': len(t_grid_long),
                'model_type': model_key,
            },
            lambda m=model_obj, fn=feature_names_fs: _predict_long_grid(m, fn, feature_dict_long, t_grid_long)
        )
        histgbm_results_long[model_key] = dp_long_pred
        print(f"    [ok] {model_key}: {np.sum(~np.isnan(dp_long_pred))} valid points")

    Dp_long_index = histgbm_results_long[DP_MODEL_TYPE]
    print(f"  [ok] Reconstructed {np.sum(~np.isnan(Dp_long_index))} valid Dp_index points (production model: {DP_MODEL_TYPE})")

    n_neg_long = np.sum((Dp_long_index < 0) & ~np.isnan(Dp_long_index))
    n_total_long = np.sum(~np.isnan(Dp_long_index))
    print(f"  Long-term Dp_index range: {np.nanmin(Dp_long_index):.2f} to {np.nanmax(Dp_long_index):.2f}")
    if n_neg_long > 0:
        print(f"  [warn] {n_neg_long}/{n_total_long} ({100 * n_neg_long / n_total_long:.2f}%) negative values")
    else:
        print(f"  [ok] All values >= 0")

    # Save DP time series to CSV
    print("\n  Saving DP time series to CSV...")

    # Align Dp_sat with the long time grid (interpolate to match t_grid_long)
    # Dp_sat is computed on t_grid, need to map it to t_grid_long
    dp_sat_on_long_grid = np.full(len(t_grid_long), np.nan)

    # Create mapping from t_grid to indices in t_grid_long
    t_grid_seconds = np.array([(t - t_grid_long[0]).total_seconds() for t in t_grid])
    t_grid_long_seconds = np.array([(t - t_grid_long[0]).total_seconds() for t in t_grid_long])

    # Interpolate Dp_sat onto the long grid
    valid_dp_sat = ~np.isnan(Dp_sat)
    if np.any(valid_dp_sat):
        dp_sat_on_long_grid = np.interp(
            t_grid_long_seconds,
            t_grid_seconds[valid_dp_sat],
            Dp_sat[valid_dp_sat],
            left=np.nan,
            right=np.nan
        )

    # Create DataFrame for easy CSV export
    dp_df = pd.DataFrame({
        'datetime': [t.isoformat() for t in t_grid_long],
        'dp_sat': dp_sat_on_long_grid,
        'dp_def': histgbm_results_long['Dp_def'],
        'dp_est': histgbm_results_long['Dp_est']
    })

    # The long grid spans the whole SW-All.csv record, but the models also need inputs
    # (OMNI, Bremen, Mg II) that start later and may end earlier. Drop the leading and
    # trailing rows where no Dp value exists; interior rows are kept so the grid stays
    # regular (NaN marks gaps).
    any_valid = dp_df[['dp_sat', 'dp_def', 'dp_est']].notna().any(axis=1).to_numpy()
    if any_valid.any():
        first_row, last_row = np.argmax(any_valid), len(any_valid) - 1 - np.argmax(any_valid[::-1])
        dp_df = dp_df.iloc[first_row:last_row + 1].reset_index(drop=True)

    dp_csv_path = script_dir / "dp_timeseries_longterm.csv.gz"

    # Write the gzipped CSV with metadata as header comments. The gzip header gets a fixed
    # timestamp and no file name, so identical data always gives an identical file.
    with open(dp_csv_path, 'wb') as raw, \
            gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz, \
            io.TextIOWrapper(gz, encoding='utf-8', newline='') as f:
        f.write(f"# Planetary Satellite Drag Index (Dp) Time Series\n")
        f.write(f"# Model Type: {DP_MODEL_TYPE}\n")
        f.write(f"# Start Date: {dp_df['datetime'].iloc[0]}\n")
        f.write(f"# End Date: {dp_df['datetime'].iloc[-1]}\n")
        f.write(f"# Number of Points: {len(dp_df)}\n")
        f.write(f"# Dp anchor: Q{DP_ANCHOR_PERCENTILE:g}(Dp_sat) = {DP_ANCHOR_VALUE:g}; "
                f"scale factors s are fit against Dp (a_dot_n = s * Dp, s < 0), "
                f"so no consensus-to-index constant is needed\n")
        f.write(f"# Description: Long-term reconstruction of Dp index using HistGBM model\n")
        f.write(f"# Columns:\n")
        f.write(f"#   dp_sat: Satellite-derived Dp (available for limited period where satellite data exists)\n")
        f.write(f"#   dp_def: HistGBM with combined feature set (where all of its observed inputs exist)\n")
        f.write(f"#   dp_est: HistGBM with minimal feature set (where all of its observed inputs exist)\n")
        f.write(f"#   Values are NaN wherever a required input is missing; no input is extrapolated\n")
        f.write(f"#\n")
        # Write the data
        dp_df.to_csv(f, index=False)

    print(f"  [ok] Saved DP time series to: {dp_csv_path}")
    print(f"    Contains {len(dp_df)} hourly time points ({dp_df['datetime'].iloc[0]} to {dp_df['datetime'].iloc[-1]})")
    for col in ('dp_sat', 'dp_def', 'dp_est'):
        valid_rows = dp_df.loc[dp_df[col].notna(), 'datetime']
        if len(valid_rows):
            print(f"    {col}: {len(valid_rows)} valid points, {valid_rows.iloc[0]} to {valid_rows.iloc[-1]}")

    # Report (and optionally prune) TLE files that did not pass the filters
    tle_dir_path = Path(TLE_DIR)
    all_tle_files = set(tle_files(tle_dir_path))
    used_sat_ids = set(satellites.keys())
    unused_files = all_tle_files - used_sat_ids

    if not unused_files:
        print(f"\n  [ok] All {len(all_tle_files)} TLE files in solarcycle_tles passed the filters")
    elif PRUNE_UNUSED_TLES:
        print(f"\n  Pruning {len(unused_files)} TLE files that did not pass the filters (PRUNE_UNUSED_TLES=True)...")
        for sat_id in sorted(unused_files):
            file_path = tle_file(tle_dir_path, sat_id)
            if file_path is not None:
                file_path.unlink()
        print(f"  [ok] Deleted {len(unused_files)} TLE files; kept {len(used_sat_ids)}")
    else:
        print(f"\n  [info] {len(unused_files)}/{len(all_tle_files)} TLE files in solarcycle_tles did not "
              f"pass the filters (left in place; set PRUNE_UNUSED_TLES=True to delete them)")

    print(f"\n  Finding top 10 events (3-day windows) over the reconstructed {DP_MODEL_TYPE} history...")
    dp_top10 = top_n_events(t_grid_long, Dp_long_index, n=10, window_days=3, minimize=False)
    print_top_events_table(f"Top 10 {DP_MODEL_TYPE} events", dp_top10, value_label='Dp')

    dst_long = reindex_within_record(omni_df['dst'], t_grid_long, 'nearest', HOURLY_RECORD_SPAN).values
    dst_top10 = top_n_events(t_grid_long, dst_long, n=10, window_days=3, minimize=True)
    print_top_events_table("Top 10 Dst events", dst_top10, value_label='Dst [nT]')

    print("\n[5/5] Creating figures...")

    print("\n  Four-panel orbital plot (2024) -> fig1_four_panel_orbits.pdf")
    date_2024_start, date_2024_end = datetime(2024, 1, 1), datetime(2024, 7, 29)
    sat_ids_selected = select_satellites_by_filesize(satellites, TLE_DIR, n=5, offset=10)
    print(f"  Selected satellites for 4-panel plot: {sat_ids_selected}")

    # Print orbital parameters for selected satellites
    print("\n  Orbital parameters (mean values over 2024 period):")
    print(f"  {'Sat ID':<10} {'Alt (km)':<12} {'Eccentricity':<15} {'Inclination ( deg)':<15}")
    print("  " + "-" * 55)
    for sat_id in sat_ids_selected:
        if sat_id in satellites:
            data = satellites[sat_id]
            # Filter to 2024 period for representative values
            mask_2024 = np.array([(date_2024_start <= t <= date_2024_end) for t in data['times']])
            if np.sum(mask_2024) > 0:
                mean_alt = np.mean(data['sma'][mask_2024] - R_E)
                mean_ecc = np.mean(data['ecc'][mask_2024])
                mean_inc = np.mean(data['inc'][mask_2024])
            else:
                # Fall back to all-time mean if no 2024 data
                mean_alt = np.mean(data['sma'] - R_E)
                mean_ecc = np.mean(data['ecc'])
                mean_inc = np.mean(data['inc'])
            print(f"  {sat_id:<10} {mean_alt:>8.1f}    {mean_ecc:>10.6f}      {mean_inc:>10.2f}")
    print()

    plot_four_panel_orbits(
        satellites, sat_ids_selected, date_2024_start, date_2024_end,
        mode=NORMALIZATION_MODE, scale_factors=scale_factors, t_grid=t_grid, dp=Dp_sat
    )

    if PLOT_INDIVIDUAL_SATELLITES:
        print("\n  Individual satellite signals -> fig_individual_satellites.pdf/.html")
        plot_individual_signals(t_grid, sat_a_dot_ns, satellites)
        plot_individual_signals_interactive(t_grid, sat_a_dot_ns, satellites)
    else:
        print("\n  Skipping individual satellite signals (PLOT_INDIVIDUAL_SATELLITES=False)")

    print("\n  Dp_sat vs Dp_def / Dp_est -> fig_dp_comparison.pdf")
    plot_dp_comparison(t_grid, Dp_sat, {key: res['dp_index'] for key, res in histgbm_results.items()},
                        datetime(2023, 7, 1), datetime(2024, 7, 31))

    print("\n  Long-term Dp_sat (TLE period) -> fig_dp_longterm.pdf")
    plot_dp_longterm(t_grid, Dp_sat)

    print(f"\n  Reconstructed {DP_MODEL_TYPE} over the full space-weather record "
          f"-> fig_dp_longterm_reconstructed.pdf")
    plot_dp_longterm_reconstructed(t_grid_long, Dp_long_index)

    print("\n  Space weather panel (2024) -> fig_space_weather_panel.pdf")
    plot_space_weather_panel(sw_df_3hour, t_grid, Dp_sat, date_2024_start, date_2024_end)

    print("\n  Residual diagnostics -> fig_residual_diagnostics.pdf")
    plot_residual_diagnostics(t_grid, sat_a_dot_ns, satellites)

    if SAMPLE_SATELLITE_ID is not None:
        sample_satellites = satellites
        if SAMPLE_SATELLITE_ID not in sample_satellites:
            print(f"  '{SAMPLE_SATELLITE_ID}' not in solarcycle_tles; checking query_tles...")
            query_data = load_satellite_from_dirs(SAMPLE_SATELLITE_ID, [QUERY_TLE_DIR], min_points=50)
            if query_data is not None:
                sample_satellites = {**satellites, SAMPLE_SATELLITE_ID: query_data}
            else:
                print(f"  [warn] '{SAMPLE_SATELLITE_ID}' not found in query_tles either; skipping sample-satellite figures")

        print(f"\n  Sample satellite leave-one-out validation ({SAMPLE_SATELLITE_ID}) "
              f"-> fig_sample_satellite_validation_{SAMPLE_SATELLITE_ID}.pdf")
        validation = run_sample_satellite_validation(sample_satellites, t_grid, SAMPLE_SATELLITE_ID, mode=NORMALIZATION_MODE)
        if validation is not None:
            plot_sample_satellite_validation(validation)

        print(f"\n  Dp_def vs normalized decay rate ({SAMPLE_SATELLITE_ID}) "
              f"-> fig_dp_def_vs_a_dot_n_heatmap_{SAMPLE_SATELLITE_ID}.pdf")
        plot_dp_def_vs_a_dot_n_heatmap(
            sample_satellites, t_grid, histgbm_results['Dp_def']['dp_index'],
            SAMPLE_SATELLITE_ID, bins=60
        )


    # ========================================================================
    # Validation correlations for ~1000 random debris satellites
    # ========================================================================

    print("\n  Computing validation correlations for random debris satellites...")

    # Load validation satellites from random_debris_2024
    VALIDATION_TLE_DIR = str(script_dir / "data" / "tles" / "random_debris_2024") + "/"
    print(f"  Loading validation satellites from: {VALIDATION_TLE_DIR}")

    validation_satellites = load_satellites(VALIDATION_TLE_DIR, min_points=50)
    print(f"  Loaded {len(validation_satellites)} validation satellites")

    # Get consensus satellite IDs (those used in main computation)
    consensus_sat_ids = set(satellites.keys())
    print(f"  Consensus computed from {len(consensus_sat_ids)} satellites")

    # Exclude any validation satellites that are in consensus
    validation_satellites = {
        sat_id: data for sat_id, data in validation_satellites.items()
        if sat_id not in consensus_sat_ids
    }
    print(f"  After exclusion: {len(validation_satellites)} validation satellites (not in consensus)")

    if len(validation_satellites) > 0:
        # Apply SMA correction to validation satellites if enabled
        if ENABLE_SMA_CORRECTION:
            print("  Applying SMA correction to validation satellites...")
            validation_satellites = correct_satellites_sma(validation_satellites, atol_km=SMA_CORRECTION_ATOL_KM)

        # Compute correlations
        correlations = compute_validation_correlations(
            validation_satellites, consensus_sat_ids, t_grid, histgbm_results['Dp_def']['dp_index']
        )

        if len(correlations) > 0:
            # Plot histogram
            plot_correlation_histogram(correlations)

            # Create combined figure (heatmap for SAMPLE_SATELLITE_ID + scatter plot)
            if SAMPLE_SATELLITE_ID is not None:
                print(f"\n  Creating combined figure: heatmap for {SAMPLE_SATELLITE_ID} + correlation vs eccentricity...")
                plot_combined_heatmap_and_scatter(
                    sample_satellites, t_grid, histgbm_results['Dp_def']['dp_index'],
                    SAMPLE_SATELLITE_ID, correlations
                )
        else:
            print(f"  [warn] No valid correlations computed")
    else:
        print(f"  [warn] No validation satellites remaining after exclusion")


    print("\n" + "=" * 70)
    print("COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
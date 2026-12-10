#!/usr/bin/env python3
"""
Step 2 of the Dp pipeline: Swarm-A propagation validation.

Propagates Swarm-A from its SP3 precise orbit under three drag models and compares each
against the SP3 truth:
    1) Gravity-only
    2) NRLMSIS 2.1 drag with a ballistic coefficient fit to SP3 truth
    3) Dp-driven along-track drag surrogate (uses dp_timeseries_longterm.csv.gz from step 1)

Scenario (defaults below):
- 7-day pre-fit window for the MSIS ballistic coefficient
- 7-day TLE window for the Dp scale factor of the reference object (fit directly against
  Dp: a_dot_n ~= s * Dp)
- 7-day forward propagation from PROP_START, seeded with the SP3 state at PROP_START
- custom fixed-step RK4 propagator: point-mass + J2 Earth gravity, Sun/Moon third-body
  gravity from precomputed astropy ephemerides
- MSIS evaluated along a reference orbit and interpolated (USE_FULL_FIDELITY_MSIS=False)
- comparison figure uses the smoothed mean SMA altitude

The functions here are also the code paths timed by measure_cost_comparison.py (step 3).

AI assistance disclosure: Claude (Anthropic) was used to help write, refactor, and document
this script. All technical content has been reviewed by the author.
"""

import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import astropy.units as u
import erfa
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymsis
from astropy.coordinates import (
    GCRS,
    ITRS,
    CartesianDifferential,
    CartesianRepresentation,
    EarthLocation,
    get_body_barycentric_posvel,
)
from astropy.time import Time
from astropy.utils import iers
from scipy.optimize import minimize_scalar
from scipy.signal import butter, sosfiltfilt

from compute_dp_index import (
    ANALYSIS_WINDOW_END,
    ANALYSIS_WINDOW_START,
    ENABLE_SMA_CORRECTION,
    MIN_POINTS_IN_WINDOW,
    _compute_a_dot_n_raw,
    _fit_single_satellite_scale_against_dp,
    _interp_and_weight,
    build_t_grid_from_satellites,
    compute_dp_from_satellites,
    correct_satellites_sma,
    dens_expo,
    load_satellites,
    read_sw_all_csv,
    restrict_satellites_to_window,
    tle_file,
)
from load_dp_from_csv import interpolate_dp_to_grid

iers.conf.auto_download = False


# =========================================================
# CONSTANTS
# =========================================================

MU_EARTH = 398600.4418
MU_SUN = 132712440017.99
MU_MOON = 4902.800118
R_E_KM = 6378.137
J2 = 1.08262668e-3
OMEGA_EARTH_RAD_S = 7.2921150e-5
J2000_UTC = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


# =========================================================
# USER CONFIG
# =========================================================

DP_REFERENCE_SAT_ID = "39452"
DP_INDEX_SOURCE = "Dp_est"     # "Dp_sat" | "Dp_est" | "Dp_def"

SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR / "data"
FIG_DIR = SCRIPT_DIR / "fig"
FIG_DIR.mkdir(exist_ok=True)

SP3_DIR = DATA_DIR / "swarm_a" / "sp3_com"
SP3_SATELLITE_ID = None
SP3_VELOCITY_SCALE_TO_MPS = 0.1

PROP_START = datetime(2024, 5, 9, 0, 0, 0)
PROP_END = PROP_START + timedelta(days=7)

FIT_WINDOW_DAYS = 7.0

# By default the MSIS ballistic coefficient is fit against SP3 truth over the fit window
# (fit_msis_bc, about a minute). MANUAL_MSIS_BC is the value that fit returns for the
# default scenario (interpolated MSIS, 7-day window); set USE_MANUAL_MSIS_BC = True to
# skip the fit. Change it if you change the scenario.
USE_MANUAL_MSIS_BC = False
MANUAL_MSIS_BC = 0.0058923313

USE_FULL_FIDELITY_MSIS = False

# GCRS->geodetic conversion for MSIS inputs. True: interpolate a cached GCRS->ITRS rotation
# (exact astropy matrices every FRAME_CACHE_NODE_STEP_S, plus exact Earth rotation for the
# offset to the nearest node) and convert with erfa.gc2gd (~5 us/call, within ~3 cm of
# astropy). False: full astropy transform on every call (~1.5 ms/call).
FAST_FRAME_TRANSFORM = True
FRAME_CACHE_NODE_STEP_S = 60.0

MSIS_BC_BOUNDS = (1e-3, 1e-1)
MSIS_GRID_POINTS = 12
MSIS_REFINE_AFTER_GRID = True
MSIS_MAX_REFINEMENT_EVALS = 20
MSIS_PARALLEL_WORKERS = max(1, min(8, (os.cpu_count() or 2) - 1))
MSIS_FIT_SAMPLE_STRIDE = 2
MSIS_REFERENCE_SAMPLE_STEP_S = 60.0

PROPAGATION_STEP_S = 30.0
THIRD_BODY_EPHEM_SAMPLE_STEP_S = 300.0

CALIBRATION_WINDOW_DAYS = 7.0   # Dp scale-factor fit window (matches FIT_WINDOW_DAYS for MSIS)
DP_EVENT_START = PROP_START

RTN_WEIGHT_R = 1.0
RTN_WEIGHT_T = 1.0
RTN_WEIGHT_N = 1.0
REMOVE_MEAN_ALONG_TRACK_BIAS = False

# Mean SMA altitude smoothing for the comparison figure
SMA_AVERAGING_N_ORBITS = 1.0  # Boxcar over 1 orbit (~1.5 hours)
SMA_LOWPASS_CUTOFF_HOURS = 3.0  # Light low-pass to preserve storm dynamics
SMA_LOWPASS_ORDER = 3  # Gentle rolloff
EDGE_PAD_CUTOFF_MULTIPLE = 2.0
REMOVE_SP3_ARC_STEPS = False
SP3_ARC_STEP_FIT_HOURS = 3.0
PLOT_TRIM_END_HOURS = 6.0

SAVE_PAPER_FIGURE = True

SW_ALL_CSV = DATA_DIR / "space_weather" / "SW-All.csv"
TLE_DIR = str(DATA_DIR / "tles" / "solarcycle_tles") + "/"
QUERY_TLE_DIR = str(DATA_DIR / "tles" / "query_tles") + "/"

# The reference object's TLEs: query_tles if it was queried separately, else the population.
DP_QUERY_TLE_FILE = tle_file(QUERY_TLE_DIR, DP_REFERENCE_SAT_ID)
DP_IS_QUERY_SAT = DP_QUERY_TLE_FILE is not None
DP_TLE_FILE = DP_QUERY_TLE_FILE if DP_IS_QUERY_SAT else tle_file(TLE_DIR, DP_REFERENCE_SAT_ID)

COLOR_TRUTH = "black"
COLOR_DP = "firebrick"
COLOR_MSIS = "darkcyan"
COLOR_GRAV = "darkgray"
DP_INDEX_COLOR = "tab:blue"
DP_INDEX_ALPHA = 0.4
MSIS_LABEL = "MSIS (full)" if USE_FULL_FIDELITY_MSIS else "MSIS (interp)"

FIG_SIZE_IN = (5.0, 3.6)
FIG_DPI = 300
AXIS_FONT_SIZE = 8
TICK_FONT_SIZE = 7.5
GRID_COLOR = "0.92"
GRID_LINEWIDTH = 0.4
SERIES_LINEWIDTH = 1.3


# =========================================================
# DATA STRUCTURES
# =========================================================

@dataclass
class SpaceWeatherMSIS21:
    df: pd.DataFrame
    # get_indices depends only on (UTC date, 3-hour slot), so results are memoized on that key.
    _index_cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    @classmethod
    def from_csv(cls, csv_path):
        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"Space weather CSV not found: {csv_path}")

        # Shared reader: correct centuries for two-digit years, observed rows only.
        df = read_sw_all_csv(csv_path)

        required = [
            "DATE",
            "AP1", "AP2", "AP3", "AP4", "AP5", "AP6", "AP7", "AP8",
            "AP_AVG", "F10.7_OBS", "F10.7_OBS_CENTER81",
        ]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required SW-All.csv columns: {missing}")

        df["date"] = df["datetime"].dt.tz_localize("UTC")
        df = (
            df[[
                "date",
                "F10.7_OBS", "F10.7_OBS_CENTER81", "AP_AVG",
                "AP1", "AP2", "AP3", "AP4", "AP5", "AP6", "AP7", "AP8",
            ]]
            .rename(columns={
                "F10.7_OBS": "f107",
                "F10.7_OBS_CENTER81": "f107a",
                "AP_AVG": "ap_daily",
                "AP1": "ap1", "AP2": "ap2", "AP3": "ap3", "AP4": "ap4",
                "AP5": "ap5", "AP6": "ap6", "AP7": "ap7", "AP8": "ap8",
            })
            .sort_values("date")
            .reset_index(drop=True)
        )
        return cls(df=df)

    def get_indices(self, dt_utc):
        dt_key = dt_utc.astimezone(timezone.utc) if dt_utc.tzinfo is not None else dt_utc
        key = (dt_key.year, dt_key.month, dt_key.day, dt_key.hour // 3)
        cached = self._index_cache.get(key)
        if cached is None:
            cached = self._index_cache[key] = self._compute_indices(dt_utc)
        f107, f107a, aps = cached
        return f107, f107a, list(aps)

    def _compute_indices(self, dt_utc):
        ts = pd.Timestamp(dt_utc)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")

        rows = self.df[self.df["date"] <= ts]
        row_idx = rows.index[-1] if len(rows) else 0
        row = self.df.iloc[row_idx]

        f107 = float(row["f107"])
        f107a = float(row["f107a"])
        ap_daily = float(row["ap_daily"])
        slot = min(ts.hour // 3, 7)

        start_idx = max(0, row_idx - 3)
        ap_seq = []
        for idx in range(start_idx, row_idx + 1):
            r = self.df.iloc[idx]
            ap_seq.extend(float(r[f"ap{i}"]) for i in range(1, 9))

        current_index = (row_idx - start_idx) * 8 + int(slot)

        def get_bin(back_steps):
            idx = current_index - back_steps
            return ap_seq[idx] if idx >= 0 else ap_daily

        ap0 = get_bin(0)
        apm3 = get_bin(1)
        apm6 = get_bin(2)
        apm9 = get_bin(3)
        hist_12_33 = [get_bin(k) for k in range(4, 12)]
        hist_36_57 = [get_bin(k) for k in range(12, 20)]
        aps = [ap_daily, ap0, apm3, apm6, apm9, float(np.mean(hist_12_33)), float(np.mean(hist_36_57))]
        return f107, f107a, aps


@dataclass
class DPData:
    """Dp driver for the propagator.

    scale_sat is the target satellite's drag sensitivity in a_dot_n per Dp unit, fit
    against dp_selected itself, and is NEGATIVE: the satellite's decay rate follows as
    dp_selected * scale_sat * norm_factor with no rescaling and no sign flip.
    """
    t_grid_seconds: np.ndarray
    t_grid_epoch: datetime
    dp_selected: np.ndarray
    scale_sat: float
    dp_index_source: str

    @property
    def t_grid_epoch_seconds(self):
        return utc_to_j2000_seconds(self.t_grid_epoch)


@dataclass
class ThirdBodyEphemeris:
    sample_times_j2000_s: np.ndarray
    r_sun_km: np.ndarray
    r_moon_km: np.ndarray


# =========================================================
# GENERIC HELPERS
# =========================================================

def utc_to_j2000_seconds(dt):
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (dt - J2000_UTC).total_seconds()


def j2000_seconds_to_utc_datetime(t):
    return J2000_UTC + timedelta(seconds=float(t))


def _naive_utc(dt):
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def altitude_from_r_km(r_km):
    return np.linalg.norm(np.asarray(r_km, dtype=float)) - R_E_KM


def compute_keplerian_sma_km(r_km, v_kmps):
    r = np.asarray(r_km, dtype=float)
    v = np.asarray(v_kmps, dtype=float)
    rmag = np.linalg.norm(r)
    vmag = np.linalg.norm(v)
    energy = 0.5 * vmag**2 - MU_EARTH / rmag
    return -MU_EARTH / (2.0 * energy)


def hermite_interpolate_position(t_query, node_times, node_pos, node_vel, seconds_per_time_unit=3600.0):
    t_query = np.atleast_1d(np.asarray(t_query, dtype=float))
    node_times = np.asarray(node_times, dtype=float)
    node_pos = np.asarray(node_pos, dtype=float)
    node_vel = np.asarray(node_vel, dtype=float)

    if len(node_times) < 2:
        return np.repeat(node_pos[:1], len(t_query), axis=0)

    t_clamped = np.clip(t_query, node_times[0], node_times[-1])
    i0 = np.clip(np.searchsorted(node_times, t_clamped, side="right") - 1, 0, len(node_times) - 2)
    i1 = i0 + 1

    t0 = node_times[i0]
    span = node_times[i1] - t0
    s = np.where(span > 0.0, (t_clamped - t0) / np.where(span > 0.0, span, 1.0), 0.0)

    s2 = s * s
    s3 = s2 * s
    h00 = 2.0 * s3 - 3.0 * s2 + 1.0
    h10 = s3 - 2.0 * s2 + s
    h01 = -2.0 * s3 + 3.0 * s2
    h11 = s3 - s2

    span_s = (span * seconds_per_time_unit)[:, None]
    return (
        h00[:, None] * node_pos[i0]
        + h10[:, None] * span_s * node_vel[i0]
        + h01[:, None] * node_pos[i1]
        + h11[:, None] * span_s * node_vel[i1]
    )


# =========================================================
# SP3 READ / TRUTH
# =========================================================

def read_sp3(file_path):
    sp3_data = {}
    current_epoch = None
    data_started = False

    with open(file_path, "r", encoding="latin-1", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.rstrip("\n")
            if not data_started:
                if line.startswith("*"):
                    data_started = True
                else:
                    continue

            if line.startswith("*"):
                tokens = line.split()
                second = float(tokens[6])
                sec_int = int(second)
                micro = int(round((second - sec_int) * 1e6))
                current_epoch = datetime(
                    int(tokens[1]), int(tokens[2]), int(tokens[3]),
                    int(tokens[4]), int(tokens[5]), sec_int, micro
                )
                sp3_data[current_epoch] = {}
            elif line.startswith("P"):
                sat = line[1:4].strip()
                sp3_data[current_epoch].setdefault(sat, {}).update({
                    "x": float(line[4:18].strip()),
                    "y": float(line[18:32].strip()),
                    "z": float(line[32:46].strip()),
                })
            elif line.startswith("V"):
                sat = line[1:4].strip()
                sp3_data[current_epoch].setdefault(sat, {}).update({
                    "vx": float(line[4:18].strip()),
                    "vy": float(line[18:32].strip()),
                    "vz": float(line[32:46].strip()),
                })
    return sp3_data


def load_all_sp3_paths(sp3_dir):
    all_paths = {}
    sp3_files = sorted(p for p in Path(sp3_dir).iterdir() if p.is_file() and p.suffix.lower() == ".sp3")
    if not sp3_files:
        raise RuntimeError(f"No .sp3 files found in {sp3_dir}")

    for f in sp3_files:
        print(f"Reading SP3: {f.name}")
        sp3_data = read_sp3(f)
        for epoch_dt, sat_map in sp3_data.items():
            for sat, data in sat_map.items():
                if all(k in data for k in ("x", "y", "z", "vx", "vy", "vz")):
                    all_paths.setdefault(sat, []).append(
                        (epoch_dt, data["x"], data["y"], data["z"], data["vx"], data["vy"], data["vz"])
                    )

    for sat, rows in list(all_paths.items()):
        dedup = {row[0]: row for row in sorted(rows, key=lambda r: r[0])}
        all_paths[sat] = [dedup[t] for t in sorted(dedup)]
    return all_paths


def get_eci_state_from_sp3_path(path_rows, velocity_scale_to_mps):
    state_array = np.array([
        [t, x, y, z, vx * velocity_scale_to_mps, vy * velocity_scale_to_mps, vz * velocity_scale_to_mps]
        for (t, x, y, z, vx, vy, vz) in path_rows
    ], dtype=object)

    obstime_dt = state_array[:, 0]
    obstime = Time(obstime_dt)

    rep = CartesianRepresentation(
        state_array[:, 1].astype(float) * u.km,
        state_array[:, 2].astype(float) * u.km,
        state_array[:, 3].astype(float) * u.km,
    ).with_differentials(CartesianDifferential(
        state_array[:, 4].astype(float) * (u.m / u.s),
        state_array[:, 5].astype(float) * (u.m / u.s),
        state_array[:, 6].astype(float) * (u.m / u.s),
    ))

    gcrs = ITRS(rep, obstime=obstime).transform_to(GCRS(obstime=obstime))
    pos = gcrs.cartesian
    vel = pos.differentials["s"]

    return np.column_stack([
        obstime_dt,
        pos.x.to(u.km).value,
        pos.y.to(u.km).value,
        pos.z.to(u.km).value,
        vel.d_x.to(u.km / u.s).value,
        vel.d_y.to(u.km / u.s).value,
        vel.d_z.to(u.km / u.s).value,
    ])


def slice_truth_window(truth_state, start_dt, end_dt):
    mask = np.array([(row[0] >= start_dt) and (row[0] <= end_dt) for row in truth_state], dtype=bool)
    return truth_state[mask]


def nearest_state_index_at_epoch(state_array, target_dt):
    return int(np.argmin([abs((row[0] - target_dt).total_seconds()) for row in state_array]))



# =========================================================
# EPHEMERIDES / FRAMES
# =========================================================

def get_sun_moon_positions_km(dt_utc):
    t = Time(dt_utc)
    earth_pos, earth_vel = get_body_barycentric_posvel("earth", t)
    sun_pos, sun_vel = get_body_barycentric_posvel("sun", t)
    moon_pos, moon_vel = get_body_barycentric_posvel("moon", t)

    r_sun = (sun_pos.xyz - earth_pos.xyz).to(u.km).value
    r_moon = (moon_pos.xyz - earth_pos.xyz).to(u.km).value
    return r_sun, r_moon


def precompute_sun_moon_history(start_dt, end_dt, sample_step_s=300.0):
    t0 = utc_to_j2000_seconds(start_dt)
    tf = utc_to_j2000_seconds(end_dt)
    sample_times = np.arange(t0, tf + 0.5 * sample_step_s, sample_step_s, dtype=float)

    dts = [j2000_seconds_to_utc_datetime(t) for t in sample_times]
    obstime = Time(dts)

    earth_pos, _ = get_body_barycentric_posvel("earth", obstime)
    sun_pos, _ = get_body_barycentric_posvel("sun", obstime)
    moon_pos, _ = get_body_barycentric_posvel("moon", obstime)

    r_sun = (sun_pos.xyz - earth_pos.xyz).to(u.km).value.T
    r_moon = (moon_pos.xyz - earth_pos.xyz).to(u.km).value.T

    return ThirdBodyEphemeris(
        sample_times_j2000_s=sample_times,
        r_sun_km=np.asarray(r_sun, dtype=float),
        r_moon_km=np.asarray(r_moon, dtype=float),
    )


def interpolate_third_body_positions(t_j2000_s, third_body_ephem):
    t = float(t_j2000_s)
    tt = third_body_ephem.sample_times_j2000_s

    if len(tt) == 1:
        return third_body_ephem.r_sun_km[0], third_body_ephem.r_moon_km[0]

    t_clamped = min(max(t, float(tt[0])), float(tt[-1]))

    r_sun = np.array([
        np.interp(t_clamped, tt, third_body_ephem.r_sun_km[:, i])
        for i in range(3)
    ], dtype=float)

    r_moon = np.array([
        np.interp(t_clamped, tt, third_body_ephem.r_moon_km[:, i])
        for i in range(3)
    ], dtype=float)

    return r_sun, r_moon


# Earth rotation angle rate (IAU 2000 ERA definition), rad/s of UT1.
_ERA_RATE_RAD_S = 2.0 * math.pi * 1.00273781191135448 / 86400.0
_FRAME_BLOCK_S = 86400.0
_GCRS_TO_ITRS_BLOCKS = {}


def _gcrs_to_itrs_block(block_idx):
    """Exact astropy GCRS->ITRS rotation matrices at nodes spanning one day, built once."""
    mats = _GCRS_TO_ITRS_BLOCKS.get(block_idx)
    if mats is not None:
        return mats
    n_nodes = int(round(_FRAME_BLOCK_S / FRAME_CACHE_NODE_STEP_S)) + 1
    node_t = block_idx * _FRAME_BLOCK_S + FRAME_CACHE_NODE_STEP_S * np.arange(n_nodes)
    obstime = Time([j2000_seconds_to_utc_datetime(t) for t in node_t])
    mats = np.empty((n_nodes, 3, 3))
    for j in range(3):
        basis = np.zeros((3, n_nodes))
        basis[j] = 1.0
        itrs = GCRS(CartesianRepresentation(basis * u.km), obstime=obstime).transform_to(
            ITRS(obstime=obstime)).cartesian
        mats[:, :, j] = np.stack([itrs.x.value, itrs.y.value, itrs.z.value], axis=1)
    _GCRS_TO_ITRS_BLOCKS[block_idx] = mats
    return mats


def gcrs_to_itrs_fast(t_j2000_s, r_gcrs):
    """GCRS->ITRS using the nearest cached matrix plus exact Earth rotation for the offset.

    Precession, nutation and polar motion change negligibly over half a node step; only the
    Earth rotation angle matters there, and it is applied analytically about the z axis.
    """
    block_idx = int(t_j2000_s // _FRAME_BLOCK_S)
    k = int(round((t_j2000_s - block_idx * _FRAME_BLOCK_S) / FRAME_CACHE_NODE_STEP_S))
    x = _gcrs_to_itrs_block(block_idx)[k] @ np.asarray(r_gcrs, dtype=float)
    dt = t_j2000_s - (block_idx * _FRAME_BLOCK_S + k * FRAME_CACHE_NODE_STEP_S)
    c, s = math.cos(_ERA_RATE_RAD_S * dt), math.sin(_ERA_RATE_RAD_S * dt)
    return np.array([c * x[0] + s * x[1], -s * x[0] + c * x[1], x[2]])


def eci_to_geodetic(dt_utc, r_eci_km):
    if FAST_FRAME_TRANSFORM:
        r_itrs_m = gcrs_to_itrs_fast(utc_to_j2000_seconds(dt_utc), r_eci_km) * 1e3
        lon, lat, h_m = erfa.gc2gd(1, r_itrs_m)  # WGS84, same routine astropy uses
        return math.degrees(lat), math.degrees(lon), max(0.0, h_m / 1e3)
    return eci_to_geodetic_astropy(dt_utc, r_eci_km)


def eci_to_geodetic_astropy(dt_utc, r_eci_km):
    rep = CartesianRepresentation(
        x=float(r_eci_km[0]) * u.km,
        y=float(r_eci_km[1]) * u.km,
        z=float(r_eci_km[2]) * u.km,
    )
    gcrs = GCRS(rep, obstime=Time(dt_utc))
    itrs = gcrs.transform_to(ITRS(obstime=Time(dt_utc)))
    x_m = itrs.cartesian.x.to(u.m).value
    y_m = itrs.cartesian.y.to(u.m).value
    z_m = itrs.cartesian.z.to(u.m).value
    geo = EarthLocation.from_geocentric(x_m * u.m, y_m * u.m, z_m * u.m).to_geodetic()

    lat = geo.lat.to(u.deg).value
    lon = geo.lon.to(u.deg).value
    if lon > 180.0:
        lon -= 360.0
    elif lon < -180.0:
        lon += 360.0
    alt_km = max(0.0, geo.height.to(u.km).value)
    return lat, lon, alt_km


# =========================================================
# Dp LOADING / SCALING
# =========================================================

def _load_target_satellite_data(target_sat_id, satellites, is_query_sat):
    if not is_query_sat:
        if target_sat_id not in satellites:
            raise KeyError(f"Target satellite {target_sat_id!r} not found in main TLE population.")
        return satellites[target_sat_id]

    query_sats = load_satellites(QUERY_TLE_DIR, min_points=50)
    if target_sat_id not in query_sats:
        raise KeyError(f"Target satellite {target_sat_id!r} not found in query TLEs.")
    return query_sats[target_sat_id]


def load_dp_driver(target_sat_id, event_start, calibration_window_days, dp_index_source):
    """Environment step for Dp: put the selected Dp index on an hourly grid.

    Returns (t_grid, t_grid_seconds, dp_selected, satellites). `satellites` is the loaded
    TLE population for Dp_sat (needed later to look up the target) and {} otherwise.
    """
    if dp_index_source not in {"Dp_sat", "Dp_est", "Dp_def"}:
        raise ValueError(f"Unknown DP_INDEX_SOURCE: {dp_index_source!r}")

    if dp_index_source in {"Dp_est", "Dp_def"}:
        print(f"Using {dp_index_source} from dp_timeseries_longterm.csv.gz")
        grid_start = (event_start - timedelta(days=calibration_window_days)).replace(hour=0, minute=0, second=0)
        grid_end = PROP_END.replace(hour=0, minute=0, second=0) + timedelta(hours=1)
        n_hours = int((grid_end - grid_start).total_seconds() / 3600) + 1
        t_grid = [grid_start + timedelta(hours=i) for i in range(n_hours)]
        satellites = {}
    else:
        print("Using Dp_sat from TLE population")
        satellites = load_satellites(TLE_DIR, min_points=50)
        if ENABLE_SMA_CORRECTION:
            satellites = correct_satellites_sma(satellites)
        satellites = restrict_satellites_to_window(
            satellites, ANALYSIS_WINDOW_START, ANALYSIS_WINDOW_END, min_points=MIN_POINTS_IN_WINDOW
        )
        _, _, t_grid = build_t_grid_from_satellites(satellites)

    t_grid_seconds = np.array([(t - t_grid[0]).total_seconds() for t in t_grid], dtype=float)

    # Every source is already on the published 0-10 scale, so it drives the propagator
    # directly: scale_sat (fit below) is defined against Dp itself, which is why there is
    # no consensus-to-index constant to load and undo here.
    if dp_index_source == "Dp_sat":
        # Dp_sat IS the satellite consensus, so the target is held out to avoid circularity.
        holdout_satellites = {sid: sat for sid, sat in satellites.items() if sid != target_sat_id}
        dp_selected = compute_dp_from_satellites(holdout_satellites, t_grid, return_individual=False, mode="iterative")
    else:
        model_key = "dp_def" if dp_index_source == "Dp_def" else "dp_est"
        dp_selected = interpolate_dp_to_grid(t_grid, model=model_key)

    return t_grid, t_grid_seconds, np.asarray(dp_selected, dtype=float), satellites


def fit_dp_scale_sat(data, t_grid, dp_selected, event_start, calibration_window_days):
    """Parameter-fit step for Dp: fit the target's scale_sat from its recent TLE decay."""
    tle_cutoff = event_start - timedelta(days=calibration_window_days)
    tle_mask = np.array(data["times"]) >= tle_cutoff
    data_for_scaling = {
        "times": [t for i, t in enumerate(data["times"]) if tle_mask[i]],
        "sma": data["sma"][tle_mask],
    }

    print(f"Filtering TLEs for scale_sat computation: using last {calibration_window_days:g} days only")
    print(f"  TLE window for scaling: {tle_cutoff} -> {event_start}")
    print(f"  TLE count: {len(data_for_scaling['times'])} (filtered from {len(data['times'])})")

    rate_times, _, a_dot_n, _ = _compute_a_dot_n_raw(data_for_scaling["times"], data_for_scaling["sma"])
    a_dot_n_grid, weights_grid = _interp_and_weight(rate_times, a_dot_n, t_grid)

    t_grid_arr = np.array(t_grid)
    calib_start = event_start - timedelta(days=calibration_window_days)
    in_calib_window = (t_grid_arr >= calib_start) & (t_grid_arr <= event_start)

    a_dot_n_calib = np.where(in_calib_window, a_dot_n_grid, np.nan)
    weights_calib = np.where(in_calib_window, weights_grid, 0.0)

    scale_scalar = _fit_single_satellite_scale_against_dp(
        a_dot_n_calib, weights_calib, dp_selected, enable_time_varying=False
    )
    return float(np.nanmedian(scale_scalar))


def build_selected_dp_series(target_sat_id, event_start, calibration_window_days, is_query_sat, dp_index_source):
    t_grid, t_grid_seconds, dp_selected, satellites = load_dp_driver(
        target_sat_id, event_start, calibration_window_days, dp_index_source
    )

    data = _load_target_satellite_data(target_sat_id, satellites, is_query_sat)
    scale_sat = fit_dp_scale_sat(data, t_grid, dp_selected, event_start, calibration_window_days)

    return DPData(
        t_grid_seconds=np.asarray(t_grid_seconds, dtype=float),
        t_grid_epoch=t_grid[0],
        dp_selected=np.asarray(dp_selected, dtype=float),
        scale_sat=float(scale_sat),
        dp_index_source=dp_index_source,
    )


# =========================================================
# FORCE MODELS
# =========================================================

def accel_earth_central_j2(r_km):
    x, y, z = r_km
    r2 = x*x + y*y + z*z
    r = math.sqrt(r2)

    a_central = -MU_EARTH * np.array([x, y, z]) / (r**3)

    z2 = z*z
    factor = 1.5 * J2 * MU_EARTH * (R_E_KM**2) / (r**5)
    zx = 5.0 * z2 / r2
    a_j2 = factor * np.array([
        x * (zx - 1.0),
        y * (zx - 1.0),
        z * (zx - 3.0),
    ])
    return a_central + a_j2


def accel_third_body(r_sc_km, r_body_km, mu_body):
    dr = r_body_km - r_sc_km
    return mu_body * (dr / np.linalg.norm(dr)**3 - r_body_km / np.linalg.norm(r_body_km)**3)


def msis_density_full(dt_utc, r_eci_km, sw):
    lat, lon, alt_km = eci_to_geodetic(dt_utc, r_eci_km)
    f107, f107a, ap = sw.get_indices(dt_utc)
    try:
        dt_naive = _naive_utc(dt_utc)
        result = pymsis.calculate(
            dates=np.array([dt_naive], dtype=object),
            lons=np.array([lon]),
            lats=np.array([lat]),
            alts=np.array([alt_km]),
            f107s=np.array([f107]),
            f107as=np.array([f107a]),
            aps=np.array([ap]),
            version=2.1,
        )
        arr = np.asarray(result)
        if arr.ndim == 1:
            rho = float(arr[0])
        elif arr.ndim == 2:
            rho = float(arr[0, 0])
        elif arr.ndim == 3:
            rho = float(arr[0, 0, 0])
        else:
            rho = 0.0
    except Exception:
        rho = 0.0
    return max(0.0, rho) if np.isfinite(rho) else 0.0


def drag_accel_msis(r_eci_km, v_eci_kmps, rho_kg_m3, bc, area_m2=1.0, mass_kg=1.0):
    r_m = np.asarray(r_eci_km, dtype=float) * 1e3
    v_mps = np.asarray(v_eci_kmps, dtype=float) * 1e3
    omega = np.array([0.0, 0.0, OMEGA_EARTH_RAD_S], dtype=float)
    v_atm = np.cross(omega, r_m)
    v_rel = v_mps - v_atm
    v_rel_norm = np.linalg.norm(v_rel)
    if not np.isfinite(v_rel_norm) or v_rel_norm == 0.0 or rho_kg_m3 <= 0.0:
        return np.zeros(3)
    a_mps2 = -0.5 * rho_kg_m3 * bc * area_m2 / mass_kg * v_rel_norm * v_rel
    return a_mps2 / 1e3


def dp_accel(r_km, v_kmps, t_j2000_s, dp_data):
    altitude_km = altitude_from_r_km(r_km)
    sma_km = compute_keplerian_sma_km(r_km, v_kmps)

    t_rel = float(t_j2000_s - dp_data.t_grid_epoch_seconds)
    if t_rel < dp_data.t_grid_seconds[0] or t_rel > dp_data.t_grid_seconds[-1]:
        dp = 0.0
    else:
        dp = float(np.interp(t_rel, dp_data.t_grid_seconds, dp_data.dp_selected))

    rho_ref_kg_per_km3 = dens_expo(altitude_km) * 1e9
    norm_factor = rho_ref_kg_per_km3 * math.sqrt(sma_km * MU_EARTH)   # kg/(km s)
    # a_dot_n = s * Dp is in km^2/kg (compute_dp_index converts a_dot to km/s before
    # normalizing), so s * Dp * norm_factor is already da/dt in km/s -- no /86400 here.
    # scale_sat < 0, so this is a decay rate (negative) whenever dp > 0.
    rate_km_per_s = dp * dp_data.scale_sat * norm_factor

    n = math.sqrt(MU_EARTH / sma_km**3)
    a_t = rate_km_per_s * n / 2.0

    speed = np.linalg.norm(v_kmps)
    if speed == 0:
        return np.zeros(3)
    return a_t * (v_kmps / speed)


# =========================================================
# PROPAGATOR
# =========================================================

def total_acceleration(t_j2000_s, state, mode, sw=None, bc=None, dp_data=None, rho_interp=None, third_body_ephem=None):
    r = state[:3]
    v = state[3:]

    a = accel_earth_central_j2(r)

    if third_body_ephem is not None:
        r_sun, r_moon = interpolate_third_body_positions(t_j2000_s, third_body_ephem)
    else:
        dt_utc = j2000_seconds_to_utc_datetime(t_j2000_s)
        r_sun, r_moon = get_sun_moon_positions_km(dt_utc)

    a += accel_third_body(r, r_sun, MU_SUN)
    a += accel_third_body(r, r_moon, MU_MOON)

    if mode == "msis":
        # rho_interp=None means full fidelity (MSIS at every evaluation). Deciding from the
        # argument rather than the USE_FULL_FIDELITY_MSIS global keeps spawned fit workers,
        # which re-import this module, on the same mode as the caller.
        if rho_interp is None:
            dt_utc = j2000_seconds_to_utc_datetime(t_j2000_s)
            rho = msis_density_full(dt_utc, r, sw)
        else:
            rho = float(np.interp(t_j2000_s, rho_interp[0], rho_interp[1]))
        a += drag_accel_msis(r, v, rho, bc)

    if mode == "dp":
        a += dp_accel(r, v, t_j2000_s, dp_data)

    return a


def state_derivative(t_j2000_s, state, mode, sw=None, bc=None, dp_data=None, rho_interp=None, third_body_ephem=None):
    rdot = state[3:]
    vdot = total_acceleration(
        t_j2000_s, state, mode,
        sw=sw, bc=bc, dp_data=dp_data, rho_interp=rho_interp, third_body_ephem=third_body_ephem
    )
    return np.concatenate([rdot, vdot])


def rk4_step(f, t, y, h, **kwargs):
    k1 = f(t, y, **kwargs)
    k2 = f(t + 0.5*h, y + 0.5*h*k1, **kwargs)
    k3 = f(t + 0.5*h, y + 0.5*h*k2, **kwargs)
    k4 = f(t + h, y + h*k3, **kwargs)
    return y + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


def propagate_orbit(initial_state_km, start_dt, end_dt, mode, sw=None, bc=None, dp_data=None,
                    rho_interp=None, third_body_ephem=None, step_s=PROPAGATION_STEP_S):
    t0 = utc_to_j2000_seconds(start_dt)
    tf = utc_to_j2000_seconds(end_dt)
    t = t0
    y = np.asarray(initial_state_km, dtype=float).copy()

    times = [0.0]
    states = [y.copy()]

    while t < tf - 1e-9:
        h = min(step_s, tf - t)
        y = rk4_step(
            state_derivative, t, y, h,
            mode=mode, sw=sw, bc=bc, dp_data=dp_data,
            rho_interp=rho_interp, third_body_ephem=third_body_ephem
        )
        t += h
        times.append((t - t0) / 3600.0)
        states.append(y.copy())

    states = np.asarray(states, dtype=float)
    out = np.zeros((len(states), 7), dtype=object)
    out[:, 0] = np.asarray(times, dtype=float)
    out[:, 1:] = states
    return np.asarray(times, dtype=float), out


# =========================================================
# MSIS PRECOMPUTE / FITTING
# =========================================================

def precompute_msis_density_history(reference_initial_state_km, start_dt, end_dt, sw,
                                    sample_step_s=120.0, third_body_ephem=None):
    t_hr, states = propagate_orbit(
        reference_initial_state_km, start_dt, end_dt, mode="grav",
        third_body_ephem=third_body_ephem, step_s=PROPAGATION_STEP_S
    )
    t0_j2000 = utc_to_j2000_seconds(start_dt)
    sample_times = np.arange(t0_j2000, utc_to_j2000_seconds(end_dt) + 0.5 * sample_step_s, sample_step_s)

    state_times_j2000 = t0_j2000 + t_hr * 3600.0
    interp_state = np.vstack([
        np.interp(sample_times, state_times_j2000, states[:, i + 1].astype(float))
        for i in range(6)
    ]).T

    dts, lats, lons, alts = [], [], [], []
    for tsec, state in zip(sample_times, interp_state):
        dt_utc = j2000_seconds_to_utc_datetime(tsec)
        lat, lon, alt = eci_to_geodetic(dt_utc, state[:3])
        dts.append(dt_utc)
        lats.append(lat)
        lons.append(lon)
        alts.append(alt)

    dts_naive = [_naive_utc(dt) for dt in dts]
    sw_vals = [sw.get_indices(dt_utc) for dt_utc in dts]
    f107s = np.array([x[0] for x in sw_vals], dtype=float)
    f107as = np.array([x[1] for x in sw_vals], dtype=float)
    aps = np.array([x[2] for x in sw_vals], dtype=float)

    result = pymsis.calculate(
        dates=np.array(dts_naive, dtype=object),
        lons=np.asarray(lons, dtype=float),
        lats=np.asarray(lats, dtype=float),
        alts=np.asarray(alts, dtype=float),
        f107s=f107s,
        f107as=f107as,
        aps=aps,
        version=2.1,
    )
    arr = np.asarray(result)
    if arr.ndim == 1:
        rhos = arr.astype(float)
    elif arr.ndim == 2:
        rhos = arr[:, 0].astype(float)
    elif arr.ndim == 3:
        rhos = arr[:, 0, 0].astype(float)
    else:
        raise RuntimeError(f"Unexpected pymsis output shape: {arr.shape}")

    rhos = np.where(np.isfinite(rhos), rhos, 0.0)
    rhos = np.maximum(rhos, 0.0)
    return sample_times, rhos


def interpolate_prop_states_to_truth_times(prop_times_hr, prop_states, truth_times_hr):
    prop_state_interp = np.zeros((len(truth_times_hr), 7), dtype=object)
    prop_state_interp[:, 0] = truth_times_hr

    prop_pos = prop_states[:, 1:4].astype(float)
    prop_vel = prop_states[:, 4:7].astype(float)

    pos_interp = hermite_interpolate_position(
        truth_times_hr, prop_times_hr, prop_pos, prop_vel, seconds_per_time_unit=3600.0
    )
    prop_state_interp[:, 1:4] = pos_interp

    for j in range(4, 7):
        prop_state_interp[:, j] = np.interp(truth_times_hr, prop_times_hr, prop_states[:, j].astype(float))
    return prop_state_interp


def compute_rtn_offset_series(truth_xyz, truth_vxyz, prop_xyz):
    rtn_offsets = np.zeros((len(truth_xyz), 3))
    for i, (r_truth, v_truth, r_prop) in enumerate(zip(truth_xyz, truth_vxyz, prop_xyz)):
        d_r = r_prop - r_truth
        r_hat = r_truth / np.linalg.norm(r_truth)
        h_hat = np.cross(r_truth, v_truth)
        h_hat = h_hat / np.linalg.norm(h_hat)
        t_hat = np.cross(h_hat, r_hat)
        rtn_offsets[i, 0] = np.dot(d_r, r_hat)
        rtn_offsets[i, 1] = np.dot(d_r, t_hat)
        rtn_offsets[i, 2] = np.dot(d_r, h_hat)
    return rtn_offsets


def compute_weighted_rtn_sse(truth_times_hr, truth_xyz, truth_vxyz, prop_xyz,
                             wR=1.0, wT=1.0, wN=1.0, remove_mean_t=False):
    rtn = compute_rtn_offset_series(truth_xyz, truth_vxyz, prop_xyz)
    r = rtn[:, 0]
    t = rtn[:, 1]
    n = rtn[:, 2]
    if remove_mean_t:
        t = t - np.mean(t)
    sq_err = wR * r**2 + wT * t**2 + wN * n**2
    if len(truth_times_hr) < 2:
        return float(np.sum(sq_err))
    return float(np.trapezoid(sq_err, x=truth_times_hr))


def _evaluate_msis_fit_candidate_worker(task):
    (
        bc_fit,
        initial_state_km,
        start_dt,
        end_dt,
        density_times,
        density_values,
        truth_times_hr_sub,
        truth_xyz_sub,
        truth_vxyz_sub,
        wR,
        wT,
        wN,
        remove_mean_t,
        sw,
        use_full_fidelity,
        third_body_ephem,
    ) = task

    try:
        t_hr_prop, states_prop = propagate_orbit(
            initial_state_km, start_dt, end_dt, mode="msis",
            sw=sw, bc=bc_fit,
            rho_interp=None if use_full_fidelity else (density_times, density_values),
            third_body_ephem=third_body_ephem
        )
        prop_xyz_sub = hermite_interpolate_position(
            truth_times_hr_sub,
            t_hr_prop,
            states_prop[:, 1:4].astype(float),
            states_prop[:, 4:7].astype(float),
            seconds_per_time_unit=3600.0,
        )

        val = compute_weighted_rtn_sse(
            truth_times_hr_sub, truth_xyz_sub, truth_vxyz_sub, prop_xyz_sub,
            wR=wR, wT=wT, wN=wN, remove_mean_t=remove_mean_t
        )
        return bc_fit, val, None
    except Exception as e:
        return bc_fit, 1e30, f"{type(e).__name__}: {e}"


def fit_msis_bc(initial_state_km, truth_state_fit, truth_times_fit_s, start_dt, sw, third_body_ephem=None,
                use_full_fidelity=None, parallel_workers=None, rho_interp=None,
                grid_points=None, refine_after_grid=None, stats=None):
    """Fit the MSIS ballistic coefficient against SP3 truth over the fit window.

    The keyword arguments default to the module-level config. rho_interp may be passed in
    (precomputed density history) so callers can time that step separately; it is computed
    here when None in interpolated mode. parallel_workers=1 evaluates the coarse grid
    serially in-process. If a dict is passed as `stats`, objective-evaluation counts are
    written into it.
    """
    if use_full_fidelity is None:
        use_full_fidelity = USE_FULL_FIDELITY_MSIS
    if parallel_workers is None:
        parallel_workers = MSIS_PARALLEL_WORKERS
    if grid_points is None:
        grid_points = MSIS_GRID_POINTS
    if refine_after_grid is None:
        refine_after_grid = MSIS_REFINE_AFTER_GRID

    truth_times_fit_hr = truth_times_fit_s / 3600.0
    truth_xyz = np.array([row[1:4].astype(float) for row in truth_state_fit])
    truth_vxyz = np.array([row[4:7].astype(float) for row in truth_state_fit])

    idx = np.arange(0, len(truth_times_fit_s), MSIS_FIT_SAMPLE_STRIDE, dtype=int)
    if idx[-1] != len(truth_times_fit_s) - 1:
        idx = np.append(idx, len(truth_times_fit_s) - 1)

    truth_times_hr_sub = truth_times_fit_hr[idx]
    truth_xyz_sub = truth_xyz[idx]
    truth_vxyz_sub = truth_vxyz[idx]
    end_dt = start_dt + timedelta(seconds=float(truth_times_fit_s[-1]))

    print(f"[MSIS fit] Fit window: {start_dt} -> {end_dt}")
    print(f"[MSIS fit] Fit span: {(end_dt - start_dt).total_seconds() / 86400.0:.2f} days")
    print(f"[MSIS fit] Mode: {'Full-Fidelity' if use_full_fidelity else 'Interpolated'}")
    print(f"[MSIS fit] Total truth samples: {len(truth_times_fit_s)}")
    print(f"[MSIS fit] Downsampled samples: {len(idx)} (stride={MSIS_FIT_SAMPLE_STRIDE})")
    print(f"[MSIS fit] Optimization: coarse geometric grid search + bounded local refinement")

    if use_full_fidelity:
        rho_interp = None
    elif rho_interp is None:
        rho_interp = precompute_msis_density_history(
            initial_state_km, start_dt, end_dt, sw,
            sample_step_s=MSIS_REFERENCE_SAMPLE_STEP_S,
            third_body_ephem=third_body_ephem
        )

    bc_grid = np.geomspace(MSIS_BC_BOUNDS[0], MSIS_BC_BOUNDS[1], grid_points)

    tasks = [(
        float(bc),
        np.asarray(initial_state_km, dtype=float),
        start_dt,
        end_dt,
        np.asarray(rho_interp[0], dtype=float) if rho_interp is not None else np.array([]),
        np.asarray(rho_interp[1], dtype=float) if rho_interp is not None else np.array([]),
        np.asarray(truth_times_hr_sub, dtype=float),
        np.asarray(truth_xyz_sub, dtype=float),
        np.asarray(truth_vxyz_sub, dtype=float),
        float(RTN_WEIGHT_R), float(RTN_WEIGHT_T), float(RTN_WEIGHT_N), bool(REMOVE_MEAN_ALONG_TRACK_BIAS),
        sw,
        bool(use_full_fidelity),
        third_body_ephem,
    ) for bc in bc_grid]

    def _record(result):
        bc_fit, val, err = result
        trial_bcs.append(bc_fit)
        trial_errs.append(val)
        if err is None:
            print(f"[MSIS fit] coarse bc={bc_fit:.8g}  objective={val:.6e}", flush=True)
        else:
            print(f"[MSIS fit] coarse bc={bc_fit:.8g}  FAILED  {err}", flush=True)

    trial_bcs, trial_errs = [], []
    if parallel_workers <= 1:
        for task in tasks:
            _record(_evaluate_msis_fit_candidate_worker(task))
    else:
        with ProcessPoolExecutor(max_workers=parallel_workers) as exe:
            futures = [exe.submit(_evaluate_msis_fit_candidate_worker, task) for task in tasks]
            for fut in as_completed(futures):
                _record(fut.result())

    trial_bcs = np.asarray(trial_bcs, dtype=float)
    trial_errs = np.asarray(trial_errs, dtype=float)
    order = np.argsort(trial_bcs)
    trial_bcs = trial_bcs[order]
    trial_errs = trial_errs[order]

    best_idx = int(np.argmin(trial_errs))
    best_bc = float(trial_bcs[best_idx])
    best_val = float(trial_errs[best_idx])

    if best_idx == 0:
        print("[MSIS fit] WARNING: best coarse BC is on the LOWER bound")
    if best_idx == len(trial_bcs) - 1:
        print("[MSIS fit] WARNING: best coarse BC is on the UPPER bound")

    refine_res = None
    if refine_after_grid and len(trial_bcs) >= 3:
        lo_idx = max(0, best_idx - 1)
        hi_idx = min(len(trial_bcs) - 1, best_idx + 1)
        lo, hi = float(trial_bcs[lo_idx]), float(trial_bcs[hi_idx])

        if hi > lo:
            def objective_scalar(bc_fit):
                try:
                    t_hr_prop, states_prop = propagate_orbit(
                        initial_state_km, start_dt, end_dt, mode="msis",
                        sw=sw, bc=float(bc_fit), rho_interp=rho_interp, third_body_ephem=third_body_ephem
                    )
                    prop_xyz_sub = hermite_interpolate_position(
                        truth_times_hr_sub,
                        t_hr_prop,
                        states_prop[:, 1:4].astype(float),
                        states_prop[:, 4:7].astype(float),
                        seconds_per_time_unit=3600.0,
                    )
                    return compute_weighted_rtn_sse(
                        truth_times_hr_sub, truth_xyz_sub, truth_vxyz_sub, prop_xyz_sub,
                        wR=RTN_WEIGHT_R, wT=RTN_WEIGHT_T, wN=RTN_WEIGHT_N,
                        remove_mean_t=REMOVE_MEAN_ALONG_TRACK_BIAS
                    )
                except Exception:
                    return 1e30

            refine_res = minimize_scalar(
                objective_scalar, bounds=(lo, hi), method="bounded",
                options={"maxiter": MSIS_MAX_REFINEMENT_EVALS, "xatol": 1e-5}
            )
            if np.isfinite(refine_res.fun) and refine_res.fun < best_val:
                best_bc = float(refine_res.x)

    if stats is not None:
        stats["n_grid_evals"] = len(tasks)
        stats["n_refine_evals"] = int(refine_res.nfev) if refine_res is not None else 0
        stats["n_objective_evals"] = stats["n_grid_evals"] + stats["n_refine_evals"]
        stats["n_failed_grid_evals"] = int(np.sum(trial_errs >= 1e29))

    return best_bc, trial_bcs, trial_errs, rho_interp


# =========================================================
# SMA / ORBIT GEOMETRY
# =========================================================

def compute_osculating_elements(r_km, v_kmps):
    r_km = np.asarray(r_km, dtype=float)
    v_kmps = np.asarray(v_kmps, dtype=float)

    r_mag = np.linalg.norm(r_km, axis=1)
    v_mag = np.linalg.norm(v_kmps, axis=1)

    energy = 0.5 * v_mag**2 - MU_EARTH / r_mag
    with np.errstate(divide="ignore", invalid="ignore"):
        sma = -MU_EARTH / (2.0 * energy)
    sma = np.where(np.isfinite(sma), sma, np.nan)

    h_vec = np.cross(r_km, v_kmps)
    h_mag = np.linalg.norm(h_vec, axis=1)

    rv_dot = np.einsum("ij,ij->i", r_km, v_kmps)
    e_vec = ((v_mag**2 - MU_EARTH / r_mag)[:, None] * r_km - rv_dot[:, None] * v_kmps) / MU_EARTH
    ecc = np.linalg.norm(e_vec, axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        inc = np.arccos(np.clip(h_vec[:, 2] / h_mag, -1.0, 1.0))

    return {
        "sma_km": sma,
        "ecc": ecc,
        "inc_deg": np.degrees(inc),
        "r_mag_km": r_mag,
    }


def orbit_period_hours_from_sma_km(sma_km):
    return 2.0 * math.pi * math.sqrt(float(sma_km)**3 / MU_EARTH) / 3600.0



def boxcar_average_exact_window(times_hr, values, window_hr):
    times_hr = np.asarray(times_hr, dtype=float)
    values = np.asarray(values, dtype=float)
    if len(times_hr) < 2 or window_hr <= 0.0:
        return values.copy()

    finite = np.isfinite(values)
    if not np.any(finite):
        return values.copy()

    v = values.copy()
    if not np.all(finite):
        v[~finite] = np.interp(times_hr[~finite], times_hr[finite], values[finite])

    dt = np.diff(times_hr)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)])

    half = 0.5 * window_hr
    t0, t1 = times_hr[0], times_hr[-1]
    total_span = t1 - t0

    if window_hr >= total_span:
        span = total_span
        if span <= 0.0:
            return values.copy()
        out = np.full_like(v, (cum[-1] - cum[0]) / span)
        out[~finite] = np.nan
        return out

    # Use one-sided windows at edges to avoid offset
    out = np.zeros_like(v)
    for i, t_center in enumerate(times_hr):
        # At edges, use forward/backward windows; in middle, use centered
        if t_center < t0 + half:
            # Near start: use forward window from t0
            t_lo = t0
            t_hi = min(t0 + window_hr, t1)
        elif t_center > t1 - half:
            # Near end: use backward window to t1
            t_lo = max(t1 - window_hr, t0)
            t_hi = t1
        else:
            # Middle: centered window
            t_lo = t_center - half
            t_hi = t_center + half

        span = t_hi - t_lo
        if span > 0:
            out[i] = (np.interp(t_hi, times_hr, cum) - np.interp(t_lo, times_hr, cum)) / span
        else:
            out[i] = v[i]

    out[~finite] = np.nan
    return out


def lowpass_filter_by_period(times_hr, values, cutoff_period_hr, order=6):
    times_hr = np.asarray(times_hr, dtype=float)
    values = np.asarray(values, dtype=float)

    if len(times_hr) < 2 or cutoff_period_hr <= 0.0:
        return values.copy()

    finite = np.isfinite(values)
    if not np.any(finite):
        return values.copy()

    v = values.copy()
    if not np.all(finite):
        v[~finite] = np.interp(times_hr[~finite], times_hr[finite], values[finite])

    dt = np.diff(times_hr)
    dt_med = float(np.median(dt))
    if dt_med <= 0.0:
        return values.copy()

    total_span = times_hr[-1] - times_hr[0]
    if total_span <= cutoff_period_hr:
        return values.copy()

    min_samples = 3 * (2 * order + 1) + 2
    if len(times_hr) < min_samples:
        return values.copy()

    non_uniform = bool(np.any(np.abs(dt - dt_med) > 1e-6 * max(dt_med, 1e-12)))
    if non_uniform:
        n_uniform = int(round(total_span / dt_med)) + 1
        t_uniform = np.linspace(times_hr[0], times_hr[-1], n_uniform)
        v_to_filter = np.interp(t_uniform, times_hr, v)
    else:
        t_uniform = times_hr
        v_to_filter = v

    fs = 1.0 / dt_med
    nyquist = 0.5 * fs
    cutoff_freq = 1.0 / cutoff_period_hr
    if cutoff_freq >= nyquist:
        return values.copy()

    sos = butter(order, cutoff_freq / nyquist, btype="low", output="sos")
    coeffs = np.polyfit(t_uniform, v_to_filter, 1)
    trend = np.polyval(coeffs, t_uniform)
    resid = v_to_filter - trend

    pad_samples = int(round(EDGE_PAD_CUTOFF_MULTIPLE * cutoff_period_hr / dt_med))
    pad_samples = max(pad_samples, 3 * (2 * len(sos) + 1))
    pad_samples = min(pad_samples, len(resid) - 1)

    filtered = sosfiltfilt(sos, resid, padlen=pad_samples) + trend
    if non_uniform:
        filtered = np.interp(times_hr, t_uniform, filtered)

    out = np.asarray(filtered, dtype=float)
    out[~finite] = np.nan
    return out


def estimate_arc_boundary_steps(times_hr, values, boundaries_hr, fit_hr=3.0):
    times_hr = np.asarray(times_hr, dtype=float)
    out = np.asarray(values, dtype=float).copy()
    steps = []

    for hb in boundaries_hr:
        pre = (times_hr > hb - fit_hr) & (times_hr < hb) & np.isfinite(out)
        post = (times_hr >= hb) & (times_hr < hb + fit_hr) & np.isfinite(out)

        if np.count_nonzero(pre) < 20 or np.count_nonzero(post) < 20:
            steps.append(0.0)
            continue

        line_pre = np.polyfit(times_hr[pre], out[pre], 1)
        line_post = np.polyfit(times_hr[post], out[post], 1)
        step = float(np.polyval(line_post, hb) - np.polyval(line_pre, hb))

        out[times_hr >= hb] -= step
        steps.append(step)

    return out, np.array(steps, dtype=float)


def daily_boundaries_hr(start_dt, times_hr):
    if len(times_hr) == 0:
        return []
    first_midnight = (start_dt + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    out = []
    edge = first_midnight
    while True:
        h = (edge - start_dt).total_seconds() / 3600.0
        if h >= times_hr[-1]:
            break
        if h > times_hr[0]:
            out.append(h)
        edge += timedelta(days=1)
    return out


def mean_sma_altitude_series(times_hr, r_km, v_kmps, n_orbits=1.0,
                             lowpass_cutoff_hr=None, lowpass_order=6,
                             arc_boundaries_hr=None, remove_arc_steps=False,
                             arc_step_fit_hr=3.0):
    elements = compute_osculating_elements(r_km, v_kmps)
    finite = np.isfinite(elements["sma_km"])
    period_hr = orbit_period_hours_from_sma_km(np.median(elements["sma_km"][finite]))
    window_hr = float(n_orbits) * period_hr
    sma_mean = boxcar_average_exact_window(times_hr, elements["sma_km"], window_hr)

    arc_steps = np.array([])
    sma_boxcar_raw = sma_mean.copy()
    if arc_boundaries_hr:
        corrected, arc_steps = estimate_arc_boundary_steps(times_hr, sma_mean, arc_boundaries_hr, fit_hr=arc_step_fit_hr)
        if remove_arc_steps:
            sma_mean = corrected

    sma_mean_filtered = lowpass_filter_by_period(times_hr, sma_mean, lowpass_cutoff_hr, order=lowpass_order) if lowpass_cutoff_hr else sma_mean

    return {
        "elements": elements,
        "times_hr": np.asarray(times_hr, dtype=float),
        "sma_osc_km": elements["sma_km"],
        "sma_mean_km": sma_mean_filtered,
        "sma_boxcar_km": sma_mean,
        "sma_osc_alt_km": elements["sma_km"] - R_E_KM,
        "sma_mean_alt_km": sma_mean_filtered - R_E_KM,
        "sma_boxcar_alt_km": sma_mean - R_E_KM,
        "sma_boxcar_uncorrected_alt_km": sma_boxcar_raw - R_E_KM,
        "arc_steps": arc_steps,
        "arc_steps_removed": bool(remove_arc_steps and len(arc_steps) > 0),
        "period_hr": period_hr,
    }


# =========================================================
# PLOTS
# =========================================================

def _style_axis(ax):
    ax.set_facecolor("white")
    ax.grid(True, color=GRID_COLOR, linewidth=GRID_LINEWIDTH, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", which="both", colors="black", labelcolor="black",
                   labelsize=TICK_FONT_SIZE, direction="out", length=2.5, width=0.6)


def _frame_axis(ax, linewidth=0.8, side_colors=None):
    side_colors = side_colors or {}
    for side in ("top", "right", "bottom", "left"):
        sp = ax.spines[side]
        sp.set_visible(True)
        sp.set_color(side_colors.get(side, "black"))
        sp.set_linewidth(linewidth)


def _trim_end(times_hr, arrays, trim_hours):
    times_hr = np.asarray(times_hr, dtype=float)
    if trim_hours <= 0 or len(times_hr) == 0:
        return times_hr, [np.asarray(a) for a in arrays]
    keep = times_hr <= (times_hr[-1] - float(trim_hours))
    if not np.any(keep):
        return times_hr, [np.asarray(a) for a in arrays]
    return times_hr[keep], [np.asarray(a)[keep] for a in arrays]


def _hours_to_utc(times_hr, epoch):
    return np.array([epoch + timedelta(hours=float(h)) for h in np.asarray(times_hr, dtype=float)])


def dp_index_series_from_dp_data(dp_data):
    times = np.array([dp_data.t_grid_epoch + timedelta(seconds=float(s)) for s in dp_data.t_grid_seconds])
    return times, np.asarray(dp_data.dp_selected, dtype=float)


def make_mpl_sma_figure(
    truth_times_hr, truth_alt_series,
    t_grav_hr, grav_alt_series,
    t_msis_hr, msis_alt_series,
    t_dp_hr, dp_alt_series,
    pos_err_grav, pos_err_msis, pos_err_dp,
    epoch=None, dp_index_times=None, dp_index_values=None, dp_index_label="Dp",
    ylabel="Osculating SMA altitude [km]"
):
    epoch = epoch if epoch is not None else PROP_START

    plt.rcParams.update({
        "font.family": "Arial",
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.edgecolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })

    fig, (ax_sma, ax_err) = plt.subplots(
        2, 1, figsize=FIG_SIZE_IN, sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.0]},
        layout="constrained"
    )

    series = (
        ("grav", t_grav_hr, grav_alt_series, COLOR_GRAV),
        ("msis", t_msis_hr, msis_alt_series, COLOR_MSIS),
        ("dp", t_dp_hr, dp_alt_series, COLOR_DP),
        ("truth", truth_times_hr, truth_alt_series, COLOR_TRUTH),
    )
    for key, t_s, y, color in series:
        t_cut, (y_cut,) = _trim_end(t_s, [y], PLOT_TRIM_END_HOURS)
        ax_sma.plot(
            _hours_to_utc(t_cut, epoch), y_cut,
            color=color, linewidth=SERIES_LINEWIDTH * (1.15 if key == "truth" else 1.0)
        )

    ax_sma.set_ylabel(ylabel, fontsize=AXIS_FONT_SIZE)
    _style_axis(ax_sma)

    t_err_cut, (eg, em, ed) = _trim_end(
        truth_times_hr, [pos_err_grav, pos_err_msis, pos_err_dp], PLOT_TRIM_END_HOURS
    )
    t_err_utc = _hours_to_utc(t_err_cut, epoch)

    ax_dp = None
    if dp_index_times is not None and dp_index_values is not None and len(dp_index_times) > 0:
        ax_dp = ax_err.twinx()
        dp_t = np.asarray(dp_index_times)
        dp_v = np.asarray(dp_index_values, dtype=float)
        t_hi = epoch + timedelta(hours=float(truth_times_hr[-1] - PLOT_TRIM_END_HOURS))
        dp_dt = pd.DatetimeIndex(dp_t).tz_localize(None).to_pydatetime()
        keep = (dp_dt >= epoch) & (dp_dt <= t_hi)
        dp_dt, dp_v = dp_dt[keep], dp_v[keep]
        ax_dp.step(dp_dt, dp_v, color=DP_INDEX_COLOR, alpha=DP_INDEX_ALPHA, linewidth=SERIES_LINEWIDTH)
        ax_dp.set_ylabel(dp_index_label, fontsize=AXIS_FONT_SIZE, color=DP_INDEX_COLOR)
        ax_dp.set_ylim(0, max(1.0, float(np.nanmax(dp_v)) * 1.05))
        ax_dp.tick_params(axis="y", color=DP_INDEX_COLOR, labelcolor=DP_INDEX_COLOR, labelsize=TICK_FONT_SIZE)

    for y, color in ((eg, COLOR_GRAV), (em, COLOR_MSIS), (ed, COLOR_DP)):
        ax_err.plot(t_err_utc, y, color=color, linewidth=SERIES_LINEWIDTH)

    ax_err.set_ylabel("Position error [km]", fontsize=AXIS_FONT_SIZE)
    ax_err.set_xlabel("Date (UTC)", fontsize=AXIS_FONT_SIZE)
    ax_err.set_xlim(t_err_utc[0], t_err_utc[-1])
    _style_axis(ax_err)

    ax_err.xaxis.set_major_locator(mdates.DayLocator())
    ax_err.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))

    for ax in (ax_sma, ax_err):
        _frame_axis(ax)
    if ax_dp is not None:
        _frame_axis(ax_dp, side_colors={"right": DP_INDEX_COLOR})

    return fig


# =========================================================
# MAIN
# =========================================================

def main():
    print("=" * 72)
    print("Swarm-A SP3 propagation validation")
    print("=" * 72)
    print(f"Propagation window: {PROP_START} -> {PROP_END}")
    print(f"Propagation span: {(PROP_END - PROP_START).total_seconds()/86400.0:.2f} days")
    print(f"Pre-fit window: {FIT_WINDOW_DAYS:.2f} days")
    print(f"Dp source: {DP_INDEX_SOURCE}")
    print(f"MSIS mode: {'full-fidelity' if USE_FULL_FIDELITY_MSIS else 'interpolated'}")
    print("MSIS BC: " + (f"manual ({MANUAL_MSIS_BC:.8g})" if USE_MANUAL_MSIS_BC else
                         "fit to SP3 truth (coarse geometric grid search + bounded local refinement)"))
    print(f"Third-body ephemeris sample step: {THIRD_BODY_EPHEM_SAMPLE_STEP_S:.1f} s")

    if not SP3_DIR.exists():
        raise FileNotFoundError(f"SP3 directory not found: {SP3_DIR}")
    if not SW_ALL_CSV.exists():
        raise FileNotFoundError(f"SW-All.csv not found: {SW_ALL_CSV}")
    if DP_TLE_FILE is None:
        raise FileNotFoundError(f"No TLE file for Dp reference object {DP_REFERENCE_SAT_ID} "
                                f"in {QUERY_TLE_DIR} or {TLE_DIR}")

    all_paths = load_all_sp3_paths(SP3_DIR)
    sat_ids = list(all_paths.keys())
    if not sat_ids:
        raise RuntimeError("No valid satellite paths found in SP3 directory.")

    sat_choice = SP3_SATELLITE_ID if SP3_SATELLITE_ID is not None else sat_ids[0]
    if sat_choice not in all_paths:
        raise RuntimeError(f"Satellite {sat_choice} not found in SP3 files. Found: {sat_ids}")

    print(f"Using SP3 satellite ID: {sat_choice}")
    swarm_truth_eci = get_eci_state_from_sp3_path(all_paths[sat_choice], SP3_VELOCITY_SCALE_TO_MPS)

    earliest_truth_dt = swarm_truth_eci[0, 0]
    latest_truth_dt = swarm_truth_eci[-1, 0]
    print(f"Available truth coverage: {earliest_truth_dt} -> {latest_truth_dt}")

    fit_start_actual = max(earliest_truth_dt, PROP_START - timedelta(days=FIT_WINDOW_DAYS))
    fit_end_actual = PROP_START

    truth_fit_window = slice_truth_window(swarm_truth_eci, fit_start_actual, fit_end_actual)
    truth_prop_window = slice_truth_window(swarm_truth_eci, PROP_START, PROP_END)

    if len(truth_fit_window) < 10:
        raise RuntimeError("Too few truth points in fit window.")
    if len(truth_prop_window) < 10:
        raise RuntimeError("Too few truth points in propagation window.")

    print(f"Actual fit window:   {fit_start_actual} -> {fit_end_actual}")
    print(f"Fit span:            {(fit_end_actual - fit_start_actual).total_seconds()/86400.0:.2f} days")
    print(f"Fit window samples:  {len(truth_fit_window)}")
    print(f"Prop window samples: {len(truth_prop_window)}")

    print("\nPrecomputing Sun/Moon ephemerides...")
    fit_third_body_ephem = precompute_sun_moon_history(
        fit_start_actual, fit_end_actual, sample_step_s=THIRD_BODY_EPHEM_SAMPLE_STEP_S
    )
    prop_third_body_ephem = precompute_sun_moon_history(
        PROP_START, PROP_END, sample_step_s=THIRD_BODY_EPHEM_SAMPLE_STEP_S
    )

    truth_times_s = np.array([(truth_prop_window[i, 0] - PROP_START).total_seconds() for i in range(len(truth_prop_window))], dtype=float)
    truth_times_hr = truth_times_s / 3600.0
    prop_start_idx = nearest_state_index_at_epoch(swarm_truth_eci, PROP_START)
    initial_state_km = swarm_truth_eci[prop_start_idx, 1:7].astype(float).copy()

    print("\nTruth state nearest PROP_START used to seed propagation:")
    print(f"  r0 [km]   = {initial_state_km[:3]}")
    print(f"  v0 [km/s] = {initial_state_km[3:6]}")
    print("Using truth state nearest PROP_START directly for all forward propagations.")

    sw = SpaceWeatherMSIS21.from_csv(SW_ALL_CSV)

    fit_initial_state_km = truth_fit_window[0, 1:7].astype(float).copy()
    print("\nUsing first truth fit-window state directly for fit-span propagations / MSIS fit:")
    print(f"  r_fit0 [km]   = {fit_initial_state_km[:3]}")
    print(f"  v_fit0 [km/s] = {fit_initial_state_km[3:6]}")

    truth_msis_fit = truth_fit_window
    truth_msis_fit_times_s = np.array([(truth_msis_fit[i, 0] - fit_start_actual).total_seconds() for i in range(len(truth_msis_fit))], dtype=float)

    if USE_MANUAL_MSIS_BC:
        bc_fit = float(MANUAL_MSIS_BC)
        print(f"Using MANUAL MSIS BC: {bc_fit:.8g}")
    else:
        print("\nFitting MSIS BC...")
        bc_fit, _, _, _ = fit_msis_bc(
            fit_initial_state_km, truth_msis_fit, truth_msis_fit_times_s, fit_start_actual, sw,
            third_body_ephem=fit_third_body_ephem
        )
        print(f"Fitted MSIS BC: {bc_fit:.8g}")

    dp_data = build_selected_dp_series(
        DP_REFERENCE_SAT_ID, DP_EVENT_START, CALIBRATION_WINDOW_DAYS, DP_IS_QUERY_SAT, DP_INDEX_SOURCE
    )

    print("\n[Dp diagnostics]")
    print(f"  source: {dp_data.dp_index_source}")
    print(f"  scale_sat [a_dot_n per Dp unit, negative]: {dp_data.scale_sat:.6e}")
    print(f"  Dp range: {np.nanmin(dp_data.dp_selected):.3f} to {np.nanmax(dp_data.dp_selected):.3f}")

    if not USE_FULL_FIDELITY_MSIS:
        print("\nPrecomputing propagation MSIS density history...")
        rho_interp_prop = precompute_msis_density_history(
            initial_state_km, PROP_START, PROP_END, sw,
            sample_step_s=MSIS_REFERENCE_SAMPLE_STEP_S, third_body_ephem=prop_third_body_ephem
        )
    else:
        rho_interp_prop = None

    print("Running gravity-only propagation...")
    t_grav_hr, state_grav = propagate_orbit(
        initial_state_km, PROP_START, PROP_END, mode="grav",
        third_body_ephem=prop_third_body_ephem
    )

    print("Running MSIS propagation...")
    t_msis_hr, state_msis = propagate_orbit(
        initial_state_km, PROP_START, PROP_END, mode="msis", sw=sw, bc=bc_fit,
        rho_interp=rho_interp_prop, third_body_ephem=prop_third_body_ephem
    )

    print(f"Running Dp propagation using {dp_data.dp_index_source}...")
    t_dp_hr, state_dp = propagate_orbit(
        initial_state_km, PROP_START, PROP_END, mode="dp",
        dp_data=dp_data, third_body_ephem=prop_third_body_ephem
    )

    print("\nInitial-state consistency check at propagation start:")
    print("  Gravity start state - initial_state_km:")
    print(state_grav[0, 1:7].astype(float) - initial_state_km)
    print("  MSIS start state - initial_state_km:")
    print(state_msis[0, 1:7].astype(float) - initial_state_km)
    print("  Dp start state - initial_state_km:")
    print(state_dp[0, 1:7].astype(float) - initial_state_km)

    truth_start_state = truth_prop_window[0, 1:7].astype(float)
    print("\nTruth first plotted state in propagation window:")
    print(f"  r_truth_first [km]   = {truth_start_state[:3]}")
    print(f"  v_truth_first [km/s] = {truth_start_state[3:6]}")
    print("Difference between initial_state_km and first plotted truth state:")
    print(initial_state_km - truth_start_state)

    print("\nInitial geometric altitude check [km]:")
    print(f"  truth first plotted altitude = {altitude_from_r_km(truth_prop_window[0, 1:4].astype(float)):.6f}")
    print(f"  grav  start altitude        = {altitude_from_r_km(state_grav[0, 1:4].astype(float)):.6f}")
    print(f"  msis  start altitude        = {altitude_from_r_km(state_msis[0, 1:4].astype(float)):.6f}")
    print(f"  dp    start altitude        = {altitude_from_r_km(state_dp[0, 1:4].astype(float)):.6f}")

    truth_times_hr_plot = truth_times_hr
    truth_state_plot = truth_prop_window

    state_grav_i = interpolate_prop_states_to_truth_times(t_grav_hr, state_grav, truth_times_hr_plot)
    state_msis_i = interpolate_prop_states_to_truth_times(t_msis_hr, state_msis, truth_times_hr_plot)
    state_dp_i = interpolate_prop_states_to_truth_times(t_dp_hr, state_dp, truth_times_hr_plot)

    truth_arc_boundaries = daily_boundaries_hr(PROP_START, truth_times_hr_plot)

    # Smoothed mean SMA altitude (1-orbit boxcar + low-pass) for truth and each model
    print("\nComputing smoothed SMA altitude series...")
    truth_sma = mean_sma_altitude_series(
        truth_times_hr_plot,
        np.array([row[1:4].astype(float) for row in truth_state_plot]),
        np.array([row[4:7].astype(float) for row in truth_state_plot]),
        n_orbits=SMA_AVERAGING_N_ORBITS,
        lowpass_cutoff_hr=SMA_LOWPASS_CUTOFF_HOURS,
        lowpass_order=SMA_LOWPASS_ORDER,
        arc_boundaries_hr=truth_arc_boundaries,
        remove_arc_steps=REMOVE_SP3_ARC_STEPS,
        arc_step_fit_hr=SP3_ARC_STEP_FIT_HOURS
    )
    grav_sma = mean_sma_altitude_series(
        t_grav_hr, state_grav[:, 1:4].astype(float), state_grav[:, 4:7].astype(float),
        n_orbits=SMA_AVERAGING_N_ORBITS, lowpass_cutoff_hr=SMA_LOWPASS_CUTOFF_HOURS, lowpass_order=SMA_LOWPASS_ORDER
    )
    msis_sma = mean_sma_altitude_series(
        t_msis_hr, state_msis[:, 1:4].astype(float), state_msis[:, 4:7].astype(float),
        n_orbits=SMA_AVERAGING_N_ORBITS, lowpass_cutoff_hr=SMA_LOWPASS_CUTOFF_HOURS, lowpass_order=SMA_LOWPASS_ORDER
    )
    dp_sma = mean_sma_altitude_series(
        t_dp_hr, state_dp[:, 1:4].astype(float), state_dp[:, 4:7].astype(float),
        n_orbits=SMA_AVERAGING_N_ORBITS, lowpass_cutoff_hr=SMA_LOWPASS_CUTOFF_HOURS, lowpass_order=SMA_LOWPASS_ORDER
    )

    print(f"  Orbital period: {truth_sma['period_hr'] * 60.0:.2f} min")
    print(f"  Boxcar window: {SMA_AVERAGING_N_ORBITS:.1f} orbits")
    print(f"  Lowpass cutoff: {SMA_LOWPASS_CUTOFF_HOURS:.1f} hours")
    print(f"  Lowpass order: {SMA_LOWPASS_ORDER}")

    print("\nInitial smoothed SMA altitude [km]:")
    print(f"  truth first = {truth_sma['sma_mean_alt_km'][0]:.6f}")
    print(f"  grav  start = {grav_sma['sma_mean_alt_km'][0]:.6f}")
    print(f"  msis  start = {msis_sma['sma_mean_alt_km'][0]:.6f}")
    print(f"  dp    start = {dp_sma['sma_mean_alt_km'][0]:.6f}")

    # Use smoothed SMA altitude
    truth_alt_series = truth_sma["sma_mean_alt_km"]
    grav_alt_series = grav_sma["sma_mean_alt_km"]
    msis_alt_series = msis_sma["sma_mean_alt_km"]
    dp_alt_series = dp_sma["sma_mean_alt_km"]
    main_ylabel = "Mean SMA altitude [km]"
    print("\nUsing smoothed mean SMA altitude")

    pos_err_grav = np.array([
        np.linalg.norm(state_grav_i[i, 1:4].astype(float) - truth_state_plot[i, 1:4].astype(float))
        for i in range(len(truth_times_hr_plot))
    ])
    pos_err_msis = np.array([
        np.linalg.norm(state_msis_i[i, 1:4].astype(float) - truth_state_plot[i, 1:4].astype(float))
        for i in range(len(truth_times_hr_plot))
    ])
    pos_err_dp = np.array([
        np.linalg.norm(state_dp_i[i, 1:4].astype(float) - truth_state_plot[i, 1:4].astype(float))
        for i in range(len(truth_times_hr_plot))
    ])

    print("\nFinal position error norms wrt SP3 truth:")
    print(f"  Gravity-only: {pos_err_grav[-1]:.3f} km")
    print(f"  MSIS / BC:    {pos_err_msis[-1]:.3f} km")
    print(f"  {dp_data.dp_index_source}: {pos_err_dp[-1]:.3f} km")

    dp_index_times, dp_index_values = dp_index_series_from_dp_data(dp_data)
    dp_label_map = {"Dp_sat": r"$D_p^{sat}$", "Dp_est": r"$D_p^{est}$", "Dp_def": r"$D_p^{def}$"}

    if SAVE_PAPER_FIGURE:
        mpl_fig = make_mpl_sma_figure(
            truth_times_hr_plot, truth_alt_series,
            t_grav_hr, grav_alt_series,
            t_msis_hr, msis_alt_series,
            t_dp_hr, dp_alt_series,
            pos_err_grav, pos_err_msis, pos_err_dp,
            epoch=PROP_START,
            dp_index_times=dp_index_times,
            dp_index_values=dp_index_values,
            dp_index_label=dp_label_map.get(dp_data.dp_index_source, r"$D_p$"),
            ylabel=main_ylabel
        )
        out_path = FIG_DIR / "fig_swarmA_sma_altitude_compare.pdf"
        mpl_fig.savefig(str(out_path), dpi=FIG_DPI, bbox_inches="tight", facecolor="white")
        print(f"Saved paper figure: {out_path}")
        plt.close(mpl_fig)


if __name__ == "__main__":
    main()
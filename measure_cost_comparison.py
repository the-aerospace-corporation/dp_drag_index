#!/usr/bin/env python3
"""
Step 3 of the Dp pipeline: measured computational cost of Dp vs MSIS-based drag modelling.

Measures the actual code paths in prop_with_dp.py (step 2) for the same Swarm-A scenario
(FIT_WINDOW_DAYS fit window, PROP_START -> PROP_END propagation):

    MSIS (full)    MSIS evaluated at every RK4 force evaluation, BC fitted against SP3
    MSIS (interp)  MSIS precomputed along a reference orbit, interpolated; BC fitted
    Dp             Dp index loaded on an hourly grid; scale_sat fitted from TLEs

Each method is split into three phases:

    environment    drivers needed before fitting
                   - Sun/Moon ephemerides (all methods; MSIS also for the fit window)
                   - SW-All.csv space-weather indices (MSIS)
                   - density history along the reference orbit, fit + prop windows (MSIS interp)
                   - Dp index from dp_timeseries_longterm.csv.gz onto the hourly grid (Dp)
    parameter_fit  MSIS: fit_msis_bc (grid search + bounded refinement)
                   Dp:   TLE parse for the target + fit_dp_scale_sat
    propagation    one forward propagate_orbit over the propagation window

Each step is also tagged shared (independent of the satellite: ephemerides, SW indices,
Dp index) or per-satellite. The scaling panel extrapolates measured costs to N
satellites as shared + N * per_satellite.

Measurements
------------
* Runtime: wall clock (time.perf_counter) and CPU time (own + child processes) per step.
  Steps faster than a few seconds are repeated and the median is reported.
* Peak memory: tracemalloc peak of Python/NumPy allocations made during the step, above
  the level at step start. tracemalloc slows code 3-6x, so memory is measured in a
  separate pass and never mixed with timings. Memory held by the interpreter, imports
  and the already loaded SP3 truth is excluded. Allocations made inside Fortran/C
  libraries that bypass Python's allocator are not seen.
* Each method x pass runs in a fresh Python process (no warm caches carried between
  methods). Each process first warms up astropy (IERS tables), pymsis and the ephemeris
  code, so one-time library initialisation is not billed to any phase.

Not included (common to all methods): Python imports, parsing the SP3 files and the
ITRS->GCRS truth conversion. Every method needs the SP3 state at PROP_START as its
initial condition; this load is timed and saved in the JSON as `setup`.

Usage
-----
    python measure_cost_comparison.py                   # measure missing results, then plot
    python measure_cost_comparison.py --plot-only       # re-plot from cached results
    python measure_cost_comparison.py --force msis_full # re-measure one method
    python measure_cost_comparison.py --methods dp msis_interp --skip-memory

Frame transform: MSIS inputs use prop_with_dp's cached GCRS->ITRS rotation
(FAST_FRAME_TRANSFORM, ~5 us/call, within ~3 cm of astropy) and memoized space-weather
indices. Both MSIS variants are therefore measured with an optimized baseline. With
FAST_FRAME_TRANSFORM=False, the MSIS (full) timing pass takes ~1.5 h instead of minutes.

Output: fig/computational_cost_measured.pdf, cache/measured_costs/*.json

AI assistance disclosure: Claude (Anthropic) was used to help write, refactor, and document
this script. All technical content has been reviewed by the author.
"""

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "cache" / "measured_costs"
FIG_DIR = SCRIPT_DIR / "fig"
OUTPUT_FIG = FIG_DIR / "computational_cost_measured.pdf"
COMBINED_JSON = RESULTS_DIR / "measured_computational_costs.json"

METHODS = ["msis_full", "msis_interp", "dp"]
METHOD_LABELS = {"msis_full": "MSIS 2.1", "msis_interp": "MSIS 2.1\n(interp)", "dp": r"$\mathbf{D_p}$"}
METHOD_COLORS = {"msis_full": "darkcyan", "msis_interp": "steelblue", "dp": "firebrick"}

# Methods shown in the figure (all measured methods stay in the JSON and printed summary).
PLOT_METHODS = ["msis_full", "dp"]
PHASES = ["environment", "parameter_fit", "propagation"]

# ---------------------------------------------------------------------------
# Measurement config
# ---------------------------------------------------------------------------

# Run the MSIS BC grid search serially (1) for clean measurements: wall time == CPU time
# and no worker spawn/import overhead. Set to None to use prop_with_dp.MSIS_PARALLEL_WORKERS
# (wall time then reflects parallel speedup; CPU time still counts every worker).
FIT_PARALLEL_WORKERS = 1

# Steps shorter than this are re-run until this much time is spent (max MAX_REPEATS runs)
# and the median is reported.
REPEAT_BUDGET_S = 20.0
MAX_REPEATS = 7

# In the memory pass only, the MSIS (full) BC fit uses a 2-point grid with no refinement.
# Each objective evaluation is an identical full-length propagation whose arrays are
# freed afterwards, so the peak is the same as for the full fit, without spending
# ~5 extra hours under tracemalloc. Set False to run the complete fit in the memory pass.
REDUCED_MSIS_FULL_FIT_FOR_MEMORY = True

# Which runtime goes in the bars and the scaling plot: "wall" or "cpu".
RUNTIME_METRIC = "cpu"

# Satellite counts for the scaling panel.
N_SATELLITES = np.array([1, 10, 100, 1000])


# ===========================================================================
# WORKER: runs one method, one pass, in a fresh process
# ===========================================================================

def _cpu_seconds():
    """CPU time of this process plus any reaped child processes (e.g. pool workers)."""
    own = resource.getrusage(resource.RUSAGE_SELF)
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime + kids.ru_utime + kids.ru_stime


class Recorder:
    """Records each step's runtime or peak memory, tagged with phase and shared flag."""

    def __init__(self, pass_name):
        self.pass_name = pass_name
        self.steps = []

    def run(self, name, phase, shared, fn, repeat=True):
        if self.pass_name == "memory":
            return self._run_memory(name, phase, shared, fn)
        return self._run_timing(name, phase, shared, fn, repeat)

    def _run_timing(self, name, phase, shared, fn, repeat):
        walls, cpus = [], []
        result = None
        while True:
            c0, w0 = _cpu_seconds(), time.perf_counter()
            result = fn()
            w1, c1 = time.perf_counter(), _cpu_seconds()
            walls.append(w1 - w0)
            cpus.append(c1 - c0)
            if not repeat or len(walls) >= MAX_REPEATS or sum(walls) >= REPEAT_BUDGET_S:
                break
        rec = {
            "name": name, "phase": phase, "shared": shared,
            "wall_s": statistics.median(walls), "cpu_s": statistics.median(cpus),
            "wall_s_all": walls, "cpu_s_all": cpus, "n_runs": len(walls),
        }
        self.steps.append(rec)
        print(f"[timing] {name:<28s} {phase:<14s} wall={rec['wall_s']:10.4f} s  "
              f"cpu={rec['cpu_s']:10.4f} s  (n={len(walls)})", flush=True)
        return result

    def _run_memory(self, name, phase, shared, fn):
        tracemalloc.reset_peak()
        base, _ = tracemalloc.get_traced_memory()
        result = fn()
        current, peak = tracemalloc.get_traced_memory()
        rec = {
            "name": name, "phase": phase, "shared": shared,
            "peak_bytes": max(0, peak - base),
            "retained_bytes": max(0, current - base),
        }
        self.steps.append(rec)
        print(f"[memory] {name:<28s} {phase:<14s} peak={rec['peak_bytes'] / 1e6:10.3f} MB  "
              f"retained={rec['retained_bytes'] / 1e6:10.3f} MB", flush=True)
        return result


def _warm_up(P, sw_needed):
    """Trigger one-time library initialisation so it is not billed to any phase.

    Uses a date far from the scenario so the fast frame-transform cache built here holds
    no blocks the measured phases could reuse; they pay for their own blocks.
    """
    dt = datetime(2020, 1, 1, 1, 0, 0, tzinfo=timezone.utc)
    r = np.array([6800.0, 0.0, 0.0])
    P.eci_to_geodetic_astropy(dt, r)                           # astropy frames + IERS tables
    P.eci_to_geodetic(dt, r)                                   # erfa + fast-transform path
    P.precompute_sun_moon_history(dt, dt + timedelta(hours=1), 600.0)  # ephemeris code
    if sw_needed:
        sw = P.SpaceWeatherMSIS21.from_csv(P.SW_ALL_CSV)
        P.msis_density_full(dt, r, sw)                         # pymsis Fortran init
    import pandas as pd                                        # noqa: F401  (pandas init)


def run_worker(method, pass_name, out_path):
    t_import0 = time.perf_counter()
    import prop_with_dp as P
    import_s = time.perf_counter() - t_import0

    is_msis = method.startswith("msis")
    full_fidelity = method == "msis_full"

    _warm_up(P, sw_needed=is_msis)

    # ---- Common setup (not billed to any phase): SP3 truth -> initial states ----------
    t0 = time.perf_counter()
    all_paths = P.load_all_sp3_paths(P.SP3_DIR)
    sat_choice = P.SP3_SATELLITE_ID if P.SP3_SATELLITE_ID is not None else list(all_paths)[0]
    truth = P.get_eci_state_from_sp3_path(all_paths[sat_choice], P.SP3_VELOCITY_SCALE_TO_MPS)
    fit_start = max(truth[0, 0], P.PROP_START - timedelta(days=P.FIT_WINDOW_DAYS))
    fit_end = P.PROP_START
    truth_fit = P.slice_truth_window(truth, fit_start, fit_end)
    truth_prop = P.slice_truth_window(truth, P.PROP_START, P.PROP_END)
    fit_times_s = np.array([(row[0] - fit_start).total_seconds() for row in truth_fit], dtype=float)
    fit_y0 = truth_fit[0, 1:7].astype(float).copy()
    prop_y0 = truth[P.nearest_state_index_at_epoch(truth, P.PROP_START), 1:7].astype(float).copy()
    setup_s = time.perf_counter() - t0
    del all_paths

    if pass_name == "memory":
        tracemalloc.start()

    rec = Recorder(pass_name)
    info = {}

    # ---- Environment ----------------------------------------------------------------
    prop_eph = rec.run("ephemeris_prop_window", "environment", True,
                       lambda: P.precompute_sun_moon_history(
                           P.PROP_START, P.PROP_END, sample_step_s=P.THIRD_BODY_EPHEM_SAMPLE_STEP_S))

    if is_msis:
        fit_eph = rec.run("ephemeris_fit_window", "environment", True,
                          lambda: P.precompute_sun_moon_history(
                              fit_start, fit_end, sample_step_s=P.THIRD_BODY_EPHEM_SAMPLE_STEP_S))
        sw = rec.run("space_weather_load", "environment", True,
                     lambda: P.SpaceWeatherMSIS21.from_csv(P.SW_ALL_CSV))

        if full_fidelity:
            rho_fit = rho_prop = None
        else:
            rho_fit = rec.run("msis_density_fit_window", "environment", False,
                              lambda: P.precompute_msis_density_history(
                                  fit_y0, fit_start, fit_end, sw,
                                  sample_step_s=P.MSIS_REFERENCE_SAMPLE_STEP_S,
                                  third_body_ephem=fit_eph))
            rho_prop = rec.run("msis_density_prop_window", "environment", False,
                               lambda: P.precompute_msis_density_history(
                                   prop_y0, P.PROP_START, P.PROP_END, sw,
                                   sample_step_s=P.MSIS_REFERENCE_SAMPLE_STEP_S,
                                   third_body_ephem=prop_eph))

        # ---- Parameter fit ----------------------------------------------------------
        fit_kwargs = dict(
            third_body_ephem=fit_eph, use_full_fidelity=full_fidelity,
            parallel_workers=FIT_PARALLEL_WORKERS, rho_interp=rho_fit,
        )
        if pass_name == "memory" and full_fidelity and REDUCED_MSIS_FULL_FIT_FOR_MEMORY:
            fit_kwargs.update(grid_points=2, refine_after_grid=False)
            info["memory_fit_reduced"] = True
        fit_stats = {}
        bc, _, _, _ = rec.run("msis_bc_fit", "parameter_fit", False,
                              lambda: P.fit_msis_bc(fit_y0, truth_fit, fit_times_s, fit_start, sw,
                                                    stats=fit_stats, **fit_kwargs),
                              repeat=False)
        info.update(fitted_bc=bc, fit_stats=fit_stats)

        # ---- Propagation ------------------------------------------------------------
        _, states = rec.run("propagation", "propagation", False,
                            lambda: P.propagate_orbit(prop_y0, P.PROP_START, P.PROP_END, mode="msis",
                                                      sw=sw, bc=bc, rho_interp=rho_prop,
                                                      third_body_ephem=prop_eph),
                            repeat=not full_fidelity)

    else:  # Dp
        t_grid, t_grid_s, dp_selected, satellites = rec.run(
            "dp_index_load", "environment", True,
            lambda: P.load_dp_driver(P.DP_REFERENCE_SAT_ID, P.DP_EVENT_START,
                                     P.CALIBRATION_WINDOW_DAYS, P.DP_INDEX_SOURCE))

        # ---- Parameter fit ----------------------------------------------------------
        target = rec.run("target_tle_load", "parameter_fit", False,
                         lambda: P._load_target_satellite_data(P.DP_REFERENCE_SAT_ID, satellites,
                                                               P.DP_IS_QUERY_SAT))
        scale_sat = rec.run("dp_scale_fit", "parameter_fit", False,
                            lambda: P.fit_dp_scale_sat(target, t_grid, dp_selected,
                                                       P.DP_EVENT_START, P.CALIBRATION_WINDOW_DAYS))
        dp_data = P.DPData(t_grid_seconds=t_grid_s, t_grid_epoch=t_grid[0], dp_selected=dp_selected,
                           scale_sat=scale_sat, dp_index_source=P.DP_INDEX_SOURCE)
        info.update(scale_sat=scale_sat, dp_index_source=P.DP_INDEX_SOURCE)

        # ---- Propagation ------------------------------------------------------------
        _, states = rec.run("propagation", "propagation", False,
                            lambda: P.propagate_orbit(prop_y0, P.PROP_START, P.PROP_END, mode="dp",
                                                      dp_data=dp_data, third_body_ephem=prop_eph))

    if pass_name == "memory":
        tracemalloc.stop()

    # Sanity check that the measured run is a real solution: final error vs SP3 truth.
    t_hr = states[:, 0].astype(float)
    truth_t_hr = np.array([(row[0] - P.PROP_START).total_seconds() / 3600.0 for row in truth_prop])
    prop_i = P.interpolate_prop_states_to_truth_times(t_hr, states, truth_t_hr)
    info["final_position_error_km"] = float(np.linalg.norm(
        prop_i[-1, 1:4].astype(float) - truth_prop[-1, 1:4].astype(float)))
    info["n_rk4_steps"] = int(len(states) - 1)

    out = {
        "method": method,
        "pass": pass_name,
        "steps": rec.steps,
        "info": info,
        "setup": {"import_s": import_s, "sp3_load_and_frame_transform_s": setup_s},
        "scenario": {
            "prop_start": P.PROP_START.isoformat(), "prop_end": P.PROP_END.isoformat(),
            "fit_window_days": P.FIT_WINDOW_DAYS, "propagation_step_s": P.PROPAGATION_STEP_S,
            "msis_reference_sample_step_s": P.MSIS_REFERENCE_SAMPLE_STEP_S,
            "msis_grid_points": P.MSIS_GRID_POINTS,
            "msis_max_refinement_evals": P.MSIS_MAX_REFINEMENT_EVALS,
            "fit_parallel_workers": FIT_PARALLEL_WORKERS,
            "fast_frame_transform": P.FAST_FRAME_TRANSFORM,
        },
        "machine": {
            "platform": platform.platform(), "processor": platform.processor(),
            "python": platform.python_version(), "cpu_count": os.cpu_count(),
        },
        "measured_at": datetime.now().isoformat(timespec="seconds"),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=float))
    print(f"[worker] wrote {os.path.relpath(out_path, SCRIPT_DIR)}", flush=True)


# ===========================================================================
# DRIVER: orchestrates workers, aggregates, plots
# ===========================================================================

def result_path(method, pass_name):
    return RESULTS_DIR / f"{method}_{pass_name}.json"


def launch_worker(method, pass_name):
    out = result_path(method, pass_name)
    log = RESULTS_DIR / f"{method}_{pass_name}.log"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
           "--worker", method, "--pass", pass_name, "--out", str(out)]
    print(f"\n=== Measuring {method} ({pass_name} pass) -> log: {log}", flush=True)
    t0 = time.perf_counter()
    with open(log, "w") as fh:
        proc = subprocess.run(cmd, cwd=SCRIPT_DIR, stdout=fh, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"Worker {method}/{pass_name} failed (exit {proc.returncode}); see {log}")
    print(f"    done in {time.perf_counter() - t0:.1f} s", flush=True)


def aggregate(method):
    timing = json.loads(result_path(method, "timing").read_text())
    mem_path = result_path(method, "memory")
    memory = json.loads(mem_path.read_text()) if mem_path.exists() else None

    key = "wall_s" if RUNTIME_METRIC == "wall" else "cpu_s"
    runtime_by_phase = {ph: 0.0 for ph in PHASES}
    shared_s = per_sat_s = 0.0
    for st in timing["steps"]:
        runtime_by_phase[st["phase"]] += st[key]
        if st["shared"]:
            shared_s += st[key]
        else:
            per_sat_s += st[key]

    peak_by_phase = None
    if memory is not None:
        peak_by_phase = {ph: 0.0 for ph in PHASES}
        for st in memory["steps"]:
            peak_by_phase[st["phase"]] = max(peak_by_phase[st["phase"]], st["peak_bytes"] / 1e6)

    return {
        "fast_frame_transform": timing["scenario"].get("fast_frame_transform"),
        "runtime_metric": RUNTIME_METRIC,
        "runtime_by_phase_s": runtime_by_phase,
        "total_runtime_s": sum(runtime_by_phase.values()),
        "shared_runtime_s": shared_s,
        "per_satellite_runtime_s": per_sat_s,
        "peak_memory_by_phase_mb": peak_by_phase,
        "peak_memory_mb": max(peak_by_phase.values()) if peak_by_phase else None,
        "steps_timing": timing["steps"],
        "steps_memory": memory["steps"] if memory else None,
        "info": timing["info"],
        "setup": timing["setup"],
    }


def _fmt_seconds(s):
    if s >= 3600:
        return f"{s / 3600:.2f} h"
    if s >= 60:
        return f"{s / 60:.1f} min"
    if s >= 1:
        return f"{s:.1f} s"
    return f"{s * 1e3:.0f} ms"


def _fmt_mb(mb):
    return f"{mb:.0f} MB" if mb >= 10 else f"{mb:.1f} MB" if mb >= 1 else f"{mb * 1e3:.0f} kB"


def make_measured_figure(agg, output_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter

    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["mathtext.fontset"] = "custom"   # math text (e.g. D_p) in Arial too
    plt.rcParams["mathtext.rm"] = "Arial"
    plt.rcParams["mathtext.it"] = "Arial:italic"
    plt.rcParams["mathtext.bf"] = "Arial:bold"
    plt.rcParams["mathtext.sf"] = "Arial"
    plt.rcParams["mathtext.cal"] = "Arial"
    for k in ("font.weight", "axes.labelweight", "axes.titleweight", "figure.titleweight"):
        plt.rcParams[k] = "normal"
    grid_kw = dict(color="0.94", linewidth=0.5, linestyle="-")

    ink = "0.15"
    bar_color = "#4B0082"
    alphas = {"environment": 0.3, "parameter_fit": 0.6, "propagation": 1.0}
    phase_labels = {"environment": "Environment", "parameter_fit": "Parameter fit",
                    "propagation": "Propagation"}
    keys = [m for m in PLOT_METHODS if m in agg]
    x = np.arange(len(keys))
    metric = "wall-clock" if RUNTIME_METRIC == "wall" else "CPU"
    comma = FuncFormatter(lambda v, _: f"{v:,.0f}")

    def solid(color, alpha):
        """The opaque color a translucent bar shows on white (for legend text)."""
        return tuple(alpha * c + (1.0 - alpha) for c in to_rgb(color))

    def text_only_legend(ax, handles, colors, **kwargs):
        """Legend that is just bold labels in their series colors (no swatches)."""
        leg = ax.legend(handles=handles, frameon=False, handlelength=0, handletextpad=0,
                        **kwargs)
        for handle in leg.legend_handles:
            handle.set_visible(False)
        for text, color in zip(leg.get_texts(), colors):
            text.set_color(color)
            text.set_fontweight("bold")
        return leg

    fig = plt.figure(figsize=(9, 5.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.2], hspace=0.15, wspace=0.3)
    ax_mem = fig.add_subplot(gs[0, 0])
    ax_rt = fig.add_subplot(gs[1, 0])
    ax_sc = fig.add_subplot(gs[:, 1])

    def style(ax):
        ax.grid(axis="y", **grid_kw)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS[k] for k in keys], fontsize=10)

    # ---- Peak memory: grouped by phase (peaks do not add, so not stacked) -----------
    has_mem = all(agg[k]["peak_memory_by_phase_mb"] is not None for k in keys)
    if has_mem:
        w = 0.22
        peaks = [max(agg[k]["peak_memory_by_phase_mb"].values()) for k in keys]
        for i, k in enumerate(keys):
            vals = agg[k]["peak_memory_by_phase_mb"]
            for j, ph in enumerate(PHASES):
                ax_mem.bar(i + (j - 1) * w, vals[ph], width=w * 0.9, color=bar_color,
                           alpha=alphas[ph], edgecolor="none")
            ax_mem.text(i, peaks[i] + max(peaks) * 0.03, _fmt_mb(peaks[i]), ha="center",
                        va="bottom", fontsize=9, color=ink)
        ax_mem.set_ylim(0, max(peaks) * 1.2)
        ax_mem.set_ylabel("Peak memory (MB)", fontsize=10)
    else:
        ax_mem.text(0.5, 0.5, "memory pass not run", transform=ax_mem.transAxes,
                    ha="center", va="center", color="0.5")
    style(ax_mem)
    ax_mem.tick_params(axis="x", labelbottom=False)  # shares the method labels below

    # ---- Runtime: stacked by phase -----------------------------------------------------
    totals = []
    for i, k in enumerate(keys):
        bottom = 0.0
        for ph in PHASES:
            v = agg[k]["runtime_by_phase_s"][ph]
            if v > 0:
                ax_rt.bar(i, v, bottom=bottom, color=bar_color, alpha=alphas[ph],
                          edgecolor="white", linewidth=0.5, width=0.6)
                bottom += v
        totals.append(bottom)
    for i, tot in enumerate(totals):
        ax_rt.text(i, tot + max(totals) * 0.015, _fmt_seconds(tot), ha="center", va="bottom",
                   fontsize=9, color=ink)
    ax_rt.set_ylim(0, max(totals) * 1.15)
    ax_rt.set_ylabel(f"Runtime, {metric} (s)", fontsize=10)
    style(ax_rt)
    for tick, k in zip(ax_rt.get_xticklabels(), keys):
        tick.set_color(METHOD_COLORS[k])
        tick.set_fontweight("bold")
    # One phase legend for both bar panels, placed in the memory panel.
    text_only_legend(
        ax_mem,
        [Patch(facecolor=bar_color, alpha=alphas[ph], label=phase_labels[ph]) for ph in PHASES],
        [solid(bar_color, alphas[ph]) for ph in PHASES],
        loc="upper right", fontsize=9,
    )

    # ---- Scaling: shared + N * per-satellite, measured runtimes ------------------------
    n_sats = np.logspace(np.log10(N_SATELLITES[0]), np.log10(N_SATELLITES[-1]), 300)
    curves, handles = {}, []
    for k in keys:
        cost = agg[k]["shared_runtime_s"] + n_sats * agg[k]["per_satellite_runtime_s"]
        curves[k] = cost
        (line,) = ax_sc.plot(n_sats, cost, "-", color=METHOD_COLORS[k], linewidth=2,
                             label=METHOD_LABELS[k])
        handles.append(line)

    y_max = max(c.max() for c in curves.values()) * 1.08
    ax_sc.set_ylim(0, y_max)
    ax_sc.set_xscale("log")
    ax_sc.set_xlim(N_SATELLITES[0], N_SATELLITES[-1])
    ax_sc.yaxis.set_major_formatter(comma)
    ax_sc.set_xlabel("Number of Satellites", fontsize=11)
    ax_sc.set_ylabel(f"Total runtime, {metric} (s)", fontsize=11)
    ax_sc.grid(True, which="major", **grid_kw)
    ax_sc.set_axisbelow(True)
    text_only_legend(ax_sc, handles, [METHOD_COLORS[k] for k in keys],
                     loc="upper left", fontsize=10)
    ax_sc.spines["top"].set_visible(False)
    ax_sc.spines["right"].set_visible(False)

    fig.savefig(output_path, bbox_inches="tight", dpi=300, facecolor="white")
    fig.savefig(output_path.with_suffix(".png"), bbox_inches="tight", dpi=150, facecolor="white")
    print(f"Saved: {output_path} (+ .png preview)")
    plt.close(fig)


def print_summary(agg):
    print("\n" + "=" * 86)
    print(f"MEASURED COMPUTATIONAL COST (single satellite, runtime metric = {RUNTIME_METRIC})")
    print("=" * 86)
    print(f"{'method':<13s}{'env':>11s}{'fit':>11s}{'prop':>11s}{'total':>11s}"
          f"{'shared':>11s}{'per-sat':>11s}{'peak mem':>12s}")
    for k in [m for m in METHODS if m in agg]:
        a = agg[k]
        r = a["runtime_by_phase_s"]
        mem = _fmt_mb(a["peak_memory_mb"]) if a["peak_memory_mb"] is not None else "-"
        print(f"{k:<13s}{_fmt_seconds(r['environment']):>11s}{_fmt_seconds(r['parameter_fit']):>11s}"
              f"{_fmt_seconds(r['propagation']):>11s}{_fmt_seconds(a['total_runtime_s']):>11s}"
              f"{_fmt_seconds(a['shared_runtime_s']):>11s}{_fmt_seconds(a['per_satellite_runtime_s']):>11s}"
              f"{mem:>12s}")
    print("\nPer-step detail:")
    for k in [m for m in METHODS if m in agg]:
        mem_steps = {s["name"]: s for s in (agg[k]["steps_memory"] or [])}
        for st in agg[k]["steps_timing"]:
            m = mem_steps.get(st["name"])
            mtxt = _fmt_mb(m["peak_bytes"] / 1e6) if m else "-"
            print(f"  {k:<12s} {st['name']:<26s} {st['phase']:<14s} "
                  f"{'shared' if st['shared'] else 'per-sat':<8s} wall={st['wall_s']:9.3f} s "
                  f"cpu={st['cpu_s']:9.3f} s n={st['n_runs']}  peak={mtxt}")
        print(f"  {k:<12s} info: {agg[k]['info']}")
    if "dp" in agg:
        for k in ("msis_full", "msis_interp"):
            if k in agg:
                print(f"\nSpeedup {k} / dp (1 satellite, total): "
                      f"{agg[k]['total_runtime_s'] / agg['dp']['total_runtime_s']:,.0f}×")
    print("=" * 86)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--force", nargs="*", choices=METHODS, default=[],
                    help="re-measure these methods even if cached results exist")
    ap.add_argument("--skip-memory", action="store_true", help="skip the tracemalloc pass")
    ap.add_argument("--plot-only", action="store_true", help="only aggregate + plot cached results")
    # internal: worker mode
    ap.add_argument("--worker", choices=METHODS, help=argparse.SUPPRESS)
    ap.add_argument("--pass", dest="pass_name", choices=["timing", "memory"], help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        sys.path.insert(0, str(SCRIPT_DIR))
        run_worker(args.worker, args.pass_name, Path(args.out))
        return

    if not args.plot_only:
        passes = ["timing"] + ([] if args.skip_memory else ["memory"])
        for method in args.methods:
            for pass_name in passes:
                if result_path(method, pass_name).exists() and method not in args.force:
                    print(f"=== Using cached {method} ({pass_name}): {result_path(method, pass_name)}")
                    continue
                launch_worker(method, pass_name)

    agg = {m: aggregate(m) for m in METHODS if result_path(m, "timing").exists()}
    if not agg:
        raise SystemExit("No measurements found; run without --plot-only first.")

    COMBINED_JSON.write_text(json.dumps(agg, indent=2, default=float))
    print(f"Saved aggregated results: {COMBINED_JSON}")
    print_summary(agg)
    FIG_DIR.mkdir(exist_ok=True)
    make_measured_figure(agg, OUTPUT_FIG)


if __name__ == "__main__":
    main()

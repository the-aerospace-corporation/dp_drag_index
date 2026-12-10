# Planetary Satellite Drag Index (Dp): Analysis Pipeline

Code and data to reproduce the results and figures of the Planetary Satellite Drag Index (Dp) paper.

Dp is a space-weather index of thermospheric drag on satellites. It is built from the orbital decay of a population of objects tracked by two-line element sets (TLEs), reconstructed from space-weather drivers with gradient-boosted tree models (HistGBM), and validated by propagating Swarm-A against its precise SP3 orbits. This repository computes the index, validates it, measures its computational cost against MSIS-based drag modelling, and analyzes how the consensus converges with population size.

See [QUICK_REFERENCE.md](QUICK_REFERENCE.md) for compact tables of outputs, cache files and configuration.

## Quick start

```bash
pip install -r requirements.txt     # Python 3.13
python run_pipeline.py              # runs steps 1-4 in order
```

All inputs are in `data/`, so no downloads are needed. Every step can also be run on its own (see [Pipeline](#pipeline)); `python run_pipeline.py --steps 2 3` or `--from 2` runs a subset.

To compute Dp_est or Dp_def from your own space-weather data with the trained models, no pipeline run is needed:

```bash
python compute_dp_est_from_drivers.py examples/drivers_2024.csv   # needs F10.7 and ap
python compute_dp_def_from_drivers.py examples/drivers_2024.csv   # also needs Dst, Mg II (and radio fluxes)
```

See [Computing Dp from your own space-weather data](#computing-dp-from-your-own-space-weather-data).

The scripts locate `data/`, `fig/` and `cache/` relative to their own location, so they can be launched from any directory, but they must stay together in the repository root (they import each other).

## Pipeline

The four scripts are consecutive steps of one analysis. Step 1 produces the index; steps 2 and 3 use it; step 4 is an independent check that uses the same Dp method on a second population.

```
data/tles/solarcycle_tles ─┐
data/space_weather/ ───────┴─► [1] compute_dp_index.py ──► dp_timeseries_longterm.csv.gz
data/tles/random_debris_2024 ─►     (+ population validation)        │
                                                                     ▼
data/swarm_a/sp3_com ──────────► [2] prop_with_dp.py ◄── load_dp_from_csv.py
data/tles/query_tles/39452 ───►          │
                                         ▼  (same code paths, timed)
                                 [3] measure_cost_comparison.py

data/tles/random_debris_2024 ─► [4] convergence_by_pop.py
```

| Step | Script | What it does | Main outputs |
|------|--------|--------------|--------------|
| 1 | `compute_dp_index.py` | Computes Dp_sat from TLE decay, fits HistGBM reconstructions Dp_def and Dp_est, reconstructs both over the space-weather record, validates against `random_debris_2024` | `dp_timeseries_longterm.csv.gz`, 10 figures |
| 2 | `prop_with_dp.py` | Propagates Swarm-A from SP3 truth with gravity-only, MSIS 2.1 and Dp drag models | `fig_swarmA_sma_altitude_compare.pdf` |
| 3 | `measure_cost_comparison.py` | Measures runtime and peak memory of the step-2 code paths for MSIS (full), MSIS (interpolated) and Dp | `computational_cost_measured.pdf`, `cache/measured_costs/` |
| 4 | `convergence_by_pop.py` | Builds the consensus from `random_debris_2024` and measures how it converges as objects are added | `fig_convergence_by_pop.pdf`, `fig_per_object_correlation.pdf`, `convergence_ranking.txt` |
| — | `load_dp_from_csv.py` | Helper module: reads and interpolates `dp_timeseries_longterm.csv.gz` (used by steps 2 and 3) | — |
| — | `compute_dp_est_from_drivers.py` | Standalone: Dp_est from user-supplied F10.7 and ap, using the model saved by step 1 | `<input>_dp_est.csv` |
| — | `compute_dp_def_from_drivers.py` | Standalone: Dp_def from user-supplied F10.7, ap, Dst, Mg II and radio fluxes | `<input>_dp_def.csv` |
| — | `run_pipeline.py` | Runs steps 1-4 in order | — |

`dp_timeseries_longterm.csv.gz` is included, so steps 2-4 can be run without first re-running step 1.

### Step 1: `compute_dp_index.py`

1. Loads the TLE population (`data/tles/solarcycle_tles/`) and corrects storm-time semi-major axis (SMA) errors with isotonic regression.
2. Computes normalized decay rates `a_dot_n = a_dot / (rho_ref * sqrt(a * mu))`, which removes the altitude dependence.
3. Fits per-satellite, time-varying scale factors iteratively against the cross-satellite weighted-median consensus. The consensus is Dp_sat, anchored so that its 99.9th percentile equals 10.
4. Fits two HistGBM models to Dp_sat: **Dp_def** (combined feature set: F10.7, ap, Dst, Bremen radio fluxes, Mg II) and **Dp_est** (minimal feature set: F10.7 and ap only), and reconstructs both wherever their observed inputs exist (Dp_est 1970-2026, Dp_def 1978-2026). Inputs are never extrapolated beyond their own records, and forecast rows in `SW-All.csv` are not used.
5. Writes `dp_timeseries_longterm.csv.gz` and validates Dp_def against the independent `random_debris_2024` population and a held-out sample object (`SAMPLE_SATELLITE_ID`, Swarm-A, NORAD 39452).

The module docstring describes the method in detail. Intermediate results are cached (see [Caching](#caching)).

Figures: `fig1_four_panel_orbits.pdf`, `fig_dp_comparison.pdf`, `fig_dp_longterm.pdf`, `fig_dp_longterm_reconstructed.pdf`, `fig_space_weather_panel.pdf`, `fig_residual_diagnostics.pdf`, `fig_sample_satellite_validation_39452.pdf`, `fig_dp_def_vs_a_dot_n_heatmap_39452.pdf`, `fig_validation_correlation_histogram.pdf`, `fig_combined_heatmap_scatter.pdf`, and, only with `PLOT_INDIVIDUAL_SATELLITES = True`, `fig_individual_satellites.pdf` / `.html`.

### Step 2: `prop_with_dp.py`

Propagates Swarm-A for 7 days from 2024-05-09 (the May 2024 geomagnetic storm), starting from the SP3 state, with a fixed-step RK4 integrator (point-mass + J2 gravity, Sun/Moon third-body gravity) under three drag models:

- **Gravity-only**
- **MSIS 2.1** with a ballistic coefficient fit to SP3 truth over the preceding 7 days
- **Dp**: an along-track drag surrogate driven by Dp_est from `dp_timeseries_longterm.csv.gz`, with Swarm-A's scale factor fit from its own TLEs over the preceding 7 days

The default Dp source here is `Dp_est` (`DP_INDEX_SOURCE`), the minimal-feature model that needs only F10.7 and ap; step 1's production model (`DP_MODEL_TYPE`) is `Dp_def`. Both columns are in the CSV.

### Step 3: `measure_cost_comparison.py`

Runs the actual step-2 code for each method in a fresh Python process, split into environment, parameter-fit and propagation phases, and records CPU/wall time (timing pass) and `tracemalloc` peak memory (separate memory pass). Costs are extrapolated to N satellites as shared + N × per-satellite. Measurements are saved in `cache/measured_costs/` and reused on later runs.

```bash
python measure_cost_comparison.py                    # measure missing results, then plot
python measure_cost_comparison.py --plot-only        # re-plot from saved results
python measure_cost_comparison.py --force dp         # re-measure one method
python measure_cost_comparison.py --methods dp msis_interp --skip-memory
```

The MSIS (full) passes are the slow ones: minutes with `FAST_FRAME_TRANSFORM = True` (default), about 1.5 hours without.

### Step 4: `convergence_by_pop.py`

Applies the step-1 method (SMA correction, filters, iterative scale factors, weighted-median consensus) to the ~1000 objects of `random_debris_2024` over 2024. It ranks the objects by correlation with the full-population consensus, excludes the 16 least correlated (`N_LOWEST_CORRELATION_EXCLUDED`), then adds objects in rank order and reports the R² between each partial consensus and the full one.

## Repository layout

```
.
├── compute_dp_index.py          # Step 1 (also the shared library for steps 2-4)
├── prop_with_dp.py              # Step 2
├── measure_cost_comparison.py   # Step 3
├── convergence_by_pop.py        # Step 4
├── load_dp_from_csv.py          # Helper: read dp_timeseries_longterm.csv.gz
├── run_pipeline.py              # Run steps 1-4
├── compute_dp_est_from_drivers.py  # Standalone: Dp_est from your own F10.7 and ap
├── compute_dp_def_from_drivers.py  # Standalone: Dp_def from your own drivers
├── models/                      # Trained HistGBM models saved by step 1 (dp_est_, dp_def_histgbm.pkl)
├── examples/                    # Example driver file (2024) and both scripts' output
├── dp_timeseries_longterm.csv.gz  # Dp time series (output of step 1, included; gzipped CSV)
├── requirements.txt
├── data/                        # Inputs (see Data sources)
│   ├── tles/
│   │   ├── solarcycle_tles/     # Dp population: 714 objects, one <NORAD id>.txt.gz each
│   │   ├── random_debris_2024/  # Independent validation / convergence population: 1021 objects
│   │   └── query_tles/          # Objects outside the population: 39452 (Swarm-A), 39453 (Swarm-C)
│   ├── swarm_a/sp3_com/         # Swarm-A precise orbits, 2024-05-01 to 2024-05-17
│   └── space_weather/           # SW-All.csv, OMNI2 hourly, Bremen radio fluxes, Mg II
├── fig/                         # Output figures
└── cache/                       # Cached intermediates (step 1) and cost measurements (step 3)
```

## Data sources

| Path | Contents | Source |
|------|----------|--------|
| `data/tles/` | Two-line element sets, one gzipped text file per object, `<NORAD catalog number>.txt.gz` (plain `.txt` files also work, e.g. new downloads) | [Space-Track.org](https://www.space-track.org) |
| `data/swarm_a/sp3_com/` | Swarm-A Level 2 precise orbits, centre of mass (`SP3ACOM_2`) | [ESA Swarm data](https://swarm-diss.eo.esa.int) |
| `data/space_weather/SW-All.csv` | Daily/3-hourly Kp, ap, F10.7, 1957-10-01 onward (only observed rows, through 2026-05-08, are used) | [CelesTrak space weather](https://celestrak.org/SpaceData/) |
| `data/space_weather/omni2_hourly_longterm.lst` (`.fmt`) | Hourly Dst, ap, F10.7, AE, Lyman-α, 1970-01-01 to 2026-04-01 | [NASA GSFC OMNIWeb](https://omniweb.gsfc.nasa.gov) |
| `data/space_weather/solar_flux_history_bremen.txt` | Daily solar radio flux at 1, 2, 3.75 and 9.4 GHz (Nobeyama/Toyokawa) compiled by the University of Bremen | [IUP Bremen](https://www.iup.uni-bremen.de/UVSAT/data/) |
| `data/space_weather/MgII_composite_bremen.txt` | Composite Mg II index, version 8 | [IUP Bremen](https://www.iup.uni-bremen.de/UVSAT/data/) |

Please cite the original data providers when using these data, and check their terms before redistributing.

## Computing Dp from your own space-weather data

Two short, standalone scripts (numpy, pandas, scikit-learn) apply the trained HistGBM models to any driver time series. Step 1 trains the models and saves them to `models/`; the scripts only load them.

| Script | Index | Required drivers | Optional |
|--------|-------|------------------|----------|
| `compute_dp_est_from_drivers.py` | Dp_est | `f107`, `ap` | `ap_daily` |
| `compute_dp_def_from_drivers.py` | Dp_def | `f107`, `ap`, `dst`, `mgii` | `f30`, `f15`, `f8`, `f3_2`, `ap_daily` |

```bash
python compute_dp_est_from_drivers.py examples/drivers_2024.csv   # -> examples/drivers_2024_dp_est.csv
python compute_dp_def_from_drivers.py examples/drivers_2024.csv   # -> examples/drivers_2024_dp_def.csv
```

```python
from compute_dp_est_from_drivers import compute_dp_est
from compute_dp_def_from_drivers import compute_dp_def
dp_est = compute_dp_est(f107, ap)              # pandas Series indexed by UTC time -> hourly Series
dp_def = compute_dp_def(f107, ap, dst, mgii, radio_fluxes={"f30": f30, "f15": f15, "f8": f8, "f3_2": f3_2})
```

Input is a CSV with a `time` column (UTC, ISO 8601) and these driver columns; other columns are ignored, so one file can serve both scripts:

| Column | Meaning |
|--------|---------|
| `f107` | Observed (not 1-AU adjusted) daily F10.7 [sfu] |
| `ap` | 3-hourly ap index (hourly values also work) |
| `dst` | Hourly Dst index [nT] |
| `mgii` | Daily Mg II core-to-wing index (Bremen composite) |
| `f30`, `f15`, `f8`, `f3_2` | Daily solar radio fluxes [sfu] at 30, 15, 8 and 3.2 cm (1, 2, 3.75 and 9.4 GHz). Missing values, or missing columns, are estimated from F10.7 with the linear fits used in training |
| `ap_daily` | Daily Ap. If omitted, it is the rounded daily mean of `ap`, which equals CelesTrak's daily Ap on ~94% of days |

Each column has its own cadence: a value applies from its timestamp for one sampling interval of that column (a day for daily indices, 3 h for 3-hourly ap). Leave cells blank between values, as in `examples/drivers_2024.csv` (2024 data from the files in `data/space_weather/`). Where a driver has no value, the output is NaN; nothing is extrapolated, except the radio-flux estimate above. Output is hourly from the first to the last input time. The first 81 days are left out because the 27- and 81-day solar averages are still filling (keep them with `--include-spinup`), so supply at least 81 days of history before the period of interest.

Every step-1 run checks that both scripts, given the raw driver records, reproduce step 1's Dp_est and Dp_def exactly, so they cannot drift apart. For the 2024 example the outputs match the published `dp_est` and `dp_def` to four decimals in 96% of hours (mean differences 0.004 and 0.003). The rest comes from deriving daily Ap from `ap`: with CelesTrak's daily Ap supplied, only 4 (Dp_est) and 2 (Dp_def) isolated hours differ, from rounding-level differences in the long-term averages.

## Output data

`dp_timeseries_longterm.csv.gz` (gzipped, ~7 MB; ~28 MB uncompressed; hourly, 1970-01-02 to 2026-04-01) has `#` header comments with metadata, followed by four columns:

- `datetime`: ISO 8601 timestamp (UTC)
- `dp_sat`: satellite-derived Dp (only where TLE observations exist, 2013-12-30 to 2024-12-31)
- `dp_def`: HistGBM reconstruction, combined feature set (from 1978-11-07, when the Mg II record starts)
- `dp_est`: HistGBM reconstruction, minimal feature set (from 1970-01-02, when the OMNI record starts)

Values are NaN wherever a model's inputs are missing; both reconstructions end with the OMNI record on 2026-04-01.

All three are on the same 0-10 scale (99.9th percentile of Dp_sat = 10). Load it with `load_dp_from_csv.py` or with `pandas.read_csv(path, comment='#')`, which decompresses it automatically.

## Configuration

Parameters are module-level constants near the top of each script; the defaults produce the figures and CSV included in the repository. The main ones are listed in [QUICK_REFERENCE.md](QUICK_REFERENCE.md#key-configuration-constants). Settings shared by several steps (TLE filters, SMA correction, consensus mode, scale-factor fit) are defined once in `compute_dp_index.py` and imported by the other scripts, so the steps cannot drift apart.

## Caching

`compute_dp_index.py` caches intermediate results in `cache/<step>_<hash>.pkl`. The hash covers `CACHE_VERSION`, the relevant configuration, and the path, size and modification time of the input files, so:

- Changing a setting, editing or re-downloading a data file, or moving the folder produces a new hash: the step is recomputed and a new file is written. Old files are never read again and are not removed.
- A full set is about 2-3 GB (the satellite interpolant files are ~1 GB each), so stale sets add up.
- Only `compute_dp_index.py` uses these files.

Disable caching with `DISABLE_CACHE=1 python compute_dp_index.py`; clear it with `rm cache/*.pkl`. Do not delete `cache/measured_costs/`: it holds the step-3 measurements (`--plot-only` needs them, and re-measuring takes a long time).

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `FileNotFoundError` for `dp_timeseries_longterm.csv.gz` | Run step 1 (`python compute_dp_index.py`) |
| `No module named 'compute_dp_index'` | Keep all scripts together in the repository root |
| `findfont: Font family 'Arial' not found` | Harmless; matplotlib falls back to its default font (install Arial to match the paper figures) |
| `cache/` very large | `rm cache/*.pkl` (see [Caching](#caching)) |
| `MemoryError` in step 1 | Restrict `ANALYSIS_WINDOW_START` / `ANALYSIS_WINDOW_END` in `compute_dp_index.py` |

## AI assistance

Claude (Anthropic), a large language model, was used to help write, refactor, and document the code in this repository. All code and technical content were reviewed by the author, who is responsible for the methods and results. Each script carries the same statement in its module docstring.

## Citation

If you use this code or the Dp time series, please cite:

> Parker, W. E. (2027). *The Planetary Satellite Drag Index Dp*.

Full publication details will be added here once available.

## License

Copyright (c) 2026 The Aerospace Corporation. Released under the MIT License; see [LICENSE](LICENSE).

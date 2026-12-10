"""
Step 4 of the Dp pipeline: convergence of the consensus with population size.

Builds the Dp consensus from the independent random_debris_2024 population (~1000
objects) over TEST_WINDOW_START..TEST_WINDOW_END, using the same SMA correction, decay-rate
filters, scale-factor calibration and consensus as compute_dp_index.py (step 1). It then
ranks every object by its correlation with the full-population consensus, adds objects one
at a time in that order (most correlated first), and reports the R^2 between each partial
consensus and the full one.

Independent of steps 1-3: it reads only the random_debris_2024 TLEs.

AI assistance disclosure: Claude (Anthropic) was used to help write, refactor, and document
this script. All technical content has been reviewed by the author.
"""

import os
from pathlib import Path
from datetime import datetime, timedelta
from multiprocessing import Pool, cpu_count

import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt

from compute_dp_index import (
    load_satellites,
    correct_satellites_sma,
    _weighted_consensus,
    precompute_satellite_interpolants,
    calibrate_scale_factors_iterative,
    ENABLE_SMA_CORRECTION,
    SMA_CORRECTION_ATOL_KM,
    CONSENSUS_MODE,
)

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.axisbelow'] = True

# ============================================================================
# CONFIGURATION
# ============================================================================

TEST_WINDOW_START = datetime(2024, 1, 1)
TEST_WINDOW_END = datetime(2025, 1, 1)
MIN_POINTS_TOTAL = 50  # Minimum TLEs required per object (permissive: keeps almost all objects)

# Number of least-correlated objects (relative to the full-population consensus) that are
# excluded from the ranking and the convergence curve.
N_LOWEST_CORRELATION_EXCLUDED = 16


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def compute_correlation(signal1, signal2):
    """Compute correlation between two signals, ignoring NaNs."""
    valid = ~(np.isnan(signal1) | np.isnan(signal2))
    if np.sum(valid) < 10:
        return np.nan
    return np.corrcoef(signal1[valid], signal2[valid])[0, 1]


def compute_r_squared(signal1, signal2):
    """Compute R² (squared Pearson correlation) between two signals."""
    corr = compute_correlation(signal1, signal2)
    if np.isnan(corr):
        return np.nan
    return corr ** 2


def rank_by_correlation(sat_signals, consensus):
    """
    Rank satellites by correlation with consensus.

    Returns list of (sat_id, correlation) tuples sorted by correlation.
    """
    print("  Ranking satellites by correlation with final consensus...")

    correlations = []
    for sat_id, signal in sat_signals.items():
        corr = compute_correlation(signal, consensus)
        if not np.isnan(corr):
            correlations.append((sat_id, corr))

    correlations.sort(key=lambda x: x[1], reverse=True)

    print(f"  [ok] Ranked {len(correlations)} satellites")
    print(f"    Highest: {correlations[0][0]} (r={correlations[0][1]:.4f})")
    print(f"    Lowest: {correlations[-1][0]} (r={correlations[-1][1]:.4f})")

    return correlations


def _compute_convergence_point(args):
    """Helper for parallel computation of one convergence point."""
    n, sat_order, sat_signals, sat_weights, consensus_final = args

    # Get first n satellites
    current_ids = sat_order[:n]
    data_matrix = np.array([sat_signals[sid] for sid in current_ids])
    weight_matrix = np.array([sat_weights[sid] for sid in current_ids])

    # Compute consensus
    consensus = _weighted_consensus(data_matrix, weight_matrix, mode=CONSENSUS_MODE)

    # R² with final
    r2 = compute_r_squared(consensus, consensus_final)

    return n, r2


def compute_convergence(sat_signals, sat_weights, sat_order, consensus_final):
    """
    Compute consensus convergence as satellites are added incrementally, in sat_order.

    Evaluates every population size from 1 to len(sat_order), in parallel.

    Returns arrays of (n_objects, r_squared_with_final).
    """
    n_values = list(range(1, len(sat_order) + 1))
    print(f"  Computing convergence at all {len(n_values)} population sizes...")

    # Prepare arguments for parallel processing
    args_list = [(n, sat_order, sat_signals, sat_weights, consensus_final)
                 for n in n_values]

    # Parallel computation
    n_cpus = cpu_count()
    print(f"  Parallelizing across {n_cpus} CPUs...")

    with Pool(n_cpus) as pool:
        results = pool.map(_compute_convergence_point, args_list)

    # Sort results by n
    results.sort(key=lambda x: x[0])

    n_list = [r[0] for r in results]
    r2_list = [r[1] for r in results]

    print(f"  [ok] Convergence computed")
    return np.array(n_list), np.array(r2_list)


def plot_per_object_correlations(ranking, fig_dir, output_filename='fig_per_object_correlation.pdf'):
    """
    Plot histogram of per-object correlation with final consensus.
    """
    output_path = fig_dir / output_filename
    fig, ax = plt.subplots(1, 1, figsize=(5, 3))

    correlations = [corr for _, corr in ranking]

    ax.hist(correlations, bins=50, color='steelblue', alpha=0.8, edgecolor='white')

    ax.set_xlabel('Correlation with Final Consensus')
    ax.set_ylabel('Number of Objects')
    ax.set_title('Distribution of Individual Object Correlations')
    ax.grid(True, alpha=0.3, axis='y')

    # Add statistics
    mean_corr = np.mean(correlations)
    median_corr = np.median(correlations)
    ax.axvline(mean_corr, color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'Mean: {mean_corr:.3f}')
    ax.axvline(median_corr, color='orange', linestyle='--', linewidth=2, alpha=0.7, label=f'Median: {median_corr:.3f}')

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', dpi=300)
    print(f"  Saved: {output_path}")
    plt.close(fig)


def plot_convergence(n_corr, r2_values, fig_dir, output_filename='fig_convergence_by_pop.pdf'):
    """
    Plot convergence curve: R² vs number of objects.
    """
    output_path = fig_dir / output_filename
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))

    # Plot convergence curve
    ax.plot(n_corr, r2_values, '-', color='firebrick', linewidth=2,
            alpha=0.8, label='Ordered by correlation')

    ax.set_xlabel('Number of Objects')
    ax.set_ylabel('R² with 1000-object Consensus')
    ax.set_xscale('log')

    # No spines or tick marks; keep tick labels
    for side in ('top', 'right', 'bottom', 'left'):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis='both', which='both', length=0)

    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', dpi=300)
    print(f"  Saved: {output_path}")
    plt.close(fig)


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("PLANETARY SATELLITE DRAG INDEX (Dp) - STEP 4: CONVERGENCE BY POPULATION SIZE")
    print("=" * 70)

    print(f"\nTest window: {TEST_WINDOW_START.date()} to {TEST_WINDOW_END.date()}")
    print(f"Minimum TLEs per object: {MIN_POINTS_TOTAL}")
    print(f"Consensus mode: {CONSENSUS_MODE}")

    script_dir = Path(__file__).parent
    os.chdir(script_dir)

    fig_dir = script_dir / "fig"
    fig_dir.mkdir(exist_ok=True)

    TLE_DIR = str(script_dir / "data" / "tles" / "random_debris_2024") + "/"

    # ========================================================================
    # Load all satellites (minimal filtering)
    # ========================================================================

    print("\n[1/6] Loading satellites...")
    satellites = load_satellites(TLE_DIR, min_points=MIN_POINTS_TOTAL)

    if ENABLE_SMA_CORRECTION:
        print("  Applying SMA correction...")
        satellites = correct_satellites_sma(satellites, atol_km=SMA_CORRECTION_ATOL_KM)

    # ========================================================================
    # Build time grid and compute signals
    # ========================================================================

    print(f"\n[2/6] Computing satellite signals...")
    t_grid = []
    t_current = TEST_WINDOW_START.replace(minute=0, second=0, microsecond=0)
    while t_current <= TEST_WINDOW_END:
        t_grid.append(t_current)
        t_current += timedelta(hours=1)

    print(f"  Time grid: {len(t_grid)} hourly points")

    sat_signals, sat_weights = precompute_satellite_interpolants(satellites, t_grid)

    # Same per-satellite scale-factor calibration as compute_dp_index.py; afterwards
    # sat_signals holds each object's scaled signal a_dot_ns on the Dp scale.
    print(f"  Applying scale factor calibration...")
    _, sat_signals, _ = calibrate_scale_factors_iterative(sat_signals, sat_weights)

    # ========================================================================
    # Compute final consensus (all satellites)
    # ========================================================================

    print(f"\n[3/6] Computing final consensus...")
    sat_ids = list(sat_signals.keys())
    data_matrix = np.array([sat_signals[sid] for sid in sat_ids])
    weight_matrix = np.array([sat_weights[sid] for sid in sat_ids])
    consensus_final = _weighted_consensus(data_matrix, weight_matrix, mode=CONSENSUS_MODE)
    print(f"  [ok] Final consensus computed from {len(sat_ids)} objects")

    # ========================================================================
    # Rank satellites by correlation
    # ========================================================================

    print(f"\n[4/6] Ranking satellites...")
    ranking_full = rank_by_correlation(sat_signals, consensus_final)

    n_drop = N_LOWEST_CORRELATION_EXCLUDED
    ranking = ranking_full[:-n_drop] if n_drop > 0 else ranking_full
    print(f"  [ok] Using {len(ranking)} objects (excluded the {n_drop} least correlated)")

    # Remove these objects from sat_signals and sat_weights
    kept_sat_ids = [sat_id for sat_id, _ in ranking]
    sat_signals = {sid: sat_signals[sid] for sid in kept_sat_ids}
    sat_weights = {sid: sat_weights[sid] for sid in kept_sat_ids}

    # Save ranking
    ranking_file = script_dir / "convergence_ranking.txt"
    with open(ranking_file, 'w') as f:
        f.write(f"Satellite Ranking by Correlation with Final Consensus\n")
        f.write(f"Test window: {TEST_WINDOW_START.date()} to {TEST_WINDOW_END.date()}\n")
        f.write(f"Total satellites: {len(ranking)}\n\n")
        f.write(f"{'Rank':<6} {'Sat ID':<15} {'Correlation':<12}\n")
        f.write("=" * 40 + "\n")
        for rank, (sat_id, corr) in enumerate(ranking, 1):
            f.write(f"{rank:<6} {sat_id:<15} {corr:>11.6f}\n")
    print(f"  Saved: {ranking_file}")

    # ========================================================================
    # Compute convergence curve
    # ========================================================================

    print(f"\n[5/6] Computing convergence curve...")
    corr_order = [sat_id for sat_id, _ in ranking]
    n_corr, r2_values = compute_convergence(sat_signals, sat_weights,
                                            corr_order, consensus_final)

    # ========================================================================
    # Plot
    # ========================================================================

    print(f"\n[6/6] Creating figures...")
    plot_per_object_correlations(ranking, fig_dir)
    plot_convergence(n_corr, r2_values, fig_dir)

    # ========================================================================
    # Summary
    # ========================================================================

    print(f"\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total objects: {len(sat_signals)}")
    print(f"\nTop 10 most correlated objects:")
    for rank, (sat_id, corr) in enumerate(ranking[:10], 1):
        print(f"  {rank:2d}. {sat_id:15s} r={corr:.6f}, R²={corr**2:.6f}")

    # Population size needed to reach each R² threshold
    for threshold in [0.90, 0.95, 0.99]:
        idx = np.where(r2_values >= threshold)[0]
        if len(idx) > 0:
            n_needed = n_corr[idx[0]]
            pct = 100 * n_needed / len(sat_signals)
            print(f"\nReach R²={threshold:.2f} ({threshold:.0%} variance explained): {n_needed}/{len(sat_signals)} objects ({pct:.1f}%)")

    print("\n" + "=" * 70)
    print("COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()

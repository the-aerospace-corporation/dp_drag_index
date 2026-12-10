"""
Helper module: load the Dp time series written by step 1 of the pipeline.

Provides functions to read the pre-computed Dp values (dp_sat, dp_def, dp_est) from
dp_timeseries_longterm.csv.gz, the file compute_dp_index.py writes, so later steps
(prop_with_dp.py and, through it, measure_cost_comparison.py) do not recompute them.

The values are on the published 0-10 scale and drive a satellite directly: fit that
satellite's scale factor s against the index
(compute_dp_index._fit_single_satellite_scale_against_dp) and its normalized decay rate
is s * Dp. No conversion constant is needed.

Run this file directly for a quick self-test of the CSV.

AI assistance disclosure: Claude (Anthropic) was used to help write, refactor, and document
this script. All technical content has been reviewed by the author.
"""

import gzip
import io

import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

DEFAULT_CSV = Path(__file__).parent / "dp_timeseries_longterm.csv.gz"


def _row_datetime(line):
    return datetime.fromisoformat(line[:19].decode())


def _default_csv_path(csv_path):
    return DEFAULT_CSV if csv_path is None else Path(csv_path)


def _open_binary(csv_path):
    """Open the CSV for reading as bytes, decompressing it if its name ends in .gz."""
    return gzip.open(csv_path, "rb") if str(csv_path).endswith(".gz") else open(csv_path, "rb")


def _data_lines(f):
    """(column header, iterator over the non-blank data rows) of an open CSV."""
    for line in f:
        if not line.startswith(b"#"):
            return line, (row for row in f if row.strip())
    raise ValueError("No column header found")


def _first_row_datetime(csv_path=None):
    with _open_binary(_default_csv_path(csv_path)) as f:
        _, rows = _data_lines(f)
        for row in rows:
            return _row_datetime(row)
    raise ValueError(f"No data rows in {csv_path}")


def _read_rows_bracketing(csv_path, t_min, t_max):
    """Read only the rows from the last one at/before t_min to the first one at/after t_max.

    Rows must be sorted by datetime (true for the file compute_dp_index.py writes). Reads
    the file once from the top, so it works the same on gzipped and plain CSVs and does not
    assume a regular cadence. Returns the header line plus those rows as CSV text.
    """
    with _open_binary(csv_path) as f:
        header, rows_in = _data_lines(f)
        previous, rows = None, []
        for row in rows_in:
            t = _row_datetime(row)
            if not rows:
                if t < t_min:
                    previous = row
                    continue
                if t > t_min and previous is not None:
                    rows.append(previous)  # bracket t_min (needed for interpolation)
            rows.append(row)
            if t >= t_max:
                break
        if not rows and previous is not None:  # every row is before t_min
            rows = [previous]
    return (header + b"".join(rows)).decode()


def load_dp_timeseries_csv(csv_path=None, t_min=None, t_max=None):
    """
    Load the DP time series CSV file.

    Args:
        csv_path: Path to dp_timeseries_longterm.csv.gz (or an uncompressed .csv). If None,
            looks in the script directory.
        t_min, t_max: Optional naive-UTC datetimes. If both are given, only the rows from
            the last one at/before t_min to the first one at/after t_max are read, instead
            of the whole file.

    Returns:
        Tuple of (metadata_dict, dataframe):
        - metadata_dict: Dictionary with metadata parsed from header comments
        - dataframe: pandas DataFrame with columns ['datetime', 'dp_sat', 'dp_def', 'dp_est']

    Raises:
        FileNotFoundError: If CSV file doesn't exist
    """
    csv_path = _default_csv_path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"DP time series CSV not found: {csv_path}\n"
            f"Run compute_dp_index.py first to generate it."
        )

    # Read metadata from header comments
    metadata = {}
    with _open_binary(csv_path) as f:
        for raw_line in f:
            line = raw_line.decode()
            if not line.startswith('#'):
                break
            if ':' in line:
                key, value = line[1:].split(':', 1)
                key = key.strip().lower().replace(' ', '_')
                value = value.strip()
                metadata[key] = value

    # Read the data (only the needed window when t_min/t_max are given)
    if t_min is not None and t_max is not None:
        df = pd.read_csv(io.StringIO(_read_rows_bracketing(csv_path, t_min, t_max)))
    else:
        df = pd.read_csv(csv_path, comment='#')
    df['datetime'] = pd.to_datetime(df['datetime'])

    return metadata, df


def get_dp_arrays_from_csv(model='dp_def', csv_path=None, t_min=None, t_max=None):
    """
    Extract DP values as numpy arrays aligned with datetime grid.

    Args:
        model: Which model to extract ('dp_sat', 'dp_def' or 'dp_est')
        csv_path: Path to CSV file (None = auto-detect)
        t_min, t_max: Optional window; see load_dp_timeseries_csv

    Returns:
        Tuple of (datetimes, dp_values):
        - datetimes: list of datetime objects
        - dp_values: numpy array of DP values (NaN where missing in CSV)
    """
    if model not in ['dp_sat', 'dp_def', 'dp_est']:
        raise ValueError(f"model must be 'dp_sat', 'dp_def' or 'dp_est', got: {model}")

    _, df = load_dp_timeseries_csv(csv_path, t_min=t_min, t_max=t_max)

    datetimes = df['datetime'].tolist()
    dp_values = df[model].values

    return datetimes, dp_values


def interpolate_dp_to_grid(t_grid, model='dp_def', csv_path=None):
    """
    Interpolate DP values from CSV onto a provided time grid.

    This is the main function validation scripts should use. It loads the
    pre-computed DP values and interpolates them onto the validation grid.

    Args:
        t_grid: List/array of datetime objects to interpolate onto
        model: Which model to use ('dp_sat', 'dp_def' or 'dp_est')
        csv_path: Path to CSV file (None = auto-detect)

    Returns:
        numpy array of DP values interpolated onto t_grid

    Example:
        >>> from datetime import datetime, timedelta
        >>> t_grid = [datetime(2024, 5, 9) + timedelta(hours=i) for i in range(168)]
        >>> dp_values = interpolate_dp_to_grid(t_grid, model='dp_est')
    """
    # Only the rows bracketing the grid affect the interpolation, so read just those.
    t_grid = list(t_grid)
    datetimes_csv, dp_csv = get_dp_arrays_from_csv(
        model, csv_path, t_min=min(t_grid), t_max=max(t_grid)
    )
    if len(datetimes_csv) < 2:  # grid at/beyond the file's edge: fall back to a full read
        datetimes_csv, dp_csv = get_dp_arrays_from_csv(model, csv_path)

    # Seconds are measured from the file's first row (as with a full read), so the
    # floating-point arithmetic, and therefore the result, is identical either way.
    epoch = _first_row_datetime(csv_path)
    csv_seconds = np.array([(dt - epoch).total_seconds() for dt in datetimes_csv])
    grid_seconds = np.array([(dt - epoch).total_seconds() for dt in t_grid])

    # Interpolate
    dp_interp = np.interp(grid_seconds, csv_seconds, dp_csv, left=np.nan, right=np.nan)

    return dp_interp


def get_csv_metadata(csv_path=None):
    """
    Get metadata from the CSV file.

    Returns:
        Dictionary with metadata from header comments
    """
    metadata, _ = load_dp_timeseries_csv(csv_path)
    return metadata


if __name__ == '__main__':
    # Self-test when run directly
    print("=" * 70)
    print("Testing DP CSV loader")
    print("=" * 70)

    try:
        # Test loading metadata
        print("\n[1/5] Loading metadata...")
        metadata = get_csv_metadata()
        print(f"  [ok] Model type: {metadata.get('model_type', 'N/A')}")
        print(f"  [ok] Date range: {metadata.get('start_date', 'N/A')} to {metadata.get('end_date', 'N/A')}")
        print(f"  [ok] Points: {metadata.get('number_of_points', 'N/A')}")
        print(f"  [ok] Dp anchor: {metadata.get('dp_anchor', 'N/A')}")

        # Test loading arrays
        print("\n[2/5] Loading dp_sat...")
        datetimes_sat, dp_sat = get_dp_arrays_from_csv('dp_sat')
        n_valid = np.sum(~np.isnan(dp_sat))
        print(f"  [ok] Loaded {len(dp_sat)} values ({n_valid} valid)")
        if n_valid > 0:
            print(f"  [ok] Range: {np.nanmin(dp_sat):.2f} to {np.nanmax(dp_sat):.2f}")

        print("\n[3/5] Loading dp_def...")
        datetimes_def, dp_def = get_dp_arrays_from_csv('dp_def')
        print(f"  [ok] Loaded {len(dp_def)} values")
        print(f"  [ok] Range: {np.nanmin(dp_def):.2f} to {np.nanmax(dp_def):.2f}")

        print("\n[4/5] Loading dp_est...")
        datetimes_est, dp_est = get_dp_arrays_from_csv('dp_est')
        print(f"  [ok] Loaded {len(dp_est)} values")
        print(f"  [ok] Range: {np.nanmin(dp_est):.2f} to {np.nanmax(dp_est):.2f}")

        # Test interpolation
        print("\n[5/5] Testing interpolation...")
        from datetime import timedelta
        # Half-hour offsets so the grid falls between rows, over a period where dp_def exists
        test_grid = [datetime(2024, 5, 1, 0, 30) + timedelta(hours=i) for i in range(24 * 14)]
        dp_interp = interpolate_dp_to_grid(test_grid, 'dp_def')
        n_valid_interp = int(np.sum(~np.isnan(dp_interp)))
        if n_valid_interp != len(test_grid):
            raise RuntimeError(f"interpolation returned {len(test_grid) - n_valid_interp} NaN values "
                               f"inside the dp_def record")
        print(f"  [ok] Interpolated to {len(dp_interp)} points (2024-05-01 to 2024-05-15)")
        print(f"  [ok] Range: {np.nanmin(dp_interp):.2f} to {np.nanmax(dp_interp):.2f}")

        print("\n" + "=" * 70)
        print("[ok] All tests passed!")
        print("=" * 70)

    except FileNotFoundError as e:
        print(f"\n[x] Error: {e}")
        print("\nRun compute_dp_index.py first to generate dp_timeseries_longterm.csv.gz")
    except Exception as e:
        print(f"\n[x] Unexpected error: {e}")
        raise

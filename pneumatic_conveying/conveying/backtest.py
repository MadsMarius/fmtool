"""Historical backtesting and simulation-based sensitivity of monitoring rules.

Two complementary analyses:

1. **Historical replay** - every monitoring statistic is recomputed in a
   streaming loop using only observations up to t, and checked against the
   vectorized implementation (proves the vectorized charts are causal). Alarm
   episodes, first-alarm times and alarm durations are then summarized.
2. **Simulation study** - real baseline residuals are block-resampled to
   create in-control sequences and sequences with an injected drift or step.
   This estimates false-alarm rates and detection delays of each rule. The
   injected changes are SYNTHETIC and only characterize the detectors; they
   are not claims about the plant.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from conveying.spc import alarm_episodes, cusum_chart, ewma_chart, modified_z


def streaming_replay(values: np.ndarray, center: float, sigma: float, params: dict[str, object]) -> pl.DataFrame:
    """Recompute EWMA, CUSUM and robust z using only data available at each t.

    Returns:
        Frame with one row per t: ewma, cusum_upper, robust_z, each computed
        from ``values[: t + 1]`` exclusively.
    """
    lam, width = float(params["ewma_lambda"]), float(params["ewma_L"])
    k, h = float(params["cusum_k"]), float(params["cusum_h"])
    rows = []
    for t in range(values.size):
        available = values[: t + 1]
        ewma, _, _ = ewma_chart(available, center, sigma, lam, width)
        upper, _, _ = cusum_chart(available, center, sigma, k, h)
        rows.append(
            {
                "t": t,
                "ewma": float(ewma[-1]),
                "cusum_upper": float(upper[-1]),
                "robust_z": float(modified_z(available[-1:], center, sigma)[0]),
            }
        )
    return pl.DataFrame(rows)


def alarm_summary(monitored: pl.DataFrame, signal_columns: list[str], time_column: str) -> pl.DataFrame:
    """Summarize alarm behaviour of several boolean signal columns.

    Returns:
        One row per signal: number of alarmed observations, episodes, first
        alarm time, longest episode (observations) and alarm share.
    """
    times = monitored.get_column(time_column).to_list()
    rows = []
    for column in signal_columns:
        flags = monitored.get_column(column).fill_null(False).to_numpy()
        episodes = alarm_episodes(flags)
        rows.append(
            {
                "signal": column,
                "n_alarm_obs": int(flags.sum()),
                "n_episodes": len(episodes),
                "first_alarm": times[episodes[0][0]] if episodes else None,
                "longest_episode_obs": max((e - s + 1 for s, e in episodes), default=0),
                "alarm_share": float(flags.mean()) if flags.size else float("nan"),
            }
        )
    return pl.DataFrame(rows)


def _block_bootstrap_paths(
    residuals: np.ndarray, n_paths: int, length: int, block: int, rng: np.random.Generator
) -> np.ndarray:
    """Moving-block bootstrap paths of baseline residuals (n_paths x length)."""
    n = residuals.size
    block = max(1, min(block, n))
    n_blocks = int(np.ceil(length / block))
    starts = rng.integers(0, n - block + 1, size=(n_paths, n_blocks))
    index = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_paths, -1)[:, :length]
    return residuals[index]


def simulate_detection(
    baseline_values: np.ndarray,
    center: float,
    sigma: float,
    params: dict[str, object],
    drifts_s_per_day: list[float],
    steps_s: list[float],
    n_cycles: int,
    n_sims: int,
    cycles_per_day: float,
    rng: np.random.Generator,
) -> pl.DataFrame:
    """Estimate false-alarm rate and detection delay of each rule by simulation.

    Each scenario adds a deterministic change (a drift in seconds of cycle total
    per day, or a step in seconds at the start) to block-resampled baseline
    residuals. Values are in minutes like the monitored total.

    Returns:
        One row per scenario and rule: share of paths with an alarm, median
        detection delay in cycles (first alarm index), and the share of paths
        alarmed within the first 8 cycles (in-control runs: false alarms).
    """
    residuals = baseline_values - np.median(baseline_values)
    block = max(2, int(np.ceil(residuals.size ** (1 / 3))))
    lam, width = float(params["ewma_lambda"]), float(params["ewma_L"])
    k, h = float(params["cusum_k"]), float(params["cusum_h"])
    z_thr = float(params["robust_z_threshold"])
    scenarios = [("in-control", 0.0, 0.0)]
    scenarios += [(f"drift {d:g} s/day", d, 0.0) for d in drifts_s_per_day if d > 0]
    scenarios += [(f"step {s:g} s", 0.0, s) for s in steps_s]
    t_days = np.arange(n_cycles) / cycles_per_day
    rows = []
    for name, drift, step in scenarios:
        paths = _block_bootstrap_paths(residuals, n_sims, n_cycles, block, rng) + center
        paths = paths + (drift * t_days + step)[None, :] / 60.0
        first = {"robust z": [], "EWMA": [], "CUSUM": [], "rolling median 8 > P90": []}
        p90 = float(np.percentile(baseline_values, 90))
        for path in paths:
            ewma, ucl, _ = ewma_chart(path, center, sigma, lam, width)
            upper, _, _ = cusum_chart(path, center, sigma, k, h)
            roll = pl.Series(path).rolling_median(8, min_samples=8).to_numpy()
            signals = {
                "robust z": np.abs(modified_z(path, center, sigma)) > z_thr,
                "EWMA": ewma > ucl,
                "CUSUM": upper > h,
                "rolling median 8 > P90": np.nan_to_num(roll, nan=-np.inf) > p90,
            }
            for rule, flags in signals.items():
                hits = np.flatnonzero(flags)
                first[rule].append(int(hits[0]) if hits.size else -1)
        for rule, firsts in first.items():
            arr = np.array(firsts)
            detected = arr >= 0
            rows.append(
                {
                    "scenario": name,
                    "rule": rule,
                    "share_paths_alarmed": float(detected.mean()),
                    "median_first_alarm_cycle": float(np.median(arr[detected])) if detected.any() else float("nan"),
                    "share_alarm_within_8_cycles": float(((arr >= 0) & (arr < 8)).mean()),
                }
            )
    return pl.DataFrame(rows)

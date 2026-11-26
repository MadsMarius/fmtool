"""Individual pot performance and exploratory pipe-restriction localization.

Each pot is compared with its *own* frozen baseline. Changes in mean cycle
total are decomposed exactly into pot contributions using mean differences
(valid for comparable cycles, where every pot is conveyed exactly once).
Median differences are reported per pot but do NOT add up to the difference
of median cycle totals.

Localization results are engineering hypotheses about where conveying
performance changed - never a diagnosis of a physical blockage.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy import stats

from conveying.baseline import FrozenBaseline
from conveying.inference import adjust_pvalues, bootstrap_ci_difference


def add_batch_position(events: pl.DataFrame, vessel_ops: pl.DataFrame, fill_label: str = "FILL") -> pl.DataFrame:
    """Add ``batch_position``: 1 for the first pot conveyed after a vessel fill.

    Each pot event is matched (as-of, backward) to the latest FILL end before
    its conveying phase starts; positions are counted within each fill.
    Events without a preceding fill in the data get a null position.
    """
    fills = (
        vessel_ops.filter(pl.col("pot_id") == fill_label)
        .select(pl.col("end_ts").alias("_fill_end"))
        .sort("_fill_end")
        .with_row_index("_fill_id")
    )
    joined = events.sort("conveying_phase_start_ts").join_asof(
        fills, left_on="conveying_phase_start_ts", right_on="_fill_end", strategy="backward"
    )
    return (
        joined.with_columns(
            pl.when(pl.col("_fill_id").is_not_null())
            .then(pl.int_range(1, pl.len() + 1).over("_fill_id"))
            .alias("batch_position"),
            ((pl.col("conveying_phase_start_ts") - pl.col("_fill_end")).dt.total_milliseconds() / 1000).alias(
                "s_since_fill_end"
            ),
        )
        .drop("_fill_id", "_fill_end")
        .sort("start_ts")
    )


def pot_deviation_table(
    comparable_events: pl.DataFrame,
    baseline: FrozenBaseline,
    current_cycle_ids: list[str],
    rng: np.random.Generator,
    n_boot: int,
    block_length: int,
    abnormal_z: float,
    min_practical_change_s: float,
    p_adjust_method: str,
    alpha: float = 0.05,
    min_share_denominator_s: float = 30.0,
) -> pl.DataFrame:
    """Compare every pot's current conveying times with its frozen baseline.

    Args:
        comparable_events: First conveying per pot in comparable cycles.
        baseline: Frozen baseline (defines baseline cycles and pot statistics).
        current_cycle_ids: Cycles forming the "current" period.
        rng: Random generator for the bootstrap.
        n_boot: Bootstrap resamples.
        block_length: Moving-block length for the bootstrap CI.
        abnormal_z: Robust z above which a conveying counts as abnormal.
        min_practical_change_s: Practical-significance threshold (seconds).
        p_adjust_method: Multiple-comparison method (e.g. ``holm``).
        alpha: Family-wise significance level after adjustment.
        min_share_denominator_s: Percent contributions are only reported when the
            total mean shift is at least this many seconds (otherwise the shares
            explode around a near-zero denominator).

    Returns:
        One row per pot with baseline/current statistics, absolute and relative
        deviations, CI of the median shift, adjusted Mann-Whitney p-values,
        abnormal share, variability ratio, contribution to the mean-total change
        and a behaviour classification.
    """
    base_ids = list(baseline.cycle_ids)
    rows = []
    for pot, base_stats in baseline.pots.items():
        events = comparable_events.filter(pl.col("pot_id") == pot).sort("start_ts")
        base = events.filter(pl.col("cycle_id").is_in(base_ids)).get_column("conveying_s").to_numpy()
        cur = events.filter(pl.col("cycle_id").is_in(current_cycle_ids)).get_column("conveying_s").to_numpy()
        if base.size < 3 or cur.size < 3:
            continue
        sigma = base_stats["mad_sigma"]
        z_cur = (cur - base_stats["median"]) / sigma if sigma > 0 else np.full(cur.size, np.nan)
        cur_median = float(np.median(cur))
        cur_mad = float(np.median(np.abs(cur - cur_median)))
        ci = bootstrap_ci_difference(base, cur, "median", n_boot, 0.95, rng, block_length)
        rows.append(
            {
                "pot_id": pot,
                "n_baseline": int(base.size),
                "n_current": int(cur.size),
                "baseline_mean_s": float(base.mean()),
                "baseline_median_s": base_stats["median"],
                "baseline_p10_s": base_stats["p10"],
                "baseline_p90_s": base_stats["p90"],
                "baseline_std_s": base_stats["std"],
                "baseline_mad_s": base_stats["mad"],
                "current_mean_s": float(cur.mean()),
                "current_median_s": cur_median,
                "current_p10_s": float(np.percentile(cur, 10)),
                "current_p90_s": float(np.percentile(cur, 90)),
                "current_std_s": float(cur.std(ddof=1)),
                "current_mad_s": cur_mad,
                "abs_dev_median_s": cur_median - base_stats["median"],
                "rel_dev_median_pct": 100 * (cur_median - base_stats["median"]) / base_stats["median"],
                "abs_dev_mean_s": float(cur.mean() - base.mean()),
                "ci_median_shift_low_s": ci[0],
                "ci_median_shift_high_s": ci[1],
                "mwu_p": float(stats.mannwhitneyu(cur, base, alternative="two-sided").pvalue),
                "abnormal_share_current": float(np.mean(np.abs(z_cur) > abnormal_z)),
                "variability_ratio": cur_mad / base_stats["mad"] if base_stats["mad"] > 0 else float("nan"),
            }
        )
    table = pl.DataFrame(rows)
    if table.height == 0:
        return table
    adjusted = adjust_pvalues(table.get_column("mwu_p").to_list(), p_adjust_method)
    total_mean_shift = table.get_column("abs_dev_mean_s").sum()
    table = table.with_columns(
        pl.Series("mwu_p_adjusted", adjusted),
        (pl.col("abs_dev_mean_s") / 60.0).alias("contribution_to_mean_total_min"),
        (
            (100 * pl.col("abs_dev_mean_s") / total_mean_shift)
            if abs(total_mean_shift) >= min_share_denominator_s
            else pl.lit(None, dtype=pl.Float64)
        ).alias("contribution_share_pct"),
        ((pl.col("ci_median_shift_low_s") > 0) | (pl.col("ci_median_shift_high_s") < 0)).alias("shift_ci_excludes_0"),
        (pl.Series("mwu_p_adjusted", adjusted) < alpha).alias("shift_significant_adjusted"),
        (pl.col("abs_dev_median_s").abs() >= min_practical_change_s).alias("practically_relevant"),
    )
    return table.with_columns(classify_pot_behaviour()).sort("pot_id")


def classify_pot_behaviour() -> pl.Expr:
    """Expression labelling pot behaviour from the deviation table columns.

    A shift is *supported* only when the block-bootstrap CI of the median shift
    excludes zero AND the multiplicity-adjusted Mann-Whitney p-value is below
    alpha AND the shift exceeds the practical threshold.

    Labels (first match wins):
    ``consistent increase`` (supported upward shift, variability not
    increased by >= 50 %), ``increase with higher variability``, ``increased variability``
    (MAD ratio >= 1.5 without shift), ``intermittently slow`` (no shift but >= 10 %
    abnormal conveyings), ``isolated abnormal events`` (some abnormal
    conveyings), ``improved`` (relevant downward shift), ``stable``.
    """
    supported = pl.col("shift_ci_excludes_0") & pl.col("shift_significant_adjusted") & pl.col("practically_relevant")
    shift_up = (pl.col("abs_dev_median_s") > 0) & supported
    shift_down = (pl.col("abs_dev_median_s") < 0) & supported
    high_var = pl.col("variability_ratio") >= 1.5
    return (
        pl.when(shift_up & ~high_var)
        .then(pl.lit("consistent increase"))
        .when(shift_up & high_var)
        .then(pl.lit("increase with higher variability"))
        .when(shift_down)
        .then(pl.lit("improved"))
        .when(high_var)
        .then(pl.lit("increased variability"))
        .when(pl.col("abnormal_share_current") >= 0.10)
        .then(pl.lit("intermittently slow"))
        .when(pl.col("abnormal_share_current") > 0)
        .then(pl.lit("isolated abnormal events"))
        .otherwise(pl.lit("stable"))
        .alias("behaviour")
    )


def daily_pot_deviation(comparable_events: pl.DataFrame, baseline: FrozenBaseline) -> pl.DataFrame:
    """Daily median deviation (s and %) of each pot from its baseline median.

    Returns:
        Long frame: date, pot_id, n, median_s, dev_s, dev_pct.
    """
    medians = pl.DataFrame(
        {"pot_id": list(baseline.pots), "baseline_median_s": [v["median"] for v in baseline.pots.values()]}
    )
    return (
        comparable_events.with_columns(pl.col("scheduled_start").dt.date().alias("date"))
        .group_by("date", "pot_id")
        .agg(pl.len().alias("n"), pl.col("conveying_s").median().alias("median_s"))
        .join(medians, on="pot_id")
        .with_columns(
            (pl.col("median_s") - pl.col("baseline_median_s")).alias("dev_s"),
            (100 * (pl.col("median_s") / pl.col("baseline_median_s") - 1)).alias("dev_pct"),
        )
        .sort("date", "pot_id")
    )


def neighbour_runs(flags_by_rank: list[tuple[str, bool]]) -> list[list[str]]:
    """Groups of physically adjacent pots that are all flagged.

    Args:
        flags_by_rank: (pot, flagged) pairs ordered closest -> furthest.

    Returns:
        Runs of >= 2 adjacent flagged pots.
    """
    runs: list[list[str]] = []
    current: list[str] = []
    for pot, flagged in flags_by_rank:
        if flagged:
            current.append(pot)
            continue
        if len(current) >= 2:
            runs.append(current)
        current = []
    if len(current) >= 2:
        runs.append(current)
    return runs


def localization_evidence(
    pot_table: pl.DataFrame,
    physical_rank: dict[str, int],
    distances_m: dict[str, float],
    shared_sections: tuple[dict[str, object], ...],
    batch_positions: pl.DataFrame,
) -> dict[str, object]:
    """Collect spatial-pattern evidence for exploratory restriction localization.

    Args:
        pot_table: Output of :func:`pot_deviation_table`.
        physical_rank: Pot -> rank from the sending vessel (1 = closest).
        distances_m: Pot -> distance (may be empty).
        shared_sections: Configured shared pipe sections (may be empty).
        batch_positions: Frame with pot_id and modal ``batch_position``.

    Returns:
        Dict with the per-pot evidence frame, rank correlations, neighbour runs,
        section summaries and a batch-position comparison.
    """
    frame = (
        pot_table.join(batch_positions, on="pot_id", how="left")
        .with_columns(
            pl.col("pot_id").replace_strict(physical_rank, default=None, return_dtype=pl.Int32).alias("physical_rank"),
            pl.col("pot_id").replace_strict(distances_m, default=None, return_dtype=pl.Float64).alias("distance_m")
            if distances_m
            else pl.lit(None, dtype=pl.Float64).alias("distance_m"),
            (pl.col("behaviour").is_in(["consistent increase", "increase with higher variability"])).alias(
                "deteriorated"
            ),
        )
        .sort("physical_rank")
    )
    position = frame.get_column("distance_m") if distances_m else frame.get_column("physical_rank")
    position_label = "distance_m" if distances_m else "physical_rank"
    corr_abs = stats.spearmanr(position.to_numpy(), frame.get_column("abs_dev_median_s").to_numpy())
    corr_rel = stats.spearmanr(position.to_numpy(), frame.get_column("rel_dev_median_pct").to_numpy())
    corr_base = stats.spearmanr(
        frame.get_column("baseline_median_s").to_numpy(), frame.get_column("rel_dev_median_pct").to_numpy()
    )
    runs = neighbour_runs(list(zip(frame["pot_id"].to_list(), frame["deteriorated"].to_list(), strict=True)))
    section_rows = []
    for section in shared_sections:
        pots = list(section.get("pots", []))
        sub = frame.filter(pl.col("pot_id").is_in(pots))
        section_rows.append(
            {
                "section": str(section.get("name", "")),
                "n_pots": sub.height,
                "mean_abs_dev_s": sub.get_column("abs_dev_median_s").mean(),
                "share_deteriorated": sub.get_column("deteriorated").mean(),
            }
        )
    first = frame.filter(pl.col("batch_position") == 1).get_column("abs_dev_median_s").to_numpy()
    other = frame.filter(pl.col("batch_position") > 1).get_column("abs_dev_median_s").to_numpy()
    batch_test = (
        float(stats.mannwhitneyu(first, other, alternative="two-sided").pvalue)
        if first.size >= 2 and other.size >= 2
        else float("nan")
    )
    return {
        "frame": frame,
        "position_variable": position_label,
        "spearman_abs_vs_position": (float(corr_abs.statistic), float(corr_abs.pvalue)),
        "spearman_rel_vs_position": (float(corr_rel.statistic), float(corr_rel.pvalue)),
        "spearman_rel_vs_baseline_level": (float(corr_base.statistic), float(corr_base.pvalue)),
        "n_deteriorated": int(frame.get_column("deteriorated").sum()),
        "n_pots": frame.height,
        "neighbour_runs": runs,
        "sections": pl.DataFrame(section_rows) if section_rows else None,
        "batch_first_vs_other_p": batch_test,
        "batch_first_mean_abs_dev_s": float(first.mean()) if first.size else float("nan"),
        "batch_other_mean_abs_dev_s": float(other.mean()) if other.size else float("nan"),
    }


def localization_hypotheses(evidence: dict[str, object], alpha: float = 0.05) -> list[str]:
    """Translate localization evidence into explicitly hedged hypotheses.

    Returns:
        Ordered list of plain-language engineering hypotheses.
    """
    n_det, n_pots = int(evidence["n_deteriorated"]), int(evidence["n_pots"])
    rho_abs, p_abs = evidence["spearman_abs_vs_position"]
    hypotheses: list[str] = []
    if n_pots and n_det / n_pots >= 0.75:
        hypotheses.append(
            f"{n_det}/{n_pots} pots deteriorated together. A common cause upstream of all branches "
            "(sending vessel, shared main pipe near the vessel, air supply, material properties) is more "
            "plausible than a restriction in a single branch."
        )
    elif n_det == 1:
        pot = evidence["frame"].filter(pl.col("deteriorated")).get_column("pot_id").first()
        hypotheses.append(f"Only {pot} deteriorated. A local cause in its branch or receiving equipment is plausible.")
    elif n_det == 0:
        hypotheses.append("No pot shows a practically relevant, statistically supported increase.")
    for run in evidence["neighbour_runs"]:
        hypotheses.append(
            f"Adjacent pots {run[0]}-{run[-1]} deteriorated together; a shared pipe section serving them "
            "is a candidate location (verify against the piping drawing)."
        )
    if np.isfinite(p_abs) and p_abs < alpha:
        direction = "further from" if rho_abs > 0 else "closer to"
        hypotheses.append(
            f"Absolute deterioration increases for pots {direction} the vessel (Spearman rho={rho_abs:.2f}, "
            f"p={p_abs:.1e}); consistent with a restriction affecting the part of the main pipe that conveying "
            f"to those pots passes through."
        )
    batch_p = float(evidence["batch_first_vs_other_p"])
    if np.isfinite(batch_p) and batch_p < alpha:
        hypotheses.append(
            "First-after-fill pots deviate differently from the others; vessel filling / pressurisation "
            "effects may confound the spatial pattern."
        )
    hypotheses.append(
        "All statements are hypotheses derived from conveying times only; confirm by inspection, pressure "
        "measurements or targeted cleaning before acting."
    )
    return hypotheses


def first_conveying_effect(events: pl.DataFrame) -> pl.DataFrame:
    """Conveying time by batch position and by position in the cycle.

    Returns:
        Long frame: grouping ("batch_position" / "position_in_cycle"), position,
        n, median_s, pots (pots observed in that position).
    """
    frames = []
    for column in ("batch_position", "position_in_cycle"):
        frames.append(
            events.filter(pl.col(column).is_not_null())
            .group_by(column)
            .agg(
                pl.len().alias("n"),
                pl.col("conveying_s").median().alias("median_s"),
                pl.col("pot_id").unique().sort().str.join(",").alias("pots"),
            )
            .rename({column: "position"})
            .with_columns(pl.lit(column).alias("grouping"), pl.col("position").cast(pl.Int64))
            .sort("position")
        )
    return pl.concat(frames).select("grouping", "position", "n", "median_s", "pots")

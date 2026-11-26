"""Tests for baselines, maintenance metrics, SPC, inference and leakage prevention."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from conveying.backtest import streaming_replay
from conveying.baseline import determine_anchor, freeze_baseline, robust_summary, select_window
from conveying.config import MaintenanceEvent
from conveying.inference import bootstrap_ci_difference, cliffs_delta, compare_two_samples
from conveying.maintenance import degradation_percent
from conveying.modelling import FEATURE_COLUMNS, assert_no_lookahead, build_forecast_features
from conveying.pots import neighbour_runs
from conveying.spc import alarm_episodes, binary_segmentation, cusum_chart, ewma_chart, imr_limits

SPC_PARAMS = {"ewma_lambda": 0.2, "ewma_L": 2.86, "cusum_k": 0.5, "cusum_h": 5.0}


def _cycle_table(totals: list[float], start: datetime) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "cycle_id": [f"C{i:03d}" for i in range(len(totals))],
            "scheduled_start": [start + timedelta(hours=3 * i) for i in range(len(totals))],
            "total_conveying_min": totals,
            "is_comparable": [True] * len(totals),
            "mean_concurrent_station_conveyings": [1.0] * len(totals),
        }
    ).with_columns(pl.col("scheduled_start").cast(pl.Datetime("ms")))


def test_robust_summary_known_values() -> None:
    stats = robust_summary(np.array([1.0, 2.0, 3.0, 4.0, 100.0]))
    assert stats["n"] == 5
    assert stats["median"] == 3.0
    assert stats["mad"] == 1.0
    assert stats["mad_sigma"] == pytest.approx(1.4826)
    assert stats["mean"] == pytest.approx(22.0)


def test_robust_summary_empty_and_nan() -> None:
    stats = robust_summary(np.array([np.nan]))
    assert stats["n"] == 0 and np.isnan(stats["median"])


def test_provisional_anchor_when_maintenance_outside_coverage() -> None:
    cycles = _cycle_table([60.0] * 30, datetime(2026, 10, 4, 0, 6))
    event = MaintenanceEvent(
        "M1", "L", datetime(2026, 3, 22), False, (), (), "pipe_cleaning", "cleaning", "", False, None, None
    )
    anchor = determine_anchor(cycles, "L", [event], min_cycles=12, settling_days=0, allow_provisional=True)
    assert anchor.basis == "provisional_data_start"
    assert any("PROVISIONAL" in w for w in anchor.warnings)
    with pytest.raises(ValueError):
        determine_anchor(cycles, "L", [event], 12, 0, allow_provisional=False)


def test_post_maintenance_anchor_inside_coverage() -> None:
    cycles = _cycle_table([60.0] * 40, datetime(2026, 10, 1, 0, 6))
    event = MaintenanceEvent("M2", "L", datetime(2026, 10, 2), True, (), (), "pipe_cleaning", "", "", True, None, None)
    anchor = determine_anchor(cycles, "L", [event], min_cycles=12, settling_days=0, allow_provisional=True)
    assert anchor.basis == "post_maintenance" and anchor.maintenance_event_id == "M2"


def test_frozen_baseline_ignores_later_deterioration() -> None:
    totals = [60.0 + 0.1 * (i % 3) for i in range(16)] + [70.0] * 20
    cycles = _cycle_table(totals, datetime(2026, 10, 4, 0, 6))
    assigned = pl.DataFrame(
        {"cycle_id": cycles["cycle_id"], "pot_id": ["P1"] * len(totals), "conveying_s": totals, "repeat_index": 0}
    )
    anchor = determine_anchor(cycles, "L", [], 12, 0, True)
    frozen = freeze_baseline(cycles, assigned, "L", anchor, "cycles:16", 12)
    assert frozen.total["n"] == 16
    assert frozen.total["median"] == pytest.approx(60.1)
    assert frozen.sufficient
    assert select_window(cycles, anchor.timestamp, "days:1").height == 8


def test_insufficient_baseline_is_flagged() -> None:
    cycles = _cycle_table([60.0] * 5, datetime(2026, 10, 4, 0, 6))
    assigned = pl.DataFrame({"cycle_id": cycles["cycle_id"], "pot_id": "P1", "conveying_s": 60.0, "repeat_index": 0})
    frozen = freeze_baseline(cycles, assigned, "L", determine_anchor(cycles, "L", [], 3, 0, True), "cycles:16", 12)
    assert not frozen.sufficient
    assert any("Insufficient" in w for w in frozen.warnings)


@pytest.mark.parametrize(
    ("current", "healthy", "pre", "expected"),
    [
        (57.16, 54.16, 60.98, 43.988),
        (54.16, 54.16, 60.98, 0.0),
        (60.98, 54.16, 60.98, 100.0),
        (50.0, 54.0, 60.0, -66.667),
    ],
)
def test_degradation_percent(current: float, healthy: float, pre: float, expected: float) -> None:
    assert degradation_percent(current, healthy, pre) == pytest.approx(expected, abs=1e-3)


def test_degradation_percent_zero_span_is_nan() -> None:
    assert np.isnan(degradation_percent(55.0, 54.0, 54.0))
    assert np.isnan(degradation_percent(np.nan, 54.0, 60.0))


def test_ewma_and_cusum_detect_shift_and_replay_is_causal() -> None:
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(60, 1, 40), rng.normal(63, 1, 20)])
    ewma, ucl, _ = ewma_chart(x, 60, 1, 0.2, 2.86)
    upper, _, h = cusum_chart(x, 60, 1, 0.5, 5)
    assert not (ewma[:40] > ucl[:40]).any()
    assert (ewma[45:] > ucl[45:]).all()
    assert np.argmax(upper > h) >= 40
    replay = streaming_replay(x, 60, 1, SPC_PARAMS)
    assert np.allclose(replay["ewma"].to_numpy(), ewma)
    assert np.allclose(replay["cusum_upper"].to_numpy(), upper)


def test_imr_limits_and_episodes() -> None:
    limits = imr_limits(np.array([10.0, 12.0, 10.0, 12.0]))
    assert limits.mr_bar == 2.0
    assert limits.sigma == pytest.approx(2.0 / 1.128)
    assert alarm_episodes(np.array([False, True, True, False, True])) == [(1, 2), (4, 4)]


def test_binary_segmentation_finds_step() -> None:
    rng = np.random.default_rng(2)
    x = np.concatenate([rng.normal(0, 1, 30), rng.normal(4, 1, 30)])
    changes = binary_segmentation(x, sigma=1.0, min_segment=5, penalty_factor=3.0)
    assert changes and abs(changes[0] - 30) <= 2
    assert binary_segmentation(rng.normal(0, 1, 60), 1.0, 5, 3.0) == []


def test_two_sample_comparison_and_effect_sizes() -> None:
    rng = np.random.default_rng(3)
    a, b = rng.normal(60, 1, 40), rng.normal(62, 1, 40)
    result = compare_two_samples(a, b, "a", "b", rng, n_boot=2000)
    assert result["mean_diff"] == pytest.approx(b.mean() - a.mean())
    assert result["ci_mean_diff_block"][0] > 0
    assert result["hac_p"] < 0.01
    assert cliffs_delta(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 1.0
    low, high = bootstrap_ci_difference(a, a.copy(), "median", 2000, 0.95, rng)
    assert low <= 0 <= high


def _builder(series: pl.DataFrame) -> pl.DataFrame:
    return build_forecast_features(series, "total_conveying_min", "scheduled_start")


def test_forecast_features_have_no_lookahead() -> None:
    rng = np.random.default_rng(4)
    series = _cycle_table(list(60 + rng.normal(0, 1, 40)), datetime(2026, 10, 4, 0, 6))
    for cut in (10, 20, 39):
        assert_no_lookahead(series, _builder, "total_conveying_min", FEATURE_COLUMNS, cut)


def test_lookahead_check_catches_a_leaky_feature() -> None:
    rng = np.random.default_rng(5)
    series = _cycle_table(list(60 + rng.normal(0, 1, 40)), datetime(2026, 10, 4, 0, 6))

    def leaky(frame: pl.DataFrame) -> pl.DataFrame:
        return frame.with_columns(
            pl.col("total_conveying_min").rolling_mean(5, center=True, min_samples=1).alias("leak")
        )

    with pytest.raises(AssertionError):
        assert_no_lookahead(series, leaky, "total_conveying_min", ("leak",), 20)


def test_neighbour_runs() -> None:
    flags = [("A", True), ("B", True), ("C", False), ("D", True), ("E", True), ("F", True)]
    assert neighbour_runs(flags) == [["A", "B"], ["D", "E", "F"]]
    assert neighbour_runs([("A", True), ("B", False)]) == []

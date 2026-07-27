import numpy as np
import pytest

from scripts.diversity.bev import GridSpec
from scripts.diversity.compute_diversity import (
    apply_filters,
    build_grid,
    in_mask2d,
    weighted_mean_ratio,
    unweighted_mean_ratio,
    bootstrap_ci_weighted_ratio,
    aggregate,
)


# ---------------------------------------------------------------------------
# apply_filters: opacity >= 0.1 AND max_axis_m <= 0.3, nothing else.
# ---------------------------------------------------------------------------
def test_apply_filters_keeps_only_points_passing_both_thresholds():
    points = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]], dtype=float)
    opacity = np.array([0.05, 0.5, 0.5, 0.9])       # index 0 fails opacity
    max_axis = np.array([0.1, 0.1, 0.5, 0.2])        # index 2 fails scale
    kept = apply_filters(points, opacity, max_axis)
    np.testing.assert_allclose(kept, points[[1, 3]])


def test_apply_filters_boundary_values_are_inclusive():
    points = np.array([[0, 0, 0]], dtype=float)
    kept = apply_filters(points, np.array([0.1]), np.array([0.3]))
    assert kept.shape[0] == 1


def test_apply_filters_all_pass():
    points = np.random.default_rng(0).random((5, 3))
    kept = apply_filters(points, np.full(5, 0.9), np.full(5, 0.05))
    assert kept.shape[0] == 5


def test_apply_filters_none_pass_returns_empty():
    points = np.random.default_rng(0).random((5, 3))
    kept = apply_filters(points, np.zeros(5), np.full(5, 5.0))
    assert kept.shape[0] == 0


# ---------------------------------------------------------------------------
# build_grid / in_mask2d
# ---------------------------------------------------------------------------
def test_build_grid_bounds_cover_all_input_points_with_padding():
    a = np.array([[-1.0, 0.0, -1.0], [1.0, 0.0, 1.0]])
    grid = build_grid(a, pad=0.5, res=0.1)
    assert grid.x_min <= -1.0 - 0.5 + 1e-9
    assert grid.z_min <= -1.0 - 0.5 + 1e-9
    x_max = grid.x_min + grid.nx * grid.resolution
    z_max = grid.z_min + grid.nz * grid.resolution
    assert x_max >= 1.0 + 0.5 - 1e-9
    assert z_max >= 1.0 + 0.5 - 1e-9


def test_build_grid_ignores_empty_point_sets():
    a = np.array([[0.0, 0.0, 0.0]])
    empty = np.zeros((0, 3))
    grid = build_grid(empty, a, empty, pad=1.0, res=0.1)
    assert grid.nx > 0 and grid.nz > 0


def test_build_grid_raises_if_every_set_is_empty():
    with pytest.raises(ValueError):
        build_grid(np.zeros((0, 3)))


def test_in_mask2d_membership_matches_a_hand_built_mask():
    grid = GridSpec(x_min=0.0, z_min=0.0, nx=4, nz=4, resolution=1.0)
    mask = np.zeros((4, 4), dtype=bool)
    mask[2, 1] = True  # row=z-cell 2, col=x-cell 1 -> covers x in [1,2), z in [2,3)
    points = np.array([
        [1.5, 0.0, 2.5],   # inside the marked cell
        [0.5, 0.0, 0.5],   # inside grid, different (unmarked) cell
        [-5.0, 0.0, -5.0],  # outside grid bounds entirely
    ])
    result = in_mask2d(points, grid, mask)
    np.testing.assert_array_equal(result, [True, False, False])


def test_in_mask2d_empty_points_returns_empty_array():
    grid = GridSpec(x_min=0.0, z_min=0.0, nx=2, nz=2, resolution=1.0)
    result = in_mask2d(np.zeros((0, 3)), grid, np.zeros((2, 2), dtype=bool))
    assert result.shape == (0,)


# ---------------------------------------------------------------------------
# Aggregation over synthetic per-scene records.
# ---------------------------------------------------------------------------
def _record(ratio, weight, failed=False):
    return {"episode": "ep", "spread_error_ratio": ratio, "omega_point_count": weight, "failed": failed}


def test_weighted_mean_ratio_matches_hand_computed_average():
    records = [_record(0.2, 100), _record(0.8, 300)]
    # weighted mean = (0.2*100 + 0.8*300) / 400 = 260/400 = 0.65
    assert weighted_mean_ratio(records) == pytest.approx(0.65)


def test_weighted_mean_ratio_excludes_failed_and_nan_and_zero_weight_records():
    records = [
        _record(0.2, 100),
        _record(float("nan"), 500),
        _record(0.9, 0),
        _record(0.5, 200, failed=True),
    ]
    # only the first record has finite ratio + positive weight
    assert weighted_mean_ratio(records) == pytest.approx(0.2)


def test_weighted_mean_ratio_all_unusable_is_nan():
    records = [_record(float("nan"), 100), _record(0.5, 0)]
    assert np.isnan(weighted_mean_ratio(records))


def test_unweighted_mean_ratio_is_the_plain_mean_of_finite_ratios():
    records = [_record(0.2, 1), _record(0.4, 1000), _record(float("nan"), 1)]
    assert unweighted_mean_ratio(records) == pytest.approx(0.3)


def test_bootstrap_ci_contains_the_point_estimate_for_identical_scenes():
    records = [_record(0.3, 100) for _ in range(20)]
    lo, hi = bootstrap_ci_weighted_ratio(records, n_resamples=500, seed=0)
    assert lo == pytest.approx(0.3, abs=1e-9)
    assert hi == pytest.approx(0.3, abs=1e-9)


def test_bootstrap_ci_widens_with_more_scene_to_scene_variance():
    low_variance = [_record(0.3 + 0.001 * (i % 2), 100) for i in range(20)]
    high_variance = [_record(0.1 if i % 2 == 0 else 0.9, 100) for i in range(20)]
    lo1, hi1 = bootstrap_ci_weighted_ratio(low_variance, n_resamples=2000, seed=1)
    lo2, hi2 = bootstrap_ci_weighted_ratio(high_variance, n_resamples=2000, seed=1)
    assert (hi2 - lo2) > (hi1 - lo1)


def test_aggregate_reports_all_scenes_even_when_some_failed():
    records = [_record(0.2, 100), {"episode": "bad", "failed": True, "error": "x",
                                     "spread_error_ratio": float("nan"), "omega_point_count": 0}]
    agg = aggregate(records)
    assert agg["n_scenes_total"] == 2
    assert agg["n_scenes_failed"] == 1
    assert agg["n_scenes_used"] == 1
    assert len(agg["scatter_ratio_vs_omega_size"]) == 1  # failed scene excluded from scatter, not from the count

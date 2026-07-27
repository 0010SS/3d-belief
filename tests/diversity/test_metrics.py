import numpy as np, pytest
from scripts.diversity.metrics import (
    occupancy_probability, mean_entropy_bits, pairwise_iou, iou_disagreement,
    participation_ratio, cluster_count, masked_pixel_std,
    calibration_sign_test,
)
ALL = np.ones((4, 4), dtype=bool)

def test_identical_hypotheses_have_zero_entropy():
    masks = np.repeat(np.eye(4, dtype=bool)[None], 10, axis=0)
    assert mean_entropy_bits(masks, ALL, miller_madow=False) == pytest.approx(0.0)

def test_half_and_half_cells_have_one_bit():
    masks = np.zeros((10, 4, 4), dtype=bool); masks[:5] = True
    assert mean_entropy_bits(masks, ALL, miller_madow=False) == pytest.approx(1.0)

def test_miller_madow_correction_raises_entropy_for_split_cells():
    masks = np.zeros((10, 4, 4), dtype=bool); masks[:5] = True
    plain = mean_entropy_bits(masks, ALL, miller_madow=False)
    corrected = mean_entropy_bits(masks, ALL, miller_madow=True)
    assert corrected > plain
    assert corrected == pytest.approx(plain + 1.0 / (2 * 10 * np.log(2)), abs=1e-9)

def test_entropy_respects_the_region_mask():
    masks = np.zeros((10, 4, 4), dtype=bool); masks[:5, 0, 0] = True
    region = np.zeros((4, 4), dtype=bool); region[0, 0] = True
    assert mean_entropy_bits(masks, region, miller_madow=False) == pytest.approx(1.0)
    ro = np.zeros((4, 4), dtype=bool); ro[1, 1] = True
    assert mean_entropy_bits(masks, ro, miller_madow=False) == pytest.approx(0.0)

def test_occupancy_probability_is_the_fraction_saying_occupied():
    masks = np.zeros((4, 2, 2), dtype=bool); masks[:3, 0, 0] = True
    assert occupancy_probability(masks)[0, 0] == pytest.approx(0.75)

def test_pairwise_iou_of_identical_masks_is_one():
    masks = np.repeat(np.eye(4, dtype=bool)[None], 3, axis=0)
    np.testing.assert_allclose(pairwise_iou(masks, ALL), np.ones((3, 3)))

def test_pairwise_iou_of_disjoint_masks_is_zero_off_diagonal():
    masks = np.zeros((2, 4, 4), dtype=bool); masks[0, 0, 0] = True; masks[1, 1, 1] = True
    S = pairwise_iou(masks, ALL)
    assert S[0, 1] == pytest.approx(0.0) and S[0, 0] == pytest.approx(1.0)

def test_two_empty_masks_count_as_identical_not_undefined():
    assert pairwise_iou(np.zeros((2, 4, 4), dtype=bool), ALL)[0, 1] == pytest.approx(1.0)

def test_iou_disagreement_ignores_the_diagonal():
    masks = np.zeros((2, 4, 4), dtype=bool); masks[0, 0, 0] = True; masks[1, 1, 1] = True
    assert iou_disagreement(masks, ALL) == pytest.approx(1.0)

def _bimodal_masks(k=10, n=20):
    a = np.zeros((n, n), dtype=bool); a[:, : n // 2] = True
    b = np.zeros((n, n), dtype=bool); b[:, n // 2 :] = True
    return np.stack([a if i < k // 2 else b for i in range(k)])

def _noise_masks(k=10, n=20, p=0.5, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((k, n, n)) < p

def test_participation_ratio_is_one_for_identical_hypotheses():
    masks = np.repeat(_bimodal_masks()[0][None], 10, axis=0)
    region = np.ones(masks.shape[1:], dtype=bool)
    assert participation_ratio(pairwise_iou(masks, region)) == pytest.approx(1.0, abs=0.05)

def test_participation_ratio_is_k_for_disjoint_hypotheses():
    k, n = 6, 12
    masks = np.zeros((k, n, n), dtype=bool)
    for i in range(k): masks[i, i, i] = True
    region = np.ones((n, n), dtype=bool)
    assert participation_ratio(pairwise_iou(masks, region)) == pytest.approx(k, abs=0.05)

def test_GATE_bimodal_and_noise_have_matched_entropy_but_differ_in_structure():
    region = np.ones((20, 20), dtype=bool)
    bim, noi = _bimodal_masks(), _noise_masks()
    h_bim = mean_entropy_bits(bim, region, miller_madow=False)
    h_noi = mean_entropy_bits(noi, region, miller_madow=False)
    assert abs(h_bim - h_noi) < 0.15, f"not entropy-matched: {h_bim} vs {h_noi}"
    pr_bim = participation_ratio(pairwise_iou(bim, region))
    pr_noi = participation_ratio(pairwise_iou(noi, region))
    print(f"\nH_bim={h_bim:.3f} H_noi={h_noi:.3f} PR_bim={pr_bim:.3f} PR_noi={pr_noi:.3f}")
    assert pr_bim < 3.0, f"bimodal PR should be ~2, got {pr_bim}"
    assert pr_noi > 2 * pr_bim, f"noise PR {pr_noi} must dominate bimodal PR {pr_bim}"

def test_cluster_count_finds_two_modes_in_the_bimodal_fixture():
    region = np.ones((20, 20), dtype=bool)
    assert cluster_count(pairwise_iou(_bimodal_masks(), region)) == 2

def test_identical_renders_have_zero_std():
    r = np.repeat(np.full((8, 8, 3), 0.4)[None], 5, axis=0)
    assert masked_pixel_std(r, np.ones((8, 8), dtype=bool)) == pytest.approx(0.0)

def test_std_uses_the_population_convention():
    r = np.zeros((2, 1, 1, 3)); r[1] = 1.0
    assert masked_pixel_std(r, np.ones((1, 1), dtype=bool)) == pytest.approx(0.5)

def test_mask_excludes_pixels_from_the_mean():
    r = np.zeros((2, 1, 2, 3)); r[1, 0, 0] = 1.0
    assert masked_pixel_std(r, np.array([[True, False]])) == pytest.approx(0.5)
    assert masked_pixel_std(r, np.array([[False, True]])) == pytest.approx(0.0)

def test_empty_mask_is_nan_not_zero():
    assert np.isnan(masked_pixel_std(np.zeros((2, 4, 4, 3)), np.zeros((4, 4), dtype=bool)))

def test_all_decreasing_episodes_give_negative_median_and_small_p():
    eps = [(np.arange(8, dtype=float), -np.arange(8, dtype=float) + i) for i in range(10)]
    out = calibration_sign_test(eps)
    assert out["median_rho"] == pytest.approx(-1.0)
    assert out["n_negative"] == 10 and out["p_value"] < 0.01

def test_no_trend_gives_a_large_p_value():
    rng = np.random.default_rng(0)
    eps = [(rng.random(12), rng.random(12)) for _ in range(10)]
    assert calibration_sign_test(eps)["p_value"] > 0.05

def test_episodes_too_short_for_a_rank_correlation_are_skipped():
    eps = [(np.array([0.0, 1.0]), np.array([1.0, 0.0]))] * 3 + \
          [(np.arange(8, dtype=float), -np.arange(8, dtype=float))] * 4
    assert calibration_sign_test(eps)["n_episodes_used"] == 4

def test_constant_coverage_episodes_are_skipped_not_counted_as_zero():
    eps = [(np.ones(8), np.arange(8, dtype=float))] * 2 + \
          [(np.arange(8, dtype=float), -np.arange(8, dtype=float))] * 5
    assert calibration_sign_test(eps)["n_episodes_used"] == 5

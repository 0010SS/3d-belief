import numpy as np, pytest
from scripts.diversity.metrics import (
    affinity_from_distance, participation_ratio, cluster_count, masked_pixel_std,
)

def test_affinity_identical_items_give_unit_similarity():
    D = np.zeros((4, 4))
    np.testing.assert_allclose(affinity_from_distance(D), np.ones((4, 4)))

def test_affinity_diagonal_is_exactly_one():
    rng = np.random.default_rng(0)
    D = rng.random((5, 5)); D = 0.5 * (D + D.T); np.fill_diagonal(D, 0.0)
    np.testing.assert_allclose(np.diag(affinity_from_distance(D)), np.ones(5))

def test_affinity_is_symmetric():
    rng = np.random.default_rng(1)
    D = rng.random((5, 5)); D = 0.5 * (D + D.T); np.fill_diagonal(D, 0.0)
    S = affinity_from_distance(D)
    np.testing.assert_allclose(S, S.T)

def test_larger_distance_gives_strictly_smaller_similarity():
    D = np.array([[0.0, 1.0, 3.0], [1.0, 0.0, 1.0], [3.0, 1.0, 0.0]])
    S = affinity_from_distance(D)
    assert S[0, 2] < S[0, 1]

def test_degenerate_zero_scale_does_not_divide_by_zero():
    S = affinity_from_distance(np.zeros((3, 3)), scale=0.0)
    assert np.all(np.isfinite(S))

def test_single_element_input_does_not_divide_by_zero():
    S = affinity_from_distance(np.zeros((1, 1)))
    assert np.all(np.isfinite(S)) and S[0, 0] == pytest.approx(1.0)

def test_all_zero_off_diagonal_distances_trigger_the_scale_fallback():
    # median off-diagonal distance is 0 here, so the scale<=0 fallback to
    # 1.0 genuinely fires (probed directly: this is the case the old,
    # misnamed constant-2.0 test claimed to cover but didn't).
    S = affinity_from_distance(np.zeros((4, 4)))
    assert np.all(np.isfinite(S))
    np.testing.assert_allclose(S, np.ones((4, 4)))

def test_uniform_off_diagonal_distances_give_uniform_off_diagonal_similarity():
    # median is 2.0 here (nonzero), so this exercises the ordinary
    # auto-scale path, not the fallback -- it pins a different, legitimate
    # property: constant input distance gives constant output similarity.
    D = np.full((4, 4), 2.0); np.fill_diagonal(D, 0.0)
    S = affinity_from_distance(D)
    off = ~np.eye(4, dtype=bool)
    assert np.all(np.isfinite(S))
    np.testing.assert_allclose(S[off], np.full(off.sum(), S[off][0]))

def test_participation_ratio_is_one_for_identical_hypotheses():
    S = np.ones((10, 10))
    assert participation_ratio(S) == pytest.approx(1.0, abs=0.05)

def test_participation_ratio_is_k_for_disjoint_hypotheses():
    k = 6
    S = np.eye(k)
    assert participation_ratio(S) == pytest.approx(k, abs=0.05)

def _block_similarity(k=10, block=5):
    S = np.zeros((k, k))
    S[:block, :block] = 1.0
    S[block:, block:] = 1.0
    return S

def test_bimodal_similarity_gives_participation_ratio_two_and_two_clusters():
    S = _block_similarity()
    assert participation_ratio(S) == pytest.approx(2.0, abs=0.05)
    assert cluster_count(S) == 2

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

def _bimodal_renders(k=10, size=16):
    a = np.zeros((size, size, 3)); b = np.ones((size, size, 3))
    return np.stack([a if i < k // 2 else b for i in range(k)])

def _noise_renders(k=10, size=16, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((k, size, size, 3))

def _pairwise_rms_distance(renders):
    flat = renders.reshape(renders.shape[0], -1)
    diff = flat[:, None, :] - flat[None, :, :]
    return np.sqrt((diff ** 2).mean(axis=-1))

def test_GATE_bimodal_and_noise_differ_in_structure():
    bim, noi = _bimodal_renders(), _noise_renders()
    s_bim = affinity_from_distance(_pairwise_rms_distance(bim))
    s_noi = affinity_from_distance(_pairwise_rms_distance(noi))
    pr_bim = participation_ratio(s_bim)
    pr_noi = participation_ratio(s_noi)
    print(f"\nPR_bim={pr_bim:.3f} PR_noi={pr_noi:.3f}")
    assert pr_bim < 3.0, f"bimodal PR should be ~2, got {pr_bim}"
    assert pr_noi > 2 * pr_bim, f"noise PR {pr_noi} must dominate bimodal PR {pr_bim}"

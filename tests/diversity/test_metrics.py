import numpy as np, pytest
from scripts.diversity.metrics import (
    affinity_from_distance, participation_ratio, cluster_count, masked_pixel_std,
    chamfer_distance, pairwise_chamfer, tmd, spread_error_ratio, best_of_k,
    eigenvalue_diagnostics,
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


# ---------------------------------------------------------------------------
# Task F additions: chamfer_distance, pairwise_chamfer, tmd, spread_error_ratio,
# best_of_k, eigenvalue_diagnostics.
# ---------------------------------------------------------------------------

def test_chamfer_identical_clouds_is_zero():
    rng = np.random.default_rng(0)
    a = rng.random((50, 3))
    assert chamfer_distance(a, a.copy()) == pytest.approx(0.0, abs=1e-9)

def test_chamfer_pure_translation_equals_the_offset_norm():
    # Every point's nearest neighbour in the shifted cloud is its own
    # corresponding shifted point, in BOTH directions -- so the symmetric
    # Chamfer distance equals exactly the translation's norm, not an
    # approximation of it. This requires points spaced well apart relative
    # to the offset (a grid, not dense random points), otherwise a point
    # could cross-match to a DIFFERENT point's shifted copy instead of its
    # own -- the offset then only upper-bounds the distance, not equals it.
    xs, ys, zs = np.meshgrid(np.arange(4) * 2.0, np.arange(4) * 2.0, np.arange(4) * 2.0)
    a = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=1)
    offset = np.array([0.3, -0.2, 0.1])  # well under half the 2.0 grid spacing
    b = a + offset
    d = chamfer_distance(a, b)
    assert d == pytest.approx(np.linalg.norm(offset), abs=1e-9)

def test_chamfer_is_symmetric_in_its_arguments():
    rng = np.random.default_rng(2)
    a = rng.random((20, 3))
    b = rng.random((25, 3))
    assert chamfer_distance(a, b) == pytest.approx(chamfer_distance(b, a))

def test_chamfer_is_invariant_to_point_order_within_a_cloud():
    # Chamfer is a set-level quantity -- shuffling rows must not change it.
    rng = np.random.default_rng(3)
    a = rng.random((15, 3))
    b = rng.random((15, 3))
    perm = rng.permutation(len(a))
    assert chamfer_distance(a, b) == pytest.approx(chamfer_distance(a[perm], b))

def test_chamfer_empty_cloud_is_nan_not_zero():
    a = np.zeros((0, 3))
    b = np.ones((5, 3))
    assert np.isnan(chamfer_distance(a, b))
    assert np.isnan(chamfer_distance(b, a))
    assert np.isnan(chamfer_distance(a, a))

def test_pairwise_chamfer_identical_clouds_gives_all_zero_matrix():
    rng = np.random.default_rng(4)
    cloud = rng.random((10, 3))
    clouds = [cloud.copy() for _ in range(5)]
    D = pairwise_chamfer(clouds)
    assert D.shape == (5, 5)
    np.testing.assert_allclose(D, np.zeros((5, 5)), atol=1e-9)

def test_pairwise_chamfer_is_symmetric():
    rng = np.random.default_rng(5)
    clouds = [rng.random((10, 3)) for _ in range(4)]
    D = pairwise_chamfer(clouds)
    np.testing.assert_allclose(D, D.T)

def test_pairwise_chamfer_two_clusters_read_larger_between_than_within():
    rng = np.random.default_rng(6)
    near_a = [rng.random((10, 3)) * 0.01 for _ in range(3)]
    near_b = [np.array([10.0, 10.0, 10.0]) + rng.random((10, 3)) * 0.01 for _ in range(3)]
    D = pairwise_chamfer(near_a + near_b)
    within = D[0, 1]
    between = D[0, 3]
    assert between > 10 * within

def test_tmd_is_mean_of_off_diagonal_entries():
    D = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]])
    off_diag_mean = (1.0 + 2.0 + 1.0 + 3.0 + 2.0 + 3.0) / 6.0
    assert tmd(D) == pytest.approx(off_diag_mean)

def test_tmd_is_zero_for_a_zero_matrix():
    assert tmd(np.zeros((5, 5))) == pytest.approx(0.0)

def test_tmd_is_nan_for_fewer_than_two_items():
    assert np.isnan(tmd(np.zeros((1, 1))))

def test_spread_error_ratio_is_the_plain_division():
    assert spread_error_ratio(0.5, 2.0) == pytest.approx(0.25)

def test_spread_error_ratio_is_one_when_spread_equals_error():
    assert spread_error_ratio(1.3, 1.3) == pytest.approx(1.0)

def test_spread_error_ratio_is_nan_for_nonpositive_or_nonfinite_error():
    assert np.isnan(spread_error_ratio(1.0, 0.0))
    assert np.isnan(spread_error_ratio(1.0, -1.0))
    assert np.isnan(spread_error_ratio(1.0, float("nan")))

def test_best_of_k_is_the_minimum():
    assert best_of_k([3.0, 1.0, 2.0]) == pytest.approx(1.0)

def test_best_of_k_ignores_nan_entries():
    assert best_of_k([float("nan"), 2.0, 0.5]) == pytest.approx(0.5)

def test_best_of_k_all_nan_is_nan():
    assert np.isnan(best_of_k([float("nan"), float("nan")]))

def test_eigenvalue_diagnostics_negligible_for_a_psd_matrix():
    diag = eigenvalue_diagnostics(np.eye(4))
    assert diag["clipped_eigenvalue_mass"] == pytest.approx(0.0, abs=1e-9)
    assert diag["max_negative_eigenvalue"] == pytest.approx(0.0, abs=1e-9)

def test_eigenvalue_diagnostics_detects_a_genuine_psd_violation():
    # Inconsistent pairwise similarity (1 and 3 are dissimilar despite both
    # being highly similar to 2) -- a real, non-floating-point-noise
    # negative eigenvalue, the exact failure mode participation_ratio
    # silently clips. Eigenvalues here are exactly [-0.8, 1.9, 1.9].
    s = np.array([
        [1.0, 0.9, -0.9],
        [0.9, 1.0, 0.9],
        [-0.9, 0.9, 1.0],
    ])
    diag = eigenvalue_diagnostics(s)
    assert diag["max_negative_eigenvalue"] == pytest.approx(-0.8, abs=1e-6)
    assert diag["clipped_eigenvalue_mass"] == pytest.approx(0.8 / 4.6, abs=1e-6)

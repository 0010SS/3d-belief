import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

def affinity_from_distance(distance, scale=None):
    """Convert a K x K distance matrix into a K x K Gaussian similarity matrix.

    Input: `distance`, a (K, K) matrix of pairwise distances between K items
    (e.g. K rendered hypotheses). Need not be pre-symmetrized.
    Returns: S = exp(-D / scale), a (K, K) similarity matrix with the
    diagonal forced to exactly 1.0 regardless of the input diagonal.

    `scale` defaults to the median off-diagonal distance of THIS matrix,
    falling back to 1.0 when that median is <= 0 (all-zero or degenerate
    input) so the division never blows up. Computing scale per-matrix,
    rather than sharing one scale across matrices, is deliberate and
    load-bearing: it makes participation_ratio invariant to a uniform
    rescaling of a given matrix's distances (multiply every entry of D by a
    positive constant and D/scale is unchanged, since scale is itself
    proportional to D). This lets two distance matrices in different units
    or magnitudes (e.g. a tight-cluster set vs. a spread-out noise set) be
    compared on a common footing. Forcing one shared scale across matrices
    instead was probed under review and found to collapse the structure
    gate's separation from ~2.57x down to 1.14-1.43x, i.e. most of that
    apparent gap was an artifact of scale mismatch, not real structure — so
    do not "simplify" this into a single global scale.

    A Gaussian kernel over a true metric (satisfies the triangle inequality)
    is positive semi-definite, which is what keeps participation_ratio's
    eigenvalue-based reading meaningful — see its docstring.
    """
    d = np.asarray(distance, dtype=np.float64)
    k = d.shape[0]
    if scale is None:
        off_diag = d[~np.eye(k, dtype=bool)]
        scale = float(np.median(off_diag)) if off_diag.size > 0 else 0.0
    if scale <= 0.0:
        scale = 1.0
    s = np.exp(-d / scale)
    np.fill_diagonal(s, 1.0)
    return s

def participation_ratio(similarity):
    """Effective number of distinct modes in a K x K similarity matrix.

    Input: `similarity`, a (K, K) matrix (symmetrized internally, so a
    slightly asymmetric input is tolerated). Returns a float in [1, K]:
    1.0 when all K items are identical (rank-1 similarity), approaching K
    when they are mutually dissimilar (similarity ~ identity). Computed as
    (sum of eigenvalues)^2 / sum(eigenvalues^2), the standard participation
    ratio / inverse Simpson index over the eigenspectrum.

    Eigenvalues are clipped to >= 0 before this division. That clip is only
    harmless when `similarity` is genuinely positive semi-definite, which
    holds for a Gaussian affinity built from a true metric distance (see
    `affinity_from_distance`) but does NOT hold in general for perceptual
    distances such as LPIPS, which are not guaranteed to satisfy the
    triangle inequality. Feeding a non-metric distance through
    `affinity_from_distance` can produce a similarity matrix with genuine
    (non-floating-point-noise) negative eigenvalues, which this function
    silently discards. Callers doing that should separately check the
    clipped mass (e.g. compare the sum of negative eigenvalues to the sum
    of positive ones) before trusting the returned ratio.
    """
    s = np.asarray(similarity, dtype=np.float64)
    s = 0.5 * (s + s.T)
    lam = np.clip(np.linalg.eigvalsh(s), 0.0, None)
    denom = float((lam ** 2).sum())
    if denom <= 0.0:
        return float("nan")
    return float((lam.sum() ** 2) / denom)

def cluster_count(similarity, max_clusters=6):
    """Best number of clusters (by silhouette score) in a K x K similarity matrix.

    Input: `similarity`, a (K, K) matrix (symmetrized internally). Converts
    it to a distance via `1 - similarity` and runs agglomerative clustering
    for each candidate cluster count from 2 to `min(max_clusters, K - 1)`,
    picking the count with the best silhouette score. Returns 1 when K < 2
    or the similarity matrix has essentially no spread (all items alike).
    """
    s = np.asarray(similarity, dtype=np.float64)
    k = s.shape[0]
    dist = np.clip(1.0 - 0.5 * (s + s.T), 0.0, None)
    np.fill_diagonal(dist, 0.0)
    if k < 2 or dist.max() < 1e-6:
        return 1
    best_n, best_score = 1, -1.0
    for n in range(2, min(max_clusters, k - 1) + 1):
        labels = AgglomerativeClustering(
            n_clusters=n, metric="precomputed", linkage="average"
        ).fit_predict(dist)
        if len(np.unique(labels)) < 2:
            continue
        score = silhouette_score(dist, labels, metric="precomputed")
        if score > best_score:
            best_n, best_score = n, score
    return best_n

def masked_pixel_std(renders, mask):
    """Mean per-pixel population std across K renders, restricted to a mask.

    Input: `renders`, a (K, H, W, C) stack of K rendered images (K >= 2),
    and `mask`, a (H, W) boolean array selecting which pixels to average
    over. Returns a float: the population standard deviation (ddof=0)
    across the K renders at each masked pixel/channel, averaged over the
    masked region. Returns NaN (not 0.0) when the mask is empty or K < 2,
    since "no diversity measured" is not the same claim as "zero diversity".
    """
    r = np.asarray(renders, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if m.sum() == 0 or r.shape[0] < 2:
        return float("nan")
    return float(r.std(axis=0)[m].mean())

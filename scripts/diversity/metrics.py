import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

def affinity_from_distance(distance, scale=None):
    """K x K distance matrix -> K x K similarity with unit diagonal.

    S = exp(-D / scale), scale defaulting to the median off-diagonal distance
    (0 -> 1.0). A Gaussian affinity is PSD, which keeps participation_ratio's
    eigenvalue interpretation valid; a plain 1 - D/D.max() is not.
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
    s = np.asarray(similarity, dtype=np.float64); s = 0.5 * (s + s.T)
    lam = np.clip(np.linalg.eigvalsh(s), 0.0, None)
    denom = float((lam ** 2).sum())
    if denom <= 0.0: return float("nan")
    return float((lam.sum() ** 2) / denom)

def cluster_count(similarity, max_clusters=6):
    s = np.asarray(similarity, dtype=np.float64); k = s.shape[0]
    dist = np.clip(1.0 - 0.5 * (s + s.T), 0.0, None); np.fill_diagonal(dist, 0.0)
    if k < 2 or dist.max() < 1e-6: return 1
    best_n, best_score = 1, -1.0
    for n in range(2, min(max_clusters, k - 1) + 1):
        labels = AgglomerativeClustering(n_clusters=n, metric="precomputed", linkage="average").fit_predict(dist)
        if len(np.unique(labels)) < 2: continue
        score = silhouette_score(dist, labels, metric="precomputed")
        if score > best_score: best_n, best_score = n, score
    return best_n

def masked_pixel_std(renders, mask):
    r = np.asarray(renders, dtype=np.float64); m = np.asarray(mask, dtype=bool)
    if m.sum() == 0 or r.shape[0] < 2: return float("nan")
    return float(r.std(axis=0)[m].mean())

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from typing import Dict, Sequence, Tuple
from scipy.stats import binomtest, spearmanr

_LOG2 = np.log(2.0)

def occupancy_probability(masks):
    return np.asarray(masks, dtype=np.float64).mean(axis=0)

def _binary_entropy_bits(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    out = np.zeros_like(p)
    mid = (p > 0.0) & (p < 1.0)
    pm = p[mid]
    out[mid] = -(pm * np.log(pm) + (1 - pm) * np.log(1 - pm)) / _LOG2
    return out

def mean_entropy_bits(masks, region, miller_madow=True):
    masks = np.asarray(masks, dtype=bool); region = np.asarray(region, dtype=bool)
    if region.sum() == 0: return float("nan")
    k = masks.shape[0]
    p = occupancy_probability(masks)[region]
    h = _binary_entropy_bits(p)
    if miller_madow:
        contested = (p > 0.0) & (p < 1.0)
        h = h + contested * (1.0 / (2.0 * k * _LOG2))
    return float(h.mean())

def pairwise_iou(masks, region):
    masks = np.asarray(masks, dtype=bool); region = np.asarray(region, dtype=bool)
    flat = masks.reshape(masks.shape[0], -1)[:, region.ravel()]
    inter = (flat.astype(np.float64) @ flat.astype(np.float64).T)
    counts = flat.sum(axis=1).astype(np.float64)
    union = counts[:, None] + counts[None, :] - inter
    out = np.ones_like(union); nz = union > 0
    out[nz] = inter[nz] / union[nz]
    return out

def iou_disagreement(masks, region):
    s = pairwise_iou(masks, region); k = s.shape[0]
    if k < 2: return float("nan")
    off = ~np.eye(k, dtype=bool)
    return float(1.0 - s[off].mean())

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

_MIN_STEPS_FOR_RHO = 4

def calibration_sign_test(per_episode):
    rhos = []
    for coverage, diversity in per_episode:
        cov = np.asarray(coverage, dtype=np.float64); div = np.asarray(diversity, dtype=np.float64)
        ok = np.isfinite(cov) & np.isfinite(div); cov, div = cov[ok], div[ok]
        if cov.size < _MIN_STEPS_FOR_RHO: continue
        if np.ptp(cov) == 0 or np.ptp(div) == 0: continue
        rho = spearmanr(cov, div).statistic
        if np.isfinite(rho): rhos.append(float(rho))
    n = len(rhos); n_neg = int(sum(r < 0 for r in rhos))
    p = binomtest(n_neg, n, 0.5).pvalue if n > 0 else float("nan")
    return {"rhos": rhos, "median_rho": float(np.median(rhos)) if n else float("nan"),
            "n_negative": n_neg, "n_episodes_used": n, "p_value": float(p)}

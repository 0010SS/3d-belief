from typing import NamedTuple, Tuple
import numpy as np

class GridSpec(NamedTuple):
    x_min: float; z_min: float; nx: int; nz: int; resolution: float

def rasterize(points, grid, height_lo=0.15, height_hi=1.8):
    occ = np.zeros((grid.nz, grid.nx), dtype=bool)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0: return occ
    pts = pts[(pts[:, 1] >= height_lo) & (pts[:, 1] <= height_hi)]
    if pts.shape[0] == 0: return occ
    col = np.floor((pts[:, 0] - grid.x_min) / grid.resolution).astype(np.int64)
    row = np.floor((pts[:, 2] - grid.z_min) / grid.resolution).astype(np.int64)
    inside = (col >= 0) & (col < grid.nx) & (row >= 0) & (row < grid.nz)
    occ[row[inside], col[inside]] = True
    return occ

def region_masks(observed_occ):
    occ = np.asarray(observed_occ); unobserved = occ == -1
    return unobserved, ~unobserved

def frustum_observed_mask(poses, fov_deg, grid, max_range_m=3.0):
    xs = grid.x_min + (np.arange(grid.nx) + 0.5) * grid.resolution
    zs = grid.z_min + (np.arange(grid.nz) + 0.5) * grid.resolution
    X, Z = np.meshgrid(xs, zs)
    half_fov = np.deg2rad(fov_deg) / 2.0
    mask = np.zeros((grid.nz, grid.nx), dtype=bool)
    for pose in poses:
        pose = np.asarray(pose, dtype=np.float64)
        cam_pos = pose[:3, 3]
        forward = pose[:3, :3] @ np.array([0.0, 0.0, 1.0])
        fwd_xz = np.array([forward[0], forward[2]])
        fwd_norm = np.linalg.norm(fwd_xz)
        if fwd_norm < 1e-9: continue
        fwd_xz = fwd_xz / fwd_norm
        dx, dz = X - cam_pos[0], Z - cam_pos[2]
        dist = np.hypot(dx, dz)
        safe_dist = np.where(dist < 1e-9, 1.0, dist)
        cos_bearing = np.clip((dx * fwd_xz[0] + dz * fwd_xz[1]) / safe_dist, -1.0, 1.0)
        mask |= (dist <= max_range_m) & (np.arccos(cos_bearing) <= half_fov)
    return mask

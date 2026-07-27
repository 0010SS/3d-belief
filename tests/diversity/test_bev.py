import numpy as np, pytest
from scripts.diversity.bev import GridSpec, rasterize, region_masks, frustum_observed_mask
GRID = GridSpec(x_min=0.0, z_min=0.0, nx=10, nz=10, resolution=1.0)

def test_single_point_marks_its_cell():
    occ = rasterize(np.array([[2.5, 1.0, 3.5]]), GRID)
    assert occ.shape == (10, 10) and occ[3, 2] and occ.sum() == 1

def test_points_below_floor_and_above_ceiling_are_dropped():
    pts = np.array([[2.5, 0.05, 3.5], [2.5, 2.5, 3.5]])
    assert rasterize(pts, GRID, height_lo=0.15, height_hi=1.8).sum() == 0

def test_points_outside_grid_are_dropped_not_clipped():
    pts = np.array([[-5.0, 1.0, 3.5], [50.0, 1.0, 3.5]])
    assert rasterize(pts, GRID).sum() == 0

def test_empty_input_gives_empty_grid():
    occ = rasterize(np.zeros((0, 3)), GRID)
    assert occ.shape == (10, 10) and occ.sum() == 0

def test_two_clouds_on_shared_grid_are_comparable():
    a = rasterize(np.array([[2.5, 1.0, 3.5]]), GRID)
    b = rasterize(np.array([[2.5, 1.0, 3.5]]), GRID)
    np.testing.assert_array_equal(a, b)

def test_region_masks_partition_the_grid():
    occ = np.array([[-1, 0, 1], [-1, -1, 0]], dtype=np.int8)
    unobs, obs = region_masks(occ)
    np.testing.assert_array_equal(unobs, occ == -1)
    np.testing.assert_array_equal(obs, occ != -1)
    assert not np.any(unobs & obs) and np.all(unobs | obs)

def _frustum_grid():
    return GridSpec(x_min=-5.0, z_min=-5.0, nx=100, nz=100, resolution=0.1)

def _frustum_cell(grid, x, z):
    return (int((z - grid.z_min) / grid.resolution),
            int((x - grid.x_min) / grid.resolution))

def test_cell_ahead_within_range_is_observed():
    g = _frustum_grid()
    m = frustum_observed_mask([np.eye(4)], 90.0, g, max_range_m=3.0)
    assert m[_frustum_cell(g, 0.0, 2.0)]

def test_cell_behind_the_camera_is_not_observed():
    g = _frustum_grid()
    m = frustum_observed_mask([np.eye(4)], 90.0, g, max_range_m=3.0)
    assert not m[_frustum_cell(g, 0.0, -2.0)]

def test_cell_beyond_max_range_is_not_observed():
    g = _frustum_grid()
    m = frustum_observed_mask([np.eye(4)], 90.0, g, max_range_m=1.0)
    assert not m[_frustum_cell(g, 0.0, 2.0)]

def test_two_poses_give_the_union_of_their_masks():
    g = _frustum_grid()
    p2 = np.eye(4); p2[:3, 3] = [2.0, 0.0, 0.0]
    a = frustum_observed_mask([np.eye(4)], 90.0, g)
    b = frustum_observed_mask([p2], 90.0, g)
    both = frustum_observed_mask([np.eye(4), p2], 90.0, g)
    np.testing.assert_array_equal(both, a | b)

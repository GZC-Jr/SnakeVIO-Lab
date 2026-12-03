"""Geometry and resource safety checks for the shared terrain representation."""
from pathlib import Path
import zipfile

import numpy as np
import pytest

from snake_vio.simulation.terrain_assets import (
    audit_heightfield_partition, crop_texture, describe_source_route, grid_mesh, jezero_five_tile_partition,
    main_crater_five_tile_partition, safe_extract_usdz, sample_heightfield, source_convex_hull,
    source_aligned_five_tile_partition,
)


def test_heightfield_preserves_saddle_diagonal_and_upward_normals():
    # A bilinear interpolator or the other diagonal gives a different height.
    x = y = np.array([0., 1.])
    heights = np.array([[0., 0.], [0., 1.]])
    query = np.array([[.75, .25], [.25, .75], [.5, .5]])
    z, normal = sample_heightfield(x, y, heights, query)
    np.testing.assert_allclose(z, [.25, .25, .5])
    np.testing.assert_allclose(normal[:2], [[0., -1/np.sqrt(2), 1/np.sqrt(2)],
                                          [-1/np.sqrt(2), 0., 1/np.sqrt(2)]])
    vertices, triangles = grid_mesh(x, y, heights)
    tri = vertices[triangles]
    normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    assert np.all(normals[:, 2] > 0)
    centroid = tri.mean(1)
    np.testing.assert_allclose(sample_heightfield(x, y, heights, centroid[:, :2])[0], centroid[:, 2])


def test_heightfield_rejects_nonfinite_nonuniform_and_outside():
    with pytest.raises(ValueError, match='uniformly'):
        grid_mesh([0., 1., 3.], [0., 1.], np.zeros((2, 3)))
    with pytest.raises(ValueError, match='boundary'):
        sample_heightfield([0., 1.], [0., 1.], np.zeros((2, 2)), [[1.1, .5]])
    with pytest.raises(ValueError, match='Invalid'):
        grid_mesh([0., 1.], [0., 1.], [[0., np.nan], [0., 0.]])


@pytest.mark.parametrize('member', ['../outside.usda', '/absolute.usda', 'folder\\escape.usda'])
def test_package_path_validation_precedes_any_extraction(tmp_path, member):
    package = tmp_path/'unsafe.usdz'
    with zipfile.ZipFile(package, 'w') as archive:
        archive.writestr('valid.usda', '#usda 1.0')
        archive.writestr(member, 'bad')
    destination = tmp_path/'unpack'
    with pytest.raises(ValueError, match='Unsafe'):
        safe_extract_usdz(package, destination)
    assert not destination.exists()


def test_package_symlink_and_size_are_rejected(tmp_path):
    package = tmp_path/'unsafe.usdz'
    with zipfile.ZipFile(package, 'w') as archive:
        item = zipfile.ZipInfo('link')
        item.external_attr = 0o120777 << 16
        archive.writestr(item, '../outside')
    with pytest.raises(ValueError, match='Unsafe'):
        safe_extract_usdz(package, tmp_path/'unpack')
    with pytest.raises(ValueError, match='budget'):
        safe_extract_usdz(package, tmp_path/'unpack', max_bytes=1)


def test_texture_crop_preserves_original_pixels_and_normalized_uv(tmp_path):
    from PIL import Image
    pixels = np.arange(12*16*3, dtype=np.uint8).reshape(12, 16, 3)
    source, output = tmp_path/'source.png', tmp_path/'crop.png'
    Image.fromarray(pixels).save(source)
    uv = np.array([[.3, .3], [.7, .7], [.35, .65]])
    remapped, record = crop_texture(source, output, uv, padding_pixels=1)
    left, top, right, bottom = record['crop_box_left_top_right_bottom_px']
    np.testing.assert_array_equal(np.array(Image.open(output)), pixels[top:bottom, left:right])
    # Compare continuous source pixel locations, including the vertical flip.
    before = np.column_stack((uv[:, 0]*16, (1-uv[:, 1])*12))
    after = np.column_stack((remapped[:, 0]*(right-left)+left,
                             (1-remapped[:, 1])*(bottom-top)+top))
    np.testing.assert_allclose(after, before, atol=1e-6)


def test_partition_float32_audit_preserves_nonplanar_source_without_mutation():
    x = y = (np.arange(201)-100)*.244140625
    xx, yy = np.meshgrid(x, y)
    heights = -.07*xx+.01*yy+.004*np.sin(2*xx)+.002*np.cos(yy)
    heights.setflags(write=False)
    before = heights.copy()
    result = audit_heightfield_partition(x, y, heights, jezero_five_tile_partition())
    np.testing.assert_array_equal(heights, before)
    assert result['source_cells_covered_exactly_once']
    assert result['source_top_triangles'] == 80000
    assert result['native_height_samples'] == 40837
    assert result['query_count'] == 90000
    assert result['max_height_error_m'] <= 1e-6
    assert result['max_normal_error_deg'] <= .001


def test_partition_audit_rejects_loss_of_relief_to_float32_quantization():
    x = y = (np.arange(201)-100)*.244140625
    xx, yy = np.meshgrid(x, y)
    heights = 1e6-.07*xx+.01*yy+.004*np.sin(2*xx)
    with pytest.raises(ValueError, match='surface-equivalence budget'):
        audit_heightfield_partition(x, y, heights, jezero_five_tile_partition())


def test_main_partition_keeps_original_central_source_cells_and_complete_fov_crop():
    from snake_vio.datasets.terrain_archive import heightfield_partition_tiles
    x = (np.arange(37)-18)*1.7578125+.5
    y = (np.arange(37)-18)*1.7578125
    xx, yy = np.meshgrid(x, y)
    heights = .02*xx-.1*yy+.001*np.sin(xx)
    p = main_crater_five_tile_partition()
    c = {'type': 'heightfield', 'geometry': 'collision.npz',
         'representation': 'source_aligned_partitioned_heightfield',
         'required_capabilities': ['source_aligned_heightfield_partition_v1'], 'partition': p}
    tiles = heightfield_partition_tiles(c, x, y, heights)
    assert sum((len(t['x_m'])-1)*(len(t['y_m'])-1) for t in tiles) == 1296
    np.testing.assert_array_equal(tiles[0]['x_m'], [-1.2578125, .5, 2.2578125, 4.015625])
    assert tiles[0]['y_m'][[0,-1]].tolist() == [-1.7578125, 1.7578125]
    assert min(-.4-tiles[0]['x_m'][0], tiles[0]['x_m'][-1]-1.82,
               -.06-tiles[0]['y_m'][0], tiles[0]['y_m'][-1]-.06) == .8578125
    assert x[-1]-1.7-np.sqrt(20**2+16**2+12**2)-np.linalg.norm([.09,.025,.025]) > 2.


def test_source_hull_preserves_all_extreme_points_and_measures_concavity_separately():
    pytest.importorskip('scipy.spatial', reason='Source hull conversion uses retained SDK SciPy')
    vertices = np.array([[a,b,c] for a in [-1.,1.] for b in [-1.,1.] for c in [-1.,1.]]+[[0.,0.,0.]])
    faces = np.array([[0,1,2],[1,2,8]],dtype=np.int32)
    matrix = np.eye(4); matrix[:3,:3] = [[0.,2.,0.],[-2.,0.,0.],[0.,0.,2.]]
    matrix[3,:3] = [21.,-3.,5.]
    origin = np.array([-.5,0.,.6323765733506944])
    hull, triangles, source_ids, translation, audit = source_convex_hull(vertices,faces,matrix,origin)
    assert len(hull)==8 and 8 not in source_ids
    np.testing.assert_array_equal(hull, vertices[source_ids]@matrix[:3,:3])
    np.testing.assert_allclose(hull+translation, (vertices@matrix[:3,:3]+matrix[3,:3]-origin)[source_ids],atol=1e-14)
    points=hull[triangles]; normal=np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0])
    assert np.all(np.einsum('ij,ij->i',normal,points.mean(1)-hull.mean(0))>0)
    assert audit['source_visual_hull_sampled_depth_max_m']>1.
    assert audit['max_source_hull_support_error_bound_m']<1e-5
    assert not audit['vertex_limit_or_simplification_applied']


def test_source_hull_does_not_apply_default_sixty_four_vertex_limit():
    pytest.importorskip('scipy.spatial', reason='Source hull conversion uses retained SDK SciPy')
    # Distinct points on a sphere are all extreme; losing any point changes support.
    z = np.linspace(-.99,.99,100); a=np.arange(100)*np.pi*(3-np.sqrt(5))
    vertices=np.column_stack((np.sqrt(1-z*z)*np.cos(a),np.sqrt(1-z*z)*np.sin(a),z))
    _,_,ids,_,audit=source_convex_hull(vertices,np.array([[0,1,2]]),np.eye(4),np.zeros(3))
    assert len(ids)==100 and audit['hull_vertices']==100


def test_source_hull_rejects_world_precision_loss_and_reflections():
    pytest.importorskip('scipy.spatial', reason='Source hull conversion uses retained SDK SciPy')
    vertices=np.array([[a,b,c] for a in [-.01,.01] for b in [-.01,.01] for c in [-.01,.01]])
    faces=np.array([[0,1,2]])
    matrix=np.eye(4);matrix[3,0]=1e6
    with pytest.raises(ValueError,match='representation error budget'):
        source_convex_hull(vertices,faces,matrix,np.zeros(3))
    matrix=np.eye(4);matrix[0,0]=-1
    with pytest.raises(ValueError,match='Invalid source'):
        source_convex_hull(vertices,faces,matrix,np.zeros(3))


def test_arbitrary_source_partition_expands_support_and_covers_rectangular_grid():
    from snake_vio.datasets.terrain_archive import heightfield_partition_tiles
    x, y = np.arange(-10., 11.), np.arange(-12., 13.)
    p = source_aligned_five_tile_partition(x, y, [[-2.2, -1.4], [3.1, 4.2]])
    collision = {'type': 'heightfield', 'geometry': 'collision.npz',
                 'representation': 'source_aligned_partitioned_heightfield',
                 'required_capabilities': ['source_aligned_heightfield_partition_v1'], 'partition': p}
    tiles = heightfield_partition_tiles(collision, x, y, np.zeros((len(y), len(x))))
    assert tiles[0]['x_m'][[0, -1]].tolist() == [-3., 4.]
    assert tiles[0]['y_m'][[0, -1]].tolist() == [-2., 5.]
    assert sum((len(t['x_m'])-1)*(len(t['y_m'])-1) for t in tiles) == 480
    with pytest.raises(ValueError, match='surrounding'):
        source_aligned_five_tile_partition(x, y, [[-10., -2.], [1., 2.]])


def _route_definition(kind, waypoints, heading, **extra):
    return {'schema': 'marslab_source_route_v1', 'kind': kind,
            'reference_heading_rad': heading, 'waypoints_xy_m': waypoints,
            'complexity_policy': 'descriptive_only_user_scope_20261203', **extra}


def test_route_negative_x_uses_distance_slope_and_rotated_spawn_footprint():
    x = y = np.arange(-3., 4.)
    xx, yy = np.meshgrid(x, y)
    heights = .1*xx
    route = describe_source_route(x, y, heights, [42., 9., 7.],
        _route_definition('crater_entry', [[0., 0.], [-1., 0.]], np.pi))
    assert route['route_end_minus_start_height_m'] == pytest.approx(-.1)
    np.testing.assert_allclose(route['route_slope_deg_min_max'], [-np.rad2deg(np.arctan(.1))]*2)
    # With a 180 degree yaw, the tail extends towards world +X, uphill.
    assert route['footprint_surface_max_m'] == pytest.approx(.04)
    assert route['suggested_base_spawn_z_m'] == pytest.approx(.092)
    np.testing.assert_allclose(route['source_surface_at_spawn_m'], [42., 9., 7.])
    assert not route['minimum_complexity']['required']
    assert route['landform']['entry_direction_downhill_verified']


def test_route_polyline_respects_heading_and_does_not_require_artificial_relief():
    x = y = np.arange(-3., 4.)
    spec = _route_definition('rock_bypass', [[0., 0.], [0., .2], [-.3, .6], [-.3, 1.]],
                             np.pi/2, target_obstacle_id='rock_12')
    route = describe_source_route(x, y, np.zeros((7, 7)), [0., 0., 0.], spec)
    assert route['planned_path_length_m'] == pytest.approx(1.1)
    assert route['route_detrended_peak_to_valley_m'] == 0.
    assert route['start_xy_m'] == [0., 0.] and route['end_xy_m'] == [-.3, 1.]
    assert route['route_to_boundary_min_m'] == 2.
    np.testing.assert_allclose(route['footprint_bounds_world_xy_m'], [[-.06, -.4], [.06, .12]])
    with pytest.raises(ValueError, match='heading'):
        describe_source_route(x, y, np.zeros((7, 7)), [0., 0., 0.], {**spec, 'reference_heading_rad': 0.})


def test_route_summit_requires_real_local_maximum_not_only_a_label():
    x = y = np.arange(-3., 4.)
    xx, yy = np.meshgrid(x, y)
    spec = _route_definition('summit_straight', [[-.2, 0.], [.8, 0.]], 0.,
                             landform={'summit_xy_m': [0., 0.]})
    route = describe_source_route(x, y, -.1*(xx**2+yy**2), [0., 0., 2.], spec)
    assert route['landform']['local_maximum_8_neighbors_verified']
    assert route['landform']['minimum_neighbor_drop_m'] == .1
    with pytest.raises(ValueError, match='local maximum'):
        describe_source_route(x, y, .1*xx, [0., 0., 2.], spec)


def test_route_rejects_false_downhill_duplicate_points_and_outside_footprint():
    x = y = np.arange(-3., 4.)
    xx, yy = np.meshgrid(x, y)
    with pytest.raises(ValueError, match='descending'):
        describe_source_route(x, y, .1*xx, [0., 0., 0.],
            _route_definition('crater_entry', [[0., 0.], [1., 0.]], 0.))
    with pytest.raises(ValueError, match='zero-length'):
        describe_source_route(x, y, .1*xx, [0., 0., 0.],
            _route_definition('crater_entry', [[0., 0.], [0., 0.]], 0.))
    with pytest.raises(ValueError, match='boundary'):
        describe_source_route(x, y, -.1*xx, [0., 0., 0.],
            _route_definition('crater_entry', [[-2.9, 0.], [0., 0.]], 0.))

"""Geometry checks that guard the native terrain/depth interface."""
import numpy as np
import pytest

from snake_vio.sensors.terrain_projection import ray_triangle_intersection, terrain_projection_check
from snake_vio.simulation.terrain_scene import heightfield_arrays


def test_ray_distance_retains_optical_depth_without_normalizing_direction():
    vertices = np.array([[-4., -4., 0.], [4., -4., 0.], [0., 4., 0.]])
    hit = ray_triangle_intersection([0., 0., 2.], [1., 0., -1.], vertices, [[0, 1, 2]])
    assert hit[0] == pytest.approx(2.)
    assert sum(hit[2]) == pytest.approx(1.)
    assert ray_triangle_intersection([0., 0., 2.], [0., 0., 1.], vertices, [[0, 1, 2]]) is None


@pytest.mark.parametrize('depth_error,passed', [(0., True), (.002, False)])
def test_archived_triangle_depth_detects_geometry_mismatch(tmp_path, depth_error, passed):
    vertices = np.array([[-4., -4., 0.], [4., -4., 0.], [4., 4., 0.], [-4., 4., 0.]])
    np.savez(tmp_path/'mesh.npz', vertices_m=vertices, triangles=[[0, 1, 2], [0, 2, 3]])
    manifest = {'visual_meshes': [{'id': 'terrain', 'geometry': 'mesh.npz'}]}
    pose = np.diag([1., -1., -1., 1.])
    pose[2, 3] = 1.
    report = terrain_projection_check(manifest, tmp_path, np.full((24, 32), 1.+depth_error),
        [[16., 0., 16.], [0., 16., 12.], [0., 0., 1.]], pose,
        camera='cam0', archive_manifest_sha256='a'*64)
    assert report['passed'] is passed
    assert report['tested_rays'] >= 100
    assert report['max_depth_error_m'] == pytest.approx(depth_error)


def test_heightfield_grid_rejects_nonuniform_or_reversed_axes(tmp_path):
    path = tmp_path/'grid.npz'
    heights = np.arange(9).reshape(3, 3)*.001
    for x in ([0., 1., 3.], [2., 1., 0.]):
        np.savez(path, x_m=x, y_m=[0., 1., 2.], heights_m=heights)
        with pytest.raises(ValueError, match='regular and increasing'):
            heightfield_arrays(path)
    np.savez(path, x_m=[-1., 0., 1.], y_m=[2., 3., 4.], heights_m=heights)
    assert np.array_equal(heightfield_arrays(path)[2], heights)


def test_native_shared_rock_texture_is_bound_by_shape_identity(tmp_path):
    from snake_vio.simulation.terrain_scene import _native_visual_source
    manifest = {'visual_meshes': [
        {'id': 'rock_a', 'prim_path': '/Terrain/Rocks/a', 'texture': 'shared.png'},
        {'id': 'rock_b', 'prim_path': '/Terrain/Rocks/b', 'texture': 'shared.png'}]}
    assert _native_visual_source(manifest, tmp_path, '/World/Terrain/Rocks/b',
                                 tmp_path/'shared.png')['id'] == 'rock_b'
    for label, texture in [('/World/Terrain/Rocks/c', 'shared.png'),
                           ('/World/Terrain/Rocks/a', 'unrecorded.png')]:
        with pytest.raises(ValueError, match='cannot be matched'):
            _native_visual_source(manifest, tmp_path, label, tmp_path/texture)


def test_obstacle_audit_reads_actual_support_and_manifold_buffers(tmp_path):
    """The real installed Warp CPU solver is exercised without a GPU claim."""
    from types import SimpleNamespace
    wp = pytest.importorskip('warp')
    newton = pytest.importorskip('newton')
    from newton.solvers import SolverMuJoCo
    from scipy.spatial import ConvexHull
    from snake_vio.simulation.terrain_scene import _audit_mjwarp_obstacles
    wp.init()
    vertices = np.array([[-.2, -.12, -.08], [.21, -.1, -.04],
                         [.01, .15, -.09], [.04, .03, .2]])
    hull = ConvexHull(vertices)
    triangles = hull.simplices.copy()
    faces = vertices[triangles]
    inward = np.einsum('ij,ij->i', np.cross(faces[:, 1]-faces[:, 0], faces[:, 2]-faces[:, 0]),
                       hull.equations[:, :3]) < 0
    triangles[inward] = triangles[inward][:, [0, 2, 1]]
    np.savez(tmp_path/'rock.npz', vertices_m=vertices, triangles=triangles)
    obstacle = {'id': 'rock_a', 'visual_id': 'rock_a', 'label': '/World/Terrain/Obstacles/rock_a',
        'geometry': 'rock.npz', 'translation_world_m': [12., -8., 1.25],
        'source': {'sha256': 'a'*64}, 'error_budget': {'max_runtime_world_vertex_error_m': 1e-5}}
    builder = newton.ModelBuilder()
    SolverMuJoCo.register_custom_attributes(builder)
    builder.add_shape_convex_hull(body=-1,
        mesh=newton.Mesh(vertices, triangles.ravel(), maxhullvert=len(vertices), compute_inertia=False),
        xform=wp.transform(obstacle['translation_world_m'], wp.quat_identity()),
        cfg=newton.ModelBuilder.ShapeConfig(mu=.8, restitution=0., is_visible=False), label=obstacle['label'])
    body = builder.add_body(xform=wp.transform((0., 0., 10.), wp.quat_identity()), label='probe')
    builder.add_shape_sphere(body=body, radius=.01)
    native = builder.finalize(device='cpu')
    solver = SolverMuJoCo(native, use_mujoco_cpu=False, use_mujoco_contacts=True,
                         disable_sensors=False, nconmax=16, njmax=16)
    manager = SimpleNamespace(backend=SimpleNamespace(model=native), _solver=solver)
    info = {'root': tmp_path, 'output': tmp_path, 'friction': .8,
            'stats': {'archive_manifest_sha256': 'b'*64}}
    result = _audit_mjwarp_obstacles(info, manager, [obstacle], phase='initial', physics_step=0)
    assert result['passed'], result
    assert result['fields'][0]['runtime_max_source_hull_vertex_error_m'] < 1e-5
    with np.load(tmp_path/result['arrays_file'], allow_pickle=False) as arrays:
        for name in ('mesh_vert', 'mesh_graph', 'mesh_polyvert', 'mesh_polymap'):
            assert np.array_equal(arrays['runtime_'+name], getattr(solver.mjw_model, name).numpy())
        assert 'runtime_mesh_facenum' not in arrays
        assert result['buffer_metadata']['runtime_mesh_graph']['device'] == 'cpu'
    graph = solver.mjw_model.mesh_graph.numpy().copy()
    changed = graph.copy()
    changed[0] += 1
    solver.mjw_model.mesh_graph.assign(changed)
    result = _audit_mjwarp_obstacles(info, manager, [obstacle], phase='initial', physics_step=0)
    assert not result['passed'] and 'mesh_graph' in result['cpu_comparison_mismatched_tables']
    solver.mjw_model.mesh_graph.assign(graph)
    points = solver.mjw_model.mesh_vert.numpy().copy()
    points[0, 0] += .002
    solver.mjw_model.mesh_vert.assign(points)
    result = _audit_mjwarp_obstacles(info, manager, [obstacle], phase='initial', physics_step=0)
    assert not result['passed']
    assert result['fields'][0]['runtime_max_source_hull_vertex_error_m'] > 1e-5


@pytest.mark.parametrize('contact_provider', ['mujoco', 'newton'])
def test_partition_audit_reads_actual_installed_solver_fields_and_rejects_tamper(tmp_path, contact_provider):
    """Exercise real CPU solver buffers; this is not a native GPU motion test."""
    from types import SimpleNamespace
    import json
    wp = pytest.importorskip('warp')
    newton = pytest.importorskip('newton')
    from newton.solvers import SolverMuJoCo
    from snake_vio.datasets.terrain_archive import heightfield_partition_tiles
    from snake_vio.simulation.terrain_assets import jezero_five_tile_partition
    from snake_vio.simulation.terrain_scene import audit_terrain_physics

    x = y = np.linspace(-24.4140625, 24.4140625, 201)
    xx, yy = np.meshgrid(x, y)
    heights = .01*xx + .015*np.sin(.1*yy)
    np.savez(tmp_path/'collision.npz', x_m=x, y_m=y, heights_m=heights)
    collision = {'type': 'heightfield', 'geometry': 'collision.npz',
        'required_capabilities': ['source_aligned_heightfield_partition_v1'],
        'representation': 'source_aligned_partitioned_heightfield',
        'partition': jezero_five_tile_partition()}
    tiles = heightfield_partition_tiles(collision, x, y, heights)
    wp.init()
    builder = newton.ModelBuilder()
    SolverMuJoCo.register_custom_attributes(builder)
    for tile in tiles:
        tx, ty, z = (tile[key] for key in ('x_m', 'y_m', 'heights_m'))
        field = newton.Heightfield(data=z, nrow=len(ty), ncol=len(tx),
            hx=float((tx[-1]-tx[0])/2), hy=float((ty[-1]-ty[0])/2),
            min_z=0., max_z=float(z.max()-z.min()))
        builder.add_shape_heightfield(heightfield=field,
            cfg=newton.ModelBuilder.ShapeConfig(mu=.8, restitution=0., is_visible=False),
            xform=wp.transform((float((tx[0]+tx[-1])/2), float((ty[0]+ty[-1])/2), float(z.min())),
                               wp.quat_identity()), label=tile['label'])
    body = builder.add_body(xform=wp.transform((0., 0., 10.), wp.quat_identity()), label='probe')
    builder.add_shape_sphere(body=body, radius=.01)
    native = builder.finalize(device='cpu')
    internal = contact_provider == 'mujoco'
    solver = SolverMuJoCo(native, use_mujoco_cpu=internal, use_mujoco_contacts=internal, nconmax=16, njmax=16)
    info = {'manifest': {'collision': collision}, 'root': tmp_path, 'output': tmp_path,
            'stats': {'archive_manifest_sha256': 'a'*64}, 'friction': .8}
    scene = SimpleNamespace(_snake_terrain_info=info)
    manager = SimpleNamespace(backend=SimpleNamespace(model=native), _solver=solver)
    if not internal:
        pipeline = newton.CollisionPipeline(native, broad_phase='explicit', deterministic=False)
        pipeline.collide(native.state(), pipeline.contacts())
        manager._collision_pipeline = pipeline
    record = audit_terrain_physics(scene, manager)
    assert record['passed'] and record['schema'] == ('native_terrain_physics_v3' if internal else 'native_terrain_physics_v4')
    assert len(record['static_collision_geometries']) == len(record['fields']) == 5
    mosaic = np.full(heights.shape, np.nan)
    for field, tile in zip(record['fields'], tiles):
        with np.load(tmp_path/field['compiled_arrays_file'], allow_pickle=False) as data:
            r0, r1 = tile['rows']
            c0, c1 = tile['cols']
            view = mosaic[r0:r1+1, c0:c1+1]
            missing = np.isnan(view)
            view[missing] = data['heights_m'][missing]
    with np.load(tmp_path/'terrain_compiled_heightfield_initial.npz', allow_pickle=False) as data:
        assert np.array_equal(data['heights_m'], mosaic)
    assert np.max(np.abs(mosaic-heights)) < 1e-6
    if not internal:
        active = record['newton_collision']
        assert active['world_kinematics_initialized']
        assert active['pipeline_class'] == 'newton._src.sim.collide.CollisionPipeline'
        with np.load(tmp_path/record['active_surface_arrays_file'], allow_pickle=False) as data:
            assert np.max(np.abs(data['heights_m']-heights)) < 1e-6
        elevations = native.heightfield_elevations.numpy()
        changed = elevations.copy()
        changed[7] += .01
        native.heightfield_elevations.assign(changed)
        with pytest.raises(ValueError, match='Active terrain collision geometry differs'):
            audit_terrain_physics(scene, manager)
        failed = json.loads((tmp_path/'terrain_physics_initial.json').read_text())
        assert not failed['newton_collision']['passed']
        native.heightfield_elevations.assign(elevations)
    actual = solver.mjw_model.hfield_data.numpy()
    actual.reshape(-1)[0] += .01
    solver.mjw_model.hfield_data.assign(actual)
    with pytest.raises(ValueError, match='Active terrain collision geometry differs'):
        audit_terrain_physics(scene, manager)
    failed = json.loads((tmp_path/'terrain_physics_initial.json').read_text())
    assert failed['passed'] is False

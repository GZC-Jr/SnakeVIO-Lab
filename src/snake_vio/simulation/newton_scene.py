"""Isaac Lab 3.0 InteractiveScene construction, independent of the 4.5 runtime."""
from pathlib import Path
import shutil
import numpy as np
from scipy.spatial.transform import Rotation
from snake_vio.common.io import CODE, load_yaml, write_json
from snake_vio.simulation.model_audit import audit_urdf, audit_usd, compare_models, sha256


def build_scene(config, output):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Sdf, Gf
    import isaaclab.sim as sim_utils
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sensors import CameraCfg, ImuCfg
    from isaaclab_newton.renderers import NewtonWarpRendererCfg

    robot, sensors, room = (config[key] for key in ('robot', 'sensors', 'scene'))
    source = CODE / robot['asset']
    urdf_audit = audit_urdf(CODE / 'assets/robots/snake_robot')
    usd_audit = audit_usd(source)
    usd_audit['runtime_dof_order'] = 'Static audit; actual Newton mapping is saved separately'
    controller_file = CODE / 'assets/robots/snake_robot/config/joint_names_snake_robot.yaml'
    controller_names = load_yaml(controller_file)['controller_joint_names']
    audit = {'urdf': urdf_audit, 'usd': usd_audit,
             'comparison': compare_models(urdf_audit, usd_audit, controller_names),
             'handover_control_policy': 'Audited as background only; actual Newton DOF names drive the robot'}
    write_json(output / 'model_audit.json', audit)
    if set(usd_audit['unresolved']) - {'OmniPBR.mdl'} or usd_audit['external_assets']:
        raise ValueError('Unexpected unresolved/external model resources')
    models = output / 'model'
    models.mkdir()
    shutil.copyfile(source, models / 'source_robot.usd')
    shutil.copyfile(CODE / robot['source_urdf'], models / 'source_robot.urdf')
    shutil.copyfile(controller_file, models / 'controller_joint_names.yaml')
    # Mesh dependencies are archived as well; the simulation USD itself embeds its geometry.
    for entry in urdf_audit['meshes'].values():
        relative = Path(entry['relative_path'])
        target = models / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(CODE / 'assets/robots/snake_robot' / relative, target)
    stage = Usd.Stage.Open(str(source))
    material_changes = []
    # The supplied USD references Kit's OmniPBR.mdl. Warp uses UsdPreviewSurface;
    # preserve its authored diffuse colors in the derived copy without that runtime dependency.
    for prim in list(stage.Traverse()):
        if prim.IsA(UsdShade.Shader) and prim.GetAttribute('info:mdl:sourceAsset').Get():
            color = prim.GetAttribute('inputs:diffuse_color_constant').Get()
            path, parent = str(prim.GetPath()), prim.GetParent()
            stage.RemovePrim(path)
            shader = UsdShade.Shader.Define(stage, path)
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(color)
            shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.8)
            material = UsdShade.Material(parent)
            for name in ('outputs:mdl:surface','outputs:mdl:volume','outputs:mdl:displacement'):
                parent.RemoveProperty(name)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
            material_changes.append({'shader':path,'source':'OmniPBR.mdl','replacement':'UsdPreviewSurface','diffuse_color':list(color)})
            continue
        if prim.GetRelationship('material:binding'):
            UsdShade.MaterialBindingAPI.Apply(prim)
    default_path = str(stage.GetDefaultPrim().GetPath())
    for name, value in robot['mass_override'].items():
        api = UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(default_path + '/' + name))
        api.CreateMassAttr(value['mass_kg'])
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(*value['diagonal_inertia_kg_m2']))
    derived = models / 'robot_newton.usda'
    stage.Flatten().Export(str(derived))
    derived_audit = audit_usd(derived)
    if derived_audit['unresolved'] or derived_audit['external_assets']:
        raise ValueError('Derived Newton model is not self-contained')
    write_json(models / 'derivation.json', {'source_sha256':usd_audit['usd_sha256'],
        'derived_sha256':sha256(derived),'synthetic':True,'material_changes':material_changes,
        'mass_overrides':robot['mass_override'],'fixed_root':'UsdFileCfg.fix_root_link=True at registered spawn',
        'derived_unresolved':derived_audit['unresolved']})

    cfg = InteractiveSceneCfg(num_envs=1, env_spacing=5.)
    drive = robot['drive']
    cfg.snake = ArticulationCfg(
        prim_path='{ENV_REGEX_NS}/Snake',
        spawn=sim_utils.UsdFileCfg(usd_path=str(derived), fix_root_link=True),
        init_state=ArticulationCfg.InitialStateCfg(pos=tuple(robot['world_translation_m'])),
        actuators={'hold': ImplicitActuatorCfg(joint_names_expr=['.*'], stiffness=drive['stiffness'],
                    damping=drive['damping'], effort_limit_sim=drive['max_force_nm'])})

    def box(path, pos, size, color, collision=False):
        return AssetBaseCfg(prim_path=path, spawn=sim_utils.CuboidCfg(
            size=tuple(size), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(color)),
            collision_props=sim_utils.UsdPhysicsCollisionCfg() if collision else None),
            init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(pos)))

    cfg.floor = box('/World/Room/Floor', (0, 0, -.025), room['floor_size_m'], (.3, .3, .3), True)
    tile = room['checker_tile_m']
    ny, nz = (round(room[key] / tile) for key in ('checker_y_extent_m', 'checker_z_extent_m'))
    for iy in range(ny):
        for iz in range(nz):
            setattr(cfg, f'tile_{iy}_{iz}', box(f'/World/Room/Tile_{iy}_{iz}',
                (room['wall_x_m'], (iy-ny/2+.5)*tile, (iz+.5)*tile), (.02, tile, tile),
                (.8, .75, .6) if (iy+iz) % 2 else (.035, .05, .065)))
    for index, obj in enumerate(room['cubes']):
        setattr(cfg, f'object_{index}', box(f'/World/Room/Object_{index}', obj['position'], obj['scale'], obj['color']))
    rotation = tuple(Rotation.from_matrix(sensors['R_head_optical']).as_quat())
    for eye in range(2):
        setattr(cfg, f'cam{eye}', CameraCfg(
            prim_path=f'{{ENV_REGEX_NS}}/Snake/{robot["head_relative"]}/cam{eye}',
            width=sensors['resolution'][0], height=sensors['resolution'][1],
            # Scene updates mark sensors dirty lazily; data is fetched only at integer camera steps.
            # force_recompute does not override a nonzero period's outdated mask in this release.
            data_types=['rgb', 'distance_to_image_plane'], update_period=0.,
            update_latest_camera_pose=True,
            spawn=sim_utils.PinholeCameraCfg(focal_length=sensors['focal_length_mm'],
                horizontal_aperture=sensors['horizontal_aperture_mm'], vertical_aperture=sensors['vertical_aperture_mm'],
                clipping_range=tuple(sensors['clipping_range_m'])),
            offset=CameraCfg.OffsetCfg(pos=tuple(sensors[f'cam{eye}_translation_head_m']), rot=rotation, convention='ros'),
            renderer_cfg=NewtonWarpRendererCfg()))
    cfg.imu0 = ImuCfg(prim_path='{ENV_REGEX_NS}/Snake/' + robot['head_relative'],
        offset=ImuCfg.OffsetCfg(pos=tuple(sensors['imu_translation_head_m']),
                               rot=tuple(sensors['imu_quaternion_head_xyzw'])))
    scene = InteractiveScene(cfg)
    return scene, audit


def actual_model(scene, manager, config):
    """Record the imported model and public SDK order; never infer it from URDF counts."""
    robot = scene['snake']
    model = manager.backend.model
    names = list(robot.joint_names)
    if set(names) != set(config['robot']['expected_usd_revolute_names']):
        raise ValueError(f'Unexpected actual Newton DOFs: {names}')
    if not robot.is_fixed_base:
        raise ValueError('S01 requires the actual Newton root to be fixed')
    paths = [config['robot']['prim_path'] + '/' + name for name in robot.body_names]
    if not set(paths).issubset(set(model.body_label)):
        raise ValueError('Articulation body order does not map to Newton body labels')
    inertia = model.body_inertia.numpy()
    masses = model.body_mass.numpy()
    if not np.isfinite(inertia).all() or not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError('Nonfinite/nonpositive imported mass or inertia')
    if np.any(np.linalg.eigvalsh(inertia) <= 0):
        raise ValueError('Imported body inertia is not positive definite')
    return {'dof_names': names, 'body_paths': paths, 'backend_joint_names': list(robot.backend_joint_names),
            'backend_body_names': list(robot.backend_body_names), 'native_body_labels': list(model.body_label),
            'native_joint_labels': list(model.joint_label), 'joint_types': model.joint_type.numpy().tolist(),
            'joint_parent_body_indices': model.joint_parent.numpy().tolist(),
            'joint_child_body_indices': model.joint_child.numpy().tolist(),
            'joint_axis': model.joint_axis.numpy().tolist(),
            'joint_dof_start': model.joint_qd_start.numpy().tolist(),
            'body_indices': [model.body_label.index(path) for path in paths],
            'body_mass_kg': masses.tolist(), 'body_inertia_kg_m2': inertia.tolist(),
            'body_com_m': model.body_com.numpy().tolist(),
            'shape_count': model.shape_count, 'shape_labels': list(model.shape_label),
            'shape_flags': model.shape_flags.numpy().tolist(),
            'collision_filter_pair_count': len(model.shape_collision_filter_pairs),
            'collision_filter_pairs': [list(pair) for pair in sorted(model.shape_collision_filter_pairs)],
            'fixed_base': bool(robot.is_fixed_base), 'fixed_joint_merge': 'No authored links lost; see body list comparison',
            'actual_controller_kp': robot.data.joint_stiffness.torch.cpu().numpy().tolist(),
            'actual_controller_kd': robot.data.joint_damping.torch.cpu().numpy().tolist(),
            'actual_effort_limits_nm': robot.data.joint_effort_limits.torch.cpu().numpy().tolist(),
            'inertial_source': 'Authored masses; importer-derived inertia where source USD inertia is zero; finalized arrays archived; not hardware identification',
            'actual_dof_limits_rad': robot.data.joint_pos_limits.torch.cpu().numpy()[0].tolist()}

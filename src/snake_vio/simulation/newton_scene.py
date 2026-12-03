"""Isaac Lab 3.0 InteractiveScene construction, independent of the 4.5 runtime."""
from pathlib import Path
import shutil
import numpy as np
from scipy.spatial.transform import Rotation
from snake_vio.common.io import CODE, load_yaml, write_json
from snake_vio.simulation.model_audit import audit_urdf, audit_usd, sha256
from snake_vio.simulation.usd_gait_adapter import (
    apply_gait_model_contact, compare_model_sources, gait_model_contact_readback,
)


def robot_initial_pose(robot):
    """Return the declared one-time world pose in this SDK's XYZW convention."""
    position = np.asarray(robot['world_translation_m'], dtype=float)
    quaternion = np.asarray(robot.get('world_quaternion_xyzw', [0., 0., 0., 1.]), dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError('Robot initial world translation must contain three finite values')
    if (quaternion.shape != (4,) or not np.isfinite(quaternion).all()
            or not np.isclose(np.linalg.norm(quaternion), 1., atol=1e-7, rtol=0.)):
        raise ValueError('Robot initial world quaternion must be a unit XYZW quaternion')
    return {'pos': tuple(position), 'rot': tuple(quaternion)}


def room_boxes(room):
    """Resolve native/replay room geometry and diffuse colors from one config.

    Missing color overrides preserve the historical renderer exactly. Changing
    wall contrast never removes tiles or changes their collision policy.
    """
    def color(value):
        array = np.asarray(value, dtype=float)
        if array.shape != (3,) or not np.isfinite(array).all() or np.any((array < 0) | (array > 1)):
            raise ValueError('Room diffuse color must contain three finite values in [0,1]')
        return array.tolist()

    checker = room.get('checker_colors', [[.035, .05, .065], [.8, .75, .6]])
    if len(checker) != 2:
        raise ValueError('Room checker_colors must contain even and odd tile colors')
    checker = [color(value) for value in checker]
    result = [{'name': 'floor', 'prim_path': '/World/Room/Floor', 'position': [0, 0, -.025],
               'size': list(room['floor_size_m']), 'color': color(room.get('floor_color', [.3, .3, .3])),
               'collision': True}]
    tile = room['checker_tile_m']
    ny, nz = (round(room[key] / tile) for key in ('checker_y_extent_m', 'checker_z_extent_m'))
    for iy in range(ny):
        for iz in range(nz):
            result.append({'name': f'tile_{iy}_{iz}', 'prim_path': f'/World/Room/Tile_{iy}_{iz}',
                'position': [room['wall_x_m'], (iy-ny/2+.5)*tile, (iz+.5)*tile],
                'size': [.02, tile, tile], 'color': checker[(iy+iz) % 2], 'collision': False})
    for index, obj in enumerate(room['cubes']):
        result.append({'name': f'object_{index}', 'prim_path': f'/World/Room/Object_{index}',
            'position': list(obj['position']), 'size': list(obj['scale']),
            'color': color(obj['color']), 'collision': False})
    return result


def audit_room_materials(stage, boxes):
    """Read back the actual spawned USD materials consumed by the renderer."""
    from pxr import Usd, UsdGeom, UsdShade
    actual = []
    for item in boxes:
        prim = stage.GetPrimAtPath(item['prim_path'])
        if not prim:
            raise ValueError(f"Missing spawned room prim: {item['prim_path']}")
        geometries = []
        for child in Usd.PrimRange(prim):
            if not child.IsA(UsdGeom.Gprim):
                continue
            material, _ = UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial()
            colors = []
            if material:
                for candidate in Usd.PrimRange(material.GetPrim()):
                    if candidate.IsA(UsdShade.Shader):
                        shader = UsdShade.Shader(candidate)
                        value = shader.GetInput('diffuseColor').Get()
                        if value is not None:
                            colors.append({'shader': str(candidate.GetPath()),
                                           'diffuse_color': list(value)})
            if len(colors) != 1 or not np.allclose(colors[0]['diffuse_color'], item['color'], atol=1e-7, rtol=0):
                raise ValueError(f"Actual native room color differs: {child.GetPath()}")
            geometries.append({'prim': str(child.GetPath()), **colors[0]})
        if not geometries:
            raise ValueError(f"Room prim has no native visual geometry: {item['prim_path']}")
        actual.append({**item, 'actual_materials': geometries})
    return actual


def build_scene(config, output):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Sdf, Gf
    import isaaclab.sim as sim_utils
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sensors import CameraCfg, ImuCfg
    from isaaclab_newton.renderers import NewtonWarpRendererCfg

    robot, sensors, room = (config[key] for key in ('robot', 'sensors', 'scene'))
    free_root = robot.get('free_root', False)
    if free_root and robot.get('carrier'):
        raise ValueError('A free-root gait cannot use a driven carrier')
    source = CODE / robot['asset']
    urdf_audit = audit_urdf(CODE / 'assets/robots/snake_robot')
    usd_audit = audit_usd(source)
    usd_audit['runtime_dof_order'] = 'Static audit; actual Newton mapping is saved separately'
    controller_file = CODE / 'assets/robots/snake_robot/config/joint_names_snake_robot.yaml'
    controller_names = load_yaml(controller_file)['controller_joint_names']
    audit = {'urdf': urdf_audit, 'usd': usd_audit,
             'comparison': compare_model_sources(urdf_audit, usd_audit, controller_names,
                                                 robot.get('gait_model_adapter')),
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
    apply_gait_model_contact(stage, robot)
    for name, value in robot['mass_override'].items():
        api = UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(default_path + '/' + name))
        if 'diagonal_inertia_kg_m2' not in value and any(api.GetDiagonalInertiaAttr().Get() or ()):
            raise ValueError('A mass-only override requires importer-derived source inertia')
        api.CreateMassAttr(value['mass_kg'])
        if 'diagonal_inertia_kg_m2' in value:
            api.CreateDiagonalInertiaAttr(Gf.Vec3f(*value['diagonal_inertia_kg_m2']))
    carrier = robot.get('carrier')
    contact = robot.get('contact')
    if contact:
        # Bind materials to existing collision meshes; never replace source geometry.
        material = UsdShade.Material.Define(stage, default_path + '/GroundContactMaterial')
        physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics.CreateStaticFrictionAttr(contact['friction'])
        physics.CreateDynamicFrictionAttr(contact['friction'])
        physics.CreateRestitutionAttr(0.)
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose='physics')
    if carrier:
        if not carrier['synthetic']:
            raise ValueError('The additional slide must be explicitly synthetic')
        base = stage.GetPrimAtPath(default_path + '/' + robot['base_relative'])
        base.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        carriage_path = default_path + '/' + carrier['body']
        carriage = UsdGeom.Xform.Define(stage, carriage_path).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(carriage)
        UsdPhysics.ArticulationRootAPI.Apply(carriage)
        # Moving the articulation anchor must retain the original fixture's policy.
        source_self_collision=base.GetAttribute('physxArticulation:enabledSelfCollisions').Get()
        if source_self_collision is not False:
            raise ValueError('Original fixture self-collision policy requires explicit re-audit')
        carriage.CreateAttribute('newton:selfCollisionEnabled',Sdf.ValueTypeNames.Bool).Set(False)
        mass = UsdPhysics.MassAPI.Apply(carriage)
        mass.CreateMassAttr(carrier['mass_kg'])
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*carrier['diagonal_inertia_kg_m2']))
        slide = UsdPhysics.PrismaticJoint.Define(stage, carriage_path + '/' + carrier['slide_joint'])
        slide.CreateBody1Rel().SetTargets([carriage.GetPath()])
        slide.CreateAxisAttr('Y')
        # The world anchor is authored in world coordinates; spawning translates the whole model.
        slide.CreateLocalPos0Attr(Gf.Vec3f(*robot['world_translation_m']))
        slide.CreateLowerLimitAttr(carrier['slide_limits_m'][0])
        slide.CreateUpperLimitAttr(carrier['slide_limits_m'][1])
        pitch = UsdPhysics.RevoluteJoint.Define(stage, carriage_path + '/' + carrier['pitch_joint'])
        pitch.CreateBody0Rel().SetTargets([carriage.GetPath()])
        pitch.CreateBody1Rel().SetTargets([base.GetPath()])
        pitch.CreateAxisAttr('Y')
        pitch.CreateLowerLimitAttr(float(np.rad2deg(carrier['pitch_limits_rad'][0])))
        pitch.CreateUpperLimitAttr(float(np.rad2deg(carrier['pitch_limits_rad'][1])))
    derived = models / 'robot_newton.usda'
    stage.Flatten().Export(str(derived))
    derived_audit = audit_usd(derived)
    if derived_audit['unresolved'] or derived_audit['external_assets']:
        raise ValueError('Derived Newton model is not self-contained')
    derivation = {'source_sha256':usd_audit['usd_sha256'],
        'derived_sha256':sha256(derived),'synthetic':True,'material_changes':material_changes,
        'mass_overrides':robot['mass_override'],'base_constraint':robot['base_constraint'],
        'carrier':carrier,'fixed_root':not bool(carrier) and not free_root, 'contact':contact,
        'derived_unresolved':derived_audit['unresolved']}
    contact_readback = gait_model_contact_readback(Usd.Stage.Open(str(derived)), robot)
    if contact_readback is not None:
        derivation['runtime_contact_material_readback'] = contact_readback
    write_json(models / 'derivation.json', derivation)

    cfg = InteractiveSceneCfg(num_envs=1, env_spacing=5.)
    drive = robot['drive']
    actuators = {'hold': ImplicitActuatorCfg(joint_names_expr=robot['expected_usd_revolute_names'], stiffness=drive['stiffness'],
                    damping=drive['damping'], effort_limit_sim=drive['max_force_nm'])}
    if carrier:
        for name in ('slide','pitch'):
            spec = carrier[name+'_drive']
            actuators[name] = ImplicitActuatorCfg(joint_names_expr=[carrier[name+'_joint']],
                stiffness=spec['stiffness'], damping=spec['damping'], effort_limit_sim=spec['effort_limit'])
    cfg.snake = ArticulationCfg(
        prim_path='{ENV_REGEX_NS}/Snake',
        spawn=sim_utils.UsdFileCfg(usd_path=str(derived), fix_root_link=False if free_root else None if carrier else True),
        init_state=ArticulationCfg.InitialStateCfg(**robot_initial_pose(robot)),
        actuators=actuators)
    if 'world_quaternion_xyzw' in robot:
        pose = robot_initial_pose(robot)
        write_json(output/'scene_initial_pose.json', {
            'schema': 'robot_world_initial_pose_v1',
            'translation_world_m': list(pose['pos']),
            'quaternion_world_xyzw': list(pose['rot']),
            'source': 'ArticulationCfg.InitialStateCfg; declared before initialization and warmup',
            'scope': 'Requested initialization only; actual initial native body poses and subsequent GT are recorded separately',
            'runtime_root_drive': False})

    def box(path, pos, size, color, collision=False):
        return AssetBaseCfg(prim_path=path, spawn=sim_utils.CuboidCfg(
            size=tuple(size), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(color)),
            collision_props=sim_utils.UsdPhysicsCollisionCfg() if collision else None),
            init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(pos)))

    terrain = None
    if room.get('terrain'):
        from snake_vio.simulation.terrain_scene import prepare_terrain, TERRAIN_PRIM
        terrain = prepare_terrain(config, output)
        cfg.terrain = AssetBaseCfg(prim_path=TERRAIN_PRIM,
            spawn=sim_utils.UsdFileCfg(usd_path=str(terrain[3])))
        resolved_room = []
    else:
        resolved_room = room_boxes(room)
        for item in resolved_room:
            setattr(cfg, item['name'], box(item['prim_path'], item['position'], item['size'],
                                          item['color'], item['collision']))
    if contact and terrain is None:
        from isaaclab.sim.spawners.materials.physics_materials_cfg import UsdPhysicsRigidBodyMaterialCfg
        cfg.floor.spawn.physics_material = UsdPhysicsRigidBodyMaterialCfg(
            static_friction=contact['friction'], dynamic_friction=contact['friction'], restitution=0.)
    rotation = tuple(Rotation.from_matrix(sensors['R_head_optical']).as_quat())
    for eye in range(2 if config.get('record_sensors', True) else 0):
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
    if config.get('record_sensors', True):
        cfg.imu0 = ImuCfg(prim_path='{ENV_REGEX_NS}/Snake/' + robot['head_relative'],
            offset=ImuCfg.OffsetCfg(pos=tuple(sensors['imu_translation_head_m']),
                                   rot=tuple(sensors['imu_quaternion_head_xyzw'])))
    if 'observer' in config:
        observer = config['observer']
        cfg.observer = CameraCfg(prim_path='/World/Observer/Camera',
            width=observer['resolution'][0], height=observer['resolution'][1],
            data_types=['rgb'], update_period=0., update_latest_camera_pose=True,
            spawn=sim_utils.PinholeCameraCfg(focal_length=24., horizontal_aperture=32., clipping_range=(.01, 20.)),
            offset=CameraCfg.OffsetCfg(pos=tuple(observer['position_world_m']),
                rot=tuple(observer['quaternion_world_optical_xyzw']), convention='ros'),
            renderer_cfg=NewtonWarpRendererCfg())
    scene = InteractiveScene(cfg)
    from isaaclab.sim.utils.stage import get_current_stage
    if terrain is not None:
        from snake_vio.simulation.terrain_scene import install_terrain_physics, audit_terrain_stage
        manifest, terrain_root, terrain_stats, _ = terrain
        install_terrain_physics(scene, config, output, manifest, terrain_root, terrain_stats)
        write_json(output/'scene_visuals.json', audit_terrain_stage(
            get_current_stage(), manifest, terrain_root, terrain_stats))
    else:
        write_json(output / 'scene_visuals.json', {
            'schema': 'native_room_visuals_v1', 'visual_condition': room.get('visual_condition', 'textured'),
            'boxes': audit_room_materials(get_current_stage(), resolved_room),
            'geometry_policy': 'Same floor, wall tiles and cubes; colors do not change collision or dynamics',
            'native_renderer': 'NewtonWarpRenderer',
            'lighting': 'Unchanged NewtonWarpRendererCfg defaults: default directional light and ambient; shadows disabled',
            'dome_intensity_note': 'Saved historical room field is not a spawned dome light in the kitless Newton backend',
            'isp': 'CameraCfg default None; no exposure adjustment or image postprocessing'})
    return scene, audit


def actual_model(scene, manager, config):
    """Record the imported model and public SDK order; never infer it from URDF counts."""
    robot = scene['snake']
    model = manager.backend.model
    if config['scene'].get('terrain'):
        from snake_vio.simulation.terrain_scene import audit_terrain_physics
        audit_terrain_physics(scene, manager)
    names = list(robot.joint_names)
    robot_names = config['robot']['expected_usd_revolute_names']
    carrier = config['robot'].get('carrier')
    auxiliary_names = [carrier[k+'_joint'] for k in ('slide','pitch')] if carrier else []
    if set(names) != set(robot_names + auxiliary_names):
        raise ValueError(f'Unexpected actual Newton DOFs: {names}')
    free_root = config['robot'].get('free_root', False)
    if free_root and robot.is_fixed_base:
        raise ValueError('Ground gait requires an actual free Newton root')
    if not free_root and not carrier and not robot.is_fixed_base:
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
    types, labels = model.joint_type.numpy(), list(model.joint_label)
    specifications = []
    for name in names:
        indices = [i for i,label in enumerate(labels) if Path(label).name == name and types[i] in (0,1)]
        if len(indices) != 1:
            raise ValueError(f'Expected one scalar prismatic/revolute DOF for {name}')
        i = indices[0]
        kind = 'prismatic' if types[i] == 0 else 'revolute'
        if kind == 'prismatic' and (not carrier or name != carrier['slide_joint']):
            raise ValueError('Unexpected translation DOF')
        specifications.append({'name':name,'native_joint_index':i,'kind':kind,
            'position_unit':'m' if kind=='prismatic' else 'rad',
            'velocity_unit':'m/s' if kind=='prismatic' else 'rad/s',
            'acceleration_unit':'m/s^2' if kind=='prismatic' else 'rad/s^2',
            'role':'robot' if name in robot_names else 'synthetic_carrier'})
    return {'dof_names': [name for name in names if name in robot_names],
            'public_dof_names':names,'dof_specifications':specifications,
            'body_paths': paths, 'backend_joint_names': list(robot.backend_joint_names),
            'backend_body_names': list(robot.backend_body_names), 'native_body_labels': list(model.body_label),
            'native_joint_labels': list(model.joint_label), 'joint_types': model.joint_type.numpy().tolist(),
            'joint_parent_body_indices': model.joint_parent.numpy().tolist(),
            'joint_child_body_indices': model.joint_child.numpy().tolist(),
            'joint_axis': model.joint_axis.numpy().tolist(),
            'joint_parent_frame_xyz_xyzw': model.joint_X_p.numpy().tolist(),
            'joint_child_frame_xyz_xyzw': model.joint_X_c.numpy().tolist(),
            'initial_native_body_q_xyzw': manager.get_state_0().body_q.numpy().tolist(),
            'joint_dof_start': model.joint_qd_start.numpy().tolist(),
            'joint_coord_start':model.joint_q_start.numpy().tolist(),
            'joint_dof_count':model.joint_dof_count,'joint_coord_count':model.joint_coord_count,
            'body_indices': [model.body_label.index(path) for path in paths],
            'body_mass_kg': masses.tolist(), 'body_inertia_kg_m2': inertia.tolist(),
            'body_com_m': model.body_com.numpy().tolist(),
            'shape_count': model.shape_count, 'shape_labels': list(model.shape_label),
            'shape_flags': model.shape_flags.numpy().tolist(),
            'shape_body_indices':model.shape_body.numpy().tolist(),
            'collision_filter_pair_count': len(model.shape_collision_filter_pairs),
            'collision_filter_pairs': [list(pair) for pair in sorted(model.shape_collision_filter_pairs)],
            'fixed_base': bool(robot.is_fixed_base), 'fixed_joint_merge': 'No authored links lost; see body list comparison',
            'base_constraint':config['robot']['base_constraint'],
            'robot_body_paths':[p for p in paths if not carrier or Path(p).name != carrier['body']],
            'carrier_body_paths':[p for p in paths if carrier and Path(p).name == carrier['body']],
            'actual_controller_kp': robot.data.joint_stiffness.torch.cpu().numpy().tolist(),
            'actual_controller_kd': robot.data.joint_damping.torch.cpu().numpy().tolist(),
            'actual_effort_limits': robot.data.joint_effort_limits.torch.cpu().numpy().tolist(),
            'actual_effort_limit_units':['N' if s['kind']=='prismatic' else 'N*m' for s in specifications],
            'actual_effort_limits_nm': robot.data.joint_effort_limits.torch.cpu().numpy()[:,[names.index(n) for n in names if n in robot_names]].tolist(),
            'inertial_source': 'Authored masses; importer-derived inertia where source USD inertia is zero; finalized arrays archived; not hardware identification',
            'actual_public_dof_limits':robot.data.joint_pos_limits.torch.cpu().numpy()[0].tolist(),
            'actual_dof_limits_rad': robot.data.joint_pos_limits.torch.cpu().numpy()[0,[names.index(n) for n in names if n in robot_names]].tolist()}

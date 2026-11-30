"""Registered InteractiveScene GPU falling-object and stereo renderer verification."""
def run(output):
    """Isaac Lab v3.0.0 SimulationContext + MJWarp + Warp Camera, no external assets."""
    import argparse
    import importlib.metadata
    import json
    import os
    from pathlib import Path
    import sys

    import numpy as np
    from PIL import Image
    import torch
    import warp as wp

    root = Path(output)
    wp.config.kernel_cache_dir = os.environ['WARP_CACHE_PATH']
    wp.init()
    assert torch.cuda.is_available()
    print('Torch:', torch.__version__, 'CUDA:', torch.version.cuda, 'GPU:', torch.cuda.get_device_name(0), flush=True)

    from isaaclab.app import add_launcher_args, launch_simulation
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sensors.camera import CameraCfg
    from isaaclab.utils import configclass
    from isaaclab_newton.physics import NewtonCfg, MJWarpSolverCfg
    from isaaclab_newton.renderers import NewtonWarpRendererCfg
    from snake_vio.common.io import CODE, load_yaml

    requested_baseline = float(load_yaml(CODE/'configs/sensors/synthetic_newton.yaml')['baseline_m'])

    def camera_config(eye, x):
        return CameraCfg(
            prim_path=f'{{ENV_REGEX_NS}}/Camera{eye}', width=320, height=240,
            data_types=['rgb', 'distance_to_image_plane'], update_period=0,
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=28.5, clipping_range=(0.05, 10.0)),
            offset=CameraCfg.OffsetCfg(pos=(x, 0, 4), rot=(0, 0, 0, 1), convention='opengl'),
            renderer_cfg=NewtonWarpRendererCfg(),
        )

    @configclass
    class ProbeSceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(
            prim_path='/World/Ground',
            spawn=sim_utils.CuboidCfg(size=(5, 5, 0.1), collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.45, 0.45))),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, -0.05)),
        )
        sphere = RigidObjectCfg(
            prim_path='{ENV_REGEX_NS}/Sphere',
            spawn=sim_utils.SphereCfg(radius=0.25, rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                                    collision_props=sim_utils.UsdPhysicsCollisionCfg(), mass_props=sim_utils.MassCfg(mass=1),
                                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.12, 0.08))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.55, -0.15, 1.6)),
        )
        box = RigidObjectCfg(
            prim_path='{ENV_REGEX_NS}/Box',
            spawn=sim_utils.CuboidCfg(size=(0.48, 0.48, 0.48), rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                                    collision_props=sim_utils.UsdPhysicsCollisionCfg(), mass_props=sim_utils.MassCfg(mass=1),
                                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.85, 0.2))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.55, 0.25, 1.9)),
        )
        left = camera_config('Left', -requested_baseline/2)
        right = camera_config('Right', requested_baseline/2)

    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    args = parser.parse_args(['--viz', 'none', '--device', 'cuda:0'])
    cfg = sim_utils.SimulationCfg(
        dt=1/240, device='cuda:0', use_fabric=False,
        physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(iterations=20, ls_iterations=10, njmax=64, nconmax=32), num_substeps=1),
        save_logs_to_file=False, log_dir=str(root / 'logs'),
    )

    with launch_simulation(cfg, args):
        sim = sim_utils.SimulationContext(cfg)
        stage = sim.stage
        scene = InteractiveScene(ProbeSceneCfg(num_envs=1, env_spacing=5))
        cameras = [scene['left'], scene['right']]
        print('Resetting Isaac Lab simulation', flush=True)
        sim.reset()
        manager = sim.physics_manager
        solver = manager._solver
        assert type(solver).__name__ == 'SolverMuJoCo' and not solver.use_mujoco_cpu
        assert solver.mjw_data.qpos.device.is_cuda
        initial_positions = manager.get_state_0().body_q.numpy()[:, :3].copy()
        print('Initial body positions:', initial_positions.tolist(), flush=True)

        def capture(label):
            images, depth_stats = [], []
            for index, camera in enumerate(cameras):
                assert camera.is_initialized
                camera.update(1/240, force_recompute=True)
                rgb = camera.data.output['rgb'].torch.detach().cpu().numpy()[0]
                depth = camera.data.output['distance_to_image_plane'].torch.detach().cpu().numpy()[0]
                images.append(rgb.astype(np.uint8))
                valid = np.isfinite(depth) & (depth > 0) & (depth < 10)
                assert rgb.std() > 5 and valid.mean() > 0.5
                depth_stats.append({'valid_fraction': float(valid.mean()), 'min_m': float(depth[valid].min()), 'max_m': float(depth[valid].max())})
                Image.fromarray(images[-1]).save(root / f'lab_{label}_{index}.png')
            Image.fromarray(np.concatenate(images, axis=1)).save(root / f'lab_{label}_stereo.png')
            return np.stack(images), depth_stats

        initial_rgb, initial_depths = capture('initial')
        for tick in range(480):
            sim.step(render=False)
        wp.synchronize()
        final_positions = manager.get_state_0().body_q.numpy()[:, :3].copy()
        final_rgb, final_depths = capture('final')
        camera_positions = [camera.data.pos_w.torch.cpu().numpy()[0] for camera in cameras]
        actual_baseline = float(np.linalg.norm(camera_positions[1]-camera_positions[0]))
        assert abs(actual_baseline-requested_baseline) <= 1.e-6
        assert np.isfinite(final_positions).all()
        assert np.all(initial_positions[:, 2] - final_positions[:, 2] > 1)
        assert np.all((final_positions[:, 2] > 0.18) & (final_positions[:, 2] < 0.32))
        temporal_difference = float(np.abs(initial_rgb.astype(float) - final_rgb.astype(float)).mean())
        stereo_difference = float(np.abs(final_rgb[0].astype(float) - final_rgb[1].astype(float)).mean())
        assert temporal_difference > 0.1 and stereo_difference > 0.1
        kit_modules = [name for name in sys.modules if name in ('carb', 'isaacsim', 'ovrtx') or name.startswith(('carb.', 'isaacsim.', 'omni.kit.', 'ovrtx.'))]
        rt_libraries = sorted({line.rsplit(' ', 1)[-1] for line in Path('/proc/self/maps').read_text().splitlines() if 'libnvoptix' in line or 'libnvidia-rtcore' in line})
        assert not kit_modules and not rt_libraries
        result = {'status': 'PASS', 'isaaclab_release': 'v3.0.0',
                  'isaaclab_commit': 'e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4',
                  'torch_version': torch.__version__, 'torch_cuda': torch.version.cuda,
                  'versions': {name: importlib.metadata.version(name) for name in ('isaaclab', 'isaaclab-newton', 'newton', 'mujoco-warp', 'warp-lang', 'usd-exchange')},
                  'device': torch.cuda.get_device_name(0), 'physical_gpu': os.environ['CUDA_VISIBLE_DEVICES'],
                  'physics_manager': manager.__name__, 'solver': type(solver).__name__, 'solver_device': str(solver.mjw_data.qpos.device),
                  'renderer': type(cameras[0]._renderer).__name__, 'ticks': 480, 'dt_s': 1/240,
                  'camera_count': 2, 'width': 320, 'height': 240, 'baseline_m': actual_baseline,
                  'requested_baseline_m': requested_baseline,
                  'camera_positions_world_m': [value.tolist() for value in camera_positions],
                  'initial_body_xyz': initial_positions.tolist(), 'final_body_xyz': final_positions.tolist(),
                  'initial_depth': initial_depths, 'final_depth': final_depths,
                  'temporal_rgb_mean_abs_difference': temporal_difference, 'stereo_rgb_mean_abs_difference': stereo_difference,
                  'loaded_kit_modules': kit_modules, 'loaded_optix_rtcore_libraries': rt_libraries}
        (root / 'isaaclab_result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2), flush=True)
        stage.Export(str(root / 'probe_scene.usda'))
        sim.stop()
        sim_utils.SimulationContext.clear_instance()
    return result

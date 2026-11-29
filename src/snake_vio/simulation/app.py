"""Version-specific Isaac Sim 4.5 standalone lifecycle."""
import importlib.metadata
import os
from pathlib import Path
import sys
import numpy as np
from snake_vio.common.io import CODE, write_json


def start_app(config, output):
    if importlib.metadata.version("isaacsim") != config["isaac_sim_version"]:
        raise RuntimeError("Isaac Sim package version does not match the capture configuration")
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() not in ("YES", "Y", "1"):
        raise RuntimeError("Explicit user EULA acceptance is required; pass --accept-eula to run_capture.py")
    task = Path(os.environ["SNAKE_TASK_ROOT"])
    sys.argv = [sys.argv[0]]  # User CLI arguments are not Kit arguments.
    from isaacsim import SimulationApp
    isaac_path = Path(os.environ["ISAAC_PATH"])
    app = SimulationApp({"headless": True, "renderer": config["renderer"],
                         "width": 640, "height": 480, "active_gpu": config["gpu_index"],
                         "physics_gpu": config["gpu_index"], "multi_gpu": False,
                         "max_gpu_count": 1, "fast_shutdown": config["fast_shutdown"],
                         "extra_args": ["--portable-root", str(task / "kit"),
                                        "--ext-folder", str(isaac_path / "extscache"),
                                        "--ext-folder", str(isaac_path / "extsPhysics"),
                                        "--ext-folder", str(isaac_path / "extsDeprecated"),
                                        f"--/log/file={output}/kit.log",
                                        f"--/structuredLog/logDirectory={task}/logs/structured",
                                        f"--/structuredLog/privacySettingsFile={task}/config/privacy.toml",
                                        "--/structuredLog/enable=false",
                                        "--/crashreporter/enabled=false",
                                        "--/app/settings/persistent=false",
                                        "--/app/extensions/registryEnabled=false"]},
                         experience=str(CODE / "environments/isaac_sim/snake.headless.kit"))
    import carb
    settings = carb.settings.get_settings()
    settings.set_bool("/physics/updateToUsd", True)
    settings.set_bool("/physics/updateVelocitiesToUsd", True)
    settings.set_bool("/app/asyncRendering", False)
    from isaacsim.core.utils.extensions import enable_extension
    enable_extension("isaacsim.sensors.camera")
    enable_extension("isaacsim.sensors.physics")
    import omni.replicator.core as rep
    rep.orchestrator.set_capture_on_play(True)
    return app


def make_world(config):
    from isaacsim.core.api import World
    world = World(stage_units_in_meters=1., physics_dt=1. / config["physics_hz"],
                  rendering_dt=1. / config["render_hz"], backend="numpy", device="cpu")
    world.get_physics_context().set_gravity(float(config["gravity_world_m_s2"][2]))
    world.get_physics_context().enable_fabric(False)
    if "solver_type" in config:
        world.get_physics_context().set_solver_type(config["solver_type"])
    return world


def render_smoke(config, output):
    import omni.usd
    from pxr import Gf, UsdGeom
    from PIL import Image
    from snake_vio.simulation.scene import add_room
    from snake_vio.sensors.rig import make_rig, StereoReader, camera_optical_matrix
    world = make_world(config["simulation"])
    stage = omni.usd.get_context().get_stage()
    add_room(stage, config["scene"])
    rig = UsdGeom.Xform.Define(stage, "/World/TestRig")
    rig.AddTranslateOp().Set(Gf.Vec3d(0, 0, .4))
    cameras, _, _, _ = make_rig(stage, "/World/TestRig", config["sensors"], create_imu=False, camera_names=("cam0",))
    world.reset()
    cameras[0].initialize()
    for step in range(round(config["simulation"]["warmup_s"] * config["simulation"]["physics_hz"])):
        world.step(render=False)
        if (step + 1) % 20 == 0:
            world.render()
    reader = StereoReader(cameras, config["sensors"], config["validation"]["sensor_time_tolerance_s"])
    frame = reader.read(world, config["simulation"]["max_render_flushes"])[0]
    rgb = np.asarray(frame["rgba"])[..., :3]
    Image.fromarray(rgb).save(output / "camera.png")
    check = {"valid": True, "shape": list(rgb.shape), "std": float(rgb.std()),
             "rendering_frame": int(frame["rendering_frame"]), "rendering_time_s": float(frame["rendering_time"]),
             "actual_simulation_time_s": float(world.current_time),
             "intrinsics": cameras[0].get_intrinsics_matrix().tolist(),
             "T_world_camera_optical": camera_optical_matrix(cameras[0]).tolist(),
             "camera_attributes": {name: cameras[0].prim.GetAttribute(name).Get() for name in
                                   ("focalLength", "horizontalAperture", "verticalAperture", "cameraProjectionType")}}
    stage.Flatten().Export(str(output / "render_scene.usda"))
    from snake_vio.sensors.projection_check import check_red_cube
    from snake_vio.simulation.scene import prim_matrix
    cube = UsdGeom.Cube(stage.GetPrimAtPath("/World/Room/Object_0"))
    projection = check_red_cube(rgb, check["intrinsics"], check["T_world_camera_optical"],
                               prim_matrix(stage, "/World/Room/Object_0"), cube.GetSizeAttr().Get())
    write_json(output / "projection_validation.json", projection)
    write_json(output / "render_check.json", check)
    cameras[0].pause()
    world.stop()
    return check

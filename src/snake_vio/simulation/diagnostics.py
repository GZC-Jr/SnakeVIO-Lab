"""Read-only host and Vulkan capability inspection, with no Kit import."""
import ctypes as C
import importlib.metadata
import json
import platform
import shutil
import subprocess


def command(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=30)
        return {"command": args, "returncode": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"command": args, "error": str(exc)}


def vulkan_devices():
    class AppInfo(C.Structure):
        _fields_ = [("sType", C.c_uint32), ("pNext", C.c_void_p), ("name", C.c_char_p),
                    ("version", C.c_uint32), ("engine", C.c_char_p),
                    ("engineVersion", C.c_uint32), ("apiVersion", C.c_uint32)]
    class CreateInfo(C.Structure):
        _fields_ = [("sType", C.c_uint32), ("pNext", C.c_void_p), ("flags", C.c_uint32),
                    ("app", C.POINTER(AppInfo)), ("layerCount", C.c_uint32),
                    ("layers", C.c_void_p), ("extCount", C.c_uint32), ("exts", C.c_void_p)]
    class Extension(C.Structure):
        _fields_ = [("name", C.c_char * 256), ("version", C.c_uint32)]
    lib = C.CDLL("libvulkan.so.1")
    lib.vkCreateInstance.argtypes = [C.POINTER(CreateInfo), C.c_void_p, C.POINTER(C.c_void_p)]
    lib.vkEnumeratePhysicalDevices.argtypes = [C.c_void_p, C.POINTER(C.c_uint32), C.POINTER(C.c_void_p)]
    lib.vkGetPhysicalDeviceProperties.argtypes = [C.c_void_p, C.c_void_p]
    lib.vkEnumerateDeviceExtensionProperties.argtypes = [C.c_void_p, C.c_char_p, C.POINTER(C.c_uint32), C.POINTER(Extension)]
    lib.vkDestroyInstance.argtypes = [C.c_void_p, C.c_void_p]
    app = AppInfo(0, None, b"SnakeVIO-readonly", 1, b"none", 1, (1 << 22) | (2 << 12))
    info = CreateInfo(1, None, 0, C.pointer(app), 0, None, 0, None)
    instance = C.c_void_p()
    result = lib.vkCreateInstance(C.byref(info), None, C.byref(instance))
    if result:
        return {"create_instance_result": result, "devices": []}
    try:
        count = C.c_uint32()
        result = lib.vkEnumeratePhysicalDevices(instance, C.byref(count), None)
        if result:
            return {"enumerate_result": result, "devices": []}
        devices = (C.c_void_p * count.value)()
        result = lib.vkEnumeratePhysicalDevices(instance, C.byref(count), devices)
        if result:
            return {"enumerate_result": result, "devices": []}
        records = []
        for device in devices:
            buffer = C.create_string_buffer(4096)
            lib.vkGetPhysicalDeviceProperties(device, buffer)
            fields = (C.c_uint32 * 5).from_buffer(buffer)
            ext_count = C.c_uint32()
            status = lib.vkEnumerateDeviceExtensionProperties(device, None, C.byref(ext_count), None)
            if status:
                raise RuntimeError(f"Vulkan extension count failed: {status}")
            exts = (Extension * ext_count.value)()
            status = lib.vkEnumerateDeviceExtensionProperties(device, None, C.byref(ext_count), exts)
            if status:
                raise RuntimeError(f"Vulkan extension enumeration failed: {status}")
            names = sorted(ext.name.decode() for ext in exts)
            records.append({"name": buffer.raw[20:276].split(b"\0")[0].decode(),
                            "vendor_id": fields[2], "device_id": fields[3], "type": fields[4],
                            "ray_tracing_pipeline": "VK_KHR_ray_tracing_pipeline" in names,
                            "acceleration_structure": "VK_KHR_acceleration_structure" in names,
                            "extensions": names})
        return {"create_instance_result": 0, "devices": records}
    finally:
        lib.vkDestroyInstance(instance, None)


def inspect_environment():
    packages = {}
    for name in ("isaacsim", "omniverse-kit", "numpy", "torch", "usd-core"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        vulkan = vulkan_devices()
    except Exception as exc:
        vulkan = {"error": repr(exc)}
    return {"platform": platform.platform(), "python": platform.python_version(),
            "glibc": platform.libc_ver(), "packages": packages,
            "gpu": command(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total,memory.used,utilization.gpu", "--format=csv"]),
            "memory": command(["free", "-b"]), "disk": command(["df", "-B1", "/media/data1/users/svio_user/workspace"]),
            "tools": {name: shutil.which(name) for name in ("docker", "conda", "bwrap", "vulkaninfo")},
            "vulkan": vulkan}

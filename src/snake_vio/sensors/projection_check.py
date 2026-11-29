"""Compare rendered marker pixels to a real stage cube projected with saved K/pose."""
import itertools
import numpy as np
from scipy import ndimage


def check_red_cube(rgb, K, T_world_camera, T_world_cube, cube_size, tolerance_px=6.):
    rgb = np.asarray(rgb, dtype=float)
    mask = (rgb[..., 0] > rgb[..., 1] + 40) & (rgb[..., 0] > rgb[..., 2] + 40) & (rgb[..., 0] > 60)
    labels, count = ndimage.label(mask)
    if count == 0:
        raise ValueError("Rendered red geometry marker is missing")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    selected = int(sizes.argmax())
    if sizes[selected] < 100:
        raise ValueError("Too few connected marker pixels")
    v, u = np.where(labels == selected)
    observed = np.array([u.min(), v.min(), u.max(), v.max()], dtype=float)
    corners = np.array([[x, y, z, 1.] for x, y, z in itertools.product([-.5*cube_size, .5*cube_size], repeat=3)])
    optical = (np.linalg.inv(T_world_camera) @ T_world_cube @ corners.T)[:3]
    if np.any(optical[2] <= 0):
        raise ValueError("Projection marker crosses/behind the optical plane")
    pixels = np.asarray(K) @ optical
    pixels = pixels[:2] / pixels[2]
    h, w = rgb.shape[:2]
    expected = np.array([max(0., pixels[0].min()), max(0., pixels[1].min()),
                         min(w-1., pixels[0].max()), min(h-1., pixels[1].max())])
    error = float(np.max(np.abs(observed - expected)))
    if error > tolerance_px:
        raise ValueError(f"Rendered geometry and K/optical pose disagree by {error:.3f} pixels")
    return {"passed": True, "max_bbox_error_px": error, "tolerance_px": tolerance_px,
            "expected_bbox_uv": expected.tolist(), "observed_bbox_uv": observed.tolist(),
            "marker_pixels": int(sizes[selected])}

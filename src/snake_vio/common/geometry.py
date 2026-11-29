"""SI units. T_A_B maps B coordinates into A; stored quaternions are xyzw."""
import numpy as np

# USD camera: +X right, +Y up, -Z forward. Optical: right/down/forward.
R_USD_OPTICAL = np.diag([1.0, -1.0, -1.0])


def quaternion_matrix(q_xyzw):
    q = np.asarray(q_xyzw, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > 1e-5:
        raise ValueError("Expected normalized finite xyzw quaternion")
    q = q / np.linalg.norm(q)  # Remove only tolerated floating point norm error.
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def pose_matrix(position, q_xyzw):
    position = np.asarray(position, dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("Expected finite three-vector position")
    result = np.eye(4)
    result[:3, :3] = quaternion_matrix(q_xyzw)
    result[:3, 3] = position
    return result


def matrix_pose(matrix):
    from scipy.spatial.transform import Rotation
    matrix = np.asarray(matrix)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError("Invalid homogeneous transform")
    if not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5) or np.linalg.det(matrix[:3, :3]) < .99999:
        raise ValueError("Transform contains non-rigid rotation/scale")
    return matrix[:3, 3], Rotation.from_matrix(matrix[:3, :3]).as_quat()


def static_specific_force(q_world_imu_xyzw, gravity_world=(0, 0, -9.81)):
    return -quaternion_matrix(q_world_imu_xyzw).T @ np.asarray(gravity_world)

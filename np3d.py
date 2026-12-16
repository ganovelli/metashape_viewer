import numpy as np


def _as_mat4_f32(m: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(m, dtype=np.float32)


def identity() -> np.ndarray:
    return np.eye(4, dtype=np.float32)


def translate(tx: float, ty: float, tz: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 3] = tx
    m[1, 3] = ty
    m[2, 3] = tz
    return _as_mat4_f32(m)


def scale(sx: float, sy: float, sz: float) -> np.ndarray:
    m = np.diag([sx, sy, sz, 1.0]).astype(np.float32)
    return _as_mat4_f32(m)


def rotate_axis_angle(axis: np.ndarray | list[float], angle_rad: float) -> np.ndarray:
    v = np.asarray(axis, dtype=np.float32)
    norm = np.linalg.norm(v)
    if norm == 0.0:
        raise ValueError("Rotation axis cannot be a zero vector")
    x, y, z = v / norm

    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    t = 1.0 - c

    rot3 = np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float32,
    )

    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = rot3
    return _as_mat4_f32(m)


def look_at(eye: list[float], target: list[float], up: list[float] = (0.0, 1.0, 0.0)) -> np.ndarray:
    eye_v = np.asarray(eye, dtype=np.float32)
    target_v = np.asarray(target, dtype=np.float32)
    up_v = np.asarray(up, dtype=np.float32)

    # Right-handed camera basis: forward points toward -Z in camera space
    f = target_v - eye_v
    f /= np.linalg.norm(f)

    s = np.cross(f, up_v)
    s /= np.linalg.norm(s)

    u = np.cross(s, f)

    view = np.eye(4, dtype=np.float32)
    view[0, :3] = s
    view[1, :3] = u
    view[2, :3] = -f
    view[0, 3] = -np.dot(s, eye_v)
    view[1, 3] = -np.dot(u, eye_v)
    view[2, 3] = np.dot(f, eye_v)
    return _as_mat4_f32(view)


def perspective(fov_y_rad: float, aspect: float, near: float, far: float) -> np.ndarray:
    if not 0.0 < fov_y_rad < np.pi:
        raise ValueError("Require 0 < fov_y_rad < pi")
    if aspect <= 0.0:
        raise ValueError("Require aspect > 0")
    if near <= 0.0 or far <= near:
        raise ValueError("Require 0 < near < far for perspective projection")

    f = 1.0 / np.tan(0.5 * fov_y_rad)
    depth_range = far - near

    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = f / aspect
    proj[1, 1] = f
    proj[2, 2] = -far / depth_range
    proj[2, 3] = -(far * near) / depth_range
    proj[3, 2] = -1.0
    return _as_mat4_f32(proj)


def frustum(
    left: float,
    right: float,
    top: float,
    bottom: float,
    near: float,
    far: float,
) -> np.ndarray:
    if left >= right:
        raise ValueError("Require left < right for frustum")
    if bottom >= top:
        raise ValueError("Require bottom < top for frustum")
    if near <= 0.0 or far <= near:
        raise ValueError("Require 0 < near < far for frustum")

    depth_range = far - near

    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = (2.0 * near) / (right - left)
    proj[0, 2] = (right + left) / (right - left)
    proj[1, 1] = (2.0 * near) / (top - bottom)
    proj[1, 2] = (top + bottom) / (top - bottom)
    proj[2, 2] = -far / depth_range
    proj[2, 3] = -(far * near) / depth_range
    proj[3, 2] = -1.0

    return _as_mat4_f32(proj)


def transform_to_unit_box(min_bbox,max_bbox):
    # Compute the center and size of the bounding box
    center = (min_bbox + max_bbox) / 2.0
    size = max_bbox - min_bbox

    # Determine the maximum dimension to scale uniformly
    max_dim = np.max(size)

    # Create a transformation matrix that translates and scales the object to fit in a unit box
    translation_matrix = translate(-center[0], -center[1], -center[2])
    scaling_matrix = scale(1.0 / max_dim, 1.0 / max_dim, 1.0 / max_dim)

    # Combine translation and scaling into a single transformation matrix
    transform_matrix = np.dot(scaling_matrix, translation_matrix)

    return transform_matrix
import numpy as np


def unproject_depth(view_matrix, projection_matrix, px, py, depth, width, height):
    if not 0.0 <= depth <= 1.0:
        raise ValueError("Depth must be in the range [0, 1]")
    if width <= 0 or height <= 0:
        raise ValueError("Viewport dimensions must be positive")

    ndc = np.array(
        [
            2.0 * px / width - 1.0,
            1.0 - 2.0 * py / height,
            depth,
            1.0,
        ],
        dtype=np.float64,
    )
    world = np.linalg.inv(projection_matrix @ view_matrix) @ ndc
    if np.isclose(world[3], 0.0):
        raise ValueError("The pixel and depth map to a point at infinity")
    return world[:3] / world[3]

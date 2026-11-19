"""GPU projection of sample points into a Metashape camera."""

from collections.abc import Mapping

import numpy as np
from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader
from shapely import points


_WORKGROUP_SIZE = 256

_COMPUTE_SHADER = """
#version 430 core
layout(local_size_x = 256) in;

layout(std430, binding = 0) buffer ProjectedCoordinates {
    ivec2 coordinates[];
};
layout(std430, binding = 1) readonly buffer SamplePoints {
    vec4 points[];
};

uniform mat4 uExtrinsics;
uniform sampler2D uDepthMap;
uniform ivec2 uResolution;
uniform uint uPointCount;
uniform float uFocalLength;
uniform float uCx;
uniform float uCy;
uniform float uK1;
uniform float uK2;
uniform float uK3;
uniform float uK4;
uniform float uP1;
uniform float uP2;
uniform float uB1;
uniform float uB2;
uniform float uNear;
uniform float uFar;

void main() {
    uint pointIndex = gl_GlobalInvocationID.x;
    if (pointIndex >= uPointCount) {
        return;
    }

    coordinates[pointIndex] = ivec2(-1, -1);
    vec3 point = (uExtrinsics * points[pointIndex]).xyz;
    if (point.z <= 0.001 || uFocalLength == 0.0 || uFar <= uNear) {
        return;
    }

    float x = point.x / point.z;
    float y = -point.y / point.z;
    float r2 = x * x + y * y;
    float rMax = float(max(uResolution.x, uResolution.y)) / uFocalLength;
    if (r2 > rMax * rMax) {
        return;
    }

    float r4 = r2 * r2;
    float r6 = r4 * r2;
    float r8 = r6 * r2;
    float radial = 1.0 + uK1 * r2 + uK2 * r4 + uK3 * r6 + uK4 * r8;
    float xp = x * radial + uP1 * (r2 + 2.0 * x * x) + 2.0 * uP2 * x * y;
    float yp = y * radial + uP2 * (r2 + 2.0 * y * y) + 2.0 * uP1 * x * y;

    float pixelX = float(uResolution.x) * 0.5 + uCx + xp * uFocalLength + xp * uB1 + yp * uB2;
    float pixelY = float(uResolution.y) * 0.5 + uCy + yp * uFocalLength;
    ivec2 pixel = ivec2(roundEven(vec2(pixelX, pixelY)));
    if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, uResolution))) {
        return;
    }

    float ndcDepth =
        ((uNear + uFar) / (uFar - uNear) * point.z
        - 2.0 * uFar * uNear / (uFar - uNear)) / point.z;
    float depth = ndcDepth * 0.5 + 0.5;
    if (depth < 0.0 || depth > 1.0) {
        return;
    }

    float sceneDepth = texelFetch(uDepthMap, pixel, 0).r;
    if (depth <= sceneDepth + 0.001) {
        coordinates[pointIndex] = pixel;
    }
}
"""


def _read_value(source, key):
    if isinstance(source, Mapping):
        return source[key]
    return getattr(source, key)


def _sample_positions(samples):
    positions = [(sample.position.x, sample.position.y, sample.position.z) for sample in samples]
    return np.ascontiguousarray(positions, dtype=np.float32).reshape((-1, 3))


def _sensor_values(intrinsics):
    if hasattr(intrinsics, "calibration") or (
        isinstance(intrinsics, Mapping) and "calibration" in intrinsics
    ):
        calibration = _read_value(intrinsics, "calibration")
    else:
        calibration = intrinsics
    resolution = calibration["resolution"]
    width = _read_value(resolution, "width")
    height = _read_value(resolution, "height")

    return (
        width,
        height,
        calibration["f"],
        calibration["cx"],
        -calibration["cy"],
        calibration["k1"],
        calibration["k2"],
        calibration["k3"],
        calibration["k4"],
        calibration["p1"],
        calibration["p2"],
        calibration["b1"],
        calibration["b2"],
    )


def project_samples_GPU(samples, intrinsics, camera_matrix, near, far, depth_texture, new_samples= False):
    """Return one integer image coordinate per sample, or (-1, -1).

    ``intrinsics`` is the camera Sensor object from metashape_loader.
    ``extrinsics`` is a pair: (camera_matrix, camera), where camera_matrix is
    the first result of labeller.compute_camera_matrix(chunk, camera_id) and
    camera provides the near/far clipping planes.
    ``depth_texture`` is the OpenGL texture ID for the camera's depth texture.
    """

    if not hasattr(project_samples_GPU, "point_buffer"):
        project_samples_GPU.program = compileProgram(compileShader(_COMPUTE_SHADER, GL_COMPUTE_SHADER))
        project_samples_GPU.point_buffer = glGenBuffers(1)
        project_samples_GPU.coordinate_buffer = glGenBuffers(1)
        project_samples_GPU.points = None

    width, height, focal, cx, cy, k1, k2, k3, k4, p1, p2, b1, b2 = _sensor_values(intrinsics)
    

    import glm


    if near is None or far is None:
        raise ValueError("Camera near and far clipping planes must be set")



   


    previous_program = glGetIntegerv(GL_CURRENT_PROGRAM)
    previous_storage_buffer = glGetIntegerv(GL_SHADER_STORAGE_BUFFER_BINDING)
    previous_storage_binding = glGetIntegeri_v(GL_SHADER_STORAGE_BUFFER_BINDING, 0)
    previous_point_binding = glGetIntegeri_v(GL_SHADER_STORAGE_BUFFER_BINDING, 1)
    previous_active_texture = glGetIntegerv(GL_ACTIVE_TEXTURE)
    glActiveTexture(GL_TEXTURE0)
    previous_texture = glGetIntegerv(GL_TEXTURE_BINDING_2D)

    try:
        if new_samples:
            #for a new sampling recompute the sample positions and reallocate the buffers
            project_samples_GPU.points = _sample_positions(samples)
            if not len(project_samples_GPU.points):
                return np.empty((0, 2), dtype=np.int32)

            point_data = np.ones((len(project_samples_GPU.points), 4), dtype=np.float32)
            point_data[:, :3] = project_samples_GPU.points

            glBindBuffer(GL_SHADER_STORAGE_BUFFER, project_samples_GPU.coordinate_buffer)
            glBufferData(
                GL_SHADER_STORAGE_BUFFER,
                len(project_samples_GPU.points) * 2 * np.dtype(np.int32).itemsize,
                None,
                GL_DYNAMIC_READ,
            )
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, project_samples_GPU.point_buffer)
            glBufferData(GL_SHADER_STORAGE_BUFFER, point_data.nbytes, point_data, GL_STATIC_DRAW)
            
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, project_samples_GPU.coordinate_buffer)
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, project_samples_GPU.point_buffer)
        glBindTexture(GL_TEXTURE_2D, depth_texture)

        glUseProgram(project_samples_GPU.program)
        matrix_location = glGetUniformLocation(project_samples_GPU.program, "uExtrinsics")
        glUniformMatrix4fv(matrix_location, 1, GL_FALSE, glm.value_ptr(camera_matrix))
        glUniform1i(glGetUniformLocation(project_samples_GPU.program, "uDepthMap"), 0)
        glUniform2i(glGetUniformLocation(project_samples_GPU.program, "uResolution"), width, height)
        glUniform1ui(glGetUniformLocation(project_samples_GPU.program, "uPointCount"), len(project_samples_GPU.points))
        for name, value in (
            ("uFocalLength", focal),
            ("uCx", cx),
            ("uCy", cy),
            ("uK1", k1),
            ("uK2", k2),
            ("uK3", k3),
            ("uK4", k4),
            ("uP1", p1),
            ("uP2", p2),
            ("uB1", b1),
            ("uB2", b2),
            ("uNear", near),
            ("uFar", far),
        ):
            glUniform1f(glGetUniformLocation(project_samples_GPU.program, name), value)

        glDispatchCompute(
            (len(project_samples_GPU.points) + _WORKGROUP_SIZE - 1) // _WORKGROUP_SIZE,
            1,
            1,
        )
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT)

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, project_samples_GPU.coordinate_buffer)
        result = glGetBufferSubData(
            GL_SHADER_STORAGE_BUFFER,
            0,
            len(project_samples_GPU.points) * 2 * np.dtype(np.int32).itemsize,
        )
        return np.frombuffer(result, dtype=np.int32).reshape((-1, 2)).copy()
    finally:
        glUseProgram(previous_program)
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, previous_storage_binding)
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, previous_point_binding)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, previous_storage_buffer)
        glBindTexture(GL_TEXTURE_2D, previous_texture)
        glActiveTexture(previous_active_texture)
        #glDeleteBuffers(2, [project_samples_GPU.point_buffer, project_samples_GPU.coordinate_buffer])
        #glDeleteProgram(project_samples_GPU.program)

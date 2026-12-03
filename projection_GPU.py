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

    float ndcDepth = ((uNear + uFar) / (uFar - uNear) * point.z - 2.0 * uFar * uNear / (uFar - uNear)) / point.z;
    float depth = ndcDepth * 0.5 + 0.5;
     if (depth < 0.0 || depth > 1.0) {
        return;
    } 

    // DEBUG. REMOVE LATER
    //float _near = 0.0308458995819091;
    //ndcDepth = ((_near + uFar) / (uFar - _near) * point.z - 2.0 * uFar * _near / (uFar - _near)) / point.z;
    
    float sceneDepth = texelFetch(uDepthMap, pixel, 0).r;
    if (depth <= sceneDepth + 0.001) {
        coordinates[pointIndex] = pixel;
    }
}
"""

_FILTER_PROJECTED_SAMPLES_SHADER = """
#version 430 core
layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer InputCoordinates {
    ivec2 inputCoordinates[];
};
layout(std430, binding = 1) writeonly buffer FilteredCoordinates {
    ivec2 filteredCoordinates[];
};
layout(std430, binding = 2) writeonly buffer SourceIndices {
    uint sourceIndices[];
};
layout(std430, binding = 3) buffer ValidCount {
    uint validCount;
};

uniform uint uPointCount;

void main() {
    uint inputIndex = gl_GlobalInvocationID.x;
    if (inputIndex >= uPointCount) {
        return;
    }

    ivec2 coordinate = inputCoordinates[inputIndex];
    if (all(equal(coordinate, ivec2(-1, -1)))) {
        return;
    }

    uint outputIndex = atomicAdd(validCount, 1);
    filteredCoordinates[outputIndex] = coordinate;
    sourceIndices[outputIndex] = inputIndex;
}
"""

_NEAR_FAR_SHADER = """
#version 430 core
layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer SamplePoints {
    vec4 points[];
};
layout(std430, binding = 1) writeonly buffer WorkgroupRanges {
    vec2 ranges[];
};

uniform mat4 uCameraMatrix;
uniform uint uPointCount;

shared vec2 partialRanges[256];
const float MAX_FLOAT = 3.402823e38;

void main() {
    uint pointIndex = gl_GlobalInvocationID.x;
    uint localIndex = gl_LocalInvocationID.x;

    if (pointIndex < uPointCount) {
        float z = (uCameraMatrix * points[pointIndex]).z;
        partialRanges[localIndex] = z > 0.0
            ? vec2(z, z)
            : vec2(MAX_FLOAT, -MAX_FLOAT);
    } else {
        partialRanges[localIndex] = vec2(MAX_FLOAT, -MAX_FLOAT);
    }
    barrier();

    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (localIndex < stride) {
            partialRanges[localIndex].x = min(
                partialRanges[localIndex].x,
                partialRanges[localIndex + stride].x
            );
            partialRanges[localIndex].y = max(
                partialRanges[localIndex].y,
                partialRanges[localIndex + stride].y
            );
        }
        barrier();
    }

    if (localIndex == 0) {
        ranges[gl_WorkGroupID.x] = partialRanges[0];
    }
}
"""

_REDUCE_NEAR_FAR_SHADER = """
#version 430 core
layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer WorkgroupRanges {
    vec2 ranges[];
};
layout(std430, binding = 1) writeonly buffer NearFarResult {
    vec2 nearFar;
};

uniform uint uRangeCount;

shared vec2 partialRanges[256];
const float MAX_FLOAT = 3.402823e38;

void main() {
    uint localIndex = gl_LocalInvocationID.x;
    float minZ = MAX_FLOAT;
    float maxZ = -MAX_FLOAT;
    for (uint rangeIndex = localIndex; rangeIndex < uRangeCount; rangeIndex += 256) {
        minZ = min(minZ, ranges[rangeIndex].x);
        maxZ = max(maxZ, ranges[rangeIndex].y);
    }
    partialRanges[localIndex] = vec2(minZ, maxZ);
    barrier();

    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (localIndex < stride) {
            partialRanges[localIndex].x = min(
                partialRanges[localIndex].x,
                partialRanges[localIndex + stride].x
            );
            partialRanges[localIndex].y = max(
                partialRanges[localIndex].y,
                partialRanges[localIndex + stride].y
            );
        }
        barrier();
    }

    if (localIndex == 0) {
        nearFar = partialRanges[0];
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


def filter_projected_samples_GPU(projected_samples):
    """Return valid projected coordinates and their original row indices."""
    coordinates = np.asarray(projected_samples, dtype=np.int32)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("projected_samples must have shape (N, 2)")
    if not len(coordinates):
        return coordinates.copy(), np.empty(0, dtype=np.int32)

    coordinates = np.ascontiguousarray(coordinates)
    if not hasattr(filter_projected_samples_GPU, "program"):
        filter_projected_samples_GPU.program = compileProgram(
            compileShader(_FILTER_PROJECTED_SAMPLES_SHADER, GL_COMPUTE_SHADER)
        )
        filter_projected_samples_GPU.input_buffer = glGenBuffers(1)
        filter_projected_samples_GPU.coordinate_buffer = glGenBuffers(1)
        filter_projected_samples_GPU.index_buffer = glGenBuffers(1)
        filter_projected_samples_GPU.count_buffer = glGenBuffers(1)

    previous_program = glGetIntegerv(GL_CURRENT_PROGRAM)
    previous_storage_buffer = glGetIntegerv(GL_SHADER_STORAGE_BUFFER_BINDING)
    previous_bindings = [
        glGetIntegeri_v(GL_SHADER_STORAGE_BUFFER_BINDING, binding)
        for binding in range(4)
    ]

    try:
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, filter_projected_samples_GPU.input_buffer)
        glBufferData(GL_SHADER_STORAGE_BUFFER, coordinates.nbytes, coordinates, GL_STATIC_DRAW)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, filter_projected_samples_GPU.coordinate_buffer)
        glBufferData(
            GL_SHADER_STORAGE_BUFFER,
            coordinates.nbytes,
            None,
            GL_DYNAMIC_READ,
        )
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, filter_projected_samples_GPU.index_buffer)
        glBufferData(
            GL_SHADER_STORAGE_BUFFER,
            len(coordinates) * np.dtype(np.uint32).itemsize,
            None,
            GL_DYNAMIC_READ,
        )
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, filter_projected_samples_GPU.count_buffer)
        glBufferData(
            GL_SHADER_STORAGE_BUFFER,
            np.dtype(np.uint32).itemsize,
            np.zeros(1, dtype=np.uint32),
            GL_DYNAMIC_COPY,
        )

        for binding, buffer in enumerate((
            filter_projected_samples_GPU.input_buffer,
            filter_projected_samples_GPU.coordinate_buffer,
            filter_projected_samples_GPU.index_buffer,
            filter_projected_samples_GPU.count_buffer,
        )):
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, binding, buffer)

        glUseProgram(filter_projected_samples_GPU.program)
        glUniform1ui(
            glGetUniformLocation(filter_projected_samples_GPU.program, "uPointCount"),
            len(coordinates),
        )
        glDispatchCompute((len(coordinates) + _WORKGROUP_SIZE - 1) // _WORKGROUP_SIZE, 1, 1)
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT)

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, filter_projected_samples_GPU.count_buffer)
        valid_count = int(np.frombuffer(
            glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, np.dtype(np.uint32).itemsize),
            dtype=np.uint32,
        )[0])
        if valid_count == 0:
            return np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.int32)

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, filter_projected_samples_GPU.coordinate_buffer)
        filtered_coordinates = np.frombuffer(
            glGetBufferSubData(
                GL_SHADER_STORAGE_BUFFER,
                0,
                valid_count * 2 * np.dtype(np.int32).itemsize,
            ),
            dtype=np.int32,
        ).reshape((-1, 2)).copy()
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, filter_projected_samples_GPU.index_buffer)
        source_indices = np.frombuffer(
            glGetBufferSubData(
                GL_SHADER_STORAGE_BUFFER,
                0,
                valid_count * np.dtype(np.uint32).itemsize,
            ),
            dtype=np.uint32,
        ).astype(np.int32)
        return filtered_coordinates, source_indices
    finally:
        glUseProgram(previous_program)
        for binding, buffer in enumerate(previous_bindings):
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, binding, buffer)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, previous_storage_buffer)


def compute_near_far_GPU(samples, camera_matrix):
    """Return the minimum and maximum camera-space Z values for the samples."""
    points = _sample_positions(samples)
    if not len(points):
        raise ValueError("samples must contain at least one point")

    point_data = np.ones((len(points), 4), dtype=np.float32)
    point_data[:, :3] = points
    workgroup_count = (len(points) + _WORKGROUP_SIZE - 1) // _WORKGROUP_SIZE

    if not hasattr(compute_near_far_GPU, "program"):
        compute_near_far_GPU.program = compileProgram(
            compileShader(_NEAR_FAR_SHADER, GL_COMPUTE_SHADER)
        )
        compute_near_far_GPU.reduce_program = compileProgram(
            compileShader(_REDUCE_NEAR_FAR_SHADER, GL_COMPUTE_SHADER)
        )
        compute_near_far_GPU.point_buffer = glGenBuffers(1)
        compute_near_far_GPU.range_buffer = glGenBuffers(1)
        compute_near_far_GPU.result_buffer = glGenBuffers(1)

    import glm

    previous_program = glGetIntegerv(GL_CURRENT_PROGRAM)
    previous_storage_buffer = glGetIntegerv(GL_SHADER_STORAGE_BUFFER_BINDING)
    previous_bindings = [
        glGetIntegeri_v(GL_SHADER_STORAGE_BUFFER_BINDING, binding)
        for binding in range(2)
    ]

    try:
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, compute_near_far_GPU.point_buffer)
        glBufferData(
            GL_SHADER_STORAGE_BUFFER,
            point_data.nbytes,
            point_data,
            GL_STATIC_DRAW,
        )
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, compute_near_far_GPU.range_buffer)
        glBufferData(
            GL_SHADER_STORAGE_BUFFER,
            workgroup_count * 2 * np.dtype(np.float32).itemsize,
            None,
            GL_DYNAMIC_READ,
        )
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, compute_near_far_GPU.result_buffer)
        glBufferData(
            GL_SHADER_STORAGE_BUFFER,
            2 * np.dtype(np.float32).itemsize,
            None,
            GL_DYNAMIC_READ,
        )

        glBindBufferBase(
            GL_SHADER_STORAGE_BUFFER,
            0,
            compute_near_far_GPU.point_buffer,
        )
        glBindBufferBase(
            GL_SHADER_STORAGE_BUFFER,
            1,
            compute_near_far_GPU.range_buffer,
        )
        glUseProgram(compute_near_far_GPU.program)
        glUniformMatrix4fv(
            glGetUniformLocation(compute_near_far_GPU.program, "uCameraMatrix"),
            1,
            GL_FALSE,
            glm.value_ptr(camera_matrix),
        )
        glUniform1ui(
            glGetUniformLocation(compute_near_far_GPU.program, "uPointCount"),
            len(points),
        )
        glDispatchCompute(workgroup_count, 1, 1)
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT)

        glBindBufferBase(
            GL_SHADER_STORAGE_BUFFER,
            0,
            compute_near_far_GPU.range_buffer,
        )
        glBindBufferBase(
            GL_SHADER_STORAGE_BUFFER,
            1,
            compute_near_far_GPU.result_buffer,
        )
        glUseProgram(compute_near_far_GPU.reduce_program)
        glUniform1ui(
            glGetUniformLocation(compute_near_far_GPU.reduce_program, "uRangeCount"),
            workgroup_count,
        )
        glDispatchCompute(1, 1, 1)
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT)

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, compute_near_far_GPU.result_buffer)
        result = glGetBufferSubData(
            GL_SHADER_STORAGE_BUFFER,
            0,
            2 * np.dtype(np.float32).itemsize,
        )
        near_z, far_z = np.frombuffer(result, dtype=np.float32)
        if far_z <= 0.0:
            raise ValueError("samples must include a point with positive camera-space Z")
        return float(near_z), float(far_z)
    finally:
        glUseProgram(previous_program)
        for binding, buffer in enumerate(previous_bindings):
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, binding, buffer)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, previous_storage_buffer)


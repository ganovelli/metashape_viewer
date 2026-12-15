import  gpu_state
import numpy as np
import wgpu
import wgpu_texture
from dataclasses import dataclass, field


@dataclass
class Renderable:
    def __init__(self, vertices, faces, vertex_normals, tcoord, vertex_colors, texture=None):
       
        self.vertex_buffers : dict[int, wgpu.GPUBuffer] = {}  # {slot: buffer}

        self.n_verts = len(vertices) 
        self.n_faces = len(faces) 
        self.index_buffer = None
        self.index_format = wgpu.IndexFormat.uint32

        self.texture = texture if texture is not None else wgpu_texture.Texture()  # Use provided texture or create a default one
        self.sampler = wgpu_texture.Sampler()  # Create a default sampler

        if faces is not None and self.n_faces > 0:
            faces_arr = np.ascontiguousarray(faces, dtype=np.uint32)
            self.index_buffer = gpu_state.gs.device.create_buffer_with_data(
                data=faces_arr,
                usage=wgpu.BufferUsage.INDEX | wgpu.BufferUsage.COPY_DST,
            )

        if vertices is not None and self.n_verts > 0:
            verts_arr = np.ascontiguousarray(vertices, dtype=np.float32)
            self.vertex_buffers[0] = gpu_state.gs.device.create_buffer_with_data(
                data=verts_arr,
                usage=wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.COPY_DST,
            )
        
        if vertex_normals is not None and self.n_verts > 0:
            verts_arr = np.ascontiguousarray(vertex_normals, dtype=np.float32)
            self.vertex_buffers[1] = gpu_state.gs.device.create_buffer_with_data(
                data=verts_arr,
                usage=wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.COPY_DST,
            )
 
        if tcoord is not None and self.n_verts > 0:
            verts_arr = np.ascontiguousarray(tcoord, dtype=np.float32)
            self.vertex_buffers[2] = gpu_state.gs.device.create_buffer_with_data(
                data=verts_arr,
                usage=wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.COPY_DST,
            )

        if vertex_colors is not None and self.n_verts > 0:
            verts_arr = np.ascontiguousarray(vertex_colors, dtype=np.float32)
            self.vertex_buffers[3] = gpu_state.gs.device.create_buffer_with_data(
                data=verts_arr,
                usage=wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.COPY_DST,
            )

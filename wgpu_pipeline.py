    
import wgpu
import gpu_state
import pathlib
from typing import Literal
from wgpu_renderable import Renderable

pipeline_basic: wgpu.GPURenderPipeline | None = None
pipeline_texture: wgpu.GPURenderPipeline | None = None
pipeline_vertex_color: wgpu.GPURenderPipeline | None = None


def init_pipelines():
    global pipeline_basic, pipeline_texture, pipeline_vertex_color
    
    source = pathlib.Path("shaders/wgpu_mesh_shader.wgsl").read_text(encoding="utf-8")
    shader = gpu_state.gs.device.create_shader_module(code=source)
    position_layout = {
        "array_stride": 3 * 4,
        "step_mode": wgpu.VertexStepMode.vertex,
        "attributes": [
            {
                "format": wgpu.VertexFormat.float32x3,
                "offset": 0,
                "shader_location": 0,
            }
        ],
    }
    normal_layout = {
        "array_stride": 3 * 4,
        "step_mode": wgpu.VertexStepMode.vertex,
        "attributes": [
            {
                "format": wgpu.VertexFormat.float32x3,
                "offset": 0,
                "shader_location": 1,
            }
        ],
    }
    texture_layout = {
        "array_stride": 2 * 4,
        "step_mode": wgpu.VertexStepMode.vertex,
        "attributes": [
            {
                "format": wgpu.VertexFormat.float32x2,
                "offset": 0,
                "shader_location": 2,
            }
        ],
    }
    color_layout = {
        "array_stride": 4 * 4,
        "step_mode": wgpu.VertexStepMode.vertex,
        "attributes": [
            {
                "format": wgpu.VertexFormat.float32x4,
                "offset": 0,
                "shader_location": 3,
            }
        ],
    }

    def create_pipeline(label, vs_entry_point, fs_entry_point, vertex_buffers):
        return gpu_state.gs.device.create_render_pipeline(
            label=label,
            layout="auto",
            vertex={
                "module": shader,
                "entry_point": vs_entry_point,
                "buffers": vertex_buffers,
            },
            fragment={
                "module": shader,
                "entry_point": fs_entry_point,
                "targets": [{"format": gpu_state.gs.format}],
            },
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
            depth_stencil={
                "format": "depth32float",
                "depth_write_enabled": True,
                "depth_compare": "less",
            },
        )

    pipeline_basic = create_pipeline("pipeline_basic", "vs_main_basic", "fs_main_basic", [position_layout, normal_layout])
    pipeline_texture = create_pipeline("pipeline_texture", "vs_main_textured", "fs_main_textured", [position_layout, normal_layout, texture_layout])
    pipeline_vertex_color = create_pipeline("pipeline_vertex_color", "vs_main_colored", "fs_main_colored", [position_layout, normal_layout, color_layout])
    

def create_group(
    renderable: Renderable,
    uniform_buffer: wgpu.GPUBuffer,
    pipeline_type: Literal["pipeline_basic", "pipeline_texture", "pipeline_vertex_color"],
) -> wgpu.GPUBindGroup:
    if gpu_state.gs is None:
        raise RuntimeError("GPU state must be initialized before creating bind groups")

    def uniform_entry():
        return {
            "binding": 0,
            "resource": {
                "buffer": uniform_buffer,
                "offset": 0,
                "size": uniform_buffer.size,
            },
        }

    device = gpu_state.gs.device
    if pipeline_type == "pipeline_basic":
        pipeline = pipeline_basic
        entries = [uniform_entry()]
    elif pipeline_type == "pipeline_texture":
        pipeline = pipeline_texture
        entries = [
            uniform_entry(),
            {"binding": 1, "resource": renderable.texture.view},
            {"binding": 2, "resource": renderable.sampler.sampler},
        ]
    elif pipeline_type == "pipeline_vertex_color":
        pipeline = pipeline_vertex_color
        entries = [uniform_entry()]
    else:
        raise ValueError(f"Unsupported pipeline type: {pipeline_type!r}")

    if pipeline is None:
        raise RuntimeError(f"The {pipeline_type} pipeline has not been initialized")

    return device.create_bind_group(
        layout=pipeline.get_bind_group_layout(0),
        entries=entries,
    )


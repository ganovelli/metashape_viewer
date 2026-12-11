    
import wgpu
import gpu_state
from renderable import shader
import pathlib

def init_pipelines():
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

    def create_pipeline(vs_entry_point,fs_entry_point, vertex_buffers):
        return gpu_state.gs.device.create_render_pipeline(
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
        )

    pipeline_basic = create_pipeline("vs_main_basic", "fs_main_basic", [position_layout, normal_layout])
    pipeline_texture = create_pipeline("vs_main_textured", "fs_main_textured", [position_layout, normal_layout, texture_layout])
    pipeline_vertex_color = create_pipeline("vs_main_colored", "fs_main_colored", [position_layout, normal_layout, color_layout])
    

    return pipeline_basic, pipeline_texture, pipeline_vertex_color

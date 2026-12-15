from typing import Literal

import wgpu

import wgpu_pipeline
from wgpu_renderable import Renderable


def renderer(
    render_pass: wgpu.GPURenderPassEncoder,
    renderable: Renderable,
    uniform_buffer: wgpu.GPUBuffer,
    pipeline_name: Literal[
        "pipeline_basic",
        "pipeline_texture",
        "pipeline_vertex_color",
    ],
) -> None:
    """Set the pipeline and mesh buffers, then issue an indexed draw.

    The caller must set the bind group before calling this function.
    """
    if pipeline_name == "pipeline_basic":
        pipeline = wgpu_pipeline.pipeline_basic
        vertex_slots = (0, 1)
    elif pipeline_name == "pipeline_texture":
        pipeline = wgpu_pipeline.pipeline_texture
        vertex_slots = (0, 1, 2)
    elif pipeline_name == "pipeline_vertex_color":
        pipeline = wgpu_pipeline.pipeline_vertex_color
        vertex_slots = (0, 1, 3)
    else:
        raise ValueError(f"Unsupported pipeline name: {pipeline_name!r}")

    if pipeline is None:
        raise RuntimeError(f"{pipeline_name} has not been initialized")
    if renderable.index_buffer is None:
        raise ValueError("Renderable has no index buffer")

    missing_slots = [slot for slot in vertex_slots if slot not in renderable.vertex_buffers]
    if missing_slots:
        raise ValueError(
            f"{pipeline_name} requires vertex buffer slot(s): {missing_slots}"
        )
    bind_group = wgpu_pipeline.create_group(renderable,uniform_buffer,pipeline_name)
    render_pass.set_bind_group(0, bind_group)
    render_pass.set_pipeline(pipeline)
    for i,slot in enumerate(vertex_slots):
        render_pass.set_vertex_buffer(i, renderable.vertex_buffers[slot])
    render_pass.set_index_buffer(renderable.index_buffer, renderable.index_format)
    render_pass.draw_indexed(renderable.n_faces * 3)
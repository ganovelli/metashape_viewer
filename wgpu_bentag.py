import numpy as np
import wgpu
from imgui_bundle import imgui
from rendercanvas.auto import loop
from tkinter import filedialog


import gpu_state
from renderable import shader
 
import wgpu_shaders 
import wgpu_mesh_loader as ml
from  wgpu_texture import Texture 
from wgpu_renderable import Renderable 
import pathlib

# x, y, r, g, b
vertices = np.array([
    [ -0.6,  0.6,  0.0],
    [-0.6, -0.6, 0.0],
    [ 0.6, -0.6, 0.0],
], dtype=np.float32)

def main():
    
    gpu_state.gs = gpu_state.create_gpu_state("Bentag", (800, 600), with_imgui=True)
    source = pathlib.Path("shaders/wgpu_mesh_shader.wgsl").read_text(encoding="utf-8")
    shader = gpu_state.gs.device.create_shader_module(code=source)
    pipeline = gpu_state.gs.device.create_render_pipeline(
           layout="auto",
           vertex={
               "module": shader,
               "entry_point": "vs_main",
               "buffers": [
                   # Buffer 0: vertex positions (vec3<f32>)
                   {
                       "array_stride": 3 * 4,
                       "step_mode": wgpu.VertexStepMode.vertex,
                       "attributes": [
                           {
                               "format": wgpu.VertexFormat.float32x3,
                               "offset": 0,
                               "shader_location": 0,
                           }
                       ],
                   },
                   # Buffer 1: texture coordinates / UVs (vec2<f32>)
                   {
                       "array_stride": 2 * 4,
                       "step_mode": wgpu.VertexStepMode.vertex,
                       "attributes": [
                           {
                               "format": wgpu.VertexFormat.float32x2,
                               "offset": 0,
                               "shader_location": 1,
                           }
                       ],
                   },
               ],
           },
           fragment={
               "module": shader,
               "entry_point": "fs_main",
               "targets": [{"format": gpu_state.gs.format}],
           },
           primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
           )

    r_mesh = None
    bind_group = None

    def draw_menu():
        nonlocal bind_group
        nonlocal r_mesh
        nonlocal pipeline

        if imgui.begin_main_menu_bar():
            if imgui.begin_menu("Menu"):
                if imgui.menu_item_simple("Load mesh"):
                    mesh_path = filedialog.askopenfilename(
                        title="Load mesh",
                        filetypes=[
                            ("Mesh files", "*.obj *.ply *.stl"),
                            ("All files", "*.*"),
                        ],
                    )
                    if mesh_path:
                        print(f"Selected mesh: {mesh_path}")
                        vertices, faces, vertex_normals, tcoord, vertex_colors, bbox_min,bbox_max,texture = ml.load_mesh(mesh_path) 
                        r_mesh = Renderable(vertices, faces, vertex_normals, tcoord, vertex_colors, bbox_min, bbox_max)
                        bind_group = gpu_state.gs.device.create_bind_group(
                            layout=pipeline.get_bind_group_layout(0),
                            entries=[
                                {
                                    "binding": 0,
                                    "resource": {
                                        "buffer": uniform_buffer,
                                        "offset": 0,
                                        "size": uniform_buffer.size,  # 64 bytes
                                    },
                                },
                                {"binding": 1, "resource": r_mesh.texture.view},
                                {"binding": 2, "resource": Texture.Sampler()},
                            ],
                        )
                        
                imgui.end_menu()
            imgui.end_main_menu_bar()

    gpu_state.gs.imgui_renderer.set_gui(draw_menu)

    vertex_buffer = gpu_state.gs.device.create_buffer_with_data(
        data=vertices.tobytes(),
        usage=wgpu.BufferUsage.VERTEX,
    )

    mvp =  np.eye(4, dtype=np.float32)

    uniform_buffer = gpu_state.gs.device.create_buffer_with_data(
            data=mvp,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
    

    def draw_frame():
        nonlocal r_mesh
        if r_mesh is not None:
            current_texture = gpu_state.gs.context.get_current_texture()
            encoder = gpu_state.gs.device.create_command_encoder()

            render_pass = encoder.begin_render_pass(
                color_attachments=[
                    {
                        "view": current_texture.create_view(),
                        "resolve_target": None,
                        "clear_value": (0.1, 0.1, 0.12, 1.0),
                        "load_op": wgpu.LoadOp.clear,
                        "store_op": wgpu.StoreOp.store,
                    }
                ]
            )
            render_pass.set_pipeline(pipeline)
            render_pass.set_bind_group(0, bind_group)
            render_pass.set_vertex_buffer(0, r_mesh.vertex_buffers[0])
            render_pass.set_index_buffer(r_mesh.index_buffer, r_mesh.index_format)
            render_pass.draw_indexed(r_mesh.n_faces * 3)

            render_pass.end()

            gpu_state.gs.device.queue.submit([encoder.finish()])

        gpu_state.gs.imgui_renderer.render()

    def on_key_down(_event):
        print("ok")

    gpu_state.gs.canvas.add_event_handler(on_key_down, "key_down")
    gpu_state.gs.canvas.request_draw(draw_frame)
    loop.run()


if __name__ == "__main__":
    main()
import numpy as np
#from sklearn import pipeline
import wgpu
from imgui_bundle import imgui
from rendercanvas.auto import loop
from tkinter import filedialog


import gpu_state
 

import wgpu_mesh_loader as ml
from  wgpu_texture import Texture 
from wgpu_renderable import Renderable 
import wgpu_pipeline
import pathlib

def main():

        

    gpu_state.gs = gpu_state.create_gpu_state("Bentag", (800, 600), with_imgui=True)
    wgpu_pipeline.init_pipelines()
    
    r_mesh = None
    bind_group = None
    pipeline = None
    vertex_buffer = None
    normal_buffer = None
    bind_group = None

    def draw_menu():
        nonlocal bind_group
        nonlocal r_mesh
        nonlocal pipeline
        nonlocal vertex_buffer
        nonlocal normal_buffer
        nonlocal bind_group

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

                        #pipeline =  wgpu_pipeline.pipeline_basic
                        #bind_group = wgpu_pipeline.create_group(r_mesh,uniform_buffer,"basic")

                        pipeline =  wgpu_pipeline.pipeline_vertex_color
                        bind_group = wgpu_pipeline.create_group(r_mesh,uniform_buffer,"vertex_color")

                imgui.end_menu()
            imgui.end_main_menu_bar()

    gpu_state.gs.imgui_renderer.set_gui(draw_menu)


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
            render_pass.set_vertex_buffer(1, r_mesh.vertex_buffers[1])
            render_pass.set_vertex_buffer(2, r_mesh.vertex_buffers[3])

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
import numpy as np
import np3d

import wgpu
from imgui_bundle import imgui
from rendercanvas.auto import loop
from tkinter import filedialog


import gpu_state
import wgpu_trackball 

import wgpu_mesh_loader as ml
from  wgpu_texture import Texture 
from wgpu_renderable import Renderable 
import wgpu_pipeline
import wgpu_mesh_render
import pathlib

def main():

    gpu_state.gs = gpu_state.create_gpu_state("Bentag", (800, 600), with_imgui=True)
    width,height =  gpu_state.gs.canvas.get_physical_size()
    width_l,height_l = gpu_state.gs.canvas.get_logical_size()

    wgpu_pipeline.init_pipelines()
    
    r_mesh = None
    bind_group = None
    pipeline = None
    vertex_buffer = None
    normal_buffer = None
    bind_group = None
    transform_matrix = np3d.identity()
    trackball = wgpu_trackball.Trackball()
    trackball.reset()
    proj_matrix = None
    view_matrix = None
    depth_texture = None
    depth_size = None
    px, py = 0, 0

    def draw_menu():
        nonlocal bind_group
        nonlocal r_mesh
        nonlocal pipeline
        nonlocal vertex_buffer
        nonlocal normal_buffer
        nonlocal bind_group
        nonlocal transform_matrix
     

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
                        vertices, faces, vertex_normals, tcoord, vertex_colors, bbox_min,bbox_max,texture = ml.load_mesh(mesh_path,["model0.tif"]) 
                        r_mesh = Renderable(vertices, faces, vertex_normals, tcoord, vertex_colors, texture)
                        transform_matrix = np3d.transform_to_unit_box(bbox_min, bbox_max)
                imgui.end_menu()
            imgui.end_main_menu_bar()

    gpu_state.gs.imgui_renderer.set_gui(draw_menu)



    

    def draw_frame():
        nonlocal r_mesh
        nonlocal transform_matrix
        nonlocal proj_matrix
        nonlocal view_matrix
        nonlocal depth_texture
        nonlocal depth_size
        nonlocal px
        nonlocal py
        nonlocal width
        nonlocal height

        if r_mesh is not None:
            current_texture = gpu_state.gs.context.get_current_texture()
            width, height = map(int, gpu_state.gs.canvas.get_physical_size())
            if depth_size != (width, height):
                depth_texture = gpu_state.gs.device.create_texture(
                    size=(width, height, 1),
                    format="depth32float",
                    usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
                    sample_count=1
                )
                depth_size = (width, height)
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
                ],
                depth_stencil_attachment={
                    "view": depth_texture.create_view(),
                    "depth_clear_value": 1.0,
                    "depth_load_op": wgpu.LoadOp.clear,
                    "depth_store_op": wgpu.StoreOp.store,
                },
            )
            proj_matrix = np3d.frustum(-1.0, 1.0, 1.0, -1.0, 2.0, 10.0)
            view_matrix = np3d.look_at([0,0,5],[0,0,0],[0,1,0])
            mvp = proj_matrix @ view_matrix @ trackball.matrix() @ transform_matrix
            mvp = np.ascontiguousarray(mvp.T, dtype=np.float32).tobytes()
            uniform_buffer = gpu_state.gs.device.create_buffer_with_data(
                    data=mvp,
                    usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
                )
            #wgpu_mesh_render.renderer(render_pass, r_mesh, uniform_buffer, "pipeline_vertex_color") 
            wgpu_mesh_render.renderer(render_pass, r_mesh, uniform_buffer, "pipeline_basic") 
            render_pass.end()

            
            #depth read back
            # Read back depth_texture (assumes depth32float, COPY_SRC, sample_count=1)
            width, height = depth_texture.size[0], depth_texture.size[1]
            bytes_per_row = ((width * 4 + 255) // 256) * 256  # 4 bytes per float32, 256-byte aligned

            readback_buffer = gpu_state.gs.device.create_buffer(
                size=bytes_per_row * height,
                usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ,
            )

            encoder.copy_texture_to_buffer(
                {"texture": depth_texture, "aspect": "depth-only"},
                {"buffer": readback_buffer, "bytes_per_row": bytes_per_row},
                (width, height, 1),
            )

            gpu_state.gs.device.queue.submit([encoder.finish()])

            readback_buffer.map(wgpu.MapMode.READ, 0, readback_buffer.size)
            data = readback_buffer.read_mapped(copy=True)
            readback_buffer.unmap()

            depth_map = np.frombuffer(data, dtype=np.float32).reshape((height, bytes_per_row // 4))[:, :width]
        
            depth_value = float(depth_map[py, px])
            print(f"Depth value at pixel ({px}, {py}): {depth_value}")

        gpu_state.gs.imgui_renderer.render()


    def on_key_down(_event):
        print("key down")

    def on_mouse_down(_event):
        nonlocal trackball
        nonlocal proj_matrix
        nonlocal view_matrix
        nonlocal width
        nonlocal height
        nonlocal width_l
        nonlocal height_l
        trackball.mouse_press(proj_matrix, view_matrix, _event["x"]/width_l*width, _event["y"]/height_l*height,[0,0,width,height])
    def on_mouse_up(_event):
        nonlocal trackball
        nonlocal proj_matrix
        nonlocal view_matrix
        nonlocal width
        nonlocal height
        trackball.mouse_release()
    def on_mouse_move(_event):
        nonlocal trackball
        nonlocal proj_matrix
        nonlocal view_matrix
        nonlocal width
        nonlocal height
        nonlocal width_l
        nonlocal height_l
        nonlocal px
        nonlocal py
        
        px = int(_event["x"]/width_l*width)
        py = int(_event["y"]/height_l*height)
        trackball.mouse_move(proj_matrix, view_matrix, px, py,[0,0,width,height])
    def on_mouse_wheel(_event):
        nonlocal trackball
        nonlocal proj_matrix
        nonlocal view_matrix
        trackball.mouse_wheel(0,_event["dy"])
    def on_double_click(_event):
        nonlocal trackball
        nonlocal proj_matrix
        nonlocal view_matrix
        trackball.reset()    


    gpu_state.gs.canvas.add_event_handler(on_key_down, "key_down")
    gpu_state.gs.canvas.add_event_handler(on_mouse_down, "pointer_down")
    gpu_state.gs.canvas.add_event_handler(on_mouse_up, "pointer_up")
    gpu_state.gs.canvas.add_event_handler(on_mouse_move, "pointer_move")
    gpu_state.gs.canvas.add_event_handler(on_mouse_wheel, "wheel")
    gpu_state.gs.canvas.add_event_handler(on_double_click, "double_click")

    gpu_state.gs.canvas.request_draw(draw_frame)



    loop.run()


if __name__ == "__main__":
    main()
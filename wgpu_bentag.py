import numpy as np
import np3d

import glfw
import wgpu
from imgui_bundle import imgui
from rendercanvas.auto import loop
from tkinter import filedialog


import gpu_state
import wgpu_trackball

import wgpu_mesh_loader as ml
from wgpu_texture import Texture
from wgpu_renderable import Renderable
import wgpu_pipeline
import wgpu_mesh_render
import pathlib

import wgpu_utils


class BentagApp:
    def __init__(self):
        gpu_state.gs = gpu_state.create_gpu_state("Bentag", (800, 600), with_imgui=True)
        self.gs = gpu_state.gs
        self.width, self.height = self.gs.canvas.get_physical_size()
        self.width_l, self.height_l = self.gs.canvas.get_logical_size()

        wgpu_pipeline.init_pipelines()

        self.r_mesh = None
        self.bind_group = None
        self.pipeline = None
        self.vertex_buffer = None
        self.normal_buffer = None
        self.transform_matrix = np3d.identity()
        self.trackball = wgpu_trackball.Trackball()
        self.trackball.reset()
        self.drag_action = "rotate"
        self.proj_matrix = None
        self.view_matrix = None
        self.depth_texture = None
        self.depth_size = None
        self.px, self.py = 0, 0
        self.picked_depth = None

        self.gs.imgui_renderer.set_gui(self.draw_menu)

        self.gs.canvas.add_event_handler(self.on_key_down, "key_down")
        self.gs.canvas.add_event_handler(self.on_mouse_down, "pointer_down")
        self.gs.canvas.add_event_handler(self.on_mouse_up, "pointer_up")
        self.gs.canvas.add_event_handler(self.on_mouse_move, "pointer_move")
        self.gs.canvas.add_event_handler(self.on_mouse_wheel, "wheel")
        self.gs.canvas.add_event_handler(self.on_double_click, "double_click")

        self.gs.canvas.request_draw(self.draw_frame)

    def draw_menu(self):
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
                        (
                            vertices,
                            faces,
                            vertex_normals,
                            tcoord,
                            vertex_colors,
                            bbox_min,
                            bbox_max,
                            texture,
                        ) = ml.load_mesh(mesh_path, ["model0.tif"])
                        self.r_mesh = Renderable(
                            vertices, faces, vertex_normals, tcoord, vertex_colors, texture
                        )
                        self.transform_matrix = np3d.transform_to_unit_box(bbox_min, bbox_max)
                imgui.end_menu()
            imgui.end_main_menu_bar()

    def draw_frame(self):
        if self.r_mesh is not None:
            current_texture = self.gs.context.get_current_texture()
            self.width, self.height = map(int, self.gs.canvas.get_physical_size())
            if self.depth_size != (self.width, self.height):
                self.depth_texture = self.gs.device.create_texture(
                    size=(self.width, self.height, 1),
                    format="depth32float",
                    usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
                    sample_count=1,
                )
                self.depth_size = (self.width, self.height)
            encoder = self.gs.device.create_command_encoder()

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
                    "view": self.depth_texture.create_view(),
                    "depth_clear_value": 1.0,
                    "depth_load_op": wgpu.LoadOp.clear,
                    "depth_store_op": wgpu.StoreOp.store,
                },
            )
            self.proj_matrix = np3d.frustum(-1.0, 1.0, 1.0, -1.0, 2.0, 10.0)
            self.view_matrix = np3d.look_at([0, 0, 5], [0, 0, 0], [0, 1, 0])
            mvp = self.proj_matrix @ self.view_matrix @ self.trackball.matrix() @ self.transform_matrix
            mvp = np.ascontiguousarray(mvp.T, dtype=np.float32).tobytes()
            uniform_buffer = self.gs.device.create_buffer_with_data(
                data=mvp,
                usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
            )
            # wgpu_mesh_render.renderer(render_pass, self.r_mesh, uniform_buffer, "pipeline_vertex_color")
            wgpu_mesh_render.renderer(render_pass, self.r_mesh, uniform_buffer, "pipeline_basic")
            render_pass.end()

            # Read back the depth texture (depth32float, COPY_SRC, sample_count=1).
            self.width, self.height = self.depth_texture.size[0], self.depth_texture.size[1]
            bytes_per_row = ((self.width * 4 + 255) // 256) * 256

            readback_buffer = self.gs.device.create_buffer(
                size=bytes_per_row * self.height,
                usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ,
            )

            encoder.copy_texture_to_buffer(
                {"texture": self.depth_texture, "aspect": "depth-only"},
                {"buffer": readback_buffer, "bytes_per_row": bytes_per_row},
                (self.width, self.height, 1),
            )

            self.gs.device.queue.submit([encoder.finish()])

            readback_buffer.map(wgpu.MapMode.READ, 0, readback_buffer.size)
            data = readback_buffer.read_mapped(copy=True)
            readback_buffer.unmap()

            depth_map = np.frombuffer(data, dtype=np.float32).reshape(
                (self.height, bytes_per_row // 4)
            )[:, : self.width]

            self.picked_depth = float(depth_map[self.py, self.px])
            print(f"Depth value at pixel ({self.px}, {self.py}): {self.picked_depth}")

        self.gs.imgui_renderer.render()

    def on_key_down(self, _event):
        print("key down")

    def on_mouse_down(self, event):
        modifiers = event.get("modifiers") or ()
        self.drag_action = "translate" if "Control" in modifiers else "rotate"
        self.trackball.mouse_press(
            self.drag_action,
            self.proj_matrix,
            self.view_matrix,
            event["x"] / self.width_l * self.width,
            event["y"] / self.height_l * self.height,
            [0, 0, self.width, self.height],
        )

    def on_mouse_up(self, _event):
        self.trackball.mouse_release()
        self.drag_action = "rotate"

    def on_mouse_move(self, event):
        self.px = int(event["x"] / self.width_l * self.width)
        self.py = int(event["y"] / self.height_l * self.height)
        self.trackball.mouse_move(
            self.drag_action,
            self.proj_matrix,
            self.view_matrix,
            self.px,
            self.py,
            [0, 0, self.width, self.height],
        )

    def on_mouse_wheel(self, event):
        self.trackball.mouse_wheel(0, event["dy"])

    def on_double_click(self, _event):
        p = wgpu_utils.unproject_depth(self.view_matrix, self.proj_matrix, self.px, self.py, self.picked_depth, self.width, self.height)
        self.trackball.reset_center(p)
        glfw.set_cursor_pos(self.gs.canvas._window, self.width / 2, self.height/2)

    def run(self):
        loop.run()


def main():
    app = BentagApp()
    app.run()


if __name__ == "__main__":
    main()

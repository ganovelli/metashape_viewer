from dataclasses import dataclass
from typing import Any, Tuple

import wgpu
from rendercanvas.auto import RenderCanvas


@dataclass
class GPUState:
    canvas: Any
    context: Any
    adapter: Any
    device: Any
    format: str
    imgui_renderer: Any = None

gs: GPUState = None

def create_gpu_state(
    title: str,
    size: Tuple[int, int],
    with_imgui: bool = False,
) -> GPUState:
    canvas = RenderCanvas(title=title, size=size, update_mode="continuous")
    context = canvas.get_wgpu_context()

    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    device = adapter.request_device_sync()
    render_format = context.get_preferred_format(adapter)
    context.configure(device=device, format=render_format)

    imgui_renderer = None
    if with_imgui:
        from wgpu.utils.imgui import ImguiRenderer

        imgui_renderer = ImguiRenderer(device, canvas)

    return GPUState(
        canvas=canvas,
        context=context,
        adapter=adapter,
        device=device,
        format=render_format,
        imgui_renderer=imgui_renderer,
    )

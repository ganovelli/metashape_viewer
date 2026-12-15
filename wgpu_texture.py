from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from PIL import Image
import wgpu
import gpu_state


class Sampler:
    def __init__(self) -> None:
        if gpu_state.gs is None:
            raise RuntimeError("GPU state must be initialized before creating a sampler")
        self.sampler: wgpu.GPUSampler = gpu_state.gs.device.create_sampler(
            label="color_2d_linear_repeat",
            address_mode_u=wgpu.AddressMode.repeat,
            address_mode_v=wgpu.AddressMode.repeat,
            mag_filter=wgpu.FilterMode.linear,
            min_filter=wgpu.FilterMode.linear,
            mipmap_filter=wgpu.MipmapFilterMode.linear,
        )
        
@dataclass
class Texture:
    texture: wgpu.GPUTexture
    view: wgpu.GPUTextureView
    width: int
    height: int
    format: wgpu.TextureFormat

    def __init__(
        self,
        texture: wgpu.GPUTexture | None = None,
        view: wgpu.GPUTextureView | None = None,
        width: int = 1,
        height: int = 1,
        format: wgpu.TextureFormat = wgpu.TextureFormat.rgba8unorm_srgb,
    ) -> None:
        if gpu_state.gs is None:
            raise RuntimeError("GPU state must be initialized before creating a texture")

        if texture is None:
            if view is not None:
                raise ValueError("A texture view cannot be provided without its texture")
            texture = gpu_state.gs.device.create_texture(
                label="default_texture",
                size=(1, 1, 1),
                usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
                dimension=wgpu.TextureDimension.d2,
                format=format,
            )
            width = height = 1

        self.texture = texture
        self.view = view if view is not None else texture.create_view()
        self.width = width
        self.height = height
        self.format = format

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        srgb: bool = True,
        flip_y: bool = False,
        usage: wgpu.TextureUsage = wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        label: str | None = None,
    ) -> "Texture":
        device = gpu_state.gs.device
        queue = device.queue
        file_path = Path(path)

        with Image.open(file_path) as img:
            rgba_img = img.convert("RGBA")
            if flip_y:
                rgba_img = rgba_img.transpose(Image.FLIP_TOP_BOTTOM)
            data = np.ascontiguousarray(np.asarray(rgba_img, dtype=np.uint8))

        height, width, _ = data.shape
        tex_format = (
            wgpu.TextureFormat.rgba8unorm_srgb
            if srgb
            else wgpu.TextureFormat.rgba8unorm
        )
        tex_label = label or file_path.name

        texture = device.create_texture(
            label=tex_label,
            size=(width, height, 1),
            usage=usage,
            dimension=wgpu.TextureDimension.d2,
            format=tex_format,
            mip_level_count=1,
            sample_count=1,
        )
        
        print(data)

        queue.write_texture(
            destination={"texture": texture},
            data=data,
            data_layout={
                "offset": 0,
                "bytes_per_row": width * 4,
                "rows_per_image": height,
            },
            size=(width, height, 1),
        )

        view = texture.create_view(label=f"{tex_label}_view")

        return cls(
            texture=texture,
            view=view,
            width=width,
            height=height,
            format=tex_format,
        )
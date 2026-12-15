
struct Transforms {
    mvp: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> transforms: Transforms;
@group(0) @binding(1) var tex_color: texture_2d<f32>;
@group(0) @binding(2) var tex_sampler: sampler;

struct VertexOutBasic {
    @builtin(position) pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
};

struct VertexOutTextured {
    @builtin(position) pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
};

struct VertexOutColored {
    @builtin(position) pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};


@vertex
fn vs_main_basic(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
) -> VertexOutBasic {
    var out: VertexOutBasic;
    out.pos = transforms.mvp * vec4<f32>(pos, 1.0);
    out.normal = normal;
    return out;
}

@vertex
fn vs_main_textured(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
) -> VertexOutTextured {
    var out: VertexOutTextured;
    out.pos = transforms.mvp * vec4<f32>(pos, 1.0);
    out.normal = normal;
    out.uv = uv;
    return out;
}

@vertex
fn vs_main_colored(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(3) color: vec3<f32>,
) -> VertexOutColored {
    var out: VertexOutColored;
    out.pos = transforms.mvp * vec4<f32>(pos, 1.0);
    out.normal = normal;
    out.color = color;
    return out;
}


@fragment
fn fs_main_basic(in: VertexOutBasic) -> @location(0) vec4<f32> {
    return vec4<f32>(in.normal*0.5 + 0.5, 1.0);
}

@fragment
fn fs_main_textured(in: VertexOutTextured) -> @location(0) vec4<f32> {
   //return vec4<f32>(in.uv[0],in.uv[1],0.0, 1.0);
    return textureSample(tex_color, tex_sampler, in.uv);
}

@fragment
fn fs_main_colored(in: VertexOutColored) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color,1.0);
}

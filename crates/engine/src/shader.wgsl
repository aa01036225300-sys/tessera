// Adaptive Morphing WGSL Shader for NeuroCraft Engine:
// - `VanillaPlus` mode: Crisp 16x16 pixel-art texel snap, upgraded Minecraft face shading + smooth AO + sun.
// - `CustomGamePbr` mode: Smooth 64x64 AI-streamed PBR textures, normal bump mapping, Cook-Torrance GGX,
//   Fresnel reflections, and HDR emissive neon.

struct SceneUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,    // xyz = eye pos, w = elapsed seconds
    sun_dir: vec4<f32>,       // xyz = normalized sun dir, w = fog_density
    sun_color: vec4<f32>,     // rgb = sun radiance, w = time_of_day
    sky_zenith: vec4<f32>,    // rgb
    sky_horizon: vec4<f32>,   // rgb
    fog_color: vec4<f32>,     // rgb
    style_params: vec4<f32>,  // x = pixel_snap, y = bump_strength, z = specular_strength, w = is_vanilla_plus
};

@group(0) @binding(0)
var<uniform> scene: SceneUniforms;

@group(0) @binding(1)
var block_textures: texture_2d_array<f32>;

@group(0) @binding(2)
var block_sampler: sampler;

const PI: f32 = 3.14159265359;

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// ---------------- Fullscreen Atmospheric Sky Pass ----------------

struct SkyOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var out: SkyOut;
    let p = pos[vid];
    out.clip_pos = vec4<f32>(p.x, p.y, 0.9999, 1.0);
    out.uv = p * 0.5 + vec2<f32>(0.5, 0.5);
    return out;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let t = clamp(in.uv.y, 0.0, 1.0);
    let sky = mix(scene.sky_horizon.xyz, scene.sky_zenith.xyz, pow(t, 0.72));
    let horizon_glow = exp(-abs(in.uv.y - 0.35) * 6.0) * scene.sun_color.xyz * 0.22;
    let mapped = aces_tonemap(sky + horizon_glow);
    return vec4<f32>(mapped, 1.0);
}

// ---------------- 3D Voxel & Custom Mesh Pass ----------------

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) albedo: vec4<f32>,
    @location(4) pbr: vec4<f32>,      // x=roughness, y=metallic, z=emissive, w=ao
    @location(5) tex_info: vec2<f32>, // x=layer_index, y=tex_scale
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) albedo: vec4<f32>,
    @location(4) pbr: vec4<f32>,
    @location(5) tex_info: vec2<f32>,
};

@vertex
fn vs_voxel(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_pos = scene.view_proj * vec4<f32>(in.position, 1.0);
    out.world_pos = in.position;
    out.normal = normalize(in.normal);
    out.uv = in.uv;
    out.albedo = in.albedo;
    out.pbr = in.pbr;
    out.tex_info = in.tex_info;
    return out;
}

fn distribution_ggx(n: vec3<f32>, h: vec3<f32>, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let ndoth = max(dot(n, h), 0.0);
    let ndoth2 = ndoth * ndoth;
    let denom = (ndoth2 * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 0.0001);
}

fn geometry_schlick_ggx(ndotv: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return ndotv / max(ndotv * (1.0 - k) + k, 0.0001);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

@fragment
fn fs_voxel(in: VertexOutput) -> @location(0) vec4<f32> {
    let layer = i32(round(in.tex_info.x));
    let scaled_uv = in.uv * max(in.tex_info.y, 0.01);

    // Pixel-art texel snap in VanillaPlus vs smooth bilinear sampling in CustomGamePbr
    var sample_uv = fract(scaled_uv);
    if (scene.style_params.x > 0.5) {
        sample_uv = (floor(sample_uv * 16.0) + vec2<f32>(0.5, 0.5)) / 16.0;
    }

    let tex_color = textureSampleLevel(block_textures, block_sampler, sample_uv, layer, 0.0);
    let base_color = clamp(tex_color.xyz * in.albedo.xyz, vec3<f32>(0.005), vec3<f32>(1.0));

    var n = normalize(in.normal);
    let v = normalize(scene.camera_pos.xyz - in.world_pos);
    let l = normalize(scene.sun_dir.xyz);

    // Procedural bump-normal perturbation from AI-streamed 64x64 texture relief in CustomGamePbr mode
    let bump = scene.style_params.y;
    if (bump > 0.01 && layer > 0 && scene.style_params.x < 0.5) {
        let step_uv = 1.0 / 64.0;
        let h0 = luma(tex_color.xyz);
        let hx = luma(textureSampleLevel(block_textures, block_sampler, fract(sample_uv + vec2<f32>(step_uv, 0.0)), layer, 0.0).xyz);
        let hy = luma(textureSampleLevel(block_textures, block_sampler, fract(sample_uv + vec2<f32>(0.0, step_uv)), layer, 0.0).xyz);

        let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9);
        let tangent = normalize(cross(up_ref, n));
        let bitangent = cross(n, tangent);
        n = normalize(n + (tangent * (h0 - hx) + bitangent * (h0 - hy)) * bump * 2.2);
    }

    let roughness = clamp(in.pbr.x, 0.05, 1.0);
    let metallic = clamp(in.pbr.y, 0.0, 1.0);
    let emissive = max(in.pbr.z, 0.0);
    let ao = clamp(in.pbr.w, 0.12, 1.0);

    var hdr: vec3<f32>;

    if (scene.style_params.w > 0.5) {
        // ---- Mode A: Faithful Upgraded Vanilla+ Minecraft Shading (1:1 sRGB Pixel-Art Contrast) ----
        // Classic Minecraft cardinal face multipliers: Top=1.0, North/South(Z)=0.82, East/West(X)=0.64, Bottom=0.50
        var mc_dir_shade = 0.82;
        if (n.y > 0.5) {
            mc_dir_shade = 1.0;
        } else if (n.y < -0.5) {
            mc_dir_shade = 0.50;
        } else if (abs(n.x) > 0.5) {
            mc_dir_shade = 0.64;
        }

        // Gentle directional sun boost + crisp 4-corner smooth AO (preserves exact pixel-art saturation!)
        let ndotl = max(dot(n, l), 0.0);
        let light = mc_dir_shade * ao * (0.72 + 0.34 * ndotl);

        let h = normalize(v + l);
        let water_spec = pow(max(dot(n, h), 0.0), 48.0) * (1.0 - roughness) * scene.style_params.z * 0.45;

        var vanilla_col = base_color * light + vec3<f32>(water_spec) + base_color * emissive * 0.65;

        let dist = length(scene.camera_pos.xyz - in.world_pos);
        let fog_d = scene.sun_dir.w;
        let fog_amount = 1.0 - exp(-pow(dist * fog_d, 1.8));
        vanilla_col = mix(vanilla_col, scene.fog_color.xyz, clamp(fog_amount, 0.0, 0.92));

        return vec4<f32>(clamp(vanilla_col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    // ---- Mode B: Full Custom-Game Cook-Torrance HDR PBR Shading ----
    let h = normalize(v + l);
    let f0 = mix(vec3<f32>(0.04), base_color, metallic);
    let ndotl = max(dot(n, l), 0.0);
    let ndotv = max(dot(n, v), 0.001);

    let ndf = distribution_ggx(n, h, roughness);
    let g = geometry_schlick_ggx(ndotv, roughness) * geometry_schlick_ggx(ndotl, roughness);
    let f = fresnel_schlick(max(dot(h, v), 0.0), f0);

    let specular = ((ndf * g * f) / max(4.0 * ndotv * ndotl, 0.001)) * scene.style_params.z;
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let direct_sun = (kd * base_color / PI + specular) * scene.sun_color.xyz * ndotl * 2.5;

    let hemi_factor = n.y * 0.5 + 0.5;
    let hemi_sky = mix(
        scene.sky_horizon.xyz * 0.34,
        scene.sky_zenith.xyz * 0.55 + scene.sky_horizon.xyz * 0.38,
        hemi_factor
    );
    let ambient = hemi_sky * base_color * ao;

    let env_fresnel = fresnel_schlick(ndotv, f0) * (1.0 - roughness * 0.85) * scene.style_params.z;
    let refl_dir = reflect(-v, n);
    let sky_refl = mix(scene.sky_horizon.xyz, scene.sky_zenith.xyz, clamp(refl_dir.y * 0.5 + 0.5, 0.0, 1.0));
    let env_spec = sky_refl * env_fresnel * ao * 0.72;

    let glow = base_color * emissive * 1.65;
    hdr = direct_sun + ambient + env_spec + glow;

    let dist = length(scene.camera_pos.xyz - in.world_pos);
    let fog_d = scene.sun_dir.w;
    let fog_amount = 1.0 - exp(-pow(dist * fog_d, 1.65));
    hdr = mix(hdr, scene.fog_color.xyz, clamp(fog_amount, 0.0, 0.95));

    let ldr = aces_tonemap(hdr);
    return vec4<f32>(ldr, 1.0);
}

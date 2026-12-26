// Native macOS AppKit + Metal HDR/Bloom/Textured-PBR 3D Renderer + CoreAudio platform layer for eaw-blood.
// Supports real UV-mapped artist-sculpted 3D Star Wars ship meshes, hardware-mipmapped PBR albedo & emissive lightmaps,
// real 2K NASA planetary textures, DIN Alternate Bold proportional typography, chamfered sci-fi HUD & circular holographic radar.
#import <AudioToolbox/AudioToolbox.h>
#import <Cocoa/Cocoa.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef struct {
    float px, py, pz;
    float nx, ny, nz;
    float u, v;
    float r, g, b, emissive;
} EawMeshVertex;

typedef struct {
    uint32_t first_vertex;
    uint32_t vertex_count;
} EawMeshRange;

typedef struct {
    float vp[16];
    float eye_x, eye_y, eye_z, time;
    float fwd_x, fwd_y, fwd_z, tan_half_fov;
    float nebula_r, nebula_g, nebula_b, screen_w;
    float screen_h, shake;
    uint32_t mode_2d, pad0;
} EawFrameUniforms;

typedef struct {
    float px, py, pz, scale;
    float yaw, pitch, roll;
    uint32_t mesh_id;
    float tint_r, tint_g, tint_b, glow;
    uint32_t flags, pad0, pad1, pad2;
} EawMeshInstance;

typedef struct {
    float ax, ay, az, width;
    float bx, by, bz, pad0;
    float r, g, b, alpha;
} EawBeamInstance;

typedef struct {
    float px, py, pz, size;
    float r, g, b, alpha;
} EawParticleInstance;

typedef struct {
    float x, y, w, h;
    float r, g, b, a;
    float br, bg, bb, ba;
    uint32_t style, pad0, pad1, pad2;
} EawHudRect;

typedef struct {
    float x, y, size;
    uint32_t align;
    float r, g, b, a;
    uint32_t text_offset, text_len, pad0, pad1;
} EawHudText;

typedef struct {
    float mouse_x, mouse_y, mouse_dx, mouse_dy, scroll_y;
    float screen_w, screen_h, dt;
    uint32_t left_down, right_down, left_pressed, left_released, right_pressed, right_released;
    uint32_t shift_down, ctrl_down;
    uint32_t key_w, key_a, key_s, key_d, key_q, key_e;
    uint32_t key_space_pressed, key_c_pressed, key_esc_pressed, key_m_pressed, key_a_all_pressed;
    int32_t key_digit_pressed;
    uint32_t quit_requested;
} EawInputState;

typedef struct {
    float x, y, w, h;
    float u0, v0, u1, v1;
    float r, g, b, a;
} EawGlyphQuad;

typedef struct {
    float dir_x, dir_y, inv_w, inv_h;
} EawBlurParams;

// Modern semi-realistic Star Wars Metal Shading Language (MSL) shader suite.
static NSString *const kEawShaders =
@"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct FrameUniforms {\n"
"    float4x4 vp;\n"
"    float4 eye_time;\n"
"    float4 fwd_fov;\n"
"    float4 nebula_sw;\n"
"    float screen_h;\n"
"    float shake;\n"
"    uint mode_2d;\n"
"    uint pad0;\n"
"};\n"
"\n"
"struct MeshVertex {\n"
"    float px, py, pz;\n"
"    float nx, ny, nz;\n"
"    float u, v;\n"
"    float r, g, b, emissive;\n"
"};\n"
"\n"
"struct MeshInstance {\n"
"    float px, py, pz, scale;\n"
"    float yaw, pitch, roll;\n"
"    uint mesh_id;\n"
"    float tint_r, tint_g, tint_b, glow;\n"
"    uint flags, pad0, pad1, pad2;\n"
"};\n"
"\n"
"struct BeamInstance {\n"
"    float ax, ay, az, width;\n"
"    float bx, by, bz, pad0;\n"
"    float r, g, b, alpha;\n"
"};\n"
"\n"
"struct ParticleInstance {\n"
"    float px, py, pz, size;\n"
"    float r, g, b, alpha;\n"
"};\n"
"\n"
"struct HudRect {\n"
"    float x, y, w, h;\n"
"    float r, g, b, a;\n"
"    float br, bg, bb, ba;\n"
"    uint style, pad0, pad1, pad2;\n"
"};\n"
"\n"
"struct GlyphQuad {\n"
"    float x, y, w, h;\n"
"    float u0, v0, u1, v1;\n"
"    float r, g, b, a;\n"
"};\n"
"\n"
"struct BlurParams {\n"
"    float dir_x, dir_y, inv_w, inv_h;\n"
"};\n"
"\n"
"static float hash13(float3 p3) {\n"
"    p3 = fract(p3 * 0.1031);\n"
"    p3 += dot(p3, p3.zyx + 31.32);\n"
"    return fract((p3.x + p3.y) * p3.z);\n"
"}\n"
"\n"
"static float hash21(float2 p) {\n"
"    p = fract(p * float2(123.34, 456.21));\n"
"    p += dot(p, p + 45.32);\n"
"    return fract(p.x * p.y);\n"
"}\n"
"\n"
"static float vnoise3(float3 p) {\n"
"    float3 i = floor(p);\n"
"    float3 f = fract(p);\n"
"    f = f * f * (3.0 - 2.0 * f);\n"
"    float n000 = hash13(i + float3(0,0,0));\n"
"    float n100 = hash13(i + float3(1,0,0));\n"
"    float n010 = hash13(i + float3(0,1,0));\n"
"    float n110 = hash13(i + float3(1,1,0));\n"
"    float n001 = hash13(i + float3(0,0,1));\n"
"    float n101 = hash13(i + float3(1,0,1));\n"
"    float n011 = hash13(i + float3(0,1,1));\n"
"    float n111 = hash13(i + float3(1,1,1));\n"
"    float nx00 = mix(n000, n100, f.x);\n"
"    float nx10 = mix(n010, n110, f.x);\n"
"    float nx01 = mix(n001, n101, f.x);\n"
"    float nx11 = mix(n011, n111, f.x);\n"
"    float nxy0 = mix(nx00, nx10, f.y);\n"
"    float nxy1 = mix(nx01, nx11, f.y);\n"
"    return mix(nxy0, nxy1, f.z);\n"
"}\n"
"\n"
"static float fbm3(float3 p) {\n"
"    float v = 0.0, a = 0.52;\n"
"    for (int i = 0; i < 4; i++) {\n"
"        v += a * vnoise3(p);\n"
"        p = p * 2.04 + float3(13.7, -7.3, 5.1);\n"
"        a *= 0.5;\n"
"    }\n"
"    return v;\n"
"}\n"
"\n"
"// --- 1. 3D Deep Space Skybox, Milky Way Nebula, Sharp Stars & Sun ---\n"
"struct BgOut {\n"
"    float4 pos [[position]];\n"
"    float2 uv;\n"
"};\n"
"\n"
"vertex BgOut bg_vs(uint vid [[vertex_id]]) {\n"
"    float2 pts[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };\n"
"    BgOut o;\n"
"    o.pos = float4(pts[vid], 0.9999, 1.0);\n"
"    o.uv = pts[vid] * 0.5 + 0.5;\n"
"    return o;\n"
"}\n"
"\n"
"fragment float4 bg_fs(BgOut in [[stage_in]], constant FrameUniforms &u [[buffer(0)]]) {\n"
"    float sw = max(1.0f, u.nebula_sw.w);\n"
"    float sh = max(1.0f, u.screen_h);\n"
"    float aspect = sw / sh;\n"
"    float2 ndc = float2(in.uv.x * 2.0 - 1.0, in.uv.y * 2.0 - 1.0);\n"
"    float3 fwd = normalize(u.fwd_fov.xyz);\n"
"    float3 up_ref = (abs(fwd.y) > 0.98) ? float3(0.0, 0.0, 1.0) : float3(0.0, 1.0, 0.0);\n"
"    float3 right = normalize(cross(fwd, up_ref));\n"
"    float3 up = cross(right, fwd);\n"
"    float th = max(0.25f, u.fwd_fov.w);\n"
"    float3 rd = normalize(fwd + right * (ndc.x * aspect * th) + up * (ndc.y * th));\n"
"\n"
"    float3 col = float3(0.0025, 0.004, 0.009);\n"
"    float band = exp(-pow(rd.y * 2.6 + rd.x * 0.65, 2.0) * 4.2);\n"
"    float neb1 = fbm3(rd * 3.2 + float3(1.4, -0.7, 2.1));\n"
"    float neb2 = fbm3(rd * 6.5 - float3(2.2, 1.1, -0.9));\n"
"    float dust = smoothstep(0.40, 0.82, neb1 * 0.7 + neb2 * 0.3);\n"
"    col += u.nebula_sw.xyz * (dust * (0.20 + band * 0.58));\n"
"    col += float3(0.016, 0.028, 0.062) * pow(neb2, 2.6) * band * 0.58;\n"
"\n"
"    float2 sph = float2(atan2(rd.z, rd.x), asin(clamp(rd.y, -1.0, 1.0)));\n"
"    for (int layer = 0; layer < 2; layer++) {\n"
"        float sc = (layer == 0) ? 100.0 : 220.0;\n"
"        float2 gv = sph * float2(sc, sc * 0.75);\n"
"        float2 id = floor(gv);\n"
"        float2 f = fract(gv) - 0.5;\n"
"        float rnd = hash21(id + float(layer) * 53.7);\n"
"        if (rnd > ((layer == 0) ? 0.962 : 0.952)) {\n"
"            float2 off = float2(hash21(id * 1.91) - 0.5, hash21(id * 2.73) - 0.5) * 0.65;\n"
"            float d = length(f - off);\n"
"            float size = (layer == 0) ? mix(0.055, 0.13, fract(rnd * 31.7)) : 0.075;\n"
"            float star = exp(-d * d / (size * size * 0.18));\n"
"            float twinkle = 0.82 + 0.18 * sin(u.eye_time.w * (1.5 + rnd * 3.5) + rnd * 60.0);\n"
"            float3 scol = mix(float3(0.72, 0.86, 1.0), float3(1.0, 0.86, 0.64), fract(rnd * 17.3));\n"
"            float bright = (layer == 0) ? (0.85 + 1.5 * pow(fract(rnd * 43.1), 4.0)) : 0.52;\n"
"            col += scol * star * twinkle * bright;\n"
"        }\n"
"    }\n"
"    if (u.mode_2d == 0u) {\n"
"        float3 sun_dir = normalize(float3(0.76, 0.40, 0.50));\n"
"        float sd = max(dot(rd, sun_dir), 0.0);\n"
"        float disc = smoothstep(0.9991, 0.9997, sd);\n"
"        float corona = pow(sd, 64.0) * 0.95 + pow(sd, 10.0) * 0.13;\n"
"        col += float3(1.0, 0.92, 0.78) * (disc * 4.2 + corona);\n"
"    }\n"
"    return float4(col, 1.0);\n"
"}\n"
"\n"
"// --- 2. Textured Cook-Torrance GGX PBR Ships, Real 2K NASA Planets, Rings, Asteroids & Hex Shields ---\n"
"struct MeshOut {\n"
"    float4 pos [[position]];\n"
"    float3 world_pos;\n"
"    float3 local_pos;\n"
"    float3 normal;\n"
"    float3 local_normal;\n"
"    float2 uv;\n"
"    float3 color;\n"
"    float emissive;\n"
"    float glow;\n"
"    uint flags;\n"
"    uint mesh_id;\n"
"    uint biome;\n"
"};\n"
"\n"
"static float3 rot_ship(float3 v, float yaw, float pitch, float roll) {\n"
"    float cr = cos(roll), sr = sin(roll);\n"
"    float3 r1 = float3(v.x * cr - v.y * sr, v.x * sr + v.y * cr, v.z);\n"
"    float cp = cos(pitch), sp = sin(pitch);\n"
"    float3 r2 = float3(r1.x, r1.y * cp - r1.z * sp, r1.y * sp + r1.z * cp);\n"
"    float cy = cos(yaw), sy = sin(yaw);\n"
"    return float3(r2.x * cy + r2.z * sy, r2.y, -r2.x * sy + r2.z * cy);\n"
"}\n"
"\n"
"vertex MeshOut mesh_vs(\n"
"    uint vid [[vertex_id]],\n"
"    constant MeshVertex *verts [[buffer(0)]],\n"
"    constant FrameUniforms &u [[buffer(1)]],\n"
"    constant MeshInstance &inst [[buffer(2)]]\n"
") {\n"
"    MeshVertex v = verts[vid];\n"
"    float3 lp = float3(v.px, v.py, v.pz);\n"
"    float3 ln = float3(v.nx, v.ny, v.nz);\n"
"    float3 wp = rot_ship(lp * inst.scale, inst.yaw, inst.pitch, inst.roll) + float3(inst.px, inst.py, inst.pz);\n"
"    float3 wn = normalize(rot_ship(ln, inst.yaw, inst.pitch, inst.roll));\n"
"    MeshOut o;\n"
"    o.pos = u.vp * float4(wp, 1.0);\n"
"    o.world_pos = wp;\n"
"    o.local_pos = lp;\n"
"    o.normal = wn;\n"
"    o.local_normal = normalize(ln);\n"
"    o.uv = float2(v.u, v.v);\n"
"    o.color = float3(v.r, v.g, v.b) * float3(inst.tint_r, inst.tint_g, inst.tint_b);\n"
"    o.emissive = v.emissive;\n"
"    o.glow = inst.glow;\n"
"    o.flags = inst.flags;\n"
"    o.mesh_id = inst.mesh_id;\n"
"    o.biome = inst.pad0;\n"
"    return o;\n"
"}\n"
"\n"
"static float hex_edge(float2 p) {\n"
"    p *= 1.1547;\n"
"    float2 r = float2(1.0, 1.73205);\n"
"    float2 h = r * 0.5;\n"
"    float2 a = (p - r * floor(p / r)) - h;\n"
"    float2 ph = p - h;\n"
"    float2 b = (ph - r * floor(ph / r)) - h;\n"
"    float2 gv = (dot(a, a) < dot(b, b)) ? a : b;\n"
"    float2 av = abs(gv);\n"
"    float d = max(dot(av, normalize(r)), av.x);\n"
"    return smoothstep(0.41, 0.49, d);\n"
"}\n"
"\n"
"static float3 ggx_direct(float3 N, float3 V, float3 L, float3 albedo, float metallic, float roughness, float3 light_col) {\n"
"    float ndl = max(dot(N, L), 0.0);\n"
"    if (ndl <= 0.0001) return float3(0.0);\n"
"    float3 H = normalize(L + V);\n"
"    float ndv = max(dot(N, V), 0.001);\n"
"    float ndh = max(dot(N, H), 0.0);\n"
"    float hdv = max(dot(H, V), 0.0);\n"
"    float a = roughness * roughness;\n"
"    float a2 = a * a;\n"
"    float denom = (ndh * ndh * (a2 - 1.0) + 1.0);\n"
"    float D = a2 / (3.14159265 * denom * denom + 0.0001);\n"
"    float k = (roughness + 1.0);\n"
"    k = (k * k) * 0.125;\n"
"    float G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));\n"
"    float3 F0 = mix(float3(0.04), albedo, metallic);\n"
"    float3 F = F0 + (1.0 - F0) * pow(1.0 - hdv, 5.0);\n"
"    float3 spec = (D * G * F) / (4.0 * ndv * ndl + 0.001);\n"
"    float3 kD = (1.0 - F) * (1.0 - metallic);\n"
"    return (kD * albedo / 3.14159265 + spec) * light_col * ndl;\n"
"}\n"
"\n"
"fragment float4 mesh_fs(\n"
"    MeshOut in [[stage_in]],\n"
"    constant FrameUniforms &u [[buffer(1)]],\n"
"    texture2d<float> tex_diff [[texture(0)]],\n"
"    texture2d<float> tex_em [[texture(1)]],\n"
"    texture2d<float> tex_clouds [[texture(2)]],\n"
"    texture2d<float> tex_night [[texture(3)]]\n"
") {\n"
"    constexpr sampler samp(mag_filter::linear, min_filter::linear, mip_filter::linear, address::repeat, max_anisotropy(8));\n"
"    float3 N = normalize(in.normal);\n"
"    float3 V = normalize(u.eye_time.xyz - in.world_pos);\n"
"    float3 L_sun = normalize(float3(0.76, 0.40, 0.50));\n"
"    float3 L_fill = normalize(float3(-0.68, -0.25, -0.52));\n"
"    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);\n"
"\n"
"    // --- A. Sleek 360-deg Hexagonal Energy Deflector Shield (flags & 2) ---\n"
"    if ((in.flags & 2u) != 0u) {\n"
"        float2 h_uv = float2(atan2(in.local_normal.z, in.local_normal.x) * 4.2, in.local_normal.y * 5.8);\n"
"        float hex = hex_edge(h_uv);\n"
"        float ripple = 0.75 + 0.25 * sin(in.local_pos.y * 9.0 - u.eye_time.w * 11.0);\n"
"        float rim = pow(1.0 - max(dot(N, V), 0.0), 3.4);\n"
"        float pulse = 0.30 + in.glow * 0.70;\n"
"        float alpha = clamp((rim * 0.42 + hex * (0.10 + in.glow * 0.24)) * pulse * ripple, 0.0, 0.38);\n"
"        float3 scol = mix(float3(0.10, 0.62, 1.0), float3(0.45, 0.92, 1.0), hex * 0.65 + in.glow * 0.35);\n"
"        return float4(scol * (0.95 + in.glow * 0.65), alpha);\n"
"    }\n"
"\n"
"    // --- B. Translucent Concentric Planetary Rings (flags & 8) ---\n"
"    if ((in.flags & 8u) != 0u) {\n"
"        float r = length(in.local_pos.xz);\n"
"        float t = clamp((r - 1.34) / 0.84, 0.0, 1.0);\n"
"        float bands = 0.55 + 0.45 * sin(t * 42.0) * cos(t * 17.0 + 0.7);\n"
"        float gap = smoothstep(0.02, 0.06, abs(t - 0.58));\n"
"        float edge = smoothstep(0.0, 0.09, t) * smoothstep(1.0, 0.86, t);\n"
"        float alpha = clamp(bands * gap * edge * 0.50, 0.0, 0.58);\n"
"        float3 rcol = in.color * mix(0.65, 1.25, bands) * (0.45 + 0.65 * max(dot(float3(0,1,0), L_sun), 0.2));\n"
"        return float4(rcol, alpha);\n"
"    }\n"
"\n"
"    // --- C. Hyper-Realistic Custom 2K Star Wars Planets (0=Endor, 1=Yavin, 2=Coruscant, 3=Tatooine, 4=Moon) ---\n"
"    if ((in.flags & 4u) != 0u) {\n"
"        float3 ln = normalize(in.local_normal);\n"
"        float2 puv = float2(atan2(ln.z, ln.x) / 6.2831853 + 0.5, acos(clamp(ln.y, -1.0, 1.0)) / 3.14159265);\n"
"        float raw_ndl = dot(N, L_sun);\n"
"        float ndl = max(raw_ndl, 0.0);\n"
"        float ndl_soft = smoothstep(-0.18, 0.25, raw_ndl);\n"
"        float night = smoothstep(0.08, -0.22, raw_ndl);\n"
"        float rim = pow(1.0 - max(dot(N, V), 0.0), 3.6);\n"
"\n"
"        if (in.biome == 4u) {\n"
"            // Barren cratered cinematic moon with harsh terminator shadow\n"
"            float elev = fbm3(ln * 4.5);\n"
"            float cr = fbm3(ln * 14.0);\n"
"            float3 surf = float3(0.46, 0.48, 0.52) * mix(0.48, 1.15, elev * 0.58 + cr * 0.42);\n"
"            float3 lit = surf * (0.015 + ndl * 1.45) + float3(0.35, 0.42, 0.52) * rim * ndl_soft * 0.16;\n"
"            return float4(lit, 1.0);\n"
"        }\n"
"\n"
"        float3 surf = tex_diff.sample(samp, puv).rgb * in.color;\n"
"        // Micro-relief bump from planet terrain contrast\n"
"        float pluma = dot(surf, float3(0.3, 0.59, 0.11));\n"
"        float3 dpdx = dfdx(in.world_pos);\n"
"        float3 dpdy = dfdy(in.world_pos);\n"
"        float3 bump_n = normalize(N - (dpdx * dfdx(pluma) + dpdy * dfdy(pluma)) * 0.45);\n"
"        float bndl = max(dot(bump_n, L_sun), 0.0);\n"
"\n"
"        float cloud_val = 0.0;\n"
"        float ocean_spec = 0.0;\n"
"        float3 atmo_col = float3(0.24, 0.62, 1.0);\n"
"        if (in.biome == 0u) {\n"
"            // Endor / Forest & Ocean Worlds: deep moody emerald + ocean sun glint + swirling clouds\n"
"            surf *= 0.86;\n"
"            float is_ocean = smoothstep(0.02, 0.14, surf.b - surf.g * 0.92);\n"
"            float3 H = normalize(L_sun + V);\n"
"            ocean_spec = is_ocean * pow(max(dot(N, H), 0.0), 64.0) * 1.1;\n"
"            cloud_val = tex_clouds.sample(samp, puv + float2(u.eye_time.w * 0.004, 0.0)).r * 0.42;\n"
"            atmo_col = float3(0.26, 0.68, 1.0);\n"
"        } else if (in.biome == 1u) {\n"
"            // Yavin Prime turbulent crimson gas giant\n"
"            surf *= 0.92;\n"
"            atmo_col = float3(0.95, 0.45, 0.22);\n"
"        } else if (in.biome == 2u) {\n"
"            // Coruscant ecumenopolis: dark gunmetal surface + blazing golden night city grids!\n"
"            float city_glow = smoothstep(0.34, 0.72, surf.r * 1.15 - surf.b * 0.35);\n"
"            float3 lit_day = surf * (0.04 + bndl * 1.30);\n"
"            float3 lit_city = float3(1.0, 0.72, 0.30) * city_glow * (0.45 + night * 2.2);\n"
"            float3 atmo = float3(0.42, 0.66, 1.0) * rim * (0.06 + ndl_soft * 1.15);\n"
"            return float4(lit_day + lit_city + atmo, 1.0);\n"
"        } else {\n"
"            // Tatooine arid dunes & warm dusty desert horizon\n"
"            surf *= 0.90;\n"
"            atmo_col = float3(0.95, 0.72, 0.42);\n"
"        }\n"
"\n"
"        surf = mix(surf, float3(0.94, 0.96, 1.0), cloud_val);\n"
"        // True deep-space twilight contrast (shadow side drops cleanly into black vacuum!)\n"
"        float3 lit = surf * (0.018 + bndl * 1.55) + float3(1.0, 0.94, 0.84) * ocean_spec * (1.0 - cloud_val) * ndl;\n"
"        // Blazing sunlit Rayleigh atmospheric crescent rim\n"
"        lit += atmo_col * rim * (0.03 + ndl_soft * 1.65);\n"
"        return float4(lit, 1.0);\n"
"    }\n"
"\n"
"    // --- D. Real Sculpted Craggy Asteroids (flags & 16) ---\n"
"    if ((in.flags & 16u) != 0u) {\n"
"        float r1 = fbm3(in.local_pos * 2.8);\n"
"        float r2 = fbm3(in.local_pos * 8.5);\n"
"        float3 albedo = float3(0.30, 0.28, 0.27) * mix(0.45, 1.25, r1 * 0.65 + r2 * 0.35);\n"
"        float3 N_rock = normalize(N + float3(r2 - 0.5, r1 - 0.5, (r2 - r1) * 0.5) * 0.55);\n"
"        float3 lit = ggx_direct(N_rock, V, L_sun, albedo, 0.10, 0.88, float3(2.8, 2.65, 2.45));\n"
"        lit += albedo * (0.015 + 0.05 * max(dot(N_rock, L_fill), 0.0));\n"
"        return float4(lit, 1.0);\n"
"    }\n"
"\n"
"    // --- E. Pure HDR Emissive Parts (Sculpted EngineGlow0 Plasma Cones, Hangar Lights) ---\n"
"    if (in.emissive > 0.05) {\n"
"        return float4(in.color * in.emissive, 1.0);\n"
"    }\n"
"\n"
"    // --- F. Glossy Carbon-Black Ribbed TIE Solar Wing Panels (in.emissive < -0.5) ---\n"
"    if (in.emissive < -0.5) {\n"
"        float2 suv = in.local_pos.yz * 7.5;\n"
"        float rib = 1.0 - smoothstep(0.06, 0.14, min(fract(suv.x), 1.0 - fract(suv.x)));\n"
"        float cross_rib = 1.0 - smoothstep(0.04, 0.10, min(fract(suv.y * 0.5), 1.0 - fract(suv.y * 0.5)));\n"
"        float3 albedo = mix(float3(0.035, 0.045, 0.068), float3(0.28, 0.31, 0.36), max(rib * 0.35, cross_rib * 0.55));\n"
"        float3 N_sol = normalize(N + float3(0.0, (rib - 0.5) * 0.18, (cross_rib - 0.5) * 0.18));\n"
"        float3 lit = ggx_direct(N_sol, V, L_sun, albedo, 0.82, 0.22, float3(3.4, 3.3, 3.1));\n"
"        lit += ggx_direct(N_sol, V, L_fill, albedo, 0.82, 0.28, float3(0.35, 0.52, 0.78));\n"
"        lit += float3(0.22, 0.34, 0.52) * fresnel * 0.42;\n"
"        return float4(lit, 1.0);\n"
"    }\n"
"\n"
"    // --- G. Hyper-Realistic ILM Studio-Model Textured Ship PBR + Screen-Space Micro-Bump ---\n"
"    float3 tex_col = tex_diff.sample(samp, in.uv).rgb;\n"
"    float3 em_col = tex_em.sample(samp, in.uv).rgb;\n"
"    // Contrast-grade painted hull texture so ships feel like heavy weathered durasteel, never pale cardboard\n"
"    float3 albedo = pow(max(tex_col, float3(0.001)), float3(1.18)) * in.color * 0.88;\n"
"    float luma = dot(albedo, float3(0.299, 0.587, 0.114));\n"
"\n"
"    // Real screen-space height-map bump from painted armor panel seams & hull texture detail!\n"
"    float3 dpdx = dfdx(in.world_pos);\n"
"    float3 dpdy = dfdy(in.world_pos);\n"
"    float dlx = dfdx(luma);\n"
"    float dly = dfdy(luma);\n"
"    float3 grad = dpdx * dlx + dpdy * dly;\n"
"    float glen = length(grad);\n"
"    float3 N_pbr = (glen > 0.00001) ? normalize(N - (grad / max(glen, 0.015f)) * min(glen * 2.2, 0.24)) : N;\n"
"\n"
"    float metallic = clamp(0.32 + (1.0 - luma) * 0.48, 0.22, 0.80);\n"
"    float roughness = clamp(0.20 + luma * 0.36, 0.18, 0.56);\n"
"\n"
"    // High-contrast ILM sunlight + cool planetary rim bounce + crisp analytical IBL reflection\n"
"    float3 lit = ggx_direct(N_pbr, V, L_sun, albedo, metallic, roughness, float3(3.35, 3.22, 3.00));\n"
"    lit += ggx_direct(N_pbr, V, L_fill, albedo, metallic, roughness, float3(0.22, 0.36, 0.58) + u.nebula_sw.xyz * 0.8);\n"
"    float3 R = reflect(-V, N_pbr);\n"
"    float ibl_band = smoothstep(-0.3, 0.7, R.y) * 0.14 + pow(max(dot(R, L_sun), 0.0), 12.0) * 0.28;\n"
"    lit += albedo * (0.035 + 0.055 * (N_pbr.y * 0.5 + 0.5)) + mix(float3(0.18, 0.28, 0.42), albedo, metallic) * ibl_band * fresnel;\n"
"\n"
"    // Sharp emissive window & thruster lightmap (high threshold eliminates JPG speckles on MC80!)\n"
"    float em_lum = max(em_col.r, max(em_col.g, em_col.b));\n"
"    if (em_lum > 0.45) {\n"
"        float boost = smoothstep(0.45, 0.88, em_lum);\n"
"        lit += em_col * (boost * 3.8);\n"
"    }\n"
"\n"
"    if ((in.flags & 1u) != 0u) {\n"
"        lit += float3(0.95, 0.78, 0.26) * (fresnel * 0.55);\n"
"    }\n"
"    return float4(lit, 1.0);\n"
"}\n"
"\n"
"// --- 3. HDR Additive Laser / Turbolaser / Torpedo / Engine Trail Beams ---\n"
"struct BeamOut {\n"
"    float4 pos [[position]];\n"
"    float2 uv;\n"
"    float4 color;\n"
"};\n"
"\n"
"vertex BeamOut beam_vs(\n"
"    uint vid [[vertex_id]],\n"
"    uint iid [[instance_id]],\n"
"    constant BeamInstance *beams [[buffer(0)]],\n"
"    constant FrameUniforms &u [[buffer(1)]]\n"
") {\n"
"    BeamInstance b = beams[iid];\n"
"    float3 a = float3(b.ax, b.ay, b.az);\n"
"    float3 e = float3(b.bx, b.by, b.bz);\n"
"    float3 seg = e - a;\n"
"    float3 mid = (a + e) * 0.5;\n"
"    float3 view_dir = normalize(u.eye_time.xyz - mid);\n"
"    float3 side = cross(seg, view_dir);\n"
"    float sl = length(side);\n"
"    side = (sl > 0.0001) ? (side / sl) : float3(0.0, 1.0, 0.0);\n"
"    side *= b.width;\n"
"    float2 corners[6] = {\n"
"        float2(0.0, -1.0), float2(1.0, -1.0), float2(1.0, 1.0),\n"
"        float2(0.0, -1.0), float2(1.0, 1.0), float2(0.0, 1.0)\n"
"    };\n"
"    float2 c = corners[vid];\n"
"    float3 wp = mix(a, e, c.x) + side * c.y;\n"
"    BeamOut o;\n"
"    o.pos = u.vp * float4(wp, 1.0);\n"
"    o.uv = float2(c.x, c.y * 0.5 + 0.5);\n"
"    o.color = float4(b.r, b.g, b.b, b.alpha);\n"
"    return o;\n"
"}\n"
"\n"
"fragment float4 beam_fs(BeamOut in [[stage_in]]) {\n"
"    float d = abs(in.uv.y - 0.5) * 2.0;\n"
"    float core = exp(-d * d * 12.0);\n"
"    float halo = exp(-d * d * 2.4) * 0.70;\n"
"    float tip = smoothstep(0.0, 0.15, in.uv.x) * smoothstep(1.0, 0.88, in.uv.x);\n"
"    float hot_laser = smoothstep(0.55, 0.95, in.color.a);\n"
"    float3 col = mix(in.color.rgb * (1.35 + hot_laser * 1.2), float3(3.4, 3.4, 3.4), core * 0.75 * hot_laser);\n"
"    float a = clamp((core + halo) * tip * in.color.a, 0.0, 1.0);\n"
"    return float4(col, a);\n"
"}\n"
"\n"
"// --- 4. HDR Additive Explosions & Expanding Shockwave Rings ---\n"
"struct PartOut {\n"
"    float4 pos [[position]];\n"
"    float2 uv;\n"
"    float4 color;\n"
"    float is_ring;\n"
"};\n"
"\n"
"vertex PartOut part_vs(\n"
"    uint vid [[vertex_id]],\n"
"    uint iid [[instance_id]],\n"
"    constant ParticleInstance *parts [[buffer(0)]],\n"
"    constant FrameUniforms &u [[buffer(1)]]\n"
") {\n"
"    ParticleInstance p = parts[iid];\n"
"    float3 center = float3(p.px, p.py, p.pz);\n"
"    float sz = abs(p.size);\n"
"    float3 fwd = normalize(u.eye_time.xyz - center);\n"
"    float3 up_ref = (abs(fwd.y) > 0.95) ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);\n"
"    float3 right = normalize(cross(up_ref, fwd));\n"
"    float3 up = cross(fwd, right);\n"
"    float2 corners[6] = {\n"
"        float2(-1.0, -1.0), float2(1.0, -1.0), float2(1.0, 1.0),\n"
"        float2(-1.0, -1.0), float2(1.0, 1.0), float2(-1.0, 1.0)\n"
"    };\n"
"    float2 c = corners[vid];\n"
"    float3 wp = center + (right * c.x + up * c.y) * sz;\n"
"    PartOut o;\n"
"    o.pos = u.vp * float4(wp, 1.0);\n"
"    o.uv = c;\n"
"    o.color = float4(p.r, p.g, p.b, p.alpha);\n"
"    o.is_ring = (p.size < 0.0) ? 1.0 : 0.0;\n"
"    return o;\n"
"}\n"
"\n"
"fragment float4 part_fs(PartOut in [[stage_in]]) {\n"
"    float r = length(in.uv);\n"
"    if (r > 1.0) discard_fragment();\n"
"    if (in.is_ring > 0.5) {\n"
"        float ring = exp(-pow((r - 0.80) / 0.11, 2.0));\n"
"        return float4(in.color.rgb * 3.2, ring * in.color.a);\n"
"    }\n"
"    float glow = exp(-r * r * 4.5);\n"
"    float3 col = mix(in.color.rgb * 2.4, float3(4.2, 3.8, 3.0), glow * 0.65);\n"
"    return float4(col, glow * in.color.a);\n"
"}\n"
"\n"
"// --- 5. HDR Bloom Extract, Separable Gaussian Blur & ACES Filmic Composite ---\n"
"struct PostOut {\n"
"    float4 pos [[position]];\n"
"    float2 uv;\n"
"};\n"
"\n"
"vertex PostOut post_vs(uint vid [[vertex_id]]) {\n"
"    float2 pts[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };\n"
"    PostOut o;\n"
"    o.pos = float4(pts[vid], 0.0, 1.0);\n"
"    o.uv = float2(pts[vid].x * 0.5 + 0.5, 0.5 - pts[vid].y * 0.5);\n"
"    return o;\n"
"}\n"
"\n"
"fragment float4 bloom_extract_fs(PostOut in [[stage_in]], texture2d<float> hdr_tex [[texture(0)]]) {\n"
"    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);\n"
"    float3 c = hdr_tex.sample(s, in.uv).rgb;\n"
"    float lum = max(c.r, max(c.g, c.b));\n"
"    float soft = clamp((lum - 0.88) / 0.45, 0.0, 1.0);\n"
"    float contrib = max(0.0f, lum - 0.98) / max(lum, 0.001f);\n"
"    return float4(c * max(contrib, soft * soft * 0.30), 1.0);\n"
"}\n"
"\n"
"fragment float4 bloom_blur_fs(PostOut in [[stage_in]], texture2d<float> src [[texture(0)]], constant BlurParams &bp [[buffer(0)]]) {\n"
"    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);\n"
"    float2 step_uv = float2(bp.dir_x * bp.inv_w, bp.dir_y * bp.inv_h);\n"
"    float w[5] = { 0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216 };\n"
"    float3 acc = src.sample(s, in.uv).rgb * w[0];\n"
"    for (int i = 1; i < 5; i++) {\n"
"        float2 off = step_uv * (float(i) * 1.45);\n"
"        acc += src.sample(s, in.uv + off).rgb * w[i];\n"
"        acc += src.sample(s, in.uv - off).rgb * w[i];\n"
"    }\n"
"    return float4(acc, 1.0);\n"
"}\n"
"\n"
"static float3 aces_tonemap(float3 x) {\n"
"    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;\n"
"    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);\n"
"}\n"
"\n"
"fragment float4 composite_fs(\n"
"    PostOut in [[stage_in]],\n"
"    texture2d<float> hdr_tex [[texture(0)]],\n"
"    texture2d<float> bloom_half [[texture(1)]],\n"
"    texture2d<float> bloom_quarter [[texture(2)]]\n"
") {\n"
"    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);\n"
"    float3 hdr = hdr_tex.sample(s, in.uv).rgb;\n"
"    float3 b1 = bloom_half.sample(s, in.uv).rgb;\n"
"    float3 b2 = bloom_quarter.sample(s, in.uv).rgb;\n"
"    float3 col = hdr + b1 * 0.28 + b2 * 0.40;\n"
"    col = aces_tonemap(col * 1.06);\n"
"    float2 vc = in.uv - 0.5;\n"
"    float vig = 1.0 - dot(vc, vc) * 0.28;\n"
"    col *= vig;\n"
"    col = pow(max(col, float3(0.0)), float3(1.0 / 2.2));\n"
"    return float4(col, 1.0);\n"
"}\n"
"\n"
"// --- 6. AAA Star Wars Chamfered Dark-Glass Panels & Circular Holographic Radar ---\n"
"struct HudOut {\n"
"    float4 pos [[position]];\n"
"    float2 px_pos;\n"
"    float2 rect_size;\n"
"    float4 fill;\n"
"    float4 border;\n"
"    uint style;\n"
"};\n"
"\n"
"vertex HudOut hud_vs(\n"
"    uint vid [[vertex_id]],\n"
"    uint iid [[instance_id]],\n"
"    constant HudRect *rects [[buffer(0)]],\n"
"    constant FrameUniforms &u [[buffer(1)]]\n"
") {\n"
"    HudRect r = rects[iid];\n"
"    float2 corners[6] = {\n"
"        float2(0.0, 0.0), float2(1.0, 0.0), float2(1.0, 1.0),\n"
"        float2(0.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0)\n"
"    };\n"
"    float2 c = corners[vid];\n"
"    float2 sp = float2(r.x + c.x * r.w, r.y + c.y * r.h);\n"
"    float2 ndc = float2((sp.x / u.nebula_sw.w) * 2.0 - 1.0, 1.0 - (sp.y / u.screen_h) * 2.0);\n"
"    HudOut o;\n"
"    o.pos = float4(ndc, 0.0, 1.0);\n"
"    o.px_pos = float2(c.x * r.w, c.y * r.h);\n"
"    o.rect_size = float2(r.w, r.h);\n"
"    o.fill = float4(r.r, r.g, r.b, r.a);\n"
"    o.border = float4(r.br, r.bg, r.bb, r.ba);\n"
"    o.style = r.style;\n"
"    return o;\n"
"}\n"
"\n"
"fragment float4 hud_fs(HudOut in [[stage_in]], constant FrameUniforms &u [[buffer(1)]]) {\n"
"    float w = in.rect_size.x, h = in.rect_size.y;\n"
"    float px = in.px_pos.x, py = in.px_pos.y;\n"
"\n"
"    // Style 1: Circular Holographic Tactical Radar Disc with sweeping scan beam!\n"
"    if (in.style == 1u) {\n"
"        float2 c = float2(px / max(1.0f, w), py / max(1.0f, h)) * 2.0 - 1.0;\n"
"        float r = length(c);\n"
"        if (r > 1.0) discard_fragment();\n"
"        float outer = smoothstep(0.96, 1.0, r);\n"
"        float ring1 = exp(-pow((r - 0.66) * 55.0, 2.0)) * 0.35;\n"
"        float ring2 = exp(-pow((r - 0.33) * 55.0, 2.0)) * 0.28;\n"
"        float cross_l = (exp(-pow(c.x * 90.0, 2.0)) + exp(-pow(c.y * 90.0, 2.0))) * 0.22;\n"
"        // Rotating glowing radar sweep wedge\n"
"        float ang = atan2(c.y, c.x);\n"
"        float sweep_ang = fmod(u.eye_time.w * 1.1, 6.2831853) - 3.14159265;\n"
"        float da = ang - sweep_ang;\n"
"        if (da < -3.14159265) da += 6.2831853;\n"
"        if (da >  3.14159265) da -= 6.2831853;\n"
"        float sweep = (da <= 0.0 && da > -0.95) ? exp(da * 3.8) * 0.26 : 0.0;\n"
"        float3 base = in.fill.rgb * (1.0 - r * 0.25) + in.border.rgb * (ring1 + ring2 + cross_l + sweep);\n"
"        float3 col = mix(base, in.border.rgb * 1.35, outer);\n"
"        return float4(col, clamp(in.fill.a + outer * 0.25, 0.0, 0.96));\n"
"    }\n"
"\n"
"    // Style 3: Crisp thin circular holographic ring (for Galactic Conquest planets & galaxy grid!)\n"
"    if (in.style == 3u) {\n"
"        float2 c = float2(px / max(1.0f, w), py / max(1.0f, h)) * 2.0 - 1.0;\n"
"        float r = length(c);\n"
"        float thickness = clamp(2.4 / max(16.0f, w), 0.008, 0.08);\n"
"        float ring = 1.0 - smoothstep(thickness * 0.4, thickness, abs(r - 0.94));\n"
"        if (ring < 0.02) discard_fragment();\n"
"        return float4(in.border.rgb, in.border.a * ring);\n"
"    }\n"
"\n"
"    // Style 2: Clean crisp bar / blip / accent line\n"
"    if (in.style == 2u) {\n"
"        float bw = 1.0;\n"
"        bool on_edge = in.border.a > 0.01 && (px < bw || py < bw || px > w - bw || py > h - bw);\n"
"        return on_edge ? in.border : in.fill;\n"
"    }\n"
"\n"
"    // Style 0: Stark minimalist Star Wars Battlefront/Squadrons obsidian glass panel\n"
"    float cut = (w > 180.0 && h > 56.0) ? 9.0 : ((w > 50.0 && h > 22.0) ? 4.0 : 0.0);\n"
"    float d_tl = px + py;\n"
"    float d_br = (w - px) + (h - py);\n"
"    if (d_tl < cut || d_br < cut) discard_fragment();\n"
"    float bw = 1.0;\n"
"    bool on_edge = in.border.a > 0.01 && (\n"
"        px < bw || py < bw || px > w - bw || py > h - bw ||\n"
"        d_tl < cut + bw * 1.45 || d_br < cut + bw * 1.45\n"
"    );\n"
"    if (on_edge) return in.border;\n"
"    float grad = 1.0 - (py / max(1.0f, h)) * 0.20;\n"
"    return float4(in.fill.rgb * grad, in.fill.a);\n"
"}\n"
"\n"
"// --- 7. Crisp Retina DIN Alternate Bold Proportional Text ---\n"
"struct TextOut {\n"
"    float4 pos [[position]];\n"
"    float2 uv;\n"
"    float4 color;\n"
"};\n"
"\n"
"vertex TextOut text_vs(\n"
"    uint vid [[vertex_id]],\n"
"    uint iid [[instance_id]],\n"
"    constant GlyphQuad *quads [[buffer(0)]],\n"
"    constant FrameUniforms &u [[buffer(1)]]\n"
") {\n"
"    GlyphQuad q = quads[iid];\n"
"    float2 corners[6] = {\n"
"        float2(0.0, 0.0), float2(1.0, 0.0), float2(1.0, 1.0),\n"
"        float2(0.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0)\n"
"    };\n"
"    float2 c = corners[vid];\n"
"    float2 sp = float2(q.x + c.x * q.w, q.y + c.y * q.h);\n"
"    float2 ndc = float2((sp.x / u.nebula_sw.w) * 2.0 - 1.0, 1.0 - (sp.y / u.screen_h) * 2.0);\n"
"    TextOut o;\n"
"    o.pos = float4(ndc, 0.0, 1.0);\n"
"    o.uv = float2(mix(q.u0, q.u1, c.x), mix(q.v0, q.v1, c.y));\n"
"    o.color = float4(q.r, q.g, q.b, q.a);\n"
"    return o;\n"
"}\n"
"\n"
"fragment float4 text_fs(TextOut in [[stage_in]], texture2d<float> atlas [[texture(0)]]) {\n"
"    constexpr sampler s(mag_filter::linear, min_filter::linear);\n"
"    float cov = atlas.sample(s, in.uv).r;\n"
"    if (cov < 0.04) discard_fragment();\n"
"    return float4(in.color.rgb, in.color.a * cov);\n"
"}\n";

// --- Audio Ring Buffer (CoreAudio AudioQueue) ---
#define AUDIO_RING_SIZE 32768
static float g_audio_ring[AUDIO_RING_SIZE];
static _Atomic uint32_t g_audio_read = 0;
static _Atomic uint32_t g_audio_write = 0;
static AudioQueueRef g_audio_queue = NULL;
static AudioQueueBufferRef g_audio_bufs[3];

static void audio_cb(void *user_data, AudioQueueRef aq, AudioQueueBufferRef buf) {
    (void)user_data;
    uint32_t frames = buf->mAudioDataBytesCapacity / sizeof(float);
    float *out = (float *)buf->mAudioData;
    uint32_t r = atomic_load_explicit(&g_audio_read, memory_order_relaxed);
    uint32_t w = atomic_load_explicit(&g_audio_write, memory_order_acquire);
    for (uint32_t i = 0; i < frames; i++) {
        if (r != w) {
            out[i] = g_audio_ring[r & (AUDIO_RING_SIZE - 1)];
            r++;
        } else {
            out[i] = 0.0f;
        }
    }
    atomic_store_explicit(&g_audio_read, r, memory_order_release);
    buf->mAudioDataByteSize = frames * sizeof(float);
    AudioQueueEnqueueBuffer(aq, buf, 0, NULL);
}

static void init_audio(void) {
    AudioStreamBasicDescription fmt = {0};
    fmt.mSampleRate = 44100.0;
    fmt.mFormatID = kAudioFormatLinearPCM;
    fmt.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    fmt.mBitsPerChannel = 32;
    fmt.mChannelsPerFrame = 1;
    fmt.mFramesPerPacket = 1;
    fmt.mBytesPerFrame = sizeof(float);
    fmt.mBytesPerPacket = sizeof(float);
    if (AudioQueueNewOutput(&fmt, audio_cb, NULL, NULL, NULL, 0, &g_audio_queue) == noErr && g_audio_queue) {
        for (int i = 0; i < 3; i++) {
            AudioQueueAllocateBuffer(g_audio_queue, 1024 * sizeof(float), &g_audio_bufs[i]);
            memset(g_audio_bufs[i]->mAudioData, 0, 1024 * sizeof(float));
            g_audio_bufs[i]->mAudioDataByteSize = 1024 * sizeof(float);
            AudioQueueEnqueueBuffer(g_audio_queue, g_audio_bufs[i], 0, NULL);
        }
        AudioQueueStart(g_audio_queue, NULL);
    }
}

void eaw_mac_push_audio(const float *samples, size_t len) {
    if (!samples || len == 0) return;
    uint32_t w = atomic_load_explicit(&g_audio_write, memory_order_relaxed);
    uint32_t r = atomic_load_explicit(&g_audio_read, memory_order_acquire);
    for (size_t i = 0; i < len; i++) {
        if ((w - r) >= (AUDIO_RING_SIZE - 64)) break;
        g_audio_ring[w & (AUDIO_RING_SIZE - 1)] = samples[i];
        w++;
    }
    atomic_store_explicit(&g_audio_write, w, memory_order_release);
}

// --- Input, Window, Metal Pipelines & Texture Assets ---
static EawInputState g_inp;
static float g_prev_mx = 0.0f, g_prev_my = 0.0f;
static double g_last_time = 0.0;
static NSWindow *g_window = nil;
static CAMetalLayer *g_layer = nil;
static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;

static id<MTLRenderPipelineState> g_bg_pso = nil;
static id<MTLRenderPipelineState> g_mesh_pso = nil;
static id<MTLRenderPipelineState> g_trans_pso = nil;
static id<MTLRenderPipelineState> g_beam_pso = nil;
static id<MTLRenderPipelineState> g_part_pso = nil;
static id<MTLRenderPipelineState> g_bloom_ext_pso = nil;
static id<MTLRenderPipelineState> g_bloom_blur_pso = nil;
static id<MTLRenderPipelineState> g_comp_pso = nil;
static id<MTLRenderPipelineState> g_hud_pso = nil;
static id<MTLRenderPipelineState> g_text_pso = nil;

static id<MTLDepthStencilState> g_depth_write = nil;
static id<MTLDepthStencilState> g_depth_read = nil;
static id<MTLTexture> g_depth_tex = nil;
static id<MTLTexture> g_hdr_tex = nil;
static id<MTLTexture> g_bloom_a = nil;
static id<MTLTexture> g_bloom_b = nil;
static id<MTLTexture> g_bloom_c = nil;
static id<MTLTexture> g_bloom_d = nil;
static uint32_t g_rt_w = 0, g_rt_h = 0;

static id<MTLTexture> g_font_tex = nil;
static float g_glyph_adv[96];
static id<MTLTexture> g_white_tex = nil;
static id<MTLTexture> g_black_tex = nil;
static id<MTLTexture> g_ship_diff[16];
static id<MTLTexture> g_ship_em[16];
static id<MTLTexture> g_planet_tex[4];
static id<MTLTexture> g_planet_clouds = nil;
static id<MTLTexture> g_planet_night = nil;

static id<MTLBuffer> g_mesh_vbuf = nil;
static EawMeshRange *g_mesh_ranges = NULL;
static size_t g_mesh_range_count = 0;
static EawGlyphQuad *g_glyph_scratch = NULL;
static size_t g_glyph_cap = 0;
static uint64_t g_frame_count = 0;

@interface EawView : NSView
@end

@implementation EawView
- (BOOL)acceptsFirstResponder { return YES; }
- (BOOL)isFlipped { return YES; }

- (void)updateMouse:(NSEvent *)ev {
    NSPoint p = [self convertPoint:ev.locationInWindow fromView:nil];
    g_inp.mouse_x = (float)p.x;
    g_inp.mouse_y = (float)p.y;
}
- (void)mouseMoved:(NSEvent *)ev { [self updateMouse:ev]; }
- (void)mouseDragged:(NSEvent *)ev { [self updateMouse:ev]; }
- (void)rightMouseDragged:(NSEvent *)ev { [self updateMouse:ev]; }
- (void)mouseDown:(NSEvent *)ev { [self updateMouse:ev]; g_inp.left_down = 1; g_inp.left_pressed = 1; }
- (void)mouseUp:(NSEvent *)ev { [self updateMouse:ev]; g_inp.left_down = 0; g_inp.left_released = 1; }
- (void)rightMouseDown:(NSEvent *)ev { [self updateMouse:ev]; g_inp.right_down = 1; g_inp.right_pressed = 1; }
- (void)rightMouseUp:(NSEvent *)ev { [self updateMouse:ev]; g_inp.right_down = 0; g_inp.right_released = 1; }
- (void)scrollWheel:(NSEvent *)ev {
    g_inp.scroll_y += (float)ev.scrollingDeltaY * (ev.hasPreciseScrollingDeltas ? 0.08f : 0.7f);
}

- (void)handleKey:(NSEvent *)ev down:(BOOL)down {
    NSEventModifierFlags mods = ev.modifierFlags;
    g_inp.shift_down = (mods & NSEventModifierFlagShift) ? 1 : 0;
    g_inp.ctrl_down = ((mods & NSEventModifierFlagControl) || (mods & NSEventModifierFlagCommand)) ? 1 : 0;
    if (down && (mods & NSEventModifierFlagCommand)) {
        NSString *ch = [ev.charactersIgnoringModifiers lowercaseString];
        if ([ch isEqualToString:@"q"]) { g_inp.quit_requested = 1; return; }
    }
    uint16_t kc = ev.keyCode;
    if (kc == 13) g_inp.key_w = down ? 1 : 0;
    else if (kc == 0) {
        g_inp.key_a = down ? 1 : 0;
        if (down && !ev.isARepeat && (mods & NSEventModifierFlagCommand)) g_inp.key_a_all_pressed = 1;
    }
    else if (kc == 1) g_inp.key_s = down ? 1 : 0;
    else if (kc == 2) g_inp.key_d = down ? 1 : 0;
    else if (kc == 12) g_inp.key_q = down ? 1 : 0;
    else if (kc == 14) g_inp.key_e = down ? 1 : 0;
    else if (down && !ev.isARepeat) {
        if (kc == 49) g_inp.key_space_pressed = 1;
        else if (kc == 8) g_inp.key_c_pressed = 1;
        else if (kc == 53) g_inp.key_esc_pressed = 1;
        else if (kc == 46) g_inp.key_m_pressed = 1;
        else if (kc == 18) g_inp.key_digit_pressed = 1;
        else if (kc == 19) g_inp.key_digit_pressed = 2;
        else if (kc == 20) g_inp.key_digit_pressed = 3;
        else if (kc == 21) g_inp.key_digit_pressed = 4;
        else if (kc == 23) g_inp.key_digit_pressed = 5;
        else if (kc == 22) g_inp.key_digit_pressed = 6;
        else if (kc == 26) g_inp.key_digit_pressed = 7;
        else if (kc == 28) g_inp.key_digit_pressed = 8;
        else if (kc == 25) g_inp.key_digit_pressed = 9;
    }
}

- (void)keyDown:(NSEvent *)ev { [self handleKey:ev down:YES]; }
- (void)keyUp:(NSEvent *)ev { [self handleKey:ev down:NO]; }
- (void)flagsChanged:(NSEvent *)ev {
    NSEventModifierFlags mods = ev.modifierFlags;
    g_inp.shift_down = (mods & NSEventModifierFlagShift) ? 1 : 0;
    g_inp.ctrl_down = ((mods & NSEventModifierFlagControl) || (mods & NSEventModifierFlagCommand)) ? 1 : 0;
}
@end

@interface EawWinDelegate : NSObject <NSWindowDelegate>
@end
@implementation EawWinDelegate
- (void)windowWillClose:(NSNotification *)n { (void)n; g_inp.quit_requested = 1; }
@end
static EawWinDelegate *g_win_delegate = nil;

static id<MTLTexture> make_solid_tex(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:1 height:1 mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> t = [g_device newTextureWithDescriptor:td];
    uint8_t px[4] = { r, g, b, a };
    [t replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:px bytesPerRow:4];
    return t;
}

static id<MTLTexture> load_image_texture(NSString *path, BOOL srgb) {
    if (![[NSFileManager defaultManager] fileExistsAtPath:path]) return nil;
    NSURL *url = [NSURL fileURLWithPath:path];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, NULL);
    if (!src) return nil;
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
    CFRelease(src);
    if (!img) return nil;

    size_t w = CGImageGetWidth(img), h = CGImageGetHeight(img);
    if (w < 2 || h < 2) { CGImageRelease(img); return nil; }
    size_t bpr = w * 4;
    uint8_t *rgba = calloc(bpr * h, 1);
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(rgba, w, h, 8, bpr, cs, (CGBitmapInfo)kCGImageAlphaPremultipliedLast);
    CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h), img);
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
    CGImageRelease(img);

    MTLPixelFormat fmt = srgb ? MTLPixelFormatRGBA8Unorm_sRGB : MTLPixelFormatRGBA8Unorm;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:YES];
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [g_device newTextureWithDescriptor:td];
    [tex replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:rgba bytesPerRow:bpr];
    free(rgba);

    // Generate hardware mipmaps so distant ships & planets look razor-clean without aliasing!
    id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    [blit generateMipmapsForTexture:tex];
    [blit endEncoding];
    [cmd commit];
    return tex;
}

// Bakes a crisp proportional DIN Alternate Bold font atlas with exact per-character advance widths.
static void build_font_atlas(void) {
    const int cols = 16, rows = 6, cw = 48, ch = 56;
    const int W = cols * cw, H = rows * ch;
    uint8_t *pixels = calloc((size_t)W * (size_t)H, 1);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
    CGContextRef ctx = CGBitmapContextCreate(pixels, W, H, 8, W, cs, (CGBitmapInfo)kCGImageAlphaNone);
    CGContextSetGrayFillColor(ctx, 1.0, 1.0);
    const CGFloat font_px = 36.0;
    CTFontRef font = CTFontCreateWithName(CFSTR("DINAlternate-Bold"), font_px, NULL);
    if (!font) font = CTFontCreateWithName(CFSTR("AvenirNext-DemiBold"), font_px, NULL);
    if (!font) font = CTFontCreateWithName(CFSTR("Helvetica-Bold"), font_px, NULL);

    for (int i = 0; i < 96; i++) {
        char buf[2] = { (char)(32 + i), 0 };
        CFStringRef str = CFStringCreateWithCString(NULL, buf, kCFStringEncodingASCII);
        CFStringRef keys[2] = { kCTFontAttributeName, kCTForegroundColorFromContextAttributeName };
        CFTypeRef vals[2] = { font, kCFBooleanTrue };
        CFDictionaryRef attrs = CFDictionaryCreate(NULL, (const void **)keys, (const void **)vals, 2,
                                                   &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        CFAttributedStringRef astr = CFAttributedStringCreate(NULL, str, attrs);
        CTLineRef line = CTLineCreateWithAttributedString(astr);
        double adv = CTLineGetTypographicBounds(line, NULL, NULL, NULL);
        g_glyph_adv[i] = (float)(adv / font_px) + 0.04f;
        int col = i % cols;
        int row = i / cols;
        CGFloat x = (CGFloat)(col * cw) + 6.0;
        CGFloat y = (CGFloat)(H - (row + 1) * ch) + 14.0;
        CGContextSetTextPosition(ctx, x, y);
        CTLineDraw(line, ctx);
        CFRelease(line);
        CFRelease(astr);
        CFRelease(attrs);
        CFRelease(str);
    }
    CFRelease(font);
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);

    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm width:W height:H mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    g_font_tex = [g_device newTextureWithDescriptor:td];
    [g_font_tex replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:pixels bytesPerRow:W];
    free(pixels);
}

static id<MTLRenderPipelineState> make_pso(
    id<MTLLibrary> lib, NSString *vs, NSString *fs,
    MTLPixelFormat color_fmt, BOOL depth, int blend_mode
) {
    MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
    d.vertexFunction = [lib newFunctionWithName:vs];
    d.fragmentFunction = [lib newFunctionWithName:fs];
    d.colorAttachments[0].pixelFormat = color_fmt;
    if (depth) d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    if (blend_mode == 1) {
        d.colorAttachments[0].blendingEnabled = YES;
        d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
        d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    } else if (blend_mode == 2) {
        d.colorAttachments[0].blendingEnabled = YES;
        d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
        d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
        d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
    }
    NSError *err = nil;
    id<MTLRenderPipelineState> pso = [g_device newRenderPipelineStateWithDescriptor:d error:&err];
    if (!pso) NSLog(@"eaw-blood PSO error (%@/%@): %@", vs, fs, err);
    return pso;
}

static id<MTLTexture> make_rt(MTLPixelFormat fmt, uint32_t w, uint32_t h, MTLTextureUsage usage) {
    if (w < 4) w = 4;
    if (h < 4) h = 4;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = usage;
    return [g_device newTextureWithDescriptor:td];
}

size_t eaw_mac_asset_dir(uint8_t *out, size_t n) {
    @autoreleasepool {
        NSFileManager *fm = [NSFileManager defaultManager];
        NSString *res = [[NSBundle mainBundle].resourcePath stringByAppendingPathComponent:@"assets"];
        NSString *chosen = nil;
        if (res && [fm fileExistsAtPath:[res stringByAppendingPathComponent:@"ships.eawm"]]) {
            chosen = res;
        } else if ([fm fileExistsAtPath:@"assets/ships.eawm"]) {
            chosen = @"assets";
        }
        if (!chosen) return 0;
        const char *utf8 = [chosen UTF8String];
        size_t len = strlen(utf8);
        if (len > n) len = n;
        memcpy(out, utf8, len);
        return len;
    }
}

void eaw_mac_load_textures(const uint8_t *dir_bytes, size_t dir_len) {
    @autoreleasepool {
        if (!g_device || !dir_bytes || dir_len == 0) return;
        NSString *base = [[NSString alloc] initWithBytes:dir_bytes length:dir_len encoding:NSUTF8StringEncoding];
        NSString *tdir = [base stringByAppendingPathComponent:@"textures"];
        for (int i = 0; i < 13; i++) {
            NSString *dp = [tdir stringByAppendingPathComponent:[NSString stringWithFormat:@"ship_%d.jpg", i]];
            NSString *ep = [tdir stringByAppendingPathComponent:[NSString stringWithFormat:@"ship_%d_em.jpg", i]];
            id<MTLTexture> dt = load_image_texture(dp, YES);
            id<MTLTexture> et = load_image_texture(ep, YES);
            if (dt) g_ship_diff[i] = dt;
            if (et) g_ship_em[i] = et;
        }
        NSString *pnames[4] = { @"planet_endor.jpg", @"planet_yavin.jpg", @"planet_coruscant.jpg", @"planet_tatooine.jpg" };
        for (int i = 0; i < 4; i++) {
            id<MTLTexture> pt = load_image_texture([tdir stringByAppendingPathComponent:pnames[i]], YES);
            if (pt) g_planet_tex[i] = pt;
        }
        id<MTLTexture> pc = load_image_texture([tdir stringByAppendingPathComponent:@"planet_clouds.jpg"], NO);
        id<MTLTexture> pn = load_image_texture([tdir stringByAppendingPathComponent:@"planet_night.jpg"], YES);
        if (pc) g_planet_clouds = pc;
        if (pn) g_planet_night = pn;
    }
}

uint32_t eaw_mac_init(const uint8_t *title_bytes, size_t title_len, uint32_t w, uint32_t h) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];

        NSMenu *menubar = [[NSMenu alloc] init];
        NSMenuItem *appItem = [[NSMenuItem alloc] init];
        [menubar addItem:appItem];
        NSMenu *appMenu = [[NSMenu alloc] init];
        [appMenu addItemWithTitle:@"Quit Empire at War" action:@selector(terminate:) keyEquivalent:@"q"];
        [appItem setSubmenu:appMenu];
        [NSApp setMainMenu:menubar];

        NSString *title = [[NSString alloc] initWithBytes:title_bytes length:title_len encoding:NSUTF8StringEncoding];
        if (!title) title = @"Empire at War (Blood)";

        NSRect frame = NSMakeRect(0, 0, (CGFloat)w, (CGFloat)h);
        g_window = [[NSWindow alloc] initWithContentRect:frame
                                               styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable
                                                 backing:NSBackingStoreBuffered
                                                   defer:NO];
        g_window.title = title;
        g_window.releasedWhenClosed = NO;
        g_window.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
        g_window.backgroundColor = [NSColor colorWithSRGBRed:0.003 green:0.005 blue:0.010 alpha:1.0];
        g_window.acceptsMouseMovedEvents = YES;
        g_win_delegate = [[EawWinDelegate alloc] init];
        g_window.delegate = g_win_delegate;

        EawView *view = [[EawView alloc] initWithFrame:frame];
        view.wantsLayer = YES;
        g_device = MTLCreateSystemDefaultDevice();
        if (!g_device) return 0;

        g_layer = [CAMetalLayer layer];
        g_layer.device = g_device;
        g_layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        g_layer.framebufferOnly = NO;
        view.layer = g_layer;
        g_window.contentView = view;
        [g_window center];
        [g_window makeKeyAndOrderFront:nil];
        [g_window makeFirstResponder:view];
        [NSApp activateIgnoringOtherApps:YES];

        g_queue = [g_device newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [g_device newLibraryWithSource:kEawShaders options:nil error:&err];
        if (!lib) {
            NSLog(@"eaw-blood shader compile error: %@", err);
            return 0;
        }

        g_bg_pso = make_pso(lib, @"bg_vs", @"bg_fs", MTLPixelFormatRGBA16Float, YES, 0);
        g_mesh_pso = make_pso(lib, @"mesh_vs", @"mesh_fs", MTLPixelFormatRGBA16Float, YES, 0);
        g_trans_pso = make_pso(lib, @"mesh_vs", @"mesh_fs", MTLPixelFormatRGBA16Float, YES, 1);
        g_beam_pso = make_pso(lib, @"beam_vs", @"beam_fs", MTLPixelFormatRGBA16Float, YES, 2);
        g_part_pso = make_pso(lib, @"part_vs", @"part_fs", MTLPixelFormatRGBA16Float, YES, 2);
        g_bloom_ext_pso = make_pso(lib, @"post_vs", @"bloom_extract_fs", MTLPixelFormatRGBA16Float, NO, 0);
        g_bloom_blur_pso = make_pso(lib, @"post_vs", @"bloom_blur_fs", MTLPixelFormatRGBA16Float, NO, 0);
        g_comp_pso = make_pso(lib, @"post_vs", @"composite_fs", MTLPixelFormatBGRA8Unorm, NO, 0);
        g_hud_pso = make_pso(lib, @"hud_vs", @"hud_fs", MTLPixelFormatBGRA8Unorm, NO, 1);
        g_text_pso = make_pso(lib, @"text_vs", @"text_fs", MTLPixelFormatBGRA8Unorm, NO, 1);

        MTLDepthStencilDescriptor *ds = [[MTLDepthStencilDescriptor alloc] init];
        ds.depthCompareFunction = MTLCompareFunctionLess;
        ds.depthWriteEnabled = YES;
        g_depth_write = [g_device newDepthStencilStateWithDescriptor:ds];
        ds.depthWriteEnabled = NO;
        g_depth_read = [g_device newDepthStencilStateWithDescriptor:ds];

        g_white_tex = make_solid_tex(255, 255, 255, 255);
        g_black_tex = make_solid_tex(0, 0, 0, 255);
        for (int i = 0; i < 16; i++) {
            g_ship_diff[i] = g_white_tex;
            g_ship_em[i] = g_black_tex;
        }
        for (int i = 0; i < 4; i++) g_planet_tex[i] = g_white_tex;
        g_planet_clouds = g_black_tex;
        g_planet_night = g_black_tex;

        build_font_atlas();
        init_audio();

        memset(&g_inp, 0, sizeof(g_inp));
        g_inp.key_digit_pressed = -1;
        g_inp.screen_w = (float)w;
        g_inp.screen_h = (float)h;
        g_last_time = CACurrentMediaTime();
        return 1;
    }
}

void eaw_mac_upload_meshes(const EawMeshVertex *verts, size_t vlen, const EawMeshRange *ranges, size_t rlen) {
    @autoreleasepool {
        if (verts && vlen > 0) {
            g_mesh_vbuf = [g_device newBufferWithBytes:verts length:vlen * sizeof(EawMeshVertex) options:MTLResourceStorageModeShared];
        }
        free(g_mesh_ranges);
        g_mesh_ranges = NULL;
        g_mesh_range_count = rlen;
        if (ranges && rlen > 0) {
            g_mesh_ranges = malloc(rlen * sizeof(EawMeshRange));
            memcpy(g_mesh_ranges, ranges, rlen * sizeof(EawMeshRange));
        }
    }
}

uint32_t eaw_mac_poll(EawInputState *out) {
    @autoreleasepool {
        g_inp.left_pressed = 0;
        g_inp.left_released = 0;
        g_inp.right_pressed = 0;
        g_inp.right_released = 0;
        g_inp.scroll_y = 0.0f;
        g_inp.key_space_pressed = 0;
        g_inp.key_c_pressed = 0;
        g_inp.key_esc_pressed = 0;
        g_inp.key_m_pressed = 0;
        g_inp.key_a_all_pressed = 0;
        g_inp.key_digit_pressed = -1;

        NSEvent *ev = nil;
        while ((ev = [NSApp nextEventMatchingMask:NSEventMaskAny untilDate:[NSDate distantPast] inMode:NSDefaultRunLoopMode dequeue:YES]) != nil) {
            [NSApp sendEvent:ev];
        }

        double now = CACurrentMediaTime();
        double dt = now - g_last_time;
        g_last_time = now;
        if (dt < 0.001) dt = 0.001;
        if (dt > 0.05) dt = 0.05;
        g_inp.dt = (float)dt;

        g_inp.mouse_dx = g_inp.mouse_x - g_prev_mx;
        g_inp.mouse_dy = g_inp.mouse_y - g_prev_my;
        g_prev_mx = g_inp.mouse_x;
        g_prev_my = g_inp.mouse_y;

        NSRect bounds = g_window.contentView.bounds;
        g_inp.screen_w = (float)bounds.size.width;
        g_inp.screen_h = (float)bounds.size.height;

        const char *smoke = getenv("EAW_SMOKE_FRAMES");
        if (smoke && g_frame_count >= (uint64_t)atoll(smoke)) g_inp.quit_requested = 1;

        if (out) *out = g_inp;
        return g_inp.quit_requested ? 0 : 1;
    }
}

static void save_texture_png(id<MTLTexture> tex, const char *path) {
    uint32_t w = (uint32_t)tex.width, h = (uint32_t)tex.height;
    size_t bpr = (size_t)w * 4;
    uint8_t *bgra = malloc(bpr * (size_t)h);
    if (!bgra) return;
    [tex getBytes:bgra bytesPerRow:bpr fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
    for (size_t i = 0; i < (size_t)w * (size_t)h; i++) {
        uint8_t b = bgra[i * 4 + 0];
        bgra[i * 4 + 0] = bgra[i * 4 + 2];
        bgra[i * 4 + 2] = b;
        bgra[i * 4 + 3] = 255;
    }
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(bgra, w, h, 8, bpr, cs, (CGBitmapInfo)kCGImageAlphaPremultipliedLast);
    CGImageRef img = CGBitmapContextCreateImage(ctx);
    NSBitmapImageRep *rep = [[NSBitmapImageRep alloc] initWithCGImage:img];
    NSData *png = [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
    [png writeToFile:[NSString stringWithUTF8String:path] atomically:YES];
    CGImageRelease(img);
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
    free(bgra);
}

static void run_post_pass(
    id<MTLCommandBuffer> cmd, id<MTLTexture> dst,
    id<MTLRenderPipelineState> pso, id<MTLTexture> src,
    const EawBlurParams *bp
) {
    MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = dst;
    rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rpd];
    [enc setRenderPipelineState:pso];
    [enc setFragmentTexture:src atIndex:0];
    if (bp) [enc setFragmentBytes:bp length:sizeof(EawBlurParams) atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
}

void eaw_mac_render(
    const EawFrameUniforms *uniforms,
    const EawMeshInstance *instances, size_t inst_len,
    const EawBeamInstance *beams, size_t beam_len,
    const EawParticleInstance *particles, size_t part_len,
    const EawHudRect *rects, size_t rect_len,
    const EawHudText *texts, size_t text_len,
    const uint8_t *text_bytes, size_t text_bytes_len
) {
    @autoreleasepool {
        if (!g_layer || !uniforms) return;
        CGFloat scale = g_window.backingScaleFactor;
        if (scale < 1.0) scale = 1.0;
        NSRect bounds = g_window.contentView.bounds;
        uint32_t pw = (uint32_t)(bounds.size.width * scale);
        uint32_t ph = (uint32_t)(bounds.size.height * scale);
        if (pw < 16 || ph < 16) return;

        g_layer.contentsScale = scale;
        g_layer.drawableSize = CGSizeMake(pw, ph);

        if (!g_hdr_tex || g_rt_w != pw || g_rt_h != ph) {
            MTLTextureUsage rt_read = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            g_depth_tex = make_rt(MTLPixelFormatDepth32Float, pw, ph, MTLTextureUsageRenderTarget);
            g_hdr_tex = make_rt(MTLPixelFormatRGBA16Float, pw, ph, rt_read);
            g_bloom_a = make_rt(MTLPixelFormatRGBA16Float, pw / 2, ph / 2, rt_read);
            g_bloom_b = make_rt(MTLPixelFormatRGBA16Float, pw / 2, ph / 2, rt_read);
            g_bloom_c = make_rt(MTLPixelFormatRGBA16Float, pw / 4, ph / 4, rt_read);
            g_bloom_d = make_rt(MTLPixelFormatRGBA16Float, pw / 4, ph / 4, rt_read);
            g_rt_w = pw;
            g_rt_h = ph;
        }

        id<CAMetalDrawable> drawable = [g_layer nextDrawable];
        if (!drawable) return;

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];

        // === PASS 1: HDR 3D Scene Render ===
        MTLRenderPassDescriptor *hdr_rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        hdr_rpd.colorAttachments[0].texture = g_hdr_tex;
        hdr_rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        hdr_rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        hdr_rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.0025, 0.004, 0.009, 1.0);
        hdr_rpd.depthAttachment.texture = g_depth_tex;
        hdr_rpd.depthAttachment.loadAction = MTLLoadActionClear;
        hdr_rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
        hdr_rpd.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:hdr_rpd];

        [enc setRenderPipelineState:g_bg_pso];
        [enc setDepthStencilState:g_depth_read];
        [enc setFragmentBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

        if (g_mesh_vbuf && instances && inst_len > 0) {
            [enc setRenderPipelineState:g_mesh_pso];
            [enc setDepthStencilState:g_depth_write];
            [enc setVertexBuffer:g_mesh_vbuf offset:0 atIndex:0];
            [enc setVertexBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
            [enc setFragmentBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
            [enc setFragmentTexture:g_planet_clouds atIndex:2];
            [enc setFragmentTexture:g_planet_night atIndex:3];

            for (size_t i = 0; i < inst_len; i++) {
                if ((instances[i].flags & (2u | 8u)) != 0u) continue;
                uint32_t mid = instances[i].mesh_id;
                if (mid >= g_mesh_range_count) continue;
                id<MTLTexture> dt = g_white_tex;
                if ((instances[i].flags & 4u) != 0u) {
                    uint32_t b_id = instances[i].pad0;
                    dt = (b_id < 4u) ? g_planet_tex[b_id] : g_white_tex;
                } else if (mid < 16) {
                    dt = g_ship_diff[mid];
                }
                id<MTLTexture> et = (mid < 16) ? g_ship_em[mid] : g_black_tex;
                [enc setFragmentTexture:dt atIndex:0];
                [enc setFragmentTexture:et atIndex:1];
                EawMeshRange r = g_mesh_ranges[mid];
                [enc setVertexBytes:&instances[i] length:sizeof(EawMeshInstance) atIndex:2];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:r.first_vertex vertexCount:r.vertex_count];
            }

            // Translucent Planetary Rings & Backface-Culled 360-deg Hex Shields
            [enc setRenderPipelineState:g_trans_pso];
            [enc setDepthStencilState:g_depth_read];
            for (size_t i = 0; i < inst_len; i++) {
                if ((instances[i].flags & (2u | 8u)) == 0u) continue;
                uint32_t mid = instances[i].mesh_id;
                if (mid >= g_mesh_range_count) continue;
                [enc setCullMode:((instances[i].flags & 2u) != 0u) ? MTLCullModeFront : MTLCullModeNone];
                EawMeshRange r = g_mesh_ranges[mid];
                [enc setVertexBytes:&instances[i] length:sizeof(EawMeshInstance) atIndex:2];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:r.first_vertex vertexCount:r.vertex_count];
            }
            [enc setCullMode:MTLCullModeNone];
        }

        if (beams && beam_len > 0) {
            id<MTLBuffer> bb = [g_device newBufferWithBytes:beams length:beam_len * sizeof(EawBeamInstance) options:MTLResourceStorageModeShared];
            [enc setRenderPipelineState:g_beam_pso];
            [enc setDepthStencilState:g_depth_read];
            [enc setVertexBuffer:bb offset:0 atIndex:0];
            [enc setVertexBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:beam_len];
        }

        if (particles && part_len > 0) {
            id<MTLBuffer> pb = [g_device newBufferWithBytes:particles length:part_len * sizeof(EawParticleInstance) options:MTLResourceStorageModeShared];
            [enc setRenderPipelineState:g_part_pso];
            [enc setDepthStencilState:g_depth_read];
            [enc setVertexBuffer:pb offset:0 atIndex:0];
            [enc setVertexBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:part_len];
        }
        [enc endEncoding];

        // === PASS 2: 2-Tier HDR Separable Gaussian Bloom ===
        run_post_pass(cmd, g_bloom_a, g_bloom_ext_pso, g_hdr_tex, NULL);
        EawBlurParams bh1 = { 1.0f, 0.0f, 1.0f / (float)g_bloom_a.width, 1.0f / (float)g_bloom_a.height };
        EawBlurParams bv1 = { 0.0f, 1.0f, 1.0f / (float)g_bloom_a.width, 1.0f / (float)g_bloom_a.height };
        run_post_pass(cmd, g_bloom_b, g_bloom_blur_pso, g_bloom_a, &bh1);
        run_post_pass(cmd, g_bloom_a, g_bloom_blur_pso, g_bloom_b, &bv1);

        EawBlurParams bh2 = { 1.0f, 0.0f, 1.0f / (float)g_bloom_c.width, 1.0f / (float)g_bloom_c.height };
        EawBlurParams bv2 = { 0.0f, 1.0f, 1.0f / (float)g_bloom_c.width, 1.0f / (float)g_bloom_c.height };
        run_post_pass(cmd, g_bloom_d, g_bloom_blur_pso, g_bloom_a, &bh2);
        run_post_pass(cmd, g_bloom_c, g_bloom_blur_pso, g_bloom_d, &bv2);

        // === PASS 3: ACES Filmic Composite + AAA Chamfered Glass HUD & Proportional DIN Text ===
        MTLRenderPassDescriptor *out_rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        out_rpd.colorAttachments[0].texture = drawable.texture;
        out_rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        out_rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> oenc = [cmd renderCommandEncoderWithDescriptor:out_rpd];

        [oenc setRenderPipelineState:g_comp_pso];
        [oenc setFragmentTexture:g_hdr_tex atIndex:0];
        [oenc setFragmentTexture:g_bloom_a atIndex:1];
        [oenc setFragmentTexture:g_bloom_c atIndex:2];
        [oenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

        if (rects && rect_len > 0) {
            id<MTLBuffer> rb = [g_device newBufferWithBytes:rects length:rect_len * sizeof(EawHudRect) options:MTLResourceStorageModeShared];
            [oenc setRenderPipelineState:g_hud_pso];
            [oenc setVertexBuffer:rb offset:0 atIndex:0];
            [oenc setVertexBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
            [oenc setFragmentBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
            [oenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:rect_len];
        }

        if (texts && text_len > 0 && text_bytes && g_font_tex) {
            size_t total_chars = 0;
            for (size_t i = 0; i < text_len; i++) total_chars += texts[i].text_len;
            if (total_chars > g_glyph_cap) {
                g_glyph_cap = total_chars + 256;
                g_glyph_scratch = realloc(g_glyph_scratch, g_glyph_cap * sizeof(EawGlyphQuad));
            }
            size_t qn = 0;
            for (size_t i = 0; i < text_len; i++) {
                EawHudText t = texts[i];
                if (t.text_offset + t.text_len > text_bytes_len) continue;
                float total_w = 0.0f;
                for (uint32_t c = 0; c < t.text_len; c++) {
                    uint8_t ch = text_bytes[t.text_offset + c];
                    if (ch < 32 || ch > 127) ch = '?';
                    total_w += g_glyph_adv[ch - 32] * t.size;
                }
                float sx = t.x;
                if (t.align == 1) sx -= total_w * 0.5f;
                else if (t.align == 2) sx -= total_w;
                float gw = t.size * (48.0f / 36.0f);
                float gh = t.size * (56.0f / 36.0f);
                float cur_x = sx;
                for (uint32_t c = 0; c < t.text_len; c++) {
                    uint8_t ch = text_bytes[t.text_offset + c];
                    if (ch < 32 || ch > 127) ch = '?';
                    int idx = (int)(ch - 32);
                    int col = idx % 16;
                    int row = idx / 16;
                    EawGlyphQuad q;
                    q.x = cur_x - t.size * 0.14f;
                    q.y = t.y - t.size * 0.18f;
                    q.w = gw;
                    q.h = gh;
                    q.u0 = (float)col / 16.0f;
                    q.v0 = (float)row / 6.0f;
                    q.u1 = (float)(col + 1) / 16.0f;
                    q.v1 = (float)(row + 1) / 6.0f;
                    q.r = t.r; q.g = t.g; q.b = t.b; q.a = t.a;
                    g_glyph_scratch[qn++] = q;
                    cur_x += g_glyph_adv[idx] * t.size;
                }
            }
            if (qn > 0) {
                id<MTLBuffer> tb = [g_device newBufferWithBytes:g_glyph_scratch length:qn * sizeof(EawGlyphQuad) options:MTLResourceStorageModeShared];
                [oenc setRenderPipelineState:g_text_pso];
                [oenc setVertexBuffer:tb offset:0 atIndex:0];
                [oenc setVertexBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
                [oenc setFragmentTexture:g_font_tex atIndex:0];
                [oenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:qn];
            }
        }

        [oenc endEncoding];
        [cmd presentDrawable:drawable];
        [cmd commit];

        g_frame_count++;
        const char *cap_path = getenv("EAW_CAPTURE_PATH");
        const char *cap_at = getenv("EAW_CAPTURE_FRAME");
        uint64_t target_frame = cap_at ? (uint64_t)atoll(cap_at) : 8;
        if (cap_path && g_frame_count == target_frame) {
            [cmd waitUntilCompleted];
            save_texture_png(drawable.texture, cap_path);
        }
    }
}

void eaw_mac_shutdown(void) {
    @autoreleasepool {
        if (g_audio_queue) {
            AudioQueueStop(g_audio_queue, true);
            AudioQueueDispose(g_audio_queue, true);
            g_audio_queue = NULL;
        }
        free(g_mesh_ranges);
        g_mesh_ranges = NULL;
        free(g_glyph_scratch);
        g_glyph_scratch = NULL;
        if (g_window) {
            g_window.delegate = nil;
            [g_window orderOut:nil];
            [g_window close];
            g_window = nil;
        }
    }
}

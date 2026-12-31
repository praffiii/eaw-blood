// Native macOS AppKit + Metal AAA PBR 3D Renderer + CoreAudio platform layer for eaw-blood.
// Features:
//   - 4x Hardware MSAA (RGBA16Float HDR + Depth32Float -> Resolve)
//   - 2048x2048 Hardware Directional 3x3 PCF Shadow Mapping (self-shadowing Star Destroyers & Venators!)
//   - Real 2K Deep-Space Star Wars Skybox Panorama + 6 Custom Orbital Planet Textures (Endor, Yavin, Coruscant, Tatooine, Hoth, Mustafar)
//   - Live Offscreen 3D Studio Ship Portrait Atlas (25 real ships photographed by our PBR Metal engine at startup!)
//   - Crisp CoreGraphics Vector Faction Emblems (Empire Cog, Rebel Starbird, Republic 8-Spoke Crest, CIS Hex Crest)
//   - 2-Tier HDR Separable Gaussian Bloom + ACES Filmic Tone Mapping + DIN Alternate Bold Retina Typography
#import <AVFoundation/AVFoundation.h>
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
    float light_vp[16];
    float sun_x, sun_y, sun_z, has_shadows;
} EawShadowUniforms;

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
    uint32_t left_down, right_down, middle_down, left_pressed, left_released, right_pressed, right_released;
    uint32_t shift_down, ctrl_down;
    uint32_t key_w, key_a, key_s, key_d, key_q, key_e;
    uint32_t key_space_pressed, key_c_pressed, key_esc_pressed, key_m_pressed, key_a_all_pressed;
    uint32_t key_f_pressed, key_t_pressed, key_h_pressed, key_x_pressed, key_r_pressed;
    uint32_t key_tab_pressed, key_z_pressed, key_v_pressed, key_b_pressed;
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

typedef struct {
    float px, py, pz, size;
    float r, g, b, alpha;
    float seed, pad0, pad1, pad2;
} EawGalNode;

#define MAX_DYN_LIGHTS 16
typedef struct {
    float pos_rad[MAX_DYN_LIGHTS][4];
    float col_int[MAX_DYN_LIGHTS][4];
    uint32_t count;
    uint32_t pad0, pad1, pad2;
} EawDynLights;

// Modern AAA Star Wars Metal Shading Language (MSL) shader suite.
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
"struct ShadowUniforms {\n"
"    float4x4 light_vp;\n"
"    float4 sun_flag;\n"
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
"struct GalNode {\n"
"    float px, py, pz, size;\n"
"    float r, g, b, alpha;\n"
"    float seed, pad0, pad1, pad2;\n"
"};\n"
"\n"
"struct DynLights {\n"
"    float4 pos_rad[16];\n"
"    float4 col_int[16];\n"
"    uint count;\n"
"    uint pad0, pad1, pad2;\n"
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
"static float fbm6(float3 p) {\n"
"    float v = 0.0, a = 0.52;\n"
"    for (int i = 0; i < 6; i++) {\n"
"        v += a * vnoise3(p);\n"
"        p = p * 2.07 + float3(17.3, -9.1, 6.4);\n"
"        a *= 0.49;\n"
"    }\n"
"    return v;\n"
"}\n"
"\n"
"// Seamless cube-face projection for distortion-free Retina starfields across the entire 360 sphere\n"
"static float3 cube_star_coord(float3 d) {\n"
"    float3 a = abs(d);\n"
"    if (a.x >= a.y && a.x >= a.z) return float3(d.y / a.x, d.z / a.x, (d.x > 0.0) ? 0.0 : 1.0);\n"
"    if (a.y >= a.x && a.y >= a.z) return float3(d.x / a.y, d.z / a.y, (d.y > 0.0) ? 2.0 : 3.0);\n"
"    return float3(d.x / a.z, d.y / a.z, (d.z > 0.0) ? 4.0 : 5.0);\n"
"}\n"
"\n"
"// True astrophysical blackbody star tint (O/B blue-white -> A white -> G solar -> K amber -> M orange-red)\n"
"static float3 star_blackbody(float t) {\n"
"    if (t < 0.28) return mix(float3(0.62, 0.78, 1.00), float3(0.86, 0.93, 1.00), t / 0.28);\n"
"    if (t < 0.62) return mix(float3(0.86, 0.93, 1.00), float3(1.00, 0.97, 0.90), (t - 0.28) / 0.34);\n"
"    if (t < 0.86) return mix(float3(1.00, 0.97, 0.90), float3(1.00, 0.82, 0.56), (t - 0.62) / 0.24);\n"
"    return mix(float3(1.00, 0.82, 0.56), float3(1.00, 0.62, 0.42), (t - 0.86) / 0.14);\n"
"}\n"
"\n"
"// Ultra-crisp single-layer cube-mapped pinpoint stars\n"
"static float3 eval_star_layer(float3 cc, float scale, float threshold, float radius_sq, float brightness, float seed, float time) {\n"
"    float2 gv = cc.xy * scale;\n"
"    float2 id = floor(gv);\n"
"    float2 f = fract(gv) - 0.5;\n"
"    float face_off = cc.z * 317.13 + seed;\n"
"    float rnd = hash21(id + float2(face_off, face_off * 0.61));\n"
"    if (rnd < threshold) return float3(0.0);\n"
"    float2 off = float2(hash21(id * 1.73 + face_off) - 0.5, hash21(id * 2.41 + face_off * 1.3) - 0.5) * 0.64;\n"
"    float2 dp = f - off;\n"
"    float d2 = dot(dp, dp);\n"
"    float mag = pow(clamp((rnd - threshold) / (1.0 - threshold), 0.0, 1.0), 1.8);\n"
"    float tw = 0.88 + 0.12 * sin(time * (1.2 + fract(rnd * 91.7) * 2.4) + rnd * 120.0);\n"
"    float core = exp(-d2 / (radius_sq * (0.45 + mag * 1.15)));\n"
"    float3 scol = star_blackbody(fract(rnd * 37.91));\n"
"    return scol * core * brightness * (0.28 + 1.35 * mag) * tw;\n"
"}\n"
"\n"
"// Subtle photographic brightest stars (delicate optical Airy core, NO oversized cartoon crosses)\n"
"static float3 eval_hero_stars(float3 cc, float scale, float time) {\n"
"    float2 gv = cc.xy * scale;\n"
"    float2 id0 = floor(gv);\n"
"    float2 f0 = fract(gv) - 0.5;\n"
"    float face_off = cc.z * 521.7 + 89.3;\n"
"    float3 acc = float3(0.0);\n"
"    for (int oy = -1; oy <= 1; oy++) {\n"
"        for (int ox = -1; ox <= 1; ox++) {\n"
"            float2 id = id0 + float2(float(ox), float(oy));\n"
"            float rnd = hash21(id + float2(face_off, face_off * 0.37));\n"
"            if (rnd < 0.993) continue;\n"
"            float2 off = float2(hash21(id * 1.91 + face_off) - 0.5, hash21(id * 2.83 + face_off * 1.7) - 0.5) * 0.60;\n"
"            float2 dp = f0 - float2(float(ox), float(oy)) - off;\n"
"            float d2 = dot(dp, dp);\n"
"            float mag = clamp((rnd - 0.993) / 0.007, 0.0, 1.0);\n"
"            float tw = 0.94 + 0.06 * sin(time * 1.4 + rnd * 80.0);\n"
"            float core = exp(-d2 / 0.00048) * (0.85 + mag * 0.95);\n"
"            float halo = exp(-d2 / 0.0045) * (0.08 + mag * 0.10);\n"
"            float2 ad = abs(dp);\n"
"            float sp_h = exp(-ad.y * 190.0) * exp(-ad.x * 26.0);\n"
"            float sp_v = exp(-ad.x * 190.0) * exp(-ad.y * 26.0);\n"
"            float spikes = (sp_h + sp_v) * (0.07 + mag * 0.14);\n"
"            float3 scol = star_blackbody(fract(rnd * 53.7));\n"
"            acc += (scol * (halo + spikes) + mix(scol, float3(1.0), 0.65) * core) * tw;\n"
"        }\n"
"    }\n"
"    return acc;\n"
"}\n"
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
"// --- 0. Hardware Shadow Map Pass (Depth Only) ---\n"
"vertex float4 shadow_vs(\n"
"    uint vid [[vertex_id]],\n"
"    constant MeshVertex *verts [[buffer(0)]],\n"
"    constant ShadowUniforms &su [[buffer(1)]],\n"
"    constant MeshInstance &inst [[buffer(2)]]\n"
") {\n"
"    MeshVertex v = verts[vid];\n"
"    float3 lp = float3(v.px, v.py, v.pz) * inst.scale;\n"
"    float3 wp = rot_ship(lp, inst.yaw, inst.pitch, inst.roll) + float3(inst.px, inst.py, inst.pz);\n"
"    return su.light_vp * float4(wp, 1.0);\n"
"}\n"
"\n"
"// --- 1. 3D Deep Space Skybox Panorama + Galactic Conquest Holotable Spiral ---\n"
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
"fragment float4 bg_fs(\n"
"    BgOut in [[stage_in]],\n"
"    constant FrameUniforms &u [[buffer(0)]],\n"
"    texture2d<float> sky_tex [[texture(0)]],\n"
"    texture2d<float> galaxy_tex [[texture(1)]]\n"
") {\n"
"    float sw = max(1.0f, u.nebula_sw.w);\n"
"    float sh = max(1.0f, u.screen_h);\n"
"    float aspect = sw / sh;\n"
"    float2 ndc = float2(in.uv.x * 2.0 - 1.0, in.uv.y * 2.0 - 1.0);\n"
"    float time = u.eye_time.w;\n"
"\n"
"    float3 fwd = normalize(u.fwd_fov.xyz);\n"
"    float3 up_ref = (abs(fwd.y) > 0.98) ? float3(0.0, 0.0, 1.0) : float3(0.0, 1.0, 0.0);\n"
"    float3 right = normalize(cross(fwd, up_ref));\n"
"    float3 up = cross(right, fwd);\n"
"    float th = max(0.25f, u.fwd_fov.w);\n"
"    float3 rd = normalize(fwd + right * (ndc.x * aspect * th) + up * (ndc.y * th));\n"
"    float3 cc = cube_star_coord(rd);\n"
"\n"
"    // Mode 1: Deep Intergalactic Void Backdrop for Living 3D Rotating Galaxy (ZERO flat 2D wallpaper!)\n"
"    if (u.mode_2d != 0u) {\n"
"        float3 col = float3(0.0010, 0.0018, 0.0042);\n"
"        // Subtle distant intergalactic faint haze + crisp deep-field background stars\n"
"        float3 drift = float3(time * 0.0025, 0.0, -time * 0.0018);\n"
"        float n_bg = fbm3(rd * 2.4 + drift);\n"
"        col += float3(0.008, 0.015, 0.032) * smoothstep(0.38, 0.85, n_bg);\n"
"        col += eval_star_layer(cc, 260.0, 0.945, 0.0016, 0.42, 13.7, time);\n"
"        col += eval_star_layer(cc, 135.0, 0.974, 0.0014, 0.72, 61.2, time);\n"
"        col += eval_star_layer(cc, 64.0,  0.990, 0.0012, 1.05, 119.4, time);\n"
"        return float4(col, 1.0);\n"
"    }\n"
"\n"
"    // Mode 0: Sins of a Solar Empire II / Homeworld 3 Per-Sector Volumetric Deep-Space Atmosphere!\n"
"    // Zero static stickers — every sector has its own slowly drifting volumetric clouds, dark dust rifts & parallax.\n"
"    uint sector = u.pad0;\n"
"    float3 col = float3(0.0010, 0.0017, 0.0036);\n"
"\n"
"    // Sector-specific volumetric palette & galactic plane tilt\n"
"    float3 neb_a = float3(0.038, 0.115, 0.185);  // Endor: deep oceanic teal & indigo\n"
"    float3 neb_b = float3(0.085, 0.175, 0.245);\n"
"    float3 neb_hi = float3(0.24, 0.34, 0.42);\n"
"    float3 g_up = normalize(float3(-0.28, 0.84, -0.46));\n"
"    float neb_strength = 0.72;\n"
"    if (sector == 1u) { // Yavin IV: warm gas-giant copper-gold & amber backlit dust ribbons (Homeworld vibe)\n"
"        neb_a = float3(0.18, 0.072, 0.028);\n"
"        neb_b = float3(0.34, 0.165, 0.055);\n"
"        neb_hi = float3(0.62, 0.38, 0.16);\n"
"        g_up = normalize(float3(0.32, 0.76, -0.56));\n"
"        neb_strength = 0.92;\n"
"    } else if (sector == 2u) { // Coruscant: royal-navy Core Worlds starlight belt & warm champagne dust\n"
"        neb_a = float3(0.036, 0.072, 0.175);\n"
"        neb_b = float3(0.14, 0.16, 0.24);\n"
"        neb_hi = float3(0.42, 0.34, 0.22);\n"
"        g_up = normalize(float3(-0.42, 0.74, -0.52));\n"
"        neb_strength = 0.82;\n"
"    } else if (sector == 3u) { // Tatooine: Outer Rim twin-sun golden sand-haze & dusty violet void\n"
"        neb_a = float3(0.11, 0.068, 0.125);\n"
"        neb_b = float3(0.26, 0.165, 0.078);\n"
"        neb_hi = float3(0.54, 0.38, 0.18);\n"
"        g_up = normalize(float3(0.18, 0.88, -0.44));\n"
"        neb_strength = 0.76;\n"
"    } else if (sector == 4u) { // Hoth: freezing cobalt & crystalline ice-cyan comet dust nebula\n"
"        neb_a = float3(0.032, 0.105, 0.24);\n"
"        neb_b = float3(0.12, 0.28, 0.46);\n"
"        neb_hi = float3(0.36, 0.62, 0.82);\n"
"        g_up = normalize(float3(-0.22, 0.82, 0.52));\n"
"        neb_strength = 0.88;\n"
"    } else if (sector == 5u) { // Mustafar: volcanic ash-obsidian & smoldering ember-crimson clouds\n"
"        neb_a = float3(0.16, 0.028, 0.018);\n"
"        neb_b = float3(0.38, 0.095, 0.025);\n"
"        neb_hi = float3(0.74, 0.26, 0.06);\n"
"        g_up = normalize(float3(-0.35, 0.72, -0.60));\n"
"        neb_strength = 1.05;\n"
"    }\n"
"\n"
"    float3 g_right = normalize(cross(float3(0.0, 1.0, 0.0), g_up));\n"
"    float3 g_fwd   = normalize(cross(g_up, g_right));\n"
"    float3 gd = float3(dot(rd, g_right), dot(rd, g_up), dot(rd, g_fwd));\n"
"    float lat = gd.y;\n"
"\n"
"    // Subtle live volumetric drift + subtle camera-position parallax so sky clouds breathe & shift smoothly\n"
"    float3 par = u.eye_time.xyz * 0.00055;\n"
"    float3 drift1 = float3(time * 0.007, -time * 0.0025, time * 0.004) + par;\n"
"    float3 drift2 = float3(-time * 0.005, time * 0.003, -time * 0.006) + par * 1.6;\n"
"\n"
"    float3 warp = float3(\n"
"        fbm3(gd * 2.2 + drift1 + float3(3.1, -1.7, 5.4)),\n"
"        fbm3(gd * 2.2 + drift1 + float3(-4.2, 6.3, -2.1)),\n"
"        fbm3(gd * 2.2 + drift1 + float3(1.9, 2.8, -6.5))\n"
"    ) - 0.5;\n"
"    float cloud_lo = fbm6(gd * 3.1 + warp * 1.15 + drift1 * 0.5);\n"
"    float cloud_hi = fbm6(gd * 7.4 + warp * 0.85 + drift2 * 0.6);\n"
"\n"
"    float band_env = exp(-lat * lat * 16.0);\n"
"    float wide_env = exp(-lat * lat * 4.2);\n"
"    float wisps = smoothstep(0.36, 0.78, cloud_lo) * 0.65 + smoothstep(0.44, 0.82, cloud_hi) * 0.35;\n"
"    float ridges = smoothstep(0.60, 0.84, cloud_hi) * band_env;\n"
"\n"
"    // Sunlit volumetric rim scattering inside the clouds facing the system star\n"
"    float3 sun_dir = normalize(float3(0.68, 0.56, 0.48));\n"
"    float sd = max(dot(rd, sun_dir), 0.0);\n"
"    float sun_scatter = pow(sd, 3.0) * 0.55 + 0.45;\n"
"\n"
"    float3 vol_neb = (neb_a * wide_env * wisps * 0.42\n"
"                    + neb_b * band_env * wisps * 0.52\n"
"                    + neb_hi * ridges * (0.35 + 0.65 * sun_scatter) * 0.48) * neb_strength;\n"
"\n"
"    // High-contrast dark absorbing dust lanes carving sharp silhouettes across the glowing clouds\n"
"    float rift_n = fbm6(gd * 5.8 + warp * 1.40 + drift2 * 0.35 + float3(8.7, -2.1, 4.3));\n"
"    float dark_rift = smoothstep(0.41, 0.69, rift_n) * exp(-lat * lat * 46.0);\n"
"    float dust_absorb = 1.0 - dark_rift * 0.88;\n"
"    col += vol_neb * dust_absorb;\n"
"\n"
"    // Crisp 4-tier photographic cube-mapped Retina starfield (no oversized crosses!)\n"
"    float3 mw_dust_stars = eval_star_layer(cc, 350.0, 0.890, 0.0016, 0.52, 3.7, time);\n"
"    col += mw_dust_stars * (0.10 + band_env * 1.15) * (0.20 + 0.80 * dust_absorb);\n"
"    col += eval_star_layer(cc, 225.0, 0.946, 0.0015, 0.54, 29.4, time) * (0.42 + 0.58 * dust_absorb);\n"
"    col += eval_star_layer(cc, 124.0, 0.972, 0.0014, 0.88, 71.1, time);\n"
"    col += eval_star_layer(cc, 58.0,  0.986, 0.0013, 1.25, 137.8, time);\n"
"    col += eval_hero_stars(cc, 26.0, time);\n"
"\n"
"    // System star solar disc, atmospheric corona & subtle Tatooine binary companion star\n"
"    float disc = smoothstep(0.99935, 0.99988, sd);\n"
"    float corona = pow(sd, 110.0) * 0.85 + pow(sd, 18.0) * 0.08;\n"
"    col += float3(1.0, 0.94, 0.82) * (disc * 4.2 + corona);\n"
"    if (sector == 3u) {\n"
"        float3 sun2 = normalize(float3(0.58, 0.48, 0.65));\n"
"        float sd2 = max(dot(rd, sun2), 0.0);\n"
"        col += float3(1.0, 0.72, 0.42) * (smoothstep(0.9995, 0.99992, sd2) * 3.4 + pow(sd2, 120.0) * 0.55);\n"
"    }\n"
"    return float4(col, 1.0);\n"
"}\n"
"\n"
"// --- 1B. Living 3D Rotating Galaxy Pipeline (24,000+ Real GPU Stars, Volumetric Nebulae & Dark Dust Lanes) ---\n"
"struct GalOut {\n"
"    float4 pos [[position]];\n"
"    float2 uv;\n"
"    float4 color;\n"
"    float seed;\n"
"};\n"
"\n"
"vertex GalOut gal_vs(\n"
"    uint vid [[vertex_id]],\n"
"    uint iid [[instance_id]],\n"
"    constant GalNode *nodes [[buffer(0)]],\n"
"    constant FrameUniforms &u [[buffer(1)]]\n"
") {\n"
"    GalNode n = nodes[iid];\n"
"    // Real differential Keplerian galactic rotation right on the GPU!\n"
"    float r_xz = length(float2(n.px, n.pz));\n"
"    float omega = 0.042 / (1.0 + r_xz * 0.020);\n"
"    float ang = u.eye_time.w * omega;\n"
"    float ca = cos(ang), sa = sin(ang);\n"
"    float3 center = float3(n.px * ca - n.pz * sa, n.py, n.px * sa + n.pz * ca);\n"
"\n"
"    float3 to_eye = u.eye_time.xyz - center;\n"
"    float dist = max(length(to_eye), 1.0f);\n"
"    float3 fwd = to_eye / dist;\n"
"    float3 up_ref = (abs(fwd.y) > 0.96) ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);\n"
"    float3 right = normalize(cross(up_ref, fwd));\n"
"    float3 up = cross(fwd, right);\n"
"\n"
"    // Preserve ultra-fine razor-sharp pinpoint star size (no chunky confetti dots!) while clouds stay true world-scale\n"
"    float sz = (n.size < 1.2) ? max(n.size * 0.58, dist * 0.00115) : n.size;\n"
"    float2 corners[6] = {\n"
"        float2(-1.0, -1.0), float2(1.0, -1.0), float2(1.0, 1.0),\n"
"        float2(-1.0, -1.0), float2(1.0, 1.0), float2(-1.0, 1.0)\n"
"    };\n"
"    float2 c = corners[vid];\n"
"    // Per-cloud organic rotation so volumetric clouds never look grid-aligned\n"
"    float cr = cos(n.seed * 6.2831853 + ang * 0.5), sr = sin(n.seed * 6.2831853 + ang * 0.5);\n"
"    float2 rc = (n.size >= 1.2) ? float2(c.x * cr - c.y * sr, c.x * sr + c.y * cr) : c;\n"
"    float3 wp = center + (right * rc.x + up * rc.y) * sz;\n"
"\n"
"    GalOut o;\n"
"    o.pos = u.vp * float4(wp, 1.0);\n"
"    o.uv = c;\n"
"    o.color = float4(n.r, n.g, n.b, n.alpha);\n"
"    o.seed = n.seed;\n"
"    return o;\n"
"}\n"
"\n"
"fragment float4 gal_cloud_fs(GalOut in [[stage_in]]) {\n"
"    float r2 = dot(in.uv, in.uv);\n"
"    if (r2 > 1.0) discard_fragment();\n"
"    // Multi-lobe organic cosmic dust/nebula puff (zero hard circular discs!)\n"
"    float n1 = vnoise3(float3(in.uv * 2.4 + in.seed * 11.3, in.seed * 5.7));\n"
"    float n2 = vnoise3(float3(in.uv * 5.2 - in.seed * 7.1, in.seed * 3.1));\n"
"    float wisp = clamp(0.45 + 0.65 * n1 + 0.35 * (n2 - 0.5), 0.0, 1.0);\n"
"    float falloff = pow(1.0 - r2, 2.2) * wisp;\n"
"    float a = falloff * in.color.a;\n"
"    if (a < 0.004) discard_fragment();\n"
"    return float4(in.color.rgb, a);\n"
"}\n"
"\n"
"fragment float4 gal_star_fs(GalOut in [[stage_in]], constant FrameUniforms &u [[buffer(0)]]) {\n"
"    float r2 = dot(in.uv, in.uv);\n"
"    if (r2 > 1.0) discard_fragment();\n"
"    float tw = 0.88 + 0.12 * sin(u.eye_time.w * (1.2 + in.seed * 2.4) + in.seed * 95.0);\n"
"    float core = exp(-r2 * 18.0);\n"
"    float halo = exp(-r2 * 3.8) * 0.22;\n"
"    float3 col = in.color.rgb * (halo + core * 1.15) + float3(1.0) * (core * 0.22);\n"
"    return float4(col * tw, clamp((core + halo) * in.color.a * tw, 0.0, 1.0));\n"
"}\n"
"\n"
"// --- 2. Shadow-Mapped Cook-Torrance GGX PBR Ships, 6 Star Wars Worlds & Holographic Rings ---\n"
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
"    return smoothstep(0.42, 0.49, d);\n"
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
"static float sample_shadow_pcf(depth2d<float> smap, float4x4 light_vp, float3 wp, float3 N, float3 L) {\n"
"    constexpr sampler csamp(coord::normalized, filter::linear, address::clamp_to_edge, compare_func::less);\n"
"    float4 lp = light_vp * float4(wp + N * 0.45, 1.0);\n"
"    float3 ndc = lp.xyz / max(lp.w, 0.0001f);\n"
"    float2 suv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);\n"
"    if (suv.x < 0.01 || suv.x > 0.99 || suv.y < 0.01 || suv.y > 0.99 || ndc.z < 0.0 || ndc.z > 1.0) {\n"
"        return 1.0;\n"
"    }\n"
"    float bias = max(0.0012 * (1.0 - max(dot(N, L), 0.0)), 0.0005);\n"
"    float z = ndc.z - bias;\n"
"    float texel = 1.0 / 2048.0;\n"
"    float acc = 0.0;\n"
"    for (int oy = -1; oy <= 1; oy++) {\n"
"        for (int ox = -1; ox <= 1; ox++) {\n"
"            acc += smap.sample_compare(csamp, suv + float2(float(ox), float(oy)) * texel * 1.4, z);\n"
"        }\n"
"    }\n"
"    return acc / 9.0;\n"
"}\n"
"\n"
"fragment float4 mesh_fs(\n"
"    MeshOut in [[stage_in]],\n"
"    constant FrameUniforms &u [[buffer(1)]],\n"
"    constant ShadowUniforms &su [[buffer(2)]],\n"
"    constant DynLights &dl [[buffer(3)]],\n"
"    texture2d<float> tex_diff [[texture(0)]],\n"
"    texture2d<float> tex_em [[texture(1)]],\n"
"    depth2d<float> shadow_map [[texture(2)]]\n"
") {\n"
"    constexpr sampler samp(mag_filter::linear, min_filter::linear, mip_filter::linear, address::repeat, max_anisotropy(8));\n"
"    float3 N = normalize(in.normal);\n"
"    float3 V = normalize(u.eye_time.xyz - in.world_pos);\n"
"    float3 L_sun = normalize(su.sun_flag.xyz);\n"
"    float3 L_fill = normalize(float3(-0.70, 0.22, -0.58));\n"
"    float3 L_rim = normalize(float3(-0.35, -0.60, -0.72));\n"
"    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);\n"
"    float time = u.eye_time.w;\n"
"\n"
"    // --- A0. Razor-Thin 3D Holographic Ground Selection Bracket (flags & 64) ---\n"
"    if ((in.flags & 64u) != 0u) {\n"
"        float r = length(in.local_pos.xz);\n"
"        float t = clamp((r - 1.34) / 0.84, 0.0, 1.0);\n"
"        float outer = exp(-pow((t - 0.88) * 62.0, 2.0));\n"
"        float inner = exp(-pow((t - 0.72) * 70.0, 2.0)) * 0.24;\n"
"        float ang = atan2(in.local_pos.z, in.local_pos.x);\n"
"        float seg = smoothstep(0.18, 0.36, abs(sin(ang * 4.0 + time * 0.45)));\n"
"        float a = clamp((outer * (0.45 + 0.55 * seg) + inner) * 0.44, 0.0, 0.46);\n"
"        return float4(in.color * 0.88, a);\n"
"    }\n"
"\n"
"    // --- A. Sins II / Homeworld 3 Rim-Only Deflector Shield + Localized 3D Hex Impact Ripples (flags & 2) ---\n"
"    if ((in.flags & 2u) != 0u) {\n"
"        float2 h_uv = float2(atan2(in.local_normal.z, in.local_normal.x) * 7.2, in.local_normal.y * 9.0);\n"
"        float hex = hex_edge(h_uv);\n"
"        float ndv = abs(dot(N, V));\n"
"        float rim = pow(1.0 - ndv, 4.8);\n"
"        float pulse = in.glow;\n"
"\n"
"        // Localized 3D shield impact ripples triggered by nearby laser/explosion dynamic lights!\n"
"        float3 impact_rgb = float3(0.0);\n"
"        float impact_a = 0.0;\n"
"        uint lcnt = min(dl.count, 16u);\n"
"        for (uint li = 0u; li < lcnt; li++) {\n"
"            float3 lp = dl.pos_rad[li].xyz;\n"
"            float d_imp = length(in.world_pos - lp);\n"
"            if (d_imp < 22.0) {\n"
"                float atten = exp(-d_imp * d_imp / 78.0) * clamp(dl.col_int[li].w * 0.45, 0.0, 1.5);\n"
"                float wave = 0.5 + 0.5 * sin(d_imp * 1.45 - time * 16.0);\n"
"                float cell = (0.35 + 0.65 * hex) * (0.45 + 0.55 * wave);\n"
"                impact_rgb += mix(float3(0.35, 0.88, 1.0), dl.col_int[li].rgb, 0.45) * atten * cell * 2.4;\n"
"                impact_a += atten * cell * 0.52;\n"
"            }\n"
"        }\n"
"        float alpha = clamp((rim * 0.28 + hex * rim * 0.36) * pulse + impact_a, 0.0, 0.48);\n"
"        float3 scol = mix(float3(0.14, 0.68, 1.0), float3(0.65, 0.96, 1.0), hex * 0.65) * 1.15 + impact_rgb;\n"
"        return float4(scol, alpha);\n"
"    }\n"
"\n"
"    // --- B. Translucent Concentric Planetary Rings (flags & 8) ---\n"
"    if ((in.flags & 8u) != 0u) {\n"
"        float r = length(in.local_pos.xz);\n"
"        float t = clamp((r - 1.34) / 0.84, 0.0, 1.0);\n"
"        float bands = 0.55 + 0.45 * sin(t * 48.0) * cos(t * 19.0 + 0.7);\n"
"        float gap = smoothstep(0.02, 0.06, abs(t - 0.58));\n"
"        float edge = smoothstep(0.0, 0.09, t) * smoothstep(1.0, 0.86, t);\n"
"        float alpha = clamp(bands * gap * edge * 0.44, 0.0, 0.52);\n"
"        float3 rcol = in.color * mix(0.58, 1.15, bands) * (0.35 + 0.65 * max(dot(float3(0,1,0), L_sun), 0.2));\n"
"        return float4(rcol, alpha);\n"
"    }\n"
"\n"
"    // --- C. Sins II-Grade Multi-Layer Orbital Worlds: Drifting Clouds, Cloud Shadows, Ocean Glint & Sunset Terminator ---\n"
"    // biome: 0=Endor, 1=Yavin, 2=Coruscant, 3=Tatooine, 4=Hoth, 5=Mustafar/Sullust, 6=Dark Cratered Moon\n"
"    if ((in.flags & 4u) != 0u) {\n"
"        float3 ln = normalize(in.local_normal);\n"
"        float2 puv = float2(atan2(ln.z, ln.x) / 6.2831853 + 0.5, acos(clamp(ln.y, -1.0, 1.0)) / 3.14159265);\n"
"        float3 Lp = (u.mode_2d != 0u) ? normalize(float3(0.66, 0.48, 0.58)) : normalize(float3(0.62, 0.52, -0.58));\n"
"        float raw_ndl = dot(N, Lp);\n"
"        float ndl = max(raw_ndl, 0.0);\n"
"        float ndl_soft = smoothstep(-0.18, 0.28, raw_ndl);\n"
"        float night = smoothstep(0.10, -0.22, raw_ndl);\n"
"        float sunset_band = exp(-pow((raw_ndl - 0.02) / 0.14, 2.0));\n"
"        float ndv = max(dot(N, V), 0.0);\n"
"        float rim = pow(1.0 - ndv, 4.4);\n"
"        float rim_tight = pow(1.0 - ndv, 8.5);\n"
"\n"
"        if (in.biome == 6u) {\n"
"            // High-relief volcanic cratered moon\n"
"            float elev = fbm3(ln * 5.2);\n"
"            float cr = fbm3(ln * 18.0);\n"
"            float hval = elev * 0.58 + cr * 0.42;\n"
"            float3 dpdx = dfdx(in.world_pos), dpdy = dfdy(in.world_pos);\n"
"            float3 mn = normalize(N - (dpdx * dfdx(hval) + dpdy * dfdy(hval)) * 1.4);\n"
"            float3 surf = float3(0.24, 0.25, 0.28) * mix(0.42, 1.15, hval);\n"
"            float3 lit = surf * (0.012 + max(dot(mn, Lp), 0.0) * 0.96) + float3(0.28, 0.34, 0.44) * rim * ndl_soft * 0.16;\n"
"            return float4(lit, 1.0);\n"
"        }\n"
"\n"
"        float3 surf = tex_diff.sample(samp, puv).rgb * in.color;\n"
"        float pluma = dot(surf, float3(0.3, 0.59, 0.11));\n"
"        float3 dpdx = dfdx(in.world_pos);\n"
"        float3 dpdy = dfdy(in.world_pos);\n"
"        // Crisp terrain relief normal perturbation (dramatic shadows near the terminator!)\n"
"        float3 bump_n = normalize(N - (dpdx * dfdx(pluma) + dpdy * dfdy(pluma)) * 0.65);\n"
"        float bndl = max(dot(bump_n, Lp), 0.0);\n"
"\n"
"        // Separate rotating 3D volumetric cloud deck + real cloud shadows cast onto the surface!\n"
"        float c_ang = time * 0.014;\n"
"        float cc_a = cos(c_ang), ss_a = sin(c_ang);\n"
"        float3 cn = float3(ln.x * cc_a - ln.z * ss_a, ln.y, ln.x * ss_a + ln.z * cc_a);\n"
"        float3 cwarp = float3(fbm3(cn * 2.4 + 2.1), fbm3(cn * 2.4 - 3.7), fbm3(cn * 2.4 + 5.3)) - 0.5;\n"
"        float cloud_raw = fbm6(cn * 3.6 + cwarp * 0.95);\n"
"        float cloud_sh_raw = fbm6((cn + float3(0.035, 0.018, -0.025)) * 3.6 + cwarp * 0.95);\n"
"        float cloud_cov = 0.0;\n"
"        float cloud_shadow = 1.0;\n"
"        float3 cloud_tint = float3(0.96, 0.98, 1.0);\n"
"        float3 atmo_col = float3(0.22, 0.64, 1.0);\n"
"        float3 sunset_col = float3(1.0, 0.46, 0.16);\n"
"        float3 extra_em = float3(0.0);\n"
"        float3 ocean_spec = float3(0.0);\n"
"        float day_gain = (u.mode_2d != 0u) ? 1.18 : 1.02;\n"
"\n"
"        if (in.biome == 0u) {\n"
"            // Endor / Naboo / Mon Cala: lush oceans with wet sun glint + drifting white cyclone clouds & cloud shadows!\n"
"            surf *= 0.82;\n"
"            cloud_cov = smoothstep(0.50, 0.78, cloud_raw) * 0.62;\n"
"            cloud_shadow = 1.0 - smoothstep(0.50, 0.78, cloud_sh_raw) * 0.42;\n"
"            float is_ocean = smoothstep(0.02, 0.14, surf.b - surf.r * 0.85);\n"
"            float3 H_oc = normalize(Lp + V);\n"
"            float spec_oc = pow(max(dot(N, H_oc), 0.0), 42.0) * is_ocean * (1.0 - cloud_cov) * ndl;\n"
"            ocean_spec = float3(1.0, 0.95, 0.85) * spec_oc * 0.65;\n"
"            atmo_col = float3(0.24, 0.68, 1.0);\n"
"        } else if (in.biome == 1u) {\n"
"            // Yavin Prime turbulent banded crimson gas giant\n"
"            surf *= 0.84;\n"
"            cloud_cov = smoothstep(0.56, 0.84, cloud_raw) * 0.26;\n"
"            cloud_tint = float3(1.0, 0.72, 0.46);\n"
"            atmo_col = float3(0.98, 0.46, 0.18);\n"
"        } else if (in.biome == 2u) {\n"
"            // Coruscant ecumenopolis: gunmetal cityscape + blazing golden night city webs + high-altitude smog wisps\n"
"            float city_glow = smoothstep(0.30, 0.70, surf.r * 1.18 - surf.b * 0.30);\n"
"            surf *= 0.78;\n"
"            cloud_cov = smoothstep(0.58, 0.84, cloud_raw) * 0.24;\n"
"            cloud_shadow = 1.0 - smoothstep(0.58, 0.84, cloud_sh_raw) * 0.28;\n"
"            cloud_tint = float3(0.86, 0.90, 0.98);\n"
"            extra_em = float3(1.0, 0.74, 0.30) * city_glow * (0.28 + night * 2.35) * (1.0 - cloud_cov * 0.55);\n"
"            atmo_col = float3(0.36, 0.66, 1.0);\n"
"        } else if (in.biome == 3u) {\n"
"            // Tatooine / Geonosis warm desert + thin dust storms\n"
"            surf *= 0.82;\n"
"            cloud_cov = smoothstep(0.60, 0.86, cloud_raw) * 0.22;\n"
"            cloud_tint = float3(0.98, 0.86, 0.68);\n"
"            atmo_col = float3(0.96, 0.72, 0.38);\n"
"        } else if (in.biome == 4u) {\n"
"            // Hoth / Kamino glaciated world + icy jetstream clouds\n"
"            surf *= 0.78;\n"
"            cloud_cov = smoothstep(0.52, 0.80, cloud_raw) * 0.46;\n"
"            cloud_shadow = 1.0 - smoothstep(0.52, 0.80, cloud_sh_raw) * 0.35;\n"
"            atmo_col = float3(0.46, 0.80, 1.0);\n"
"        } else {\n"
"            // Mustafar / Sullust volcanic obsidian world + pulsing HDR molten lava rivers + glowing ash clouds!\n"
"            float lava = smoothstep(0.32, 0.72, surf.r * 1.38 - surf.b * 0.92);\n"
"            float pulse_l = 0.86 + 0.14 * sin(time * 2.1 + cloud_raw * 8.0);\n"
"            surf *= 0.72;\n"
"            cloud_cov = smoothstep(0.55, 0.82, cloud_raw) * 0.34;\n"
"            cloud_tint = float3(0.42, 0.22, 0.16);\n"
"            extra_em = float3(1.0, 0.40, 0.08) * lava * pulse_l * (1.05 + night * 2.65) * (1.0 - cloud_cov * 0.45);\n"
"            atmo_col = float3(1.0, 0.36, 0.10);\n"
"            sunset_col = float3(1.0, 0.28, 0.06);\n"
"        }\n"
"\n"
"        // Surface lit with terrain relief & cloud shadows + separate sunlit cloud deck with warm sunset terminator tint\n"
"        float3 surf_lit = surf * (0.015 + bndl * day_gain * cloud_shadow) + ocean_spec + extra_em;\n"
"        float3 cloud_col = mix(cloud_tint, sunset_col, sunset_band * 0.58) * (0.02 + ndl * day_gain * 1.08);\n"
"        float3 lit = mix(surf_lit, cloud_col, cloud_cov);\n"
"        // Dual-layer Rayleigh + Mie atmospheric scattering + sunset terminator horizon scatter\n"
"        lit += mix(atmo_col, sunset_col, sunset_band * 0.45) * rim * (0.04 + ndl_soft * 1.25);\n"
"        lit += mix(atmo_col, float3(0.88, 0.96, 1.0), 0.45) * rim_tight * ndl_soft * 0.72;\n"
"        return float4(lit, 1.0);\n"
"    }\n"
"\n"
"    // --- D. Dark Volcanic Sculpted Asteroids (flags & 16) ---\n"
"    if ((in.flags & 16u) != 0u) {\n"
"        float r1 = fbm3(in.local_pos * 2.8);\n"
"        float r2 = fbm3(in.local_pos * 8.5);\n"
"        float3 albedo = float3(0.20, 0.19, 0.19) * mix(0.45, 1.20, r1 * 0.65 + r2 * 0.35);\n"
"        float3 N_rock = normalize(N + float3(r2 - 0.5, r1 - 0.5, (r2 - r1) * 0.5) * 0.55);\n"
"        float3 lit = ggx_direct(N_rock, V, L_sun, albedo, 0.12, 0.88, float3(2.4, 2.25, 2.05));\n"
"        lit += albedo * (0.015 + 0.05 * max(dot(N_rock, L_fill), 0.0));\n"
"        return float4(lit, 1.0);\n"
"    }\n"
"\n"
"    // --- E. Volumetric Flickering HDR Ion Engine Plasma Cones ---\n"
"    if (in.emissive > 0.05) {\n"
"        float flicker = 0.90 + 0.10 * sin(time * 28.0 + in.world_pos.x * 1.7 + in.world_pos.z * 2.3);\n"
"        float core_hot = pow(max(dot(N, V), 0.0), 1.6);\n"
"        float3 eng_rgb = mix(in.color, float3(0.94, 0.98, 1.0), core_hot * 0.42) * (in.emissive * flicker * 1.12);\n"
"        return float4(eng_rgb, 1.0);\n"
"    }\n"
"\n"
"    // --- F. Sins II / Homeworld 3 Cook-Torrance GGX PBR Ships: Multi-Scale Hull Plating, Weathering, Planet IBL & Dynamic Lights ---\n"
"    float3 tex_col = tex_diff.sample(samp, in.uv).rgb;\n"
"    float3 em_col = tex_em.sample(samp, in.uv).rgb;\n"
"    float3 albedo = pow(max(tex_col, float3(0.002)), float3(1.06)) * in.color * 0.96;\n"
"    float luma = dot(albedo, float3(0.299, 0.587, 0.114));\n"
"    float cmax = max(albedo.r, max(albedo.g, albedo.b));\n"
"    float cmin = min(albedo.r, min(albedo.g, albedo.b));\n"
"    float sat = (cmax > 0.001) ? ((cmax - cmin) / cmax) : 0.0;\n"
"\n"
"    // 3-Tier Procedural Warship Armor Plating, Recessed Trenches & Micro-Greeble Detail\n"
"    // (gives giant warships like Executor SSD & Malevolence intricate multi-kilometer hull plating!)\n"
"    float3 p_bulk_id = floor(in.local_pos * float3(0.38, 0.55, 0.24));\n"
"    float bulk_rnd = hash13(p_bulk_id + float3(11.3, 7.1, 3.7));\n"
"    float3 p_bulk_f = abs(fract(in.local_pos * float3(0.38, 0.55, 0.24)) - 0.5);\n"
"    float bulk_seam = 1.0 - smoothstep(0.455, 0.496, max(p_bulk_f.x, max(p_bulk_f.y, p_bulk_f.z)));\n"
"    float3 p_sub_id = floor(in.local_pos * 1.45);\n"
"    float sub_rnd = hash13(p_sub_id + float3(29.1, -13.4, 5.9));\n"
"    float3 p_sub_f = abs(fract(in.local_pos * 1.45) - 0.5);\n"
"    float sub_seam = 1.0 - smoothstep(0.445, 0.495, max(p_sub_f.x, max(p_sub_f.y, p_sub_f.z)));\n"
"    float micro_grit = fbm3(in.local_pos * 3.6 + float3(4.2, -1.9, 8.1));\n"
"    float seam = bulk_seam * 0.65 + sub_seam * 0.35;\n"
"    // Per-armor-plate subtle reflectance & battle-weathering variation\n"
"    float plate_tone = mix(0.84, 1.14, bulk_rnd * 0.55 + sub_rnd * 0.25 + micro_grit * 0.20);\n"
"    albedo *= mix(1.0, plate_tone, 0.68);\n"
"    // Recessed panel trenches darken albedo subtly for industrial warship contrast\n"
"    albedo *= (0.78 + 0.22 * seam);\n"
"\n"
"    float height_sig = luma * 0.85 + bulk_seam * 0.16 + sub_seam * 0.10 + (bulk_rnd - 0.5) * 0.08 + micro_grit * 0.09;\n"
"    float3 dpdx = dfdx(in.world_pos);\n"
"    float3 dpdy = dfdy(in.world_pos);\n"
"    float dlx = dfdx(height_sig);\n"
"    float dly = dfdy(height_sig);\n"
"    float3 grad = dpdx * dlx + dpdy * dly;\n"
"    float glen = length(grad);\n"
"    float3 N_pbr = (glen > 0.00001) ? normalize(N - (grad / max(glen, 0.012f)) * min(glen * 3.4, 0.34)) : N;\n"
"\n"
"    // Physical material split: saturated painted faction livery = matte dielectric; bare durasteel = crisp metal!\n"
"    float is_paint = smoothstep(0.18, 0.45, sat);\n"
"    float metallic = mix(clamp(0.46 + (1.0 - luma) * 0.42 + (bulk_rnd - 0.5) * 0.16, 0.32, 0.88), 0.14, is_paint);\n"
"    float base_rough = mix(clamp(0.18 + luma * 0.28 + (micro_grit - 0.5) * 0.18, 0.14, 0.52), 0.46, is_paint);\n"
"    // Analytical Specular Anti-Aliasing (Toksvig normal-variance clamping kills shimmering thin edges!)\n"
"    float3 dndx = dfdx(N_pbr), dndy = dfdy(N_pbr);\n"
"    float nvar = clamp(dot(dndx, dndx) + dot(dndy, dndy), 0.0, 1.0);\n"
"    float roughness = sqrt(clamp(base_rough * base_rough + nvar * 0.44, 0.030, 0.94));\n"
"    // Crevice & recessed armor-trench ambient occlusion\n"
"    float ao = clamp(0.64 + 0.36 * luma, 0.50, 1.0) * (0.76 + 0.24 * seam);\n"
"\n"
"    // Real 3x3 PCF directional shadow map\n"
"    float shadow = 1.0;\n"
"    if (su.sun_flag.w > 0.5) {\n"
"        shadow = mix(0.16, 1.0, sample_shadow_pcf(shadow_map, su.light_vp, in.world_pos, N, L_sun));\n"
"    }\n"
"\n"
"    // Per-Sector Planet-Bounce IBL (ships orbiting Mustafar pick up molten red belly glow; Endor gets cyan ocean bounce!)\n"
"    float3 planet_bounce = float3(0.16, 0.38, 0.54);\n"
"    float3 sky_zenith = float3(0.14, 0.24, 0.42);\n"
"    if (u.pad0 == 1u)      { planet_bounce = float3(0.58, 0.26, 0.10); sky_zenith = float3(0.24, 0.16, 0.12); }\n"
"    else if (u.pad0 == 2u) { planet_bounce = float3(0.44, 0.34, 0.20); sky_zenith = float3(0.14, 0.22, 0.40); }\n"
"    else if (u.pad0 == 3u) { planet_bounce = float3(0.54, 0.40, 0.22); sky_zenith = float3(0.20, 0.18, 0.28); }\n"
"    else if (u.pad0 == 4u) { planet_bounce = float3(0.36, 0.60, 0.80); sky_zenith = float3(0.14, 0.28, 0.48); }\n"
"    else if (u.pad0 == 5u) { planet_bounce = float3(0.84, 0.24, 0.06); sky_zenith = float3(0.28, 0.10, 0.08); }\n"
"\n"
"    // Direct Sun + Planet-Under-Bounce Fill + Grazing Rim\n"
"    float3 L_planet = normalize(float3(-0.32, -0.82, -0.46));\n"
"    float3 lit = ggx_direct(N_pbr, V, L_sun, albedo, metallic, roughness, float3(3.75, 3.55, 3.28)) * shadow;\n"
"    lit += ggx_direct(N_pbr, V, L_planet, albedo, metallic, min(0.85, roughness + 0.15), planet_bounce * 1.15) * ao;\n"
"    lit += ggx_direct(N_pbr, V, L_fill, albedo, metallic, roughness, sky_zenith * 1.45) * ao;\n"
"    lit += ggx_direct(N_pbr, V, L_rim, albedo, metallic, roughness, float3(0.24, 0.38, 0.56)) * ao;\n"
"\n"
"    // Real-Time Dynamic Combat Point Lights (nearby explosions & turbolasers cast live colored light onto ship hulls!)\n"
"    uint lcnt = min(dl.count, 16u);\n"
"    for (uint li = 0u; li < lcnt; li++) {\n"
"        float3 lvec = dl.pos_rad[li].xyz - in.world_pos;\n"
"        float rad = max(dl.pos_rad[li].w, 1.0f);\n"
"        float d2 = dot(lvec, lvec);\n"
"        if (d2 < rad * rad) {\n"
"            float dist = sqrt(max(d2, 0.01f));\n"
"            float att = pow(clamp(1.0 - dist / rad, 0.0, 1.0), 2.0) * dl.col_int[li].w;\n"
"            lit += ggx_direct(N_pbr, V, lvec / dist, albedo, metallic, roughness, dl.col_int[li].rgb * att);\n"
"        }\n"
"    }\n"
"\n"
"    // Hemisphere + Metallic Environmental Reflection IBL\n"
"    float3 R = reflect(-V, N_pbr);\n"
"    float3 env_col = mix(planet_bounce * 0.45, sky_zenith * 0.55, clamp(R.y * 0.5 + 0.5, 0.0, 1.0));\n"
"    float sun_spec_env = pow(max(dot(R, L_sun), 0.0), mix(26.0, 6.0, roughness)) * 0.34 * shadow;\n"
"    float3 hemi_col = mix(planet_bounce * 0.14, sky_zenith * 0.18, clamp(N_pbr.y * 0.5 + 0.5, 0.0, 1.0));\n"
"    lit += (albedo * (float3(0.035) + hemi_col) + mix(env_col, albedo * env_col * 1.4, metallic) * (0.28 + fresnel * 0.72) + mix(float3(0.35), albedo, metallic) * sun_spec_env * fresnel) * ao;\n"
"\n"
"    // Sharp emissive bridge windows, ventral hangars & thruster lightmaps\n"
"    float em_lum = max(em_col.r, max(em_col.g, em_col.b));\n"
"    if (em_lum > 0.45) {\n"
"        float boost = smoothstep(0.45, 0.88, em_lum);\n"
"        lit += em_col * (boost * 4.0);\n"
"    }\n"
"\n"
"    if ((in.flags & 1u) != 0u) {\n"
"        lit += float3(0.95, 0.82, 0.34) * (fresnel * 0.18);\n"
"    }\n"
"    return float4(lit, 1.0);\n"
"}\n"
"\n"
"// --- 3. ILM-Grade Star Wars Tapered Blaster, Turbolaser, Crackling Ion & Proton Torpedo Beams ---\n"
"struct BeamOut {\n"
"    float4 pos [[position]];\n"
"    float2 uv;\n"
"    float4 color;\n"
"    float style;\n"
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
"    // Pad quad slightly for clean outer glow falloff without clipping\n"
"    side *= b.width * 2.15;\n"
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
"    o.style = b.pad0;\n"
"    return o;\n"
"}\n"
"\n"
"fragment float4 beam_fs(BeamOut in [[stage_in]], constant FrameUniforms &u [[buffer(1)]]) {\n"
"    float x = in.uv.x; // 0 = trailing tail, 1 = blazing spearhead leading tip\n"
"    float y = (in.uv.y - 0.5) * 2.0;\n"
"    float t = u.eye_time.w;\n"
"    float3 base_rgb = in.color.rgb;\n"
"\n"
"    // Style 0: Soft Engine Plasma Contrail / Repair Beam / Hyperspace Streak\n"
"    if (in.style < 0.5) {\n"
"        float d = abs(y);\n"
"        float core = exp(-d * d * 18.0);\n"
"        float halo = exp(-d * d * 3.8) * 0.45;\n"
"        float fade = smoothstep(0.0, 0.65, x) * smoothstep(1.0, 0.90, x);\n"
"        float a = clamp((core + halo) * fade * in.color.a, 0.0, 1.0);\n"
"        return float4(base_rgb * (1.2 + core * 0.9), a);\n"
"    }\n"
"\n"
"    // Style 3: Crackling Electric Ion Cannon Arc Bolt\n"
"    if (in.style > 2.5 && in.style < 3.5) {\n"
"        float arc = sin(x * 26.0 - t * 65.0) * 0.14 + sin(x * 54.0 + t * 92.0) * 0.06;\n"
"        float taper = mix(0.28, 1.0, smoothstep(0.0, 0.85, x)) * smoothstep(1.0, 0.90, x);\n"
"        float d = abs(y - arc * taper) / max(0.22f, taper);\n"
"        float bolt = exp(-d * d * 42.0);\n"
"        float arc_glow = exp(-d * d * 5.2);\n"
"        float tip_flare = exp(-pow((x - 0.90) * 14.0, 2.0)) * exp(-y * y * 10.0);\n"
"        float3 col = base_rgb * (arc_glow * 2.2 + tip_flare * 1.8) + mix(base_rgb, float3(0.95, 0.98, 1.0), 0.72) * (bolt * 2.4 + tip_flare * 1.4);\n"
"        float a = clamp((bolt + arc_glow * 0.72 + tip_flare) * taper * in.color.a, 0.0, 1.0);\n"
"        return float4(col, a);\n"
"    }\n"
"\n"
"    // Style 6: Continuous Silky Homeworld 3 Curved Fighter & Capital Engine Contrail Ribbon (ZERO segment dashes!)\n"
"    if (in.style > 5.5) {\n"
"        float d = abs(y);\n"
"        float core = exp(-d * d * 20.0);\n"
"        float glow = exp(-d * d * 3.4) * 0.52;\n"
"        float3 col = base_rgb * (1.35 + glow * 0.85) + mix(base_rgb, float3(1.0), 0.55) * (core * 1.15);\n"
"        float a = clamp((core * 0.95 + glow) * in.color.a, 0.0, 1.0);\n"
"        return float4(col, a);\n"
"    }\n"
"\n"
"    // Style 5: Animated 3D Hyperspace Trade Corridor (Sins II phase-lane pulses!)\n"
"    if (in.style > 4.5) {\n"
"        float d = abs(y);\n"
"        float core = exp(-d * d * 24.0);\n"
"        float glow = exp(-d * d * 3.8) * 0.45;\n"
"        float pkt1 = pow(0.5 + 0.5 * sin(x * 18.0 - t * 3.6), 8.0);\n"
"        float pkt2 = pow(0.5 + 0.5 * sin(x * 18.0 + t * 2.4 + 2.1), 10.0);\n"
"        float ends = smoothstep(0.0, 0.06, x) * smoothstep(1.0, 0.94, x);\n"
"        float energy = (core * 0.65 + glow + core * (pkt1 * 1.45 + pkt2 * 0.85)) * ends;\n"
"        float3 col = base_rgb * (1.15 + pkt1 * 1.2) + float3(0.95, 0.98, 1.0) * (core * pkt1 * 0.75);\n"
"        return float4(col, clamp(energy * in.color.a, 0.0, 1.0));\n"
"    }\n"
"\n"
"    // Style 4: Proton Torpedo (Glowing Golden-White Plasma Warhead + Fiery Exhaust Ribbon)\n"
"    if (in.style > 3.5) {\n"
"        float head_d = length(float2((x - 0.86) * 5.5, y * 1.8));\n"
"        float orb = exp(-head_d * head_d * 4.5);\n"
"        float wobble = sin(x * 32.0 - t * 55.0) * 0.08 * (1.0 - x);\n"
"        float tail_taper = smoothstep(0.0, 0.85, x) * smoothstep(0.96, 0.84, x);\n"
"        float td = abs(y - wobble) / max(0.18f, tail_taper * 0.85);\n"
"        float exhaust = exp(-td * td * 14.0) * tail_taper;\n"
"        float3 col = float3(1.0, 0.36, 0.06) * exhaust * 2.1 + float3(1.0, 0.88, 0.45) * orb * 3.4;\n"
"        float a = clamp(orb + exhaust * 0.85, 0.0, 1.0);\n"
"        return float4(col, a);\n"
"    }\n"
"\n"
"    // Style 1 (Starfighter Blaster) & Style 2 (Heavy Capital Turbolaser):\n"
"    // Authentic ILM tapered teardrop bolt: needle-sharp hot spearhead at x=0.92, sleek plasma wake trailing to x=0,\n"
"    // with hyper-saturated outer plasma aura & razor-thin hot inner filament (NO blurry white cotton swabs!)\n"
"    bool heavy = (in.style > 1.5);\n"
"    float head_profile = smoothstep(1.0, 0.90, x);\n"
"    float tail_profile = pow(smoothstep(0.0, 0.88, x), heavy ? 0.72 : 0.88);\n"
"    float width_env = mix(0.16, 1.0, tail_profile) * head_profile;\n"
"    float d = abs(y) / max(0.12f, width_env);\n"
"\n"
"    // Subtle travelling plasma pulse along turbolaser shaft\n"
"    float pulse = heavy ? (0.88 + 0.12 * sin(x * 22.0 - t * 48.0)) : 1.0;\n"
"    // Razor-thin hot inner filament (never blows out entire width to flat white!)\n"
"    float inner_core = exp(-d * d * (heavy ? 54.0 : 68.0)) * smoothstep(0.18, 0.92, x) * head_profile;\n"
"    // Saturated mid-plasma body\n"
"    float body = exp(-d * d * (heavy ? 11.5 : 15.0)) * tail_profile * head_profile * pulse;\n"
"    // Tight saturated outer plasma corona\n"
"    float corona = exp(-d * d * 2.8) * tail_profile * head_profile * 0.52;\n"
"    // Blazing leading spearhead pinpoint\n"
"    float spear = exp(-pow((x - 0.91) * 14.0, 2.0)) * exp(-y * y * 14.0);\n"
"\n"
"    // Keep color HYPER-SATURATED even under ACES filmic tone mapping!\n"
"    float3 hot_tint = mix(base_rgb, float3(1.0, 1.0, 1.0), 0.62);\n"
"    float3 col = base_rgb * (body * 2.4 + corona * 1.45) + hot_tint * (inner_core * 2.5 + spear * 2.1);\n"
"    float a = clamp((inner_core + body * 0.88 + corona + spear * 0.85) * in.color.a, 0.0, 1.0);\n"
"    return float4(col, a);\n"
"}\n"
"\n"
"// --- 4. Sins II / Homeworld 3 Volumetric Turbulent Fireballs, Billowing Smoke, Shockwaves & Muzzle Flashes ---\n"
"struct PartOut {\n"
"    float4 pos [[position]];\n"
"    float2 uv;\n"
"    float4 color;\n"
"    float is_ring;\n"
"    float is_flash;\n"
"    float is_dust;\n"
"    float seed;\n"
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
"    float seed = fract(float(iid) * 0.61803399 + sz * 0.37);\n"
"    float ang = seed * 6.2831853;\n"
"    float ca = cos(ang), sa = sin(ang);\n"
"    float2 rc = (p.alpha > 1.5) ? c : float2(c.x * ca - c.y * sa, c.x * sa + c.y * ca);\n"
"    float3 wp = center + (right * rc.x + up * rc.y) * sz;\n"
"    PartOut o;\n"
"    o.pos = u.vp * float4(wp, 1.0);\n"
"    o.uv = c;\n"
"    float raw_a = p.alpha;\n"
"    o.is_dust = (raw_a < 0.0) ? 1.0 : 0.0;\n"
"    o.is_flash = (raw_a > 1.5) ? 1.0 : 0.0;\n"
"    float clean_a = (raw_a < 0.0) ? (-raw_a) : ((raw_a > 1.5) ? (raw_a - 2.0) : raw_a);\n"
"    o.color = float4(p.r, p.g, p.b, clean_a);\n"
"    o.is_ring = (p.size < 0.0) ? 1.0 : 0.0;\n"
"    o.seed = seed;\n"
"    return o;\n"
"}\n"
"\n"
"fragment float4 part_fs(PartOut in [[stage_in]], constant FrameUniforms &u [[buffer(1)]]) {\n"
"    float r = length(in.uv);\n"
"    if (r > 1.0) discard_fragment();\n"
"    float t = u.eye_time.w;\n"
"\n"
"    if (in.is_dust > 0.5) {\n"
"        // Volumetric billowing smoke clouds & 3D parallax space dust motes (swirling FBM wisps!)\n"
"        float n1 = vnoise3(float3(in.uv * 2.5 + in.seed * 13.7, t * 0.35 + in.seed * 7.1));\n"
"        float n2 = vnoise3(float3(in.uv * 5.2 - in.seed * 9.3, t * 0.55 + in.seed * 4.3));\n"
"        float wisp = clamp(0.42 + 0.58 * n1 + 0.25 * (n2 - 0.5), 0.0, 1.0);\n"
"        float soft = pow(max(0.0f, 1.0f - r * r), 1.9) * wisp;\n"
"        return float4(in.color.rgb, soft * in.color.a);\n"
"    }\n"
"\n"
"    if (in.is_ring > 0.5) {\n"
"        // Crisp plasma shockwave blast wave with subtle turbulent energy rim\n"
"        float turb = vnoise3(float3(in.uv * 4.5 + in.seed * 11.0, t * 3.0));\n"
"        float rad = r + (turb - 0.5) * 0.07;\n"
"        float ring = exp(-pow((rad - 0.84) / 0.055, 2.0));\n"
"        float wake = exp(-pow((rad - 0.72) / 0.14, 2.0)) * 0.22 * turb;\n"
"        float3 col = in.color.rgb * (ring * 3.2 + wake * 1.4) + float3(1.0, 0.96, 0.86) * (ring * 1.2);\n"
"        return float4(col, clamp((ring + wake) * in.color.a, 0.0, 1.0));\n"
"    }\n"
"\n"
"    if (in.is_flash > 0.5) {\n"
"        // Razor-crisp 4-point anamorphic Star Wars cannon muzzle & impact flare!\n"
"        float2 a = abs(in.uv);\n"
"        float spike_h = exp(-a.y * 24.0) * exp(-a.x * 3.4);\n"
"        float spike_v = exp(-a.x * 24.0) * exp(-a.y * 3.4);\n"
"        float core = exp(-r * r * 20.0);\n"
"        float flare = clamp(core + (spike_h + spike_v) * 0.78, 0.0, 1.0);\n"
"        float3 col = in.color.rgb * (flare * 2.6) + float3(1.0, 1.0, 1.0) * (core * 2.1);\n"
"        return float4(col, flare * in.color.a);\n"
"    }\n"
"\n"
"    // Volumetric Turbulent Blackbody Plasma Fireball (NO smooth round beige cotton balls!)\n"
"    float3 p3 = float3(in.uv * 2.8 + in.seed * 19.3, t * 2.4 + in.seed * 13.7);\n"
"    float turb = fbm3(p3);\n"
"    float fine = vnoise3(p3 * 2.6 + float3(3.1, -5.2, 2.7));\n"
"    float warped_r = r - (turb - 0.48) * 0.52 - (fine - 0.5) * 0.16;\n"
"    float dens = clamp(1.0 - warped_r * 1.18, 0.0, 1.0);\n"
"    if (dens < 0.02) discard_fragment();\n"
"    float heat = clamp(dens * (0.65 + 0.55 * in.color.a) + (fine - 0.45) * 0.28, 0.0, 1.0);\n"
"    // Physical blackbody ramp: dark charred edge -> deep molten crimson -> roaring orange -> blinding white-gold core\n"
"    float3 col;\n"
"    if (heat > 0.74) {\n"
"        col = mix(float3(3.2, 1.65, 0.35), float3(4.8, 4.3, 3.1), (heat - 0.74) / 0.26);\n"
"    } else if (heat > 0.42) {\n"
"        col = mix(in.color.rgb * 1.9, float3(3.2, 1.65, 0.35), (heat - 0.42) / 0.32);\n"
"    } else if (heat > 0.16) {\n"
"        col = mix(float3(0.45, 0.07, 0.02), in.color.rgb * 1.9, (heat - 0.16) / 0.26);\n"
"    } else {\n"
"        col = mix(float3(0.06, 0.04, 0.04), float3(0.45, 0.07, 0.02), heat / 0.16);\n"
"    }\n"
"    float alpha = clamp(smoothstep(0.02, 0.36, dens) * in.color.a, 0.0, 1.0);\n"
"    return float4(col, alpha);\n"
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
"    float soft = clamp((lum - 1.05) / 0.55, 0.0, 1.0);\n"
"    float contrib = max(0.0f, lum - 1.15) / max(lum, 0.001f);\n"
"    return float4(c * max(contrib, soft * soft * 0.25), 1.0);\n"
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
"    float2 texel = float2(1.0 / float(max(1u, hdr_tex.get_width())), 1.0 / float(max(1u, hdr_tex.get_height())));\n"
"    float3 cM = hdr_tex.sample(s, in.uv).rgb;\n"
"    // Sub-pixel edge-aware luma AA on top of 4x MSAA (eliminates diagonal ship/laser edge jaggies!)\n"
"    float3 cNW = hdr_tex.sample(s, in.uv + float2(-texel.x, -texel.y)).rgb;\n"
"    float3 cNE = hdr_tex.sample(s, in.uv + float2( texel.x, -texel.y)).rgb;\n"
"    float3 cSW = hdr_tex.sample(s, in.uv + float2(-texel.x,  texel.y)).rgb;\n"
"    float3 cSE = hdr_tex.sample(s, in.uv + float2( texel.x,  texel.y)).rgb;\n"
"    const float3 luma_w = float3(0.299, 0.587, 0.114);\n"
"    float lM  = dot(cM / (1.0 + cM), luma_w);\n"
"    float lNW = dot(cNW / (1.0 + cNW), luma_w);\n"
"    float lNE = dot(cNE / (1.0 + cNE), luma_w);\n"
"    float lSW = dot(cSW / (1.0 + cSW), luma_w);\n"
"    float lSE = dot(cSE / (1.0 + cSE), luma_w);\n"
"    float lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));\n"
"    float lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));\n"
"    float3 hdr = cM;\n"
"    if ((lMax - lMin) > max(0.045, lMax * 0.12)) {\n"
"        float2 dir = float2(-((lNW + lNE) - (lSW + lSE)), ((lNW + lSW) - (lNE + lSE)));\n"
"        float dir_r = max((lNW + lNE + lSW + lSE) * 0.03125, 0.0078125);\n"
"        float rcp_min = 1.0 / (min(abs(dir.x), abs(dir.y)) + dir_r);\n"
"        dir = clamp(dir * rcp_min, float2(-3.0), float2(3.0)) * texel;\n"
"        float3 rgbA = 0.5 * (hdr_tex.sample(s, in.uv + dir * (1.0 / 3.0 - 0.5)).rgb + hdr_tex.sample(s, in.uv + dir * (2.0 / 3.0 - 0.5)).rgb);\n"
"        float3 rgbB = 0.5 * rgbA + 0.25 * (hdr_tex.sample(s, in.uv + dir * -0.5).rgb + hdr_tex.sample(s, in.uv + dir * 0.5).rgb);\n"
"        float lB = dot(rgbB / (1.0 + rgbB), luma_w);\n"
"        hdr = (lB < lMin || lB > lMax) ? rgbA : rgbB;\n"
"    }\n"
"    float3 b1 = bloom_half.sample(s, in.uv).rgb;\n"
"    float3 b2 = bloom_quarter.sample(s, in.uv).rgb;\n"
"    float3 col = hdr + b1 * 0.24 + b2 * 0.34;\n"
"    col = aces_tonemap(col * 1.05);\n"
"    float2 vc = in.uv - 0.5;\n"
"    float vig = 1.0 - dot(vc, vc) * 0.28;\n"
"    col *= vig;\n"
"    col = pow(max(col, float3(0.0)), float3(1.0 / 2.2));\n"
"    return float4(col, 1.0);\n"
"}\n"
"\n"
"// --- 6. AAA Star Wars HUD: Obsidian Glass, Circular Radar, 3D Ship Portraits, Vector Emblems & Smooth Hyperspace Lines ---\n"
"struct HudOut {\n"
"    float4 pos [[position]];\n"
"    float2 px_pos;\n"
"    float2 rect_size;\n"
"    float2 uv;\n"
"    float4 fill;\n"
"    float4 border;\n"
"    uint style;\n"
"    uint extra_id;\n"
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
"    float2 sp;\n"
"    if (r.style == 6u) {\n"
"        // Smooth anti-aliased glowing line from (r.x, r.y) to (r.w, r.h) with thickness r.r\n"
"        float2 a = float2(r.x, r.y);\n"
"        float2 b = float2(r.w, r.h);\n"
"        float2 d = b - a;\n"
"        float len = max(length(d), 0.001f);\n"
"        float2 perp = float2(-d.y, d.x) / len;\n"
"        float half_w = max(1.5f, r.r);\n"
"        sp = mix(a, b, c.x) + perp * ((c.y * 2.0 - 1.0) * half_w);\n"
"    } else {\n"
"        sp = float2(r.x + c.x * r.w, r.y + c.y * r.h);\n"
"    }\n"
"    float2 ndc = float2((sp.x / u.nebula_sw.w) * 2.0 - 1.0, 1.0 - (sp.y / u.screen_h) * 2.0);\n"
"    HudOut o;\n"
"    o.pos = float4(ndc, 0.0, 1.0);\n"
"    o.px_pos = float2(c.x * r.w, c.y * r.h);\n"
"    o.rect_size = float2(r.w, r.h);\n"
"    o.uv = c;\n"
"    o.fill = float4(r.r, r.g, r.b, r.a);\n"
"    o.border = float4(r.br, r.bg, r.bb, r.ba);\n"
"    o.style = r.style;\n"
"    o.extra_id = r.pad0;\n"
"    return o;\n"
"}\n"
"\n"
"fragment float4 hud_fs(\n"
"    HudOut in [[stage_in]],\n"
"    constant FrameUniforms &u [[buffer(1)]],\n"
"    texture2d<float> portrait_atlas [[texture(0)]],\n"
"    texture2d<float> emblem_atlas [[texture(1)]]\n"
") {\n"
"    constexpr sampler samp(mag_filter::linear, min_filter::linear, mip_filter::linear, address::clamp_to_edge);\n"
"\n"
"    // Style 6: Smooth glowing holographic hyperspace trade route line!\n"
"    if (in.style == 6u) {\n"
"        float dist = abs(in.uv.y - 0.5) * 2.0;\n"
"        float core = exp(-dist * dist * 10.0);\n"
"        float glow = exp(-dist * dist * 2.2) * 0.45;\n"
"        float end_fade = smoothstep(0.0, 0.08, in.uv.x) * smoothstep(1.0, 0.92, in.uv.x);\n"
"        float pulse = 0.85 + 0.15 * sin(in.uv.x * 18.0 - u.eye_time.w * 2.2);\n"
"        float a = clamp((core + glow) * end_fade * in.border.a * pulse, 0.0, 1.0);\n"
"        return float4(in.border.rgb * (1.0 + core * 0.6), a);\n"
"    }\n"
"\n"
"    // Style 4: Bright Studio-Lit 3D Ship Portrait Thumbnail (6x6 atlas of all 31 ships, heroes & defense towers!)\n"
"    if (in.style == 4u) {\n"
"        uint idx = min(in.extra_id, 35u);\n"
"        float col_i = float(idx % 6u);\n"
"        float row_i = float(idx / 6u);\n"
"        float2 suv = (float2(col_i, row_i) + in.uv) / 6.0;\n"
"        float4 p = portrait_atlas.sample(samp, suv);\n"
"        float2 pc = in.uv * 2.0 - 1.0;\n"
"        float bg_glow = exp(-dot(pc, pc) * 1.55) * 0.34;\n"
"        float3 studio_bg = float3(0.20, 0.42, 0.66) * bg_glow;\n"
"        // Lift dark hulls (Executor SSD, TIEs, Vulture Droids) cleanly so silhouettes always pop!\n"
"        float3 lifted = pow(max(p.rgb * 1.52 + float3(0.035), float3(0.0)), float3(0.78)) * in.fill.rgb;\n"
"        float3 comp = mix(studio_bg * in.fill.rgb, lifted, p.a);\n"
"        float out_a = max(p.a, bg_glow * 1.35) * in.fill.a;\n"
"        return float4(comp, clamp(out_a, 0.0, 1.0));\n"
"    }\n"
"\n"
"    // Style 5: Crisp CoreGraphics Vector Faction Emblem (0=Empire, 1=Rebels, 2=Republic, 3=CIS)\n"
"    if (in.style == 5u) {\n"
"        uint idx = min(in.extra_id, 3u);\n"
"        float2 euv = float2((float(idx) + in.uv.x) * 0.25, in.uv.y);\n"
"        float cov = emblem_atlas.sample(samp, euv).r;\n"
"        if (cov < 0.03) discard_fragment();\n"
"        return float4(in.fill.rgb, in.fill.a * cov);\n"
"    }\n"
"\n"
"    float w = in.rect_size.x, h = in.rect_size.y;\n"
"    float px = in.px_pos.x, py = in.px_pos.y;\n"
"\n"
"    // Style 1: Sins II / Homeworld 3 Circular Precision Tactical Radar Disc\n"
"    if (in.style == 1u) {\n"
"        float2 c = float2(px / max(1.0f, w), py / max(1.0f, h)) * 2.0 - 1.0;\n"
"        float r = length(c);\n"
"        if (r > 1.0) discard_fragment();\n"
"        float aa_edge = 1.0 - smoothstep(0.985, 1.0, r);\n"
"        float outer = smoothstep(0.945, 0.985, r);\n"
"        float inner_rim = exp(-pow((r - 0.91) * 75.0, 2.0)) * 0.45;\n"
"        float ring1 = exp(-pow((r - 0.64) * 60.0, 2.0)) * 0.30;\n"
"        float ring2 = exp(-pow((r - 0.32) * 60.0, 2.0)) * 0.24;\n"
"        float cross_l = (exp(-pow(c.x * 110.0, 2.0)) + exp(-pow(c.y * 110.0, 2.0))) * 0.18 * smoothstep(0.92, 0.10, r);\n"
"        float ang = atan2(c.y, c.x);\n"
"        float ticks = (r > 0.86 && r < 0.94) ? smoothstep(0.92, 0.99, abs(cos(ang * 12.0))) * 0.55 : 0.0;\n"
"        float sweep_ang = fmod(u.eye_time.w * 1.1, 6.2831853) - 3.14159265;\n"
"        float da = ang - sweep_ang;\n"
"        if (da < -3.14159265) da += 6.2831853;\n"
"        if (da >  3.14159265) da -= 6.2831853;\n"
"        float sweep = (da <= 0.0 && da > -0.95) ? exp(da * 3.6) * 0.28 : 0.0;\n"
"        float3 base = in.fill.rgb * (1.0 - r * 0.28) + in.border.rgb * (ring1 + ring2 + cross_l + sweep + inner_rim + ticks);\n"
"        float3 col = mix(base, in.border.rgb * 1.45, outer);\n"
"        return float4(col, clamp((in.fill.a + outer * 0.25) * aa_edge, 0.0, 0.96));\n"
"    }\n"
"\n"
"    // Style 3: Crisp thin circular holographic ring\n"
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
"    // Style 9: Frosted Floating 3D Map Nameplate Pill (razor contrast over bright galaxy!)\n"
"    if (in.style == 9u) {\n"
"        float cut = min(5.0f, h * 0.35f);\n"
"        float d_tl = px + py - cut;\n"
"        float d_br = (w - px) + (h - py) - cut;\n"
"        float d_edge = min(min(px, w - px), min(py, h - py));\n"
"        float d_shape = min(d_edge, min(d_tl, d_br) * 0.7071);\n"
"        float mask = smoothstep(-0.6, 0.6, d_shape);\n"
"        if (mask < 0.02) discard_fragment();\n"
"        float rim = (1.0 - smoothstep(0.6, 1.5, d_shape)) * in.border.a;\n"
"        float3 col = mix(in.fill.rgb * (1.0 - (py / max(1.0f, h)) * 0.25), in.border.rgb, rim);\n"
"        return float4(col, in.fill.a * mask);\n"
"    }\n"
"\n"
"    // Style 8: Luminous Brushed-Gold Primary CTA Button (Sins II / Homeworld 3 hero button!)\n"
"    if (in.style == 8u) {\n"
"        float cut = min(8.0f, h * 0.25f);\n"
"        float d_tl = px + py - cut;\n"
"        float d_br = (w - px) + (h - py) - cut;\n"
"        float d_edge = min(min(px, w - px), min(py, h - py));\n"
"        float d_shape = min(d_edge, min(d_tl, d_br) * 0.7071);\n"
"        float mask = smoothstep(-0.7, 0.7, d_shape);\n"
"        if (mask < 0.02) discard_fragment();\n"
"        float vy = py / max(1.0f, h);\n"
"        float vx = px / max(1.0f, w);\n"
"        float3 top_gold = in.fill.rgb * 1.18;\n"
"        float3 bot_gold = in.fill.rgb * 0.66;\n"
"        float3 col = mix(top_gold, bot_gold, pow(vy, 0.85));\n"
"        float sheen_pos = fract(u.eye_time.w * 0.16) * 2.2 - 0.6;\n"
"        float sheen = exp(-pow((vx - vy * 0.35 - sheen_pos) * 7.5, 2.0)) * 0.22;\n"
"        col += float3(1.0, 0.96, 0.78) * sheen;\n"
"        float top_hi = exp(-pow((py - 1.2) * 1.6, 2.0)) * 0.45;\n"
"        float rim = (1.0 - smoothstep(0.7, 1.8, d_shape));\n"
"        col += float3(1.0, 0.96, 0.82) * top_hi;\n"
"        col = mix(col, in.border.rgb * 1.2, rim * 0.85);\n"
"        return float4(col, in.fill.a * mask);\n"
"    }\n"
"\n"
"    // Style 7: Tactile Sci-Fi Command Button (chamfered smoked glass, top specular rim & glowing status bar!)\n"
"    if (in.style == 7u) {\n"
"        float cut = (h >= 34.0) ? 6.0 : 4.0;\n"
"        float d_tl = px + py - cut;\n"
"        float d_br = (w - px) + (h - py) - cut;\n"
"        float d_edge = min(min(px, w - px), min(py, h - py));\n"
"        float d_shape = min(d_edge, min(d_tl, d_br) * 0.7071);\n"
"        float mask = smoothstep(-0.65, 0.65, d_shape);\n"
"        if (mask < 0.02) discard_fragment();\n"
"        float vy = py / max(1.0f, h);\n"
"        float vx = px / max(1.0f, w);\n"
"        float3 col = mix(in.fill.rgb * 1.38 + float3(0.015, 0.024, 0.038), in.fill.rgb * 0.72, vy);\n"
"        float diag = exp(-pow((vx * 0.8 + vy * 0.5 - 0.32) * 3.8, 2.0)) * 0.055;\n"
"        col += float3(0.72, 0.88, 1.0) * diag;\n"
"        float top_hi = exp(-pow((py - 1.1) * 2.0, 2.0)) * 0.16;\n"
"        col += float3(0.78, 0.90, 1.0) * top_hi;\n"
"        if (in.extra_id == 1u || in.extra_id == 2u || in.extra_id == 3u) {\n"
"            float bar_glow = exp(-pow((1.0 - vy) * 4.5, 2.0)) * ((in.extra_id == 2u) ? 0.34 : 0.20);\n"
"            float led = smoothstep(h - 2.6, h - 0.8, py);\n"
"            col += in.border.rgb * (bar_glow + led * ((in.extra_id == 2u) ? 0.95 : 0.65));\n"
"        }\n"
"        float rim = (1.0 - smoothstep(0.65, 1.65, d_shape)) * in.border.a;\n"
"        bool in_corner = (px < 7.0 && py > h - 7.0) || (px > w - 7.0 && py < 7.0);\n"
"        float corner_boost = in_corner ? 1.55 : 1.0;\n"
"        col = mix(col, in.border.rgb * corner_boost, clamp(rim, 0.0, 1.0));\n"
"        return float4(col, clamp((in.fill.a + rim * 0.25) * mask, 0.0, 0.98));\n"
"    }\n"
"\n"
"    // Style 0: Sins II / Homeworld 3 Chamfered Smoked-Glass Tactical Panel (anti-aliased SDF + corner brackets!)\n"
"    float cut = (w > 180.0 && h > 56.0) ? 10.0 : ((w > 50.0 && h > 22.0) ? 5.0 : 0.0);\n"
"    float d_tl = px + py - cut;\n"
"    float d_br = (w - px) + (h - py) - cut;\n"
"    float d_edge = min(min(px, w - px), min(py, h - py));\n"
"    float d_shape = (cut > 0.5) ? min(d_edge, min(d_tl, d_br) * 0.7071) : d_edge;\n"
"    float mask = smoothstep(-0.65, 0.65, d_shape);\n"
"    if (mask < 0.02) discard_fragment();\n"
"    float vy = py / max(1.0f, h);\n"
"    float vx = px / max(1.0f, w);\n"
"    float3 col = mix(in.fill.rgb * 1.28 + float3(0.008, 0.014, 0.024), in.fill.rgb * 0.76, vy);\n"
"    float scan = 0.97 + 0.03 * sin(py * 1.57);\n"
"    col *= scan;\n"
"    float glass_sheen = exp(-pow((vx * 0.65 + vy * 0.75 - 0.28) * 3.2, 2.0)) * 0.032;\n"
"    col += float3(0.65, 0.85, 1.0) * glass_sheen;\n"
"    float top_hi = exp(-pow((py - 1.2) * 1.8, 2.0)) * 0.10;\n"
"    col += float3(0.75, 0.88, 1.0) * top_hi;\n"
"    float rim = (1.0 - smoothstep(0.65, 1.65, d_shape)) * in.border.a;\n"
"    float corner_tick = 0.0;\n"
"    if (w > 140.0 && h > 30.0) {\n"
"        bool tr_c = (px > w - 12.0 && py < 2.2) || (px > w - 2.2 && py < 12.0);\n"
"        bool bl_c = (px < 12.0 && py > h - 2.2) || (px < 2.2 && py > h - 12.0);\n"
"        if (tr_c || bl_c) corner_tick = 0.55;\n"
"    }\n"
"    col = mix(col, in.border.rgb * 1.15, clamp(rim, 0.0, 1.0));\n"
"    col += float3(0.55, 0.84, 1.0) * corner_tick;\n"
"    return float4(col, clamp((in.fill.a + rim * 0.22 + corner_tick * 0.35) * mask, 0.0, 0.98));\n"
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

static id<MTLRenderPipelineState> g_shadow_pso = nil;
static id<MTLRenderPipelineState> g_bg_pso = nil;
static id<MTLRenderPipelineState> g_gal_cloud_pso = nil;
static id<MTLRenderPipelineState> g_gal_star_pso = nil;
static id<MTLRenderPipelineState> g_mesh_pso = nil;
static id<MTLRenderPipelineState> g_mesh_1x_pso = nil;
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
static id<MTLTexture> g_shadow_tex = nil;
static id<MTLTexture> g_msaa_color = nil;
static id<MTLTexture> g_msaa_depth = nil;
static id<MTLTexture> g_hdr_tex = nil;
static id<MTLTexture> g_bloom_a = nil;
static id<MTLTexture> g_bloom_b = nil;
static id<MTLTexture> g_bloom_c = nil;
static id<MTLTexture> g_bloom_d = nil;
static uint32_t g_rt_w = 0, g_rt_h = 0;

static id<MTLTexture> g_font_tex = nil;
static float g_glyph_adv[96];
static id<MTLTexture> g_emblem_atlas = nil;
static id<MTLTexture> g_portrait_atlas = nil;
static id<MTLTexture> g_white_tex = nil;
static id<MTLTexture> g_black_tex = nil;
static id<MTLTexture> g_sky_tex = nil;
static id<MTLTexture> g_galaxy_tex = nil;
static id<MTLTexture> g_ship_diff[32];
static id<MTLTexture> g_ship_em[32];
static id<MTLTexture> g_planet_tex[6];
static AVAudioPlayer *g_music_players[4] = { nil, nil, nil, nil };
static int32_t g_active_music = -1;
static uint32_t g_music_muted = 0;

static id<MTLBuffer> g_mesh_vbuf = nil;
static id<MTLBuffer> g_gal_cloud_buf = nil;
static uint32_t g_gal_cloud_count = 0;
static id<MTLBuffer> g_gal_star_buf = nil;
static uint32_t g_gal_star_count = 0;
static EawMeshRange *g_mesh_ranges = NULL;
static size_t g_mesh_range_count = 0;
static float g_mesh_radius[32];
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
- (void)otherMouseDragged:(NSEvent *)ev { [self updateMouse:ev]; }
- (void)mouseDown:(NSEvent *)ev { [self updateMouse:ev]; g_inp.left_down = 1; g_inp.left_pressed = 1; }
- (void)mouseUp:(NSEvent *)ev { [self updateMouse:ev]; g_inp.left_down = 0; g_inp.left_released = 1; }
- (void)rightMouseDown:(NSEvent *)ev { [self updateMouse:ev]; g_inp.right_down = 1; g_inp.right_pressed = 1; }
- (void)rightMouseUp:(NSEvent *)ev { [self updateMouse:ev]; g_inp.right_down = 0; g_inp.right_released = 1; }
- (void)otherMouseDown:(NSEvent *)ev { [self updateMouse:ev]; g_inp.middle_down = 1; }
- (void)otherMouseUp:(NSEvent *)ev { [self updateMouse:ev]; g_inp.middle_down = 0; }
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
    // macOS sends no keyUp while Command is held, so the camera ignores its keys until Command is released.
    BOOL held = down && !(mods & NSEventModifierFlagCommand);
    // WASD + Arrow keys both control effortless smooth camera panning!
    if (kc == 13 || kc == 126) g_inp.key_w = held ? 1 : 0;
    else if (kc == 0 || kc == 123) {
        g_inp.key_a = held ? 1 : 0;
        if (down && !ev.isARepeat && kc == 0 && (mods & NSEventModifierFlagCommand)) g_inp.key_a_all_pressed = 1;
    }
    else if (kc == 1 || kc == 125) g_inp.key_s = held ? 1 : 0;
    else if (kc == 2 || kc == 124) g_inp.key_d = held ? 1 : 0;
    else if (kc == 12) g_inp.key_q = held ? 1 : 0;
    else if (kc == 14) g_inp.key_e = held ? 1 : 0;
    else if (down && !ev.isARepeat) {
        if (kc == 49) g_inp.key_space_pressed = 1;
        else if (kc == 8) g_inp.key_c_pressed = 1;
        else if (kc == 53) g_inp.key_esc_pressed = 1;
        else if (kc == 46) g_inp.key_m_pressed = 1;
        else if (kc == 3) g_inp.key_f_pressed = 1;     // F: Focus & Follow selected flagship
        else if (kc == 17) g_inp.key_t_pressed = 1;    // T: Attack-Move
        else if (kc == 4) g_inp.key_h_pressed = 1;     // H: Hold Position
        else if (kc == 7) g_inp.key_x_pressed = 1;     // X: Stop
        else if (kc == 15) g_inp.key_r_pressed = 1;    // R: Emergency Hyperspace Retreat
        else if (kc == 48) g_inp.key_tab_pressed = 1;  // Tab: Toggle 1x/2x Speed
        else if (kc == 6) g_inp.key_z_pressed = 1;     // Z: Power to Weapons
        else if (kc == 9) g_inp.key_v_pressed = 1;     // V: Boost Shields
        else if (kc == 11) g_inp.key_b_pressed = 1;    // B: Ion Mega-Pulse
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
    if (mods & NSEventModifierFlagCommand) g_inp.key_w = g_inp.key_a = g_inp.key_s = g_inp.key_d = g_inp.key_q = g_inp.key_e = 0;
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

    id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    [blit generateMipmapsForTexture:tex];
    [blit endEncoding];
    [cmd commit];
    return tex;
}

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

// Bakes razor-sharp CoreGraphics vector emblems (4 x 256x256):
// 0 = Galactic Empire 6-Spoke Cog, 1 = Rebel Alliance Starbird, 2 = Galactic Republic 8-Spoke Crest, 3 = Separatist CIS Hex Crest
static void build_emblem_atlas(void) {
    const int S = 256, W = S * 4, H = S;
    uint8_t *pixels = calloc((size_t)W * (size_t)H, 1);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
    CGContextRef ctx = CGBitmapContextCreate(pixels, W, H, 8, W, cs, (CGBitmapInfo)kCGImageAlphaNone);
    CGContextSetAllowsAntialiasing(ctx, true);
    CGContextSetShouldAntialias(ctx, true);

    // 0: IMPERIAL 6-SPOKE COG
    {
        CGFloat cx = 128.0, cy = 128.0;
        CGContextSetGrayStrokeColor(ctx, 1.0, 1.0);
        CGContextSetLineWidth(ctx, 18.0);
        CGContextStrokeEllipseInRect(ctx, CGRectMake(cx - 98, cy - 98, 196, 196));
        CGContextSetLineWidth(ctx, 12.0);
        CGContextStrokeEllipseInRect(ctx, CGRectMake(cx - 34, cy - 34, 68, 68));
        CGContextSetGrayFillColor(ctx, 1.0, 1.0);
        for (int i = 0; i < 6; i++) {
            double a = i * (M_PI / 3.0);
            CGContextSaveGState(ctx);
            CGContextTranslateCTM(ctx, cx, cy);
            CGContextRotateCTM(ctx, a);
            CGContextFillRect(ctx, CGRectMake(-8, 34, 16, 62));
            // Outer trapezoidal notch
            CGContextBeginPath(ctx);
            CGContextMoveToPoint(ctx, -18, 72);
            CGContextAddLineToPoint(ctx, 18, 72);
            CGContextAddLineToPoint(ctx, 11, 96);
            CGContextAddLineToPoint(ctx, -11, 96);
            CGContextClosePath(ctx);
            CGContextFillPath(ctx);
            CGContextRestoreGState(ctx);
        }
        // Cut dark inner slots between spokes
        CGContextSetGrayFillColor(ctx, 0.0, 1.0);
        CGContextFillEllipseInRect(ctx, CGRectMake(cx - 22, cy - 22, 44, 44));
    }

    // 1: REBEL ALLIANCE STARBIRD CREST
    {
        CGFloat cx = 256.0 + 128.0, cy = 128.0;
        CGContextSetGrayFillColor(ctx, 1.0, 1.0);
        CGContextBeginPath(ctx);
        CGContextAddArc(ctx, cx, cy - 4, 96, -0.35 * M_PI, 1.35 * M_PI, 1);
        CGContextAddArc(ctx, cx, cy + 12, 68, 1.32 * M_PI, -0.32 * M_PI, 0);
        CGContextClosePath(ctx);
        CGContextFillPath(ctx);
        // Central phoenix spire + twin wingtips
        CGContextBeginPath(ctx);
        CGContextMoveToPoint(ctx, cx, cy + 96);
        CGContextAddLineToPoint(ctx, cx - 22, cy + 20);
        CGContextAddLineToPoint(ctx, cx - 54, cy + 44);
        CGContextAddLineToPoint(ctx, cx - 32, cy - 26);
        CGContextAddLineToPoint(ctx, cx, cy - 58);
        CGContextAddLineToPoint(ctx, cx + 32, cy - 26);
        CGContextAddLineToPoint(ctx, cx + 54, cy + 44);
        CGContextAddLineToPoint(ctx, cx + 22, cy + 20);
        CGContextClosePath(ctx);
        CGContextFillPath(ctx);
    }

    // 2: GALACTIC REPUBLIC 8-SPOKE OPEN CIRCLE CREST
    {
        CGFloat cx = 512.0 + 128.0, cy = 128.0;
        CGContextSetGrayStrokeColor(ctx, 1.0, 1.0);
        CGContextSetLineWidth(ctx, 15.0);
        CGContextStrokeEllipseInRect(ctx, CGRectMake(cx - 98, cy - 98, 196, 196));
        CGContextSetGrayFillColor(ctx, 1.0, 1.0);
        CGContextFillEllipseInRect(ctx, CGRectMake(cx - 32, cy - 32, 64, 64));
        for (int i = 0; i < 8; i++) {
            double a = i * (M_PI / 4.0);
            CGContextSaveGState(ctx);
            CGContextTranslateCTM(ctx, cx, cy);
            CGContextRotateCTM(ctx, a);
            CGContextBeginPath(ctx);
            CGContextMoveToPoint(ctx, -6, 30);
            CGContextAddLineToPoint(ctx, 6, 30);
            CGContextAddLineToPoint(ctx, 13, 88);
            CGContextAddLineToPoint(ctx, -13, 88);
            CGContextClosePath(ctx);
            CGContextFillPath(ctx);
            CGContextRestoreGState(ctx);
        }
        CGContextSetGrayFillColor(ctx, 0.0, 1.0);
        CGContextFillEllipseInRect(ctx, CGRectMake(cx - 18, cy - 18, 36, 36));
    }

    // 3: SEPARATIST ALLIANCE (CIS) HEXAGONAL CREST
    {
        CGFloat cx = 768.0 + 128.0, cy = 128.0;
        CGContextSetGrayStrokeColor(ctx, 1.0, 1.0);
        CGContextSetLineWidth(ctx, 14.0);
        CGContextBeginPath(ctx);
        for (int i = 0; i < 6; i++) {
            double a = i * (M_PI / 3.0) + M_PI / 6.0;
            CGFloat px = cx + cos(a) * 96.0;
            CGFloat py = cy + sin(a) * 96.0;
            if (i == 0) CGContextMoveToPoint(ctx, px, py);
            else CGContextAddLineToPoint(ctx, px, py);
        }
        CGContextClosePath(ctx);
        CGContextStrokePath(ctx);
        CGContextSetGrayFillColor(ctx, 1.0, 1.0);
        for (int i = 0; i < 6; i++) {
            double a = i * (M_PI / 3.0);
            CGContextSaveGState(ctx);
            CGContextTranslateCTM(ctx, cx, cy);
            CGContextRotateCTM(ctx, a);
            CGContextBeginPath(ctx);
            CGContextMoveToPoint(ctx, -7, 22);
            CGContextAddLineToPoint(ctx, 7, 22);
            CGContextAddLineToPoint(ctx, 16, 70);
            CGContextAddLineToPoint(ctx, 0, 82);
            CGContextAddLineToPoint(ctx, -16, 70);
            CGContextClosePath(ctx);
            CGContextFillPath(ctx);
            CGContextRestoreGState(ctx);
        }
    }

    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);

    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm width:W height:H mipmapped:YES];
    td.usage = MTLTextureUsageShaderRead;
    g_emblem_atlas = [g_device newTextureWithDescriptor:td];
    [g_emblem_atlas replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:pixels bytesPerRow:W];
    free(pixels);

    id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    [blit generateMipmapsForTexture:g_emblem_atlas];
    [blit endEncoding];
    [cmd commit];
}

// Column-major matrix helpers for shadow map & offscreen 3D studio portrait renderer
static void mat4_mul(float out[16], const float a[16], const float b[16]) {
    for (int col = 0; col < 4; col++) {
        for (int row = 0; row < 4; row++) {
            out[col * 4 + row] =
                a[0 * 4 + row] * b[col * 4 + 0] +
                a[1 * 4 + row] * b[col * 4 + 1] +
                a[2 * 4 + row] * b[col * 4 + 2] +
                a[3 * 4 + row] * b[col * 4 + 3];
        }
    }
}

static void mat4_look_at(float m[16], float ex, float ey, float ez, float tx, float ty, float tz) {
    float fx = tx - ex, fy = ty - ey, fz = tz - ez;
    float fl = sqrtf(fx * fx + fy * fy + fz * fz);
    if (fl < 1e-5f) fl = 1.0f;
    fx /= fl; fy /= fl; fz /= fl;
    float ux = 0.0f, uy = 1.0f, uz = 0.0f;
    if (fabsf(fy) > 0.98f) { uy = 0.0f; uz = 1.0f; }
    float rx = fy * uz - fz * uy, ry = fz * ux - fx * uz, rz = fx * uy - fy * ux;
    float rl = sqrtf(rx * rx + ry * ry + rz * rz);
    rx /= rl; ry /= rl; rz /= rl;
    ux = ry * fz - rz * fy; uy = rz * fx - rx * fz; uz = rx * fy - ry * fx;
    m[0] = rx; m[4] = ry; m[8]  = rz; m[12] = -(rx * ex + ry * ey + rz * ez);
    m[1] = ux; m[5] = uy; m[9]  = uz; m[13] = -(ux * ex + uy * ey + uz * ez);
    m[2] = -fx; m[6] = -fy; m[10] = -fz; m[14] = (fx * ex + fy * ey + fz * ez);
    m[3] = 0.0f; m[7] = 0.0f; m[11] = 0.0f; m[15] = 1.0f;
}

static void mat4_ortho_metal(float m[16], float l, float r, float b, float t, float n, float f) {
    memset(m, 0, 16 * sizeof(float));
    m[0] = 2.0f / (r - l);
    m[5] = 2.0f / (t - b);
    m[10] = -1.0f / (f - n);
    m[12] = -(r + l) / (r - l);
    m[13] = -(t + b) / (t - b);
    m[14] = -n / (f - n);
    m[15] = 1.0f;
}

static void mat4_persp_metal(float m[16], float fov_y, float aspect, float n, float f) {
    memset(m, 0, 16 * sizeof(float));
    float y = 1.0f / tanf(fov_y * 0.5f);
    float x = y / aspect;
    m[0] = x; m[5] = y;
    m[10] = f / (n - f);
    m[11] = -1.0f;
    m[14] = (n * f) / (n - f);
}

// Photographs all 31 real sculpted Star Wars ships, heroes & defense towers offscreen into a 6x6 (1080x1080) atlas!
static void bake_ship_portraits(void) {
    if (!g_mesh_vbuf || !g_mesh_ranges || !g_mesh_1x_pso || !g_shadow_tex) return;
    const uint32_t tile = 180, grid = 6, W = tile * grid, H = tile * grid;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:W height:H mipmapped:YES];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    g_portrait_atlas = [g_device newTextureWithDescriptor:td];

    MTLTextureDescriptor *dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:W height:H mipmapped:NO];
    dd.storageMode = MTLStorageModePrivate;
    dd.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> pdepth = [g_device newTextureWithDescriptor:dd];

    id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
    MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = g_portrait_atlas;
    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
    rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    rpd.depthAttachment.texture = pdepth;
    rpd.depthAttachment.loadAction = MTLLoadActionClear;
    rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
    rpd.depthAttachment.clearDepth = 1.0;

    id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rpd];
    [enc setRenderPipelineState:g_mesh_1x_pso];
    [enc setDepthStencilState:g_depth_write];
    [enc setVertexBuffer:g_mesh_vbuf offset:0 atIndex:0];
    [enc setFragmentTexture:g_shadow_tex atIndex:2];

    EawShadowUniforms su;
    memset(&su, 0, sizeof(su));
    su.sun_x = 0.65f; su.sun_y = 0.58f; su.sun_z = 0.48f; su.has_shadows = 0.0f;
    [enc setFragmentBytes:&su length:sizeof(su) atIndex:2];
    EawDynLights empty_dl;
    memset(&empty_dl, 0, sizeof(empty_dl));
    [enc setFragmentBytes:&empty_dl length:sizeof(empty_dl) atIndex:3];

    size_t count = g_mesh_range_count < 31 ? g_mesh_range_count : 31;
    for (size_t mid = 0; mid < count; mid++) {
        uint32_t col = (uint32_t)(mid % grid);
        uint32_t row = (uint32_t)(mid / grid);
        MTLViewport vp_box = { (double)(col * tile), (double)(row * tile), (double)tile, (double)tile, 0.0, 1.0 };
        [enc setViewport:vp_box];

        float rad = g_mesh_radius[mid];
        if (rad < 1.0f) rad = 5.0f;
        float dist = rad * 2.15f;
        float ex = dist * 0.68f, ey = dist * 0.36f, ez = dist * 0.64f;
        float view[16], proj[16], vp[16];
        mat4_look_at(view, ex, ey, ez, 0.0f, 0.0f, 0.0f);
        mat4_persp_metal(proj, 0.62f, 1.0f, dist * 0.05f, dist * 8.0f);
        mat4_mul(vp, proj, view);

        EawFrameUniforms fu;
        memset(&fu, 0, sizeof(fu));
        memcpy(fu.vp, vp, sizeof(vp));
        fu.eye_x = ex; fu.eye_y = ey; fu.eye_z = ez;
        fu.screen_w = (float)tile; fu.screen_h = (float)tile;
        [enc setVertexBytes:&fu length:sizeof(fu) atIndex:1];
        [enc setFragmentBytes:&fu length:sizeof(fu) atIndex:1];

        EawMeshInstance inst;
        memset(&inst, 0, sizeof(inst));
        inst.scale = 1.0f;
        inst.yaw = 0.42f;
        inst.pitch = 0.08f;
        inst.roll = -0.10f;
        inst.mesh_id = (uint32_t)mid;
        inst.tint_r = 1.65f; inst.tint_g = 1.68f; inst.tint_b = 1.74f;
        [enc setVertexBytes:&inst length:sizeof(inst) atIndex:2];
        [enc setFragmentTexture:g_ship_diff[mid] atIndex:0];
        [enc setFragmentTexture:g_ship_em[mid] atIndex:1];

        EawMeshRange r = g_mesh_ranges[mid];
        if (r.vertex_count > 0) {
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:r.first_vertex vertexCount:r.vertex_count];
        }
    }
    [enc endEncoding];

    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    [blit generateMipmapsForTexture:g_portrait_atlas];
    [blit endEncoding];
    [cmd commit];
}

static id<MTLRenderPipelineState> make_pso(
    id<MTLLibrary> lib, NSString *vs, NSString *fs,
    MTLPixelFormat color_fmt, BOOL depth, int blend_mode, NSUInteger samples
) {
    MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
    d.vertexFunction = [lib newFunctionWithName:vs];
    if (fs) d.fragmentFunction = [lib newFunctionWithName:fs];
    d.rasterSampleCount = samples;
    if (color_fmt != MTLPixelFormatInvalid) {
        d.colorAttachments[0].pixelFormat = color_fmt;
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
    }
    if (depth) d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    NSError *err = nil;
    id<MTLRenderPipelineState> pso = [g_device newRenderPipelineStateWithDescriptor:d error:&err];
    if (!pso) NSLog(@"eaw-blood PSO error (%@/%@): %@", vs, fs, err);
    return pso;
}

static id<MTLTexture> make_rt(MTLPixelFormat fmt, uint32_t w, uint32_t h, MTLTextureUsage usage, NSUInteger samples) {
    if (w < 4) w = 4;
    if (h < 4) h = 4;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
    td.textureType = (samples > 1) ? MTLTextureType2DMultisample : MTLTextureType2D;
    td.sampleCount = samples;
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
        for (int i = 0; i < 31; i++) {
            NSString *dp = [tdir stringByAppendingPathComponent:[NSString stringWithFormat:@"ship_%d.jpg", i]];
            NSString *ep = [tdir stringByAppendingPathComponent:[NSString stringWithFormat:@"ship_%d_em.jpg", i]];
            id<MTLTexture> dt = load_image_texture(dp, YES);
            id<MTLTexture> et = load_image_texture(ep, YES);
            if (dt) g_ship_diff[i] = dt;
            if (et) g_ship_em[i] = et;
        }
        NSString *pnames[6] = {
            @"planet_endor.jpg", @"planet_yavin.jpg", @"planet_coruscant.jpg",
            @"planet_tatooine.jpg", @"planet_hoth.jpg", @"planet_volcanic.jpg"
        };
        for (int i = 0; i < 6; i++) {
            id<MTLTexture> pt = load_image_texture([tdir stringByAppendingPathComponent:pnames[i]], YES);
            if (pt) g_planet_tex[i] = pt;
        }
        id<MTLTexture> sky = load_image_texture([tdir stringByAppendingPathComponent:@"space_skybox.jpg"], YES);
        if (sky) g_sky_tex = sky;
        id<MTLTexture> gal = load_image_texture([tdir stringByAppendingPathComponent:@"galaxy_map.jpg"], YES);
        if (gal) g_galaxy_tex = gal;

        // Preload seamless looping Star Wars orchestral music tracks (0=Menu, 1=Battle, 2=Clone Wars, 3=Galactic)
        NSString *adir = [base stringByAppendingPathComponent:@"audio"];
        NSString *mnames[4] = { @"music_menu.m4a", @"music_battle.m4a", @"music_clonewars.m4a", @"music_galactic.m4a" };
        for (int i = 0; i < 4; i++) {
            NSString *mp = [adir stringByAppendingPathComponent:mnames[i]];
            if ([[NSFileManager defaultManager] fileExistsAtPath:mp]) {
                NSURL *url = [NSURL fileURLWithPath:mp];
                NSError *merr = nil;
                AVAudioPlayer *pl = [[AVAudioPlayer alloc] initWithContentsOfURL:url error:&merr];
                if (pl) {
                    pl.numberOfLoops = -1;
                    pl.volume = (i == 1 || i == 2) ? 0.30f : 0.38f;
                    [pl prepareToPlay];
                    g_music_players[i] = pl;
                }
            }
        }
    }
}

void eaw_mac_set_music(uint32_t track_id, uint32_t muted) {
    @autoreleasepool {
        if (getenv("EAW_SMOKE_FRAMES") != NULL) return;
        if (track_id >= 4u) track_id = 0u;
        if (muted != g_music_muted) {
            g_music_muted = muted;
            if (g_active_music >= 0 && g_active_music < 4 && g_music_players[g_active_music]) {
                if (muted) [g_music_players[g_active_music] pause];
                else [g_music_players[g_active_music] play];
            }
        }
        if ((int32_t)track_id == g_active_music) return;
        if (g_active_music >= 0 && g_active_music < 4 && g_music_players[g_active_music]) {
            [g_music_players[g_active_music] stop];
            g_music_players[g_active_music].currentTime = 0.0;
        }
        g_active_music = (int32_t)track_id;
        if (!g_music_muted && g_music_players[track_id]) {
            [g_music_players[track_id] play];
        }
    }
}

static float gal_rand(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return (float)((x >> 40) & 0xFFFFFFu) / (float)0x1000000u;
}

static float gal_gauss(uint64_t *s) {
    return (gal_rand(s) + gal_rand(s) + gal_rand(s) + gal_rand(s) - 2.0f) * 0.65f;
}

// Builds a silky, cinematic 38,000-node 3D barred-spiral galaxy (volumetric clouds, dark dust rifts & 36,000 fine orbiting 3D stars)
static void build_3d_galaxy(void) {
    const uint32_t MAX_CLOUDS = 2100;
    const uint32_t MAX_STARS  = 36000;
    EawGalNode *clouds = calloc(MAX_CLOUDS, sizeof(EawGalNode));
    EawGalNode *stars  = calloc(MAX_STARS, sizeof(EawGalNode));
    uint32_t ci = 0, si = 0;
    uint64_t rng = 0x57A8BA91C3E41F27ULL;

    const float bar_rot = 0.42f;
    const float cb = cosf(bar_rot), sb = sinf(bar_rot);

    // 1. Deep Cosmic Sapphire/Indigo Volumetric Spiral Arm Nebula Clouds (920)
    for (uint32_t i = 0; i < 920 && ci < MAX_CLOUDS; i++) {
        int arm = (int)(i % 4);
        int major = (arm % 2 == 0);
        float t = powf(gal_rand(&rng), 0.72f);
        float r = 16.0f + t * (major ? 122.0f : 104.0f);
        float base_ang = (float)arm * 1.5707963f + 2.35f * logf(1.0f + r / 12.5f);
        float ang = base_ang + gal_gauss(&rng) * (0.28f + t * 0.34f);
        float y = gal_gauss(&rng) * (3.4f * (1.0f - t * 0.42f));
        float cool = gal_rand(&rng);
        clouds[ci++] = (EawGalNode){
            cosf(ang) * r, y, sinf(ang) * r,
            12.0f + gal_rand(&rng) * 18.0f,
            0.05f + cool * 0.08f, 0.14f + cool * 0.18f, 0.42f + cool * 0.28f,
            (major ? 0.095f : 0.068f) * (1.0f - t * 0.48f),
            gal_rand(&rng), 0.0f, 0.0f, 0.0f
        };
    }

    // 2. Delicate H-II Star-Forming Rose/Violet Pockets along Spiral Ridges (310)
    for (uint32_t i = 0; i < 310 && ci < MAX_CLOUDS; i++) {
        int arm = (int)(i % 4);
        float t = 0.16f + powf(gal_rand(&rng), 0.85f) * 0.80f;
        float r = 20.0f + t * 106.0f;
        float base_ang = (float)arm * 1.5707963f + 2.35f * logf(1.0f + r / 12.5f);
        float ang = base_ang + gal_gauss(&rng) * 0.18f;
        float y = gal_gauss(&rng) * 2.2f;
        float rose = gal_rand(&rng);
        clouds[ci++] = (EawGalNode){
            cosf(ang) * r, y, sinf(ang) * r,
            6.0f + gal_rand(&rng) * 8.5f,
            0.52f + rose * 0.24f, 0.11f + rose * 0.10f, 0.32f + (1.0f - rose) * 0.24f,
            0.095f * (1.0f - t * 0.40f),
            gal_rand(&rng), 0.0f, 0.0f, 0.0f
        };
    }

    // 3. Dark Absorbing Cosmic Dust Filaments carving dramatic rifts inside every spiral arm (600)
    for (uint32_t i = 0; i < 600 && ci < MAX_CLOUDS; i++) {
        int arm = (int)(i % 4);
        float t = powf(gal_rand(&rng), 0.80f);
        float r = 11.0f + t * 104.0f;
        float base_ang = (float)arm * 1.5707963f + 2.35f * logf(1.0f + r / 12.5f) - 0.14f;
        float ang = base_ang + gal_gauss(&rng) * 0.11f;
        float y = gal_gauss(&rng) * 1.9f;
        clouds[ci++] = (EawGalNode){
            cosf(ang) * r, y, sinf(ang) * r,
            6.5f + gal_rand(&rng) * 9.5f,
            0.003f, 0.005f, 0.012f,
            0.48f + gal_rand(&rng) * 0.26f,
            gal_rand(&rng), 0.0f, 0.0f, 0.0f
        };
    }

    // 4. Controlled Warm Champagne-Gold Galactic Core Bar & Bulge Clouds (270 — rich glow, never blown-out white!)
    for (uint32_t i = 0; i < 270 && ci < MAX_CLOUDS; i++) {
        float t = powf(gal_rand(&rng), 1.40f);
        float lx = gal_gauss(&rng) * (29.0f * (0.22f + t));
        float lz = gal_gauss(&rng) * (13.0f * (0.22f + t));
        float px = lx * cb - lz * sb;
        float pz = lx * sb + lz * cb;
        float r = sqrtf(px * px + pz * pz);
        float y = gal_gauss(&rng) * (6.2f * expf(-r * 0.048f) + 1.1f);
        float core_k = expf(-r * r / 240.0f);
        clouds[ci++] = (EawGalNode){
            px, y, pz,
            8.0f + (1.0f - core_k) * 13.5f,
            0.78f, 0.56f + core_k * 0.18f, 0.30f + core_k * 0.28f,
            0.055f + core_k * 0.075f,
            gal_rand(&rng), 0.0f, 0.0f, 0.0f
        };
    }

    // 5. Galactic Bar & Core Bulge Ultra-Fine 3D Stars (5,200)
    for (uint32_t i = 0; i < 5200 && si < MAX_STARS; i++) {
        float u = powf(gal_rand(&rng), 1.35f);
        float lx = gal_gauss(&rng) * (32.0f * (0.16f + u));
        float lz = gal_gauss(&rng) * (15.0f * (0.16f + u));
        float px = lx * cb - lz * sb;
        float pz = lx * sb + lz * cb;
        float r = sqrtf(px * px + pz * pz);
        float y = gal_gauss(&rng) * (9.0f * expf(-r * 0.058f) + 1.0f);
        float ck = expf(-r * r / 290.0f);
        float temp = gal_rand(&rng);
        float sr = 0.96f;
        float sg = 0.76f + 0.16f * ck + 0.08f * temp;
        float sb_c = 0.46f + 0.34f * ck + 0.12f * temp;
        stars[si++] = (EawGalNode){
            px, y, pz,
            0.26f + powf(gal_rand(&rng), 3.6f) * 0.55f,
            sr, fminf(1.0f, sg), fminf(1.0f, sb_c),
            0.16f + 0.24f * ck,
            gal_rand(&rng), 0.0f, 0.0f, 0.0f
        };
    }

    // 6. Four Grand Organic Logarithmic Spiral Arms — 24,500 Ultra-Fine Misty 3D Pinpoint Stars
    for (uint32_t i = 0; i < 24500 && si < MAX_STARS; i++) {
        int arm = (int)(i % 4);
        int major = (arm % 2 == 0);
        float t = powf(gal_rand(&rng), 0.70f);
        float r = 11.0f + t * (major ? 128.0f : 110.0f);
        // Subtle organic spur perturbation so arms feel organic & feathery instead of rigid ribbons
        float spur = ((i % 7) == 0) ? (0.36f * (gal_rand(&rng) - 0.5f)) : 0.0f;
        float base_ang = (float)arm * 1.5707963f + 2.35f * logf(1.0f + r / 12.5f) + spur;
        float spread = gal_gauss(&rng) * (0.26f + t * 0.36f);
        float ang = base_ang + spread;
        float y = gal_gauss(&rng) * (4.0f * expf(-r * 0.015f) + 0.9f);
        float young = (spread > -0.06f && spread < 0.16f) ? gal_rand(&rng) : (gal_rand(&rng) * 0.52f);
        float sr, sg, sb_c;
        if (young > 0.55f) {
            sr = 0.56f; sg = 0.78f; sb_c = 1.00f;
        } else if (young > 0.25f) {
            sr = 0.88f; sg = 0.93f; sb_c = 1.00f;
        } else if (young > 0.10f) {
            sr = 1.00f; sg = 0.86f; sb_c = 0.64f;
        } else {
            sr = 1.00f; sg = 0.60f; sb_c = 0.40f;
        }
        float bright = powf(gal_rand(&rng), 3.4f);
        stars[si++] = (EawGalNode){
            cosf(ang) * r, y, sinf(ang) * r,
            0.22f + bright * 0.62f,
            sr, sg, sb_c,
            (0.14f + 0.58f * bright) * (1.0f - t * 0.38f),
            gal_rand(&rng), 0.0f, 0.0f, 0.0f
        };
    }

    // 7. Disc Fill & Inter-Arm Star Dust (3,500 soft faint stars unifying the galaxy disc naturally)
    for (uint32_t i = 0; i < 3500 && si < MAX_STARS; i++) {
        float t = powf(gal_rand(&rng), 0.75f);
        float r = 10.0f + t * 120.0f;
        float ang = gal_rand(&rng) * 6.2831853f;
        float y = gal_gauss(&rng) * (3.5f * (1.0f - t * 0.4f));
        float c = gal_rand(&rng);
        stars[si++] = (EawGalNode){
            cosf(ang) * r, y, sinf(ang) * r,
            0.20f + powf(gal_rand(&rng), 3.5f) * 0.42f,
            0.70f + c * 0.28f, 0.78f + c * 0.16f, 0.96f - c * 0.24f,
            (0.12f + gal_rand(&rng) * 0.22f) * (1.0f - t * 0.45f),
            gal_rand(&rng), 0.0f, 0.0f, 0.0f
        };
    }

    // 8. 3D Outer Galactic Halo Stars for Deep Camera Orbit Parallax (2,800)
    for (uint32_t i = 0; i < 2800 && si < MAX_STARS; i++) {
        float r = 18.0f + powf(gal_rand(&rng), 0.65f) * 165.0f;
        float ang = gal_rand(&rng) * 6.2831853f;
        float y = gal_gauss(&rng) * (20.0f + r * 0.13f);
        float c = gal_rand(&rng);
        stars[si++] = (EawGalNode){
            cosf(ang) * r, y, sinf(ang) * r,
            0.20f + powf(gal_rand(&rng), 3.2f) * 0.48f,
            0.74f + c * 0.24f, 0.80f + c * 0.16f, 0.96f - c * 0.22f,
            0.18f + gal_rand(&rng) * 0.36f,
            gal_rand(&rng), 0.0f, 0.0f, 0.0f
        };
    }

    g_gal_cloud_buf = [g_device newBufferWithBytes:clouds length:ci * sizeof(EawGalNode) options:MTLResourceStorageModeShared];
    g_gal_cloud_count = ci;
    g_gal_star_buf = [g_device newBufferWithBytes:stars length:si * sizeof(EawGalNode) options:MTLResourceStorageModeShared];
    g_gal_star_count = si;
    free(clouds);
    free(stars);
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

        // 4x MSAA Scene Pipelines + 2048px Directional Shadow Map Pipeline + 1x Portrait Pipeline
        g_shadow_pso = make_pso(lib, @"shadow_vs", nil, MTLPixelFormatInvalid, YES, 0, 1);
        g_bg_pso = make_pso(lib, @"bg_vs", @"bg_fs", MTLPixelFormatRGBA16Float, YES, 0, 4);
        g_gal_cloud_pso = make_pso(lib, @"gal_vs", @"gal_cloud_fs", MTLPixelFormatRGBA16Float, YES, 1, 4);
        g_gal_star_pso = make_pso(lib, @"gal_vs", @"gal_star_fs", MTLPixelFormatRGBA16Float, YES, 2, 4);
        g_mesh_pso = make_pso(lib, @"mesh_vs", @"mesh_fs", MTLPixelFormatRGBA16Float, YES, 0, 4);
        g_mesh_1x_pso = make_pso(lib, @"mesh_vs", @"mesh_fs", MTLPixelFormatBGRA8Unorm, YES, 0, 1);
        g_trans_pso = make_pso(lib, @"mesh_vs", @"mesh_fs", MTLPixelFormatRGBA16Float, YES, 1, 4);
        g_beam_pso = make_pso(lib, @"beam_vs", @"beam_fs", MTLPixelFormatRGBA16Float, YES, 2, 4);
        g_part_pso = make_pso(lib, @"part_vs", @"part_fs", MTLPixelFormatRGBA16Float, YES, 2, 4);
        g_bloom_ext_pso = make_pso(lib, @"post_vs", @"bloom_extract_fs", MTLPixelFormatRGBA16Float, NO, 0, 1);
        g_bloom_blur_pso = make_pso(lib, @"post_vs", @"bloom_blur_fs", MTLPixelFormatRGBA16Float, NO, 0, 1);
        g_comp_pso = make_pso(lib, @"post_vs", @"composite_fs", MTLPixelFormatBGRA8Unorm, NO, 0, 1);
        g_hud_pso = make_pso(lib, @"hud_vs", @"hud_fs", MTLPixelFormatBGRA8Unorm, NO, 1, 1);
        g_text_pso = make_pso(lib, @"text_vs", @"text_fs", MTLPixelFormatBGRA8Unorm, NO, 1, 1);

        MTLDepthStencilDescriptor *ds = [[MTLDepthStencilDescriptor alloc] init];
        ds.depthCompareFunction = MTLCompareFunctionLess;
        ds.depthWriteEnabled = YES;
        g_depth_write = [g_device newDepthStencilStateWithDescriptor:ds];
        ds.depthWriteEnabled = NO;
        g_depth_read = [g_device newDepthStencilStateWithDescriptor:ds];

        g_shadow_tex = make_rt(MTLPixelFormatDepth32Float, 2048, 2048, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, 1);

        g_white_tex = make_solid_tex(255, 255, 255, 255);
        g_black_tex = make_solid_tex(0, 0, 0, 255);
        g_sky_tex = make_solid_tex(4, 7, 15, 255);
        g_galaxy_tex = make_solid_tex(4, 7, 15, 255);
        for (int i = 0; i < 32; i++) {
            g_ship_diff[i] = g_white_tex;
            g_ship_em[i] = g_black_tex;
            g_mesh_radius[i] = 10.0f;
        }
        for (int i = 0; i < 6; i++) g_planet_tex[i] = g_white_tex;
        g_portrait_atlas = g_black_tex;

        build_font_atlas();
        build_3d_galaxy();
        build_emblem_atlas();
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
            for (size_t m = 0; m < rlen && m < 32; m++) {
                float max_r2 = 1.0f;
                uint32_t st = ranges[m].first_vertex;
                uint32_t cnt = ranges[m].vertex_count;
                for (uint32_t k = 0; k < cnt && (st + k) < vlen; k += 3) {
                    const EawMeshVertex *v = &verts[st + k];
                    float r2 = v->px * v->px + v->py * v->py + v->pz * v->pz;
                    if (r2 > max_r2) max_r2 = r2;
                }
                g_mesh_radius[m] = sqrtf(max_r2);
            }
        }
        // Bake crisp 3D studio-lit ship portrait thumbnails for the HUD right after upload!
        bake_ship_portraits();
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
        g_inp.key_f_pressed = 0;
        g_inp.key_t_pressed = 0;
        g_inp.key_h_pressed = 0;
        g_inp.key_x_pressed = 0;
        g_inp.key_r_pressed = 0;
        g_inp.key_tab_pressed = 0;
        g_inp.key_z_pressed = 0;
        g_inp.key_v_pressed = 0;
        g_inp.key_b_pressed = 0;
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
            g_msaa_color = make_rt(MTLPixelFormatRGBA16Float, pw, ph, MTLTextureUsageRenderTarget, 4);
            g_msaa_depth = make_rt(MTLPixelFormatDepth32Float, pw, ph, MTLTextureUsageRenderTarget, 4);
            g_hdr_tex = make_rt(MTLPixelFormatRGBA16Float, pw, ph, rt_read, 1);
            g_bloom_a = make_rt(MTLPixelFormatRGBA16Float, pw / 2, ph / 2, rt_read, 1);
            g_bloom_b = make_rt(MTLPixelFormatRGBA16Float, pw / 2, ph / 2, rt_read, 1);
            g_bloom_c = make_rt(MTLPixelFormatRGBA16Float, pw / 4, ph / 4, rt_read, 1);
            g_bloom_d = make_rt(MTLPixelFormatRGBA16Float, pw / 4, ph / 4, rt_read, 1);
            g_rt_w = pw;
            g_rt_h = ph;
        }

        id<CAMetalDrawable> drawable = [g_layer nextDrawable];
        if (!drawable) return;

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];

        // Compute sun shadow-map projection tightly covering the active combat focus!
        EawShadowUniforms su;
        float sx = 0.68f, sy = 0.56f, sz = 0.48f;
        float sl = sqrtf(sx * sx + sy * sy + sz * sz);
        sx /= sl; sy /= sl; sz /= sl;
        su.sun_x = sx; su.sun_y = sy; su.sun_z = sz;
        su.has_shadows = (uniforms->mode_2d == 0u) ? 1.0f : 0.0f;
        {
            float cx = uniforms->eye_x + uniforms->fwd_x * 115.0f;
            float cz = uniforms->eye_z + uniforms->fwd_z * 115.0f;
            float lview[16], lproj[16];
            mat4_look_at(lview, cx + sx * 260.0f, sy * 260.0f, cz + sz * 260.0f, cx, 0.0f, cz);
            mat4_ortho_metal(lproj, -170.0f, 170.0f, -170.0f, 170.0f, 10.0f, 620.0f);
            mat4_mul(su.light_vp, lproj, lview);
        }

        // === PASS 0: 2048x2048 Hardware Directional Shadow Map (Ships & Stations) ===
        if (uniforms->mode_2d == 0u && g_mesh_vbuf && instances && inst_len > 0) {
            MTLRenderPassDescriptor *srpd = [MTLRenderPassDescriptor renderPassDescriptor];
            srpd.depthAttachment.texture = g_shadow_tex;
            srpd.depthAttachment.loadAction = MTLLoadActionClear;
            srpd.depthAttachment.storeAction = MTLStoreActionStore;
            srpd.depthAttachment.clearDepth = 1.0;
            id<MTLRenderCommandEncoder> senc = [cmd renderCommandEncoderWithDescriptor:srpd];
            [senc setRenderPipelineState:g_shadow_pso];
            [senc setDepthStencilState:g_depth_write];
            [senc setDepthBias:2.0f slopeScale:2.5f clamp:0.02f];
            [senc setVertexBuffer:g_mesh_vbuf offset:0 atIndex:0];
            [senc setVertexBytes:&su length:sizeof(su) atIndex:1];
            for (size_t i = 0; i < inst_len; i++) {
                // Only opaque ships, stations & rocks cast directional shadows (skip planet/shield/rings)
                if ((instances[i].flags & (2u | 4u | 8u | 64u)) != 0u) continue;
                uint32_t mid = instances[i].mesh_id;
                if (mid >= g_mesh_range_count) continue;
                EawMeshRange r = g_mesh_ranges[mid];
                [senc setVertexBytes:&instances[i] length:sizeof(EawMeshInstance) atIndex:2];
                [senc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:r.first_vertex vertexCount:r.vertex_count];
            }
            [senc endEncoding];
        }

        // === PASS 1: 4x MSAA HDR 3D Scene Render -> Resolve to g_hdr_tex ===
        MTLRenderPassDescriptor *hdr_rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        hdr_rpd.colorAttachments[0].texture = g_msaa_color;
        hdr_rpd.colorAttachments[0].resolveTexture = g_hdr_tex;
        hdr_rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        hdr_rpd.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        hdr_rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.002, 0.003, 0.008, 1.0);
        hdr_rpd.depthAttachment.texture = g_msaa_depth;
        hdr_rpd.depthAttachment.loadAction = MTLLoadActionClear;
        hdr_rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
        hdr_rpd.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:hdr_rpd];

        [enc setRenderPipelineState:g_bg_pso];
        [enc setDepthStencilState:g_depth_read];
        [enc setFragmentBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:0];
        [enc setFragmentTexture:g_sky_tex atIndex:0];
        [enc setFragmentTexture:g_galaxy_tex atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

        // Living 3D Rotating Galaxy (24,000+ GPU-instanced volumetric clouds, dark dust rifts & orbiting stars!)
        if (uniforms->mode_2d != 0u && g_gal_cloud_buf && g_gal_star_buf) {
            [enc setDepthStencilState:g_depth_read];
            [enc setRenderPipelineState:g_gal_cloud_pso];
            [enc setVertexBuffer:g_gal_cloud_buf offset:0 atIndex:0];
            [enc setVertexBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:g_gal_cloud_count];

            [enc setRenderPipelineState:g_gal_star_pso];
            [enc setVertexBuffer:g_gal_star_buf offset:0 atIndex:0];
            [enc setVertexBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
            [enc setFragmentBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:g_gal_star_count];
        }

        // Harvest up to 16 live Dynamic Combat Point Lights from active explosions, flashes & heavy turbolasers!
        EawDynLights dl;
        memset(&dl, 0, sizeof(dl));
        if (uniforms->mode_2d == 0u) {
            if (particles && part_len > 0) {
                for (size_t i = 0; i < part_len && dl.count < 10u; i++) {
                    float a = particles[i].alpha;
                    if (a <= 0.15f) continue; // skip soft space dust & faded embers
                    float clean_a = (a > 1.5f) ? (a - 2.0f) : a;
                    float sz = fabsf(particles[i].size);
                    if (sz < 2.2f || clean_a < 0.22f) continue;
                    uint32_t k = dl.count++;
                    dl.pos_rad[k][0] = particles[i].px;
                    dl.pos_rad[k][1] = particles[i].py;
                    dl.pos_rad[k][2] = particles[i].pz;
                    dl.pos_rad[k][3] = fminf(110.0f, 26.0f + sz * 3.8f);
                    dl.col_int[k][0] = particles[i].r;
                    dl.col_int[k][1] = particles[i].g;
                    dl.col_int[k][2] = particles[i].b;
                    dl.col_int[k][3] = fminf(5.5f, clean_a * (sz > 8.0f ? 4.2f : 2.4f));
                }
            }
            if (beams && beam_len > 0) {
                for (size_t i = 0; i < beam_len && dl.count < MAX_DYN_LIGHTS; i++) {
                    if (beams[i].pad0 < 1.5f || beams[i].alpha < 0.35f) continue;
                    uint32_t k = dl.count++;
                    dl.pos_rad[k][0] = 0.5f * (beams[i].ax + beams[i].bx);
                    dl.pos_rad[k][1] = 0.5f * (beams[i].ay + beams[i].by);
                    dl.pos_rad[k][2] = 0.5f * (beams[i].az + beams[i].bz);
                    dl.pos_rad[k][3] = 48.0f;
                    dl.col_int[k][0] = beams[i].r;
                    dl.col_int[k][1] = beams[i].g;
                    dl.col_int[k][2] = beams[i].b;
                    dl.col_int[k][3] = 2.6f * beams[i].alpha;
                }
            }
        }

        if (g_mesh_vbuf && instances && inst_len > 0) {
            [enc setRenderPipelineState:g_mesh_pso];
            [enc setDepthStencilState:g_depth_write];
            [enc setVertexBuffer:g_mesh_vbuf offset:0 atIndex:0];
            [enc setVertexBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
            [enc setFragmentBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
            [enc setFragmentBytes:&su length:sizeof(EawShadowUniforms) atIndex:2];
            [enc setFragmentBytes:&dl length:sizeof(EawDynLights) atIndex:3];
            [enc setFragmentTexture:g_shadow_tex atIndex:2];

            for (size_t i = 0; i < inst_len; i++) {
                if ((instances[i].flags & (2u | 8u | 64u)) != 0u) continue;
                uint32_t mid = instances[i].mesh_id;
                if (mid >= g_mesh_range_count) continue;
                id<MTLTexture> dt = g_white_tex;
                if ((instances[i].flags & 4u) != 0u) {
                    uint32_t b_id = instances[i].pad0;
                    dt = (b_id < 6u) ? g_planet_tex[b_id] : g_white_tex;
                } else if (mid < 32) {
                    dt = g_ship_diff[mid];
                }
                id<MTLTexture> et = (mid < 32) ? g_ship_em[mid] : g_black_tex;
                [enc setFragmentTexture:dt atIndex:0];
                [enc setFragmentTexture:et atIndex:1];
                EawMeshRange r = g_mesh_ranges[mid];
                [enc setVertexBytes:&instances[i] length:sizeof(EawMeshInstance) atIndex:2];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:r.first_vertex vertexCount:r.vertex_count];
            }

            // Translucent Planetary Rings, 3D Holographic Selection Rings & Rim-Only Deflector Shields
            [enc setRenderPipelineState:g_trans_pso];
            [enc setDepthStencilState:g_depth_read];
            for (size_t i = 0; i < inst_len; i++) {
                if ((instances[i].flags & (2u | 8u | 64u)) == 0u) continue;
                uint32_t mid = instances[i].mesh_id;
                if (mid >= g_mesh_range_count) continue;
                [enc setCullMode:((instances[i].flags & 2u) != 0u) ? MTLCullModeBack : MTLCullModeNone];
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
            [enc setFragmentBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:beam_len];
        }

        if (particles && part_len > 0) {
            id<MTLBuffer> pb = [g_device newBufferWithBytes:particles length:part_len * sizeof(EawParticleInstance) options:MTLResourceStorageModeShared];
            [enc setRenderPipelineState:g_part_pso];
            [enc setDepthStencilState:g_depth_read];
            [enc setVertexBuffer:pb offset:0 atIndex:0];
            [enc setVertexBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
            [enc setFragmentBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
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

        // === PASS 3: ACES Filmic Composite + AAA HUD (3D Portraits, Emblems, Smooth Routes) + Retina DIN Text ===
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
            [oenc setFragmentTexture:g_portrait_atlas atIndex:0];
            [oenc setFragmentTexture:g_emblem_atlas atIndex:1];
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
        for (int i = 0; i < 4; i++) {
            if (g_music_players[i]) {
                [g_music_players[i] stop];
                g_music_players[i] = nil;
            }
        }
        g_active_music = -1;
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

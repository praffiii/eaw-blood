// Thin native macOS AppKit + Metal + CoreAudio platform layer for eaw-blood.
// All game simulation, 3D mesh generation, AI, Galactic Conquest, HUD layout, and PCM audio synthesis live in Blood.
#import <AudioToolbox/AudioToolbox.h>
#import <Cocoa/Cocoa.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    float px, py, pz;
    float nx, ny, nz;
    float r, g, b, emissive;
} EawMeshVertex;

typedef struct {
    uint32_t first_vertex;
    uint32_t vertex_count;
} EawMeshRange;

typedef struct {
    float vp[16];
    float eye_x, eye_y, eye_z, time;
    float nebula_r, nebula_g, nebula_b;
    float screen_w, screen_h, shake;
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

// Inline Metal shaders: starfield backdrop, 3D lit meshes, Fresnel shields, glowing beams, particles, HUD, bitmap text.
static NSString *const kEawShaders =
@"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct FrameUniforms {\n"
"    float4x4 vp;\n"
"    float4 eye_time;\n"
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
"};\n"
"\n"
"struct GlyphQuad {\n"
"    float x, y, w, h;\n"
"    float u0, v0, u1, v1;\n"
"    float r, g, b, a;\n"
"};\n"
"\n"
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
"static float hash21(float2 p) {\n"
"    p = fract(p * float2(123.34, 456.21));\n"
"    p += dot(p, p + 45.32);\n"
"    return fract(p.x * p.y);\n"
"}\n"
"\n"
"fragment float4 bg_fs(BgOut in [[stage_in]], constant FrameUniforms &u [[buffer(0)]]) {\n"
"    float2 uv = in.uv;\n"
"    float sw = u.nebula_sw.w;\n"
"    float sh = max(1.0f, u.screen_h);\n"
"    float2 aspect_uv = float2(uv.x * (sw / sh), uv.y);\n"
"    float n1 = sin(aspect_uv.x * 3.2 + 0.8) * cos(aspect_uv.y * 2.7 - 0.5) * 0.5 + 0.5;\n"
"    float n2 = sin((aspect_uv.x + aspect_uv.y) * 5.1) * 0.5 + 0.5;\n"
"    float neb = pow(n1 * 0.65 + n2 * 0.35, 2.2);\n"
"    float3 col = float3(0.010, 0.014, 0.026) + u.nebula_sw.xyz * (neb * 1.15);\n"
"    for (int layer = 0; layer < 2; layer++) {\n"
"        float scale = (layer == 0) ? 140.0 : 280.0;\n"
"        float2 gv = aspect_uv * scale;\n"
"        float2 id = floor(gv);\n"
"        float2 f = fract(gv) - 0.5;\n"
"        float rnd = hash21(id + float(layer) * 37.0);\n"
"        if (rnd > 0.968) {\n"
"            float2 off = float2(hash21(id * 1.7) - 0.5, hash21(id * 2.3) - 0.5) * 0.65;\n"
"            float d = length(f - off);\n"
"            float twinkle = 0.72 + 0.28 * sin(u.eye_time.w * (1.8 + rnd * 4.0) + rnd * 40.0);\n"
"            float star = smoothstep(0.16, 0.01, d) * twinkle;\n"
"            float3 scol = mix(float3(0.75, 0.86, 1.0), float3(1.0, 0.90, 0.72), fract(rnd * 19.3));\n"
"            col += scol * star * ((layer == 0) ? 1.0 : 0.65);\n"
"        }\n"
"    }\n"
"    return float4(col, 1.0);\n"
"}\n"
"\n"
"struct MeshOut {\n"
"    float4 pos [[position]];\n"
"    float3 world_pos;\n"
"    float3 normal;\n"
"    float3 color;\n"
"    float emissive;\n"
"    float glow;\n"
"    uint flags;\n"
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
"    float3 lp = float3(v.px, v.py, v.pz) * inst.scale;\n"
"    float3 ln = float3(v.nx, v.ny, v.nz);\n"
"    float3 wp = rot_ship(lp, inst.yaw, inst.pitch, inst.roll) + float3(inst.px, inst.py, inst.pz);\n"
"    float3 wn = normalize(rot_ship(ln, inst.yaw, inst.pitch, inst.roll));\n"
"    MeshOut o;\n"
"    o.pos = u.vp * float4(wp, 1.0);\n"
"    o.world_pos = wp;\n"
"    o.normal = wn;\n"
"    o.color = float3(v.r, v.g, v.b) * float3(inst.tint_r, inst.tint_g, inst.tint_b);\n"
"    o.emissive = v.emissive;\n"
"    o.glow = inst.glow;\n"
"    o.flags = inst.flags;\n"
"    return o;\n"
"}\n"
"\n"
"fragment float4 mesh_fs(MeshOut in [[stage_in]], constant FrameUniforms &u [[buffer(1)]]) {\n"
"    float3 N = normalize(in.normal);\n"
"    float3 V = normalize(u.eye_time.xyz - in.world_pos);\n"
"    float3 L1 = normalize(float3(0.65, 0.72, 0.42));\n"
"    float3 L2 = normalize(float3(-0.70, -0.25, -0.55));\n"
"    float ndl1 = max(dot(N, L1), 0.0);\n"
"    float ndl2 = max(dot(N, L2), 0.0);\n"
"    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.8);\n"
"    if ((in.flags & 2u) != 0u) {\n"
"        float ripple = 0.82 + 0.18 * sin(in.world_pos.y * 1.4 + u.eye_time.w * 12.0);\n"
"        float pulse = 0.28 + in.glow * 0.62;\n"
"        float alpha = clamp((fresnel * 0.56 + 0.02) * pulse * ripple, 0.0, 0.46);\n"
"        float3 scol = mix(float3(0.18, 0.68, 1.0), float3(0.55, 0.94, 1.0), in.glow * 0.7);\n"
"        return float4(scol * (1.1 + in.glow * 0.6), alpha);\n"
"    }\n"
"    float3 H = normalize(L1 + V);\n"
"    float spec = pow(max(dot(N, H), 0.0), 28.0) * 0.28;\n"
"    float3 base_col = in.color;\n"
"    if ((in.flags & 4u) != 0u) {\n"
"        float lat = N.y * 6.5;\n"
"        float lon = atan2(N.z, N.x);\n"
"        float band = sin(lat + sin(lon * 3.0) * 0.6) * 0.5 + 0.5;\n"
"        float swirl = sin(lon * 5.0 + N.y * 8.0) * cos(lon * 3.0 - N.y * 5.0) * 0.5 + 0.5;\n"
"        base_col = mix(base_col * 0.72, base_col * 1.18 + float3(0.08, 0.10, 0.12), band * 0.65 + swirl * 0.35);\n"
"        float night = smoothstep(0.15, -0.25, dot(N, L1));\n"
"        float lights = smoothstep(0.76, 0.92, swirl * band) * night * 0.45;\n"
"        base_col += float3(1.0, 0.78, 0.35) * lights;\n"
"    }\n"
"    float3 lit = base_col * (0.22 + ndl1 * 0.92 + ndl2 * 0.18) + float3(spec);\n"
"    if ((in.flags & 4u) != 0u) {\n"
"        float3 atmo = mix(in.color, float3(0.45, 0.78, 1.0), 0.55);\n"
"        lit += atmo * fresnel * (0.62 + ndl1 * 0.72);\n"
"    } else {\n"
"        lit += float3(0.25, 0.38, 0.55) * fresnel * 0.30;\n"
"    }\n"
"    if ((in.flags & 1u) != 0u) {\n"
"        lit += float3(0.18, 0.92, 0.48) * (0.12 + fresnel * 0.65);\n"
"    }\n"
"    if (in.emissive > 0.01) {\n"
"        lit = mix(lit, in.color * (1.1 + in.emissive * 0.8), clamp(in.emissive, 0.0, 1.0));\n"
"    }\n"
"    return float4(lit, 1.0);\n"
"}\n"
"\n"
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
"    float core = exp(-d * d * 8.0);\n"
"    float halo = exp(-d * d * 2.2) * 0.65;\n"
"    float tip = smoothstep(0.0, 0.08, in.uv.x) * smoothstep(1.0, 0.92, in.uv.x);\n"
"    float3 col = mix(in.color.rgb, float3(1.0, 1.0, 1.0), core * 0.78);\n"
"    float a = clamp((core + halo) * tip * in.color.a, 0.0, 1.0);\n"
"    return float4(col * (1.2 + core * 0.8), a);\n"
"}\n"
"\n"
"struct PartOut {\n"
"    float4 pos [[position]];\n"
"    float2 uv;\n"
"    float4 color;\n"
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
"    float3 fwd = normalize(u.eye_time.xyz - center);\n"
"    float3 up_ref = (abs(fwd.y) > 0.95) ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);\n"
"    float3 right = normalize(cross(up_ref, fwd));\n"
"    float3 up = cross(fwd, right);\n"
"    float2 corners[6] = {\n"
"        float2(-1.0, -1.0), float2(1.0, -1.0), float2(1.0, 1.0),\n"
"        float2(-1.0, -1.0), float2(1.0, 1.0), float2(-1.0, 1.0)\n"
"    };\n"
"    float2 c = corners[vid];\n"
"    float3 wp = center + (right * c.x + up * c.y) * p.size;\n"
"    PartOut o;\n"
"    o.pos = u.vp * float4(wp, 1.0);\n"
"    o.uv = c;\n"
"    o.color = float4(p.r, p.g, p.b, p.alpha);\n"
"    return o;\n"
"}\n"
"\n"
"fragment float4 part_fs(PartOut in [[stage_in]]) {\n"
"    float r2 = dot(in.uv, in.uv);\n"
"    if (r2 > 1.0) discard_fragment();\n"
"    float glow = exp(-r2 * 4.2);\n"
"    float3 col = mix(in.color.rgb, float3(1.0, 0.98, 0.90), glow * 0.55);\n"
"    return float4(col, glow * in.color.a);\n"
"}\n"
"\n"
"struct HudOut {\n"
"    float4 pos [[position]];\n"
"    float2 px_pos;\n"
"    float2 rect_size;\n"
"    float4 fill;\n"
"    float4 border;\n"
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
"    return o;\n"
"}\n"
"\n"
"fragment float4 hud_fs(HudOut in [[stage_in]]) {\n"
"    float bw = 1.5;\n"
"    bool on_edge = in.border.a > 0.01 &&\n"
"        (in.px_pos.x < bw || in.px_pos.y < bw || in.px_pos.x > in.rect_size.x - bw || in.px_pos.y > in.rect_size.y - bw);\n"
"    return on_edge ? in.border : in.fill;\n"
"}\n"
"\n"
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

// --- Input & Window State ---
static EawInputState g_inp;
static float g_prev_mx = 0.0f, g_prev_my = 0.0f;
static double g_last_time = 0.0;
static NSWindow *g_window = nil;
static CAMetalLayer *g_layer = nil;
static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLRenderPipelineState> g_bg_pso = nil;
static id<MTLRenderPipelineState> g_mesh_pso = nil;
static id<MTLRenderPipelineState> g_shield_pso = nil;
static id<MTLRenderPipelineState> g_beam_pso = nil;
static id<MTLRenderPipelineState> g_part_pso = nil;
static id<MTLRenderPipelineState> g_hud_pso = nil;
static id<MTLRenderPipelineState> g_text_pso = nil;
static id<MTLDepthStencilState> g_depth_write = nil;
static id<MTLDepthStencilState> g_depth_read = nil;
static id<MTLTexture> g_depth_tex = nil;
static uint32_t g_depth_w = 0, g_depth_h = 0;
static id<MTLTexture> g_font_tex = nil;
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

- (void)mouseDown:(NSEvent *)ev {
    [self updateMouse:ev];
    g_inp.left_down = 1;
    g_inp.left_pressed = 1;
}
- (void)mouseUp:(NSEvent *)ev {
    [self updateMouse:ev];
    g_inp.left_down = 0;
    g_inp.left_released = 1;
}
- (void)rightMouseDown:(NSEvent *)ev {
    [self updateMouse:ev];
    g_inp.right_down = 1;
    g_inp.right_pressed = 1;
}
- (void)rightMouseUp:(NSEvent *)ev {
    [self updateMouse:ev];
    g_inp.right_down = 0;
    g_inp.right_released = 1;
}
- (void)scrollWheel:(NSEvent *)ev {
    g_inp.scroll_y += (float)ev.scrollingDeltaY * (ev.hasPreciseScrollingDeltas ? 0.08f : 0.7f);
}

- (void)handleKey:(NSEvent *)ev down:(BOOL)down {
    NSEventModifierFlags mods = ev.modifierFlags;
    g_inp.shift_down = (mods & NSEventModifierFlagShift) ? 1 : 0;
    g_inp.ctrl_down = ((mods & NSEventModifierFlagControl) || (mods & NSEventModifierFlagCommand)) ? 1 : 0;
    if (down && (mods & NSEventModifierFlagCommand)) {
        NSString *ch = [ev.charactersIgnoringModifiers lowercaseString];
        if ([ch isEqualToString:@"q"]) {
            g_inp.quit_requested = 1;
            return;
        }
    }
    uint16_t kc = ev.keyCode;
    if (kc == 13) g_inp.key_w = down ? 1 : 0;      // W
    else if (kc == 0) {
        g_inp.key_a = down ? 1 : 0;                // A
        if (down && !ev.isARepeat && (mods & NSEventModifierFlagCommand)) g_inp.key_a_all_pressed = 1;
    }
    else if (kc == 1) g_inp.key_s = down ? 1 : 0;  // S
    else if (kc == 2) g_inp.key_d = down ? 1 : 0;  // D
    else if (kc == 12) g_inp.key_q = down ? 1 : 0; // Q
    else if (kc == 14) g_inp.key_e = down ? 1 : 0; // E
    else if (down && !ev.isARepeat) {
        if (kc == 49) g_inp.key_space_pressed = 1;      // Space
        else if (kc == 8) g_inp.key_c_pressed = 1;      // C
        else if (kc == 53) g_inp.key_esc_pressed = 1;   // Esc
        else if (kc == 46) g_inp.key_m_pressed = 1;     // M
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
- (void)windowWillClose:(NSNotification *)n {
    (void)n;
    g_inp.quit_requested = 1;
}
@end
static EawWinDelegate *g_win_delegate = nil;

// Bakes a crisp 16x6 ASCII (32..127) Menlo-Bold font atlas into a Metal R8Unorm texture.
static void build_font_atlas(void) {
    const int cols = 16, rows = 6, cw = 32, ch = 40;
    const int W = cols * cw, H = rows * ch;
    uint8_t *pixels = calloc((size_t)W * (size_t)H, 1);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
    CGContextRef ctx = CGBitmapContextCreate(pixels, W, H, 8, W, cs, (CGBitmapInfo)kCGImageAlphaNone);
    CGContextSetGrayFillColor(ctx, 1.0, 1.0);
    CTFontRef font = CTFontCreateWithName(CFSTR("Menlo-Bold"), 26.0, NULL);
    if (!font) font = CTFontCreateWithName(CFSTR("Helvetica-Bold"), 26.0, NULL);

    for (int i = 0; i < 96; i++) {
        char buf[2] = { (char)(32 + i), 0 };
        CFStringRef str = CFStringCreateWithCString(NULL, buf, kCFStringEncodingASCII);
        CFStringRef keys[2] = { kCTFontAttributeName, kCTForegroundColorFromContextAttributeName };
        CFTypeRef vals[2] = { font, kCFBooleanTrue };
        CFDictionaryRef attrs = CFDictionaryCreate(NULL, (const void **)keys, (const void **)vals, 2,
                                                   &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        CFAttributedStringRef astr = CFAttributedStringCreate(NULL, str, attrs);
        CTLineRef line = CTLineCreateWithAttributedString(astr);
        int col = i % cols;
        int row = i / cols;
        // CoreGraphics origin is bottom-left; flip row so row 0 sits at top of texture (v=0)
        CGFloat x = (CGFloat)(col * cw) + 5.0;
        CGFloat y = (CGFloat)(H - (row + 1) * ch) + 10.0;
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

static id<MTLRenderPipelineState> make_pso(id<MTLLibrary> lib, NSString *vs, NSString *fs, BOOL depth, int blend_mode) {
    MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
    d.vertexFunction = [lib newFunctionWithName:vs];
    d.fragmentFunction = [lib newFunctionWithName:fs];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    if (depth) d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    if (blend_mode == 1) { // Alpha blend
        d.colorAttachments[0].blendingEnabled = YES;
        d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
        d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    } else if (blend_mode == 2) { // Additive glow
        d.colorAttachments[0].blendingEnabled = YES;
        d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
        d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
        d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
    }
    NSError *err = nil;
    id<MTLRenderPipelineState> pso = [g_device newRenderPipelineStateWithDescriptor:d error:&err];
    if (!pso) {
        NSLog(@"eaw-blood PSO error (%@/%@): %@", vs, fs, err);
    }
    return pso;
}

uint32_t eaw_mac_init(const uint8_t *title_bytes, size_t title_len, uint32_t w, uint32_t h) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];

        // Basic macOS app menu so Cmd+Q works cleanly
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
        g_window.backgroundColor = [NSColor colorWithSRGBRed:0.01 green:0.014 blue:0.026 alpha:1.0];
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
        g_layer.framebufferOnly = NO; // allows optional screenshot capture for verification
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

        g_bg_pso = make_pso(lib, @"bg_vs", @"bg_fs", YES, 0);
        g_mesh_pso = make_pso(lib, @"mesh_vs", @"mesh_fs", YES, 0);
        g_shield_pso = make_pso(lib, @"mesh_vs", @"mesh_fs", YES, 1);
        g_beam_pso = make_pso(lib, @"beam_vs", @"beam_fs", YES, 2);
        g_part_pso = make_pso(lib, @"part_vs", @"part_fs", YES, 2);
        g_hud_pso = make_pso(lib, @"hud_vs", @"hud_fs", YES, 1);
        g_text_pso = make_pso(lib, @"text_vs", @"text_fs", YES, 1);

        MTLDepthStencilDescriptor *ds = [[MTLDepthStencilDescriptor alloc] init];
        ds.depthCompareFunction = MTLCompareFunctionLess;
        ds.depthWriteEnabled = YES;
        g_depth_write = [g_device newDepthStencilStateWithDescriptor:ds];
        ds.depthWriteEnabled = NO;
        g_depth_read = [g_device newDepthStencilStateWithDescriptor:ds];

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
        if (smoke && g_frame_count >= (uint64_t)atoll(smoke)) {
            g_inp.quit_requested = 1;
        }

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
    // Convert BGRA -> RGBA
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

        if (!g_depth_tex || g_depth_w != pw || g_depth_h != ph) {
            MTLTextureDescriptor *dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:pw height:ph mipmapped:NO];
            dd.storageMode = MTLStorageModePrivate;
            dd.usage = MTLTextureUsageRenderTarget;
            g_depth_tex = [g_device newTextureWithDescriptor:dd];
            g_depth_w = pw;
            g_depth_h = ph;
        }

        id<CAMetalDrawable> drawable = [g_layer nextDrawable];
        if (!drawable) return;

        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = drawable.texture;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.01, 0.014, 0.026, 1.0);
        rpd.depthAttachment.texture = g_depth_tex;
        rpd.depthAttachment.loadAction = MTLLoadActionClear;
        rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
        rpd.depthAttachment.clearDepth = 1.0;

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rpd];

        // 1. Starfield & Nebula
        [enc setRenderPipelineState:g_bg_pso];
        [enc setDepthStencilState:g_depth_read];
        [enc setFragmentBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

        // 2. Opaque 3D Ship / Station / Planet / Asteroid Meshes
        if (g_mesh_vbuf && instances && inst_len > 0) {
            [enc setRenderPipelineState:g_mesh_pso];
            [enc setDepthStencilState:g_depth_write];
            [enc setVertexBuffer:g_mesh_vbuf offset:0 atIndex:0];
            [enc setVertexBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
            [enc setFragmentBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
            for (size_t i = 0; i < inst_len; i++) {
                if ((instances[i].flags & 2u) != 0u) continue; // draw shields in pass 3
                uint32_t mid = instances[i].mesh_id;
                if (mid >= g_mesh_range_count) continue;
                EawMeshRange r = g_mesh_ranges[mid];
                [enc setVertexBytes:&instances[i] length:sizeof(EawMeshInstance) atIndex:2];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:r.first_vertex vertexCount:r.vertex_count];
            }

            // 3. Translucent Fresnel Deflector Shields
            [enc setRenderPipelineState:g_shield_pso];
            [enc setDepthStencilState:g_depth_read];
            for (size_t i = 0; i < inst_len; i++) {
                if ((instances[i].flags & 2u) == 0u) continue;
                uint32_t mid = instances[i].mesh_id;
                if (mid >= g_mesh_range_count) continue;
                EawMeshRange r = g_mesh_ranges[mid];
                [enc setVertexBytes:&instances[i] length:sizeof(EawMeshInstance) atIndex:2];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:r.first_vertex vertexCount:r.vertex_count];
            }
        }

        // 4. Additive Laser / Turbolaser / Torpedo / Hyperspace Beams
        if (beams && beam_len > 0) {
            id<MTLBuffer> bb = [g_device newBufferWithBytes:beams length:beam_len * sizeof(EawBeamInstance) options:MTLResourceStorageModeShared];
            [enc setRenderPipelineState:g_beam_pso];
            [enc setDepthStencilState:g_depth_read];
            [enc setVertexBuffer:bb offset:0 atIndex:0];
            [enc setVertexBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:beam_len];
        }

        // 5. Additive Explosion & Flash Particles
        if (particles && part_len > 0) {
            id<MTLBuffer> pb = [g_device newBufferWithBytes:particles length:part_len * sizeof(EawParticleInstance) options:MTLResourceStorageModeShared];
            [enc setRenderPipelineState:g_part_pso];
            [enc setDepthStencilState:g_depth_read];
            [enc setVertexBuffer:pb offset:0 atIndex:0];
            [enc setVertexBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:part_len];
        }

        // 6. 2D HUD Rects & Panels
        if (rects && rect_len > 0) {
            id<MTLBuffer> rb = [g_device newBufferWithBytes:rects length:rect_len * sizeof(EawHudRect) options:MTLResourceStorageModeShared];
            [enc setRenderPipelineState:g_hud_pso];
            [enc setDepthStencilState:g_depth_read];
            [enc setVertexBuffer:rb offset:0 atIndex:0];
            [enc setVertexBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:rect_len];
        }

        // 7. 2D HUD Bitmap Font Text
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
                float adv = t.size * 0.62f;
                float gw = t.size * 0.84f;
                float gh = t.size * 1.18f;
                float total_w = (float)t.text_len * adv;
                float sx = t.x;
                if (t.align == 1) sx -= total_w * 0.5f;
                else if (t.align == 2) sx -= total_w;
                for (uint32_t c = 0; c < t.text_len; c++) {
                    uint8_t ch = text_bytes[t.text_offset + c];
                    if (ch < 32 || ch > 127) ch = '?';
                    int idx = (int)(ch - 32);
                    int col = idx % 16;
                    int row = idx / 16;
                    EawGlyphQuad q;
                    q.x = sx + (float)c * adv;
                    q.y = t.y;
                    q.w = gw;
                    q.h = gh;
                    q.u0 = (float)col / 16.0f;
                    q.v0 = (float)row / 6.0f;
                    q.u1 = (float)(col + 1) / 16.0f;
                    q.v1 = (float)(row + 1) / 6.0f;
                    q.r = t.r; q.g = t.g; q.b = t.b; q.a = t.a;
                    g_glyph_scratch[qn++] = q;
                }
            }
            if (qn > 0) {
                id<MTLBuffer> tb = [g_device newBufferWithBytes:g_glyph_scratch length:qn * sizeof(EawGlyphQuad) options:MTLResourceStorageModeShared];
                [enc setRenderPipelineState:g_text_pso];
                [enc setDepthStencilState:g_depth_read];
                [enc setVertexBuffer:tb offset:0 atIndex:0];
                [enc setVertexBytes:uniforms length:sizeof(EawFrameUniforms) atIndex:1];
                [enc setFragmentTexture:g_font_tex atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:qn];
            }
        }

        [enc endEncoding];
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

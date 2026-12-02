/*
 * HLSL compute kernels for the DirectML backend — exact ports of the
 * CUDA kernels in kernels.cu (same weight tables from resample.h, same
 * mirror boundaries, same round-half-even quantization). Compiled at
 * runtime with FXC (d3dcompiler_47, cs_5_0) with IEEE strictness.
 *
 * Data lives in raw D3D12 buffers (DML tensors are buffers; video
 * planes are staged through buffers with 256-aligned row pitches).
 * Device-local data buffers are bound as UAVs for both reads and
 * writes, so they live in UNORDERED_ACCESS state while kernels run and
 * only the texture-staging copies need state transitions. The small
 * static weight tables sit in upload-heap buffers bound as SRVs
 * (GENERIC_READ covers shader reads — no transitions ever).
 *
 * Root signature (all root descriptors, no descriptor heaps):
 *   b0: 16 DWORD root constants
 *   t0: starts (StructuredBuffer<int>), t1: weights (StructuredBuffer<float>)
 *   u0,u1,u2: RWByteAddressBuffer data (roles per kernel, see entries)
 *
 * Defines per PSO variant:
 *   T16=0|1  raw video sample type: u8 (NV12) / u16 (P010)
 *   IO16=0|1 tensor element type: fp32 / fp16
 *   TPX=n    pixels per thread where dword-granular stores require it
 */
#pragma once

static const char DML_HLSL[] = R"hlsl(
cbuffer CB : register(b0) {
    int4 di;        // kernel-specific dims (see entries)
    int4 dj;        // kernel-specific (strides etc.)
    float kr, kb, yoff, yscale;
    float coff, cscale, qdiv, qmax;
};

StructuredBuffer<int>   starts  : register(t0);
StructuredBuffer<float> weights : register(t1);
RWByteAddressBuffer d0 : register(u0);
RWByteAddressBuffer d1 : register(u1);
RWByteAddressBuffer d2 : register(u2);

int mirr(int i, int n)
{
    i = i < 0 ? -i - 1 : i;
    i = i >= n ? 2 * n - 1 - i : i;
    return clamp(i, 0, n - 1);
}

// round-half-even (CUDA rintf), exact for our integer-scaled ranges
float rint_even(float v)
{
    float fl = floor(v);
    float fr = v - fl;
    float r = fl + (fr > 0.5f ? 1.0f : 0.0f);
    if (fr == 0.5f)
        r = fl + (fmod(fl, 2.0f) != 0.0f ? 1.0f : 0.0f);
    return r;
}

float quant(float v, float d, float m)
{
    return min(max(rint_even(v / d), 0.0f), m) * d;
}

uint load_u8(RWByteAddressBuffer b, uint o)
{
    return (b.Load(o & ~3u) >> ((o & 3u) * 8u)) & 0xffu;
}

uint load_u16(RWByteAddressBuffer b, uint o)  // o must be even
{
    return (b.Load(o & ~3u) >> ((o & 2u) * 8u)) & 0xffffu;
}

float load_f16e(RWByteAddressBuffer b, uint elem)
{
    uint o = elem * 2u;
    return f16tof32((b.Load(o & ~3u) >> ((o & 2u) * 8u)) & 0xffffu);
}

float load_f32e(RWByteAddressBuffer b, uint elem)
{
    return asfloat(b.Load(elem * 4u));
}

#if T16
#define RAWLOAD(buf, off) float(load_u16(buf, off))
#define RAWSIZE 2u
#else
#define RAWLOAD(buf, off) float(load_u8(buf, off))
#define RAWSIZE 1u
#endif

#if IO16
#define TLOAD(buf, elem) load_f16e(buf, elem)
#else
#define TLOAD(buf, elem) load_f32e(buf, elem)
#endif

// ---- cs_uv_h: horizontal resample of interleaved raw chroma ----
// -> 2 planar fp32 (raw units). di = {src(cw), dst(W), taps, rows(ch)},
// dj.x = uv row stride bytes. d0 = uv raw in, d1 = f32 out.
[numthreads(32, 8, 1)]
void cs_uv_h(uint3 id : SV_DispatchThreadID)
{
    int x = id.x, y = id.y;
    if (x >= di.y || y >= di.w)
        return;
    uint row = (uint)y * (uint)dj.x;
    int s0 = starts[x];
    float u = 0.0f, v = 0.0f;
    for (int j = 0; j < di.z; j++) {
        int sx = mirr(s0 + j, di.x);
        float w = weights[x * di.z + j];
        u += w * RAWLOAD(d0, row + (2u * sx) * RAWSIZE);
        v += w * RAWLOAD(d0, row + (2u * sx + 1u) * RAWSIZE);
    }
    uint plane = (uint)di.y * (uint)di.w, idx = (uint)y * (uint)di.y + x;
    d1.Store(idx * 4u, asuint(u));
    d1.Store((plane + idx) * 4u, asuint(v));
}

// ---- cs_v_f32: vertical resample of N planar fp32 planes ----
// di = {w, src rows, taps, dst rows}. d0 = f32 in, d1 = f32 out. z = plane.
[numthreads(32, 8, 1)]
void cs_v_f32(uint3 id : SV_DispatchThreadID)
{
    int x = id.x, y = id.y;
    if (x >= di.x || y >= di.w)
        return;
    uint sp = id.z * (uint)di.x * (uint)di.y;
    uint dp = id.z * (uint)di.x * (uint)di.w;
    int s0 = starts[y];
    float a = 0.0f;
    for (int j = 0; j < di.z; j++)
        a += weights[y * di.z + j] *
             load_f32e(d0, sp + (uint)mirr(s0 + j, di.y) * (uint)di.x + x);
    d1.Store((dp + (uint)y * (uint)di.x + x) * 4u, asuint(a));
}

// ---- cs_pre_combine: Y raw + upsampled chroma f32 -> RGB tensor ----
// 2 px per thread (x covers w/2; w is always even). di = {w, h},
// dj.x = y row stride bytes, dj.y = destination element offset (RIFE
// writes channel blocks of a shared input tensor). d0 = y raw,
// d1 = uvf f32 (2 planes w*h), d2 = tensor out.
[numthreads(32, 8, 1)]
void cs_pre_combine(uint3 id : SV_DispatchThreadID)
{
    int w = di.x, h = di.y;
    int x0 = id.x * 2, y = id.y;
    if (x0 >= w || y >= h)
        return;
    uint plane = (uint)w * (uint)h;
    float rgb[6];
    [unroll]
    for (int k = 0; k < 2; k++) {
        int x = x0 + k;
        uint idx = (uint)y * (uint)w + x;
        float Y = (RAWLOAD(d0, (uint)y * (uint)dj.x + (uint)x * RAWSIZE)
                   - yoff) / yscale;
        float U = (load_f32e(d1, idx) - coff) / cscale;
        float V = (load_f32e(d1, plane + idx) - coff) / cscale;
        float kg = 1.0f - kr - kb;
        rgb[k * 3 + 0] = Y + 2.0f * (1.0f - kr) * V;
        rgb[k * 3 + 2] = Y + 2.0f * (1.0f - kb) * U;
        rgb[k * 3 + 1] = Y - (2.0f * kb * (1.0f - kb) * U +
                              2.0f * kr * (1.0f - kr) * V) / kg;
    }
    uint base = (uint)dj.y + (uint)y * (uint)w + (uint)x0;
    [unroll]
    for (int p = 0; p < 3; p++) {
        uint e = p * plane + base;
#if IO16
        d2.Store(e * 2u, f32tof16(rgb[p]) | (f32tof16(rgb[3 + p]) << 16u));
#else
        d2.Store(e * 4u, asuint(rgb[p]));
        d2.Store((e + 1u) * 4u, asuint(rgb[3 + p]));
#endif
    }
}

// ---- cs_pre_rgb10: packed 10-bit RGB (x2bgr10 / R10G10B10A2) -> RGB tensor ----
// What mpv hwuploads a 4:4:4 source to on D3D11. Already full-res RGB, so this
// is a pure unpack+normalize — no YUV matrix, no chroma resample, no plan. 2 px
// per thread (x covers w/2; w is even) to match the f16 dword-packed store.
// di = {w, h}, dj.x = row stride bytes, dj.y = dst element offset. d0 = packed
// RGB u32 (R in low 10 bits), d2 = tensor out.
[numthreads(32, 8, 1)]
void cs_pre_rgb10(uint3 id : SV_DispatchThreadID)
{
    int w = di.x, h = di.y;
    int x0 = id.x * 2, y = id.y;
    if (x0 >= w || y >= h)
        return;
    uint plane = (uint)w * (uint)h;
    float rgb[6];
    [unroll]
    for (int k = 0; k < 2; k++) {
        int x = x0 + k;
        uint px = d0.Load((uint)y * (uint)dj.x + (uint)x * 4u);
        rgb[k * 3 + 0] = float(px & 0x3ffu) / 1023.0f;          // R (low 10)
        rgb[k * 3 + 1] = float((px >> 10) & 0x3ffu) / 1023.0f;  // G
        rgb[k * 3 + 2] = float((px >> 20) & 0x3ffu) / 1023.0f;  // B
    }
    uint base = (uint)dj.y + (uint)y * (uint)w + (uint)x0;
    [unroll]
    for (int p = 0; p < 3; p++) {
        uint e = p * plane + base;
#if IO16
        d2.Store(e * 2u, f32tof16(rgb[p]) | (f32tof16(rgb[3 + p]) << 16u));
#else
        d2.Store(e * 4u, asuint(rgb[p]));
        d2.Store((e + 1u) * 4u, asuint(rgb[3 + p]));
#endif
    }
}

// ---- cs_post_rgb10: RGB tensor -> packed 10-bit RGB (x2bgr10 / R10G10B10A2) ----
// Inverse of cs_pre_rgb10: a pure pack+quantize, no YUV matrix, no resample —
// the model output stays full-res RGB. di = {w, h}, dj.x = row stride bytes.
// d0 = tensor in, d1 = packed RGB u32 out (R low 10, alpha = 3).
[numthreads(32, 8, 1)]
void cs_post_rgb10(uint3 id : SV_DispatchThreadID)
{
    int w = di.x, h = di.y;
    int x = id.x, y = id.y;
    if (x >= w || y >= h)
        return;
    uint plane = (uint)w * (uint)h, idx = (uint)y * (uint)w + x;
    uint R = (uint)quant(TLOAD(d0, idx) * 1023.0f, 1.0f, 1023.0f);
    uint G = (uint)quant(TLOAD(d0, plane + idx) * 1023.0f, 1.0f, 1023.0f);
    uint B = (uint)quant(TLOAD(d0, 2u * plane + idx) * 1023.0f, 1.0f, 1023.0f);
    d1.Store((uint)y * (uint)dj.x + (uint)x * 4u,
             R | (G << 10) | (B << 20) | (3u << 30));
}

// ---- cs_pre_packed8: packed 8-bit RGBA/BGRA -> RGB tensor ----
// Same values as the CUDA backends' k_pre_packed8: byte * (float)(1/255), the
// source clamped to its last column/row where the tensor (dw x dh, even) is
// larger than the frame (w x h, odd sizes). 2 px per thread.
// di = {w, h, dw, dh}, dj.x = row stride bytes, dj.y = dst element offset,
// dj.z = 1 for B,G,R,A byte order. d0 = packed u32 in, d2 = tensor out.
[numthreads(32, 8, 1)]
void cs_pre_packed8(uint3 id : SV_DispatchThreadID)
{
    int w = di.x, h = di.y, dw = di.z, dh = di.w;
    int x0 = id.x * 2, y = id.y;
    if (x0 >= dw || y >= dh)
        return;
    uint plane = (uint)dw * (uint)dh;
    int sy = min(y, h - 1);
    const float k = 0.0039215688593685627f;  // the float 1.0f / 255.0f
    float rgb[6];
    [unroll]
    for (int t = 0; t < 2; t++) {
        int sx = min(x0 + t, w - 1);
        uint px = d0.Load((uint)sy * (uint)dj.x + (uint)sx * 4u);
        float b0 = float(px & 0xffu), b1 = float((px >> 8) & 0xffu), b2 = float((px >> 16) & 0xffu);
        rgb[t * 3 + 0] = (dj.z ? b2 : b0) * k;
        rgb[t * 3 + 1] = b1 * k;
        rgb[t * 3 + 2] = (dj.z ? b0 : b2) * k;
    }
    uint base = (uint)dj.y + (uint)y * (uint)dw + (uint)x0;
    [unroll]
    for (int p = 0; p < 3; p++) {
        uint e = p * plane + base;
#if IO16
        d2.Store(e * 2u, f32tof16(rgb[p]) | (f32tof16(rgb[3 + p]) << 16u));
#else
        d2.Store(e * 4u, asuint(rgb[p]));
        d2.Store((e + 1u) * 4u, asuint(rgb[3 + p]));
#endif
    }
}

// ---- cs_post_packed8: RGB tensor -> packed 8-bit RGBA/BGRA ----
// The top-left w x h of the sw x sh tensor (odd sizes crop the padding),
// rint-clamped to 0..255 as the CUDA backends' k_post_packed8, alpha 255.
// di = {sw, sh, w, h}, dj.x = row stride bytes, dj.y = 1 for B,G,R,A.
// d0 = tensor in, d1 = packed u32 out.
[numthreads(32, 8, 1)]
void cs_post_packed8(uint3 id : SV_DispatchThreadID)
{
    int sw = di.x, sh = di.y, w = di.z, h = di.w;
    int x = id.x, y = id.y;
    if (x >= w || y >= h)
        return;
    uint plane = (uint)sw * (uint)sh, idx = (uint)y * (uint)sw + x;
    uint R = (uint)quant(TLOAD(d0, idx) * 255.0f, 1.0f, 255.0f);
    uint G = (uint)quant(TLOAD(d0, plane + idx) * 255.0f, 1.0f, 255.0f);
    uint B = (uint)quant(TLOAD(d0, 2u * plane + idx) * 255.0f, 1.0f, 255.0f);
    if (dj.y) {
        uint t = R;
        R = B;
        B = t;
    }
    d1.Store((uint)y * (uint)dj.x + (uint)x * 4u, R | (G << 8) | (B << 16) | 0xff000000u);
}

// ---- cs_fill: fill a dword range with a constant ----
// di.x = dword count, dj.x = start dword, dj.y = value bits. d0 = dst.
[numthreads(256, 1, 1)]
void cs_fill(uint3 id : SV_DispatchThreadID)
{
    if (id.x < (uint)di.x)
        d0.Store(((uint)dj.x + id.x) * 4u, (uint)dj.y);
}

// ---- cs_window: copy a byte window between two pitched buffers ----
// Used to embed frames into the RIFE pad interior and crop them back
// out. Partial dwords at the window edges read-modify-write so the
// black pad border survives. di = {window bytes per row, rows, dwords
// per row}, dj = {src byte offset, src pitch, dst byte offset, dst
// pitch}. d0 = src, d1 = dst. Offsets/pitches are even; pitches %4==0.
[numthreads(32, 8, 1)]
void cs_window(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)di.z || id.y >= (uint)di.y)
        return;
    uint row_src = (uint)dj.x + id.y * (uint)dj.y;
    uint row_dst = (uint)dj.z + id.y * (uint)dj.w;
    uint wstart = row_dst, wend = row_dst + (uint)di.x;
    uint base = (row_dst & ~3u) + id.x * 4u;
    uint val = 0u, mask = 0u;
    [unroll]
    for (uint b = 0; b < 4; b++) {
        uint db = base + b;
        if (db >= wstart && db < wend) {
            val |= load_u8(d0, row_src + (db - wstart)) << (b * 8u);
            mask |= 0xffu << (b * 8u);
        }
    }
    if (mask != 0xffffffffu)
        val |= d1.Load(base) & ~mask;
    d1.Store(base, val);
}

// ---- cs_rife_consts: mesh + multiplier channels (RIFE input 7..10) ----
// 2 px per thread on the fp16 path (w = padded width, always even).
// di = {w, h}, dj.x = base element offset (7 * plane). d0 = tensor.
[numthreads(32, 8, 1)]
void cs_rife_consts(uint3 id : SV_DispatchThreadID)
{
    int w = di.x, h = di.y;
#if IO16
    int x0 = id.x * 2, y = id.y;
    if (x0 >= w || y >= h)
        return;
    uint plane = (uint)w * (uint)h;
    uint base = (uint)dj.x + (uint)y * (uint)w + (uint)x0;
    float vx0 = 2.0f * x0 / (w - 1) - 1.0f;
    float vx1 = 2.0f * (x0 + 1) / (w - 1) - 1.0f;
    float vy = 2.0f * y / (h - 1) - 1.0f;
    d0.Store(base * 2u, f32tof16(vx0) | (f32tof16(vx1) << 16u));
    d0.Store((plane + base) * 2u, f32tof16(vy) | (f32tof16(vy) << 16u));
    uint mw = f32tof16(2.0f / (w - 1));
    uint mh = f32tof16(2.0f / (h - 1));
    d0.Store((2u * plane + base) * 2u, mw | (mw << 16u));
    d0.Store((3u * plane + base) * 2u, mh | (mh << 16u));
#else
    int x = id.x, y = id.y;
    if (x >= w || y >= h)
        return;
    uint plane = (uint)w * (uint)h;
    uint base = (uint)dj.x + (uint)y * (uint)w + (uint)x;
    d0.Store(base * 4u, asuint(2.0f * x / (w - 1) - 1.0f));
    d0.Store((plane + base) * 4u, asuint(2.0f * y / (h - 1) - 1.0f));
    d0.Store((2u * plane + base) * 4u, asuint(2.0f / (w - 1)));
    d0.Store((3u * plane + base) * 4u, asuint(2.0f / (h - 1)));
#endif
}

)hlsl"
// MSVC caps a single string literal at 16380 bytes (C2026); adjacent
// literals concatenate into one array, so split the source here.
R"hlsl(// ---- cs_scd_partial: per-group sum of |Ya - Yb| * norm ----
// (misc.SCDetect's metric; HLSL has no float atomics, so this is a
// two-pass reduction.) di = {w, h, groups_x}, dj = {pitch_a, pitch_b},
// kr = norm. d0 = plane a, d1 = plane b, d2 = partials (one float per
// group).
groupshared float scd_gs[256];
[numthreads(32, 8, 1)]
void cs_scd_partial(uint3 id : SV_DispatchThreadID,
                    uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    float d = 0.0f;
    if (id.x < (uint)di.x && id.y < (uint)di.y) {
        float a = RAWLOAD(d0, id.y * (uint)dj.x + id.x * RAWSIZE);
        float b = RAWLOAD(d1, id.y * (uint)dj.y + id.x * RAWSIZE);
        d = abs(a - b) * kr;
    }
    scd_gs[gi] = d;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint n = 128; n > 0; n >>= 1) {
        if (gi < n)
            scd_gs[gi] += scd_gs[gi + n];
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0)
        d2.Store((gid.y * (uint)di.z + gid.x) * 4u, asuint(scd_gs[0]));
}

// ---- cs_scd_final: one group sums all partials ----
// di.x = partial count, dj.x = result float index. d0 = partials,
// d1 = result.
[numthreads(256, 1, 1)]
void cs_scd_final(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
    float a = 0.0f;
    for (uint i = gi; i < (uint)di.x; i += 256u)
        a += load_f32e(d0, i);
    scd_gs[gi] = a;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint n = 128; n > 0; n >>= 1) {
        if (gi < n)
            scd_gs[gi] += scd_gs[gi + n];
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0)
        d1.Store((uint)dj.x * 4u, asuint(scd_gs[0]));
}

// ---- cs_rgb_diff_partial: per-group sum of the mean |a - b| over the
// three tensor planes (temporal scene detection; cs_scd_final reduces).
// di = {w, h, groups_x}, dj = {a element offset, b element offset}.
// d0 = frames (both in one buffer), d2 = partials.
[numthreads(32, 8, 1)]
void cs_rgb_diff_partial(uint3 id : SV_DispatchThreadID,
                         uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    float d = 0.0f;
    if (id.x < (uint)di.x && id.y < (uint)di.y) {
        uint plane = (uint)di.x * (uint)di.y;
        uint i = id.y * (uint)di.x + id.x;
        [unroll]
        for (uint ch = 0; ch < 3; ch++)
            d += abs(TLOAD(d0, (uint)dj.x + ch * plane + i) -
                     TLOAD(d0, (uint)dj.y + ch * plane + i));
        d *= 1.0f / 3.0f;
    }
    scd_gs[gi] = d;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint n = 128; n > 0; n >>= 1) {
        if (gi < n)
            scd_gs[gi] += scd_gs[gi + n];
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0)
        d2.Store((gid.y * (uint)di.z + gid.x) * 4u, asuint(scd_gs[0]));
}

// ---- cs_temporal_gather: window frames -> [3T, ph, pw] model input ----
// Window position z reads the nearest frame on the center's side of the
// first scene cut between it and the center (see k_temporal_gather), and
// w x h frames are edge-replicated to pw x ph. di = {w, h, pw, ph},
// dj = {T, slots 0-5, slots 6-11, slots 12-14} (5 bits per window
// position: the frame's ring slot), asuint(qdiv) = bit k set when the cut
// metric between positions k and k+1 is valid, kr = threshold (<= 0
// disables), kb = 1 / (w * h). d0 = ring (slot s at s * 3*w*h elements),
// d1 = per-slot cut metrics (float sums), d2 = model input.
// IO16: 2 px per thread (pw is a multiple of 32).
uint gather_slot(uint k)
{
    uint word = k < 6u ? (uint)dj.y : (k < 12u ? (uint)dj.z : (uint)dj.w);
    return (word >> ((k % 6u) * 5u)) & 31u;
}

bool gather_cut(uint k)
{
    if (!((asuint(qdiv) >> k) & 1u))
        return false;
    return asfloat(d1.Load(gather_slot(k + 1u) * 4u)) * kb > kr;
}

[numthreads(32, 8, 1)]
void cs_temporal_gather(uint3 id : SV_DispatchThreadID)
{
    uint t = (uint)dj.x, z = id.z, center = (t - 1u) / 2u;
    uint w = (uint)di.x, h = (uint)di.y, pw = (uint)di.z, ph = (uint)di.w;
#if IO16
    uint x0 = id.x * 2u;
#else
    uint x0 = id.x;
#endif
    if (x0 >= pw || id.y >= ph || z >= t)
        return;

    uint e = z;
    if (kr > 0.0f) {
        e = center;
        if (z > center) {
            for (uint k = center; k < z; k++) {
                if (gather_cut(k))
                    break;
                e = k + 1u;
            }
        } else {
            for (uint k = center; k > z; k--) {
                if (gather_cut(k - 1u))
                    break;
                e = k - 1u;
            }
        }
    }

    uint plane = w * h, dplane = pw * ph;
    uint src = gather_slot(e) * 3u * plane;
    uint sy = min(id.y, h - 1u);
    uint dst = z * 3u * dplane + id.y * pw + x0;
    [unroll]
    for (uint ch = 0; ch < 3; ch++) {
        uint row = src + ch * plane + sy * w;
#if IO16
        float a = TLOAD(d0, row + min(x0, w - 1u));
        float b = TLOAD(d0, row + min(x0 + 1u, w - 1u));
        d2.Store((dst + ch * dplane) * 2u, f32tof16(a) | (f32tof16(b) << 16u));
#else
        d2.Store((dst + ch * dplane) * 4u, asuint(TLOAD(d0, row + min(x0, w - 1u))));
#endif
    }
}

// ---- cs_post_matrix: RGB tensor -> quantized Y raw + chroma f32 ----
// TPX px per thread (4 for u8, 2 for u16: one dword Y store; spill into
// row padding is safe). di = {w, h}, dj.x = y row stride bytes.
// d0 = tensor in, d1 = y raw out, d2 = uvf f32 out (2 planes w*h).
[numthreads(32, 8, 1)]
void cs_post_matrix(uint3 id : SV_DispatchThreadID)
{
    int w = di.x, h = di.y;
    int x0 = id.x * TPX, y = id.y;
    if (x0 >= w || y >= h)
        return;
    uint plane = (uint)w * (uint)h;
    uint ydword = 0u;
    [unroll]
    for (int k = 0; k < TPX; k++) {
        int x = min(x0 + k, w - 1);   // clamp: spill goes to row padding
        uint idx = (uint)y * (uint)w + x;
        float r = TLOAD(d0, idx);
        float g = TLOAD(d0, plane + idx);
        float b = TLOAD(d0, 2u * plane + idx);
        float Y = kr * r + (1.0f - kr - kb) * g + kb * b;
        uint q = (uint)quant(Y * yscale + yoff, qdiv, qmax);
#if T16
        ydword |= (q & 0xffffu) << (k * 16);
#else
        ydword |= (q & 0xffu) << (k * 8);
#endif
        if (x0 + k < w) {
            d2.Store(idx * 4u, asuint((b - Y) / (2.0f * (1.0f - kb))));
            d2.Store((plane + idx) * 4u,
                     asuint((r - Y) / (2.0f * (1.0f - kr))));
        }
    }
    d1.Store((uint)y * (uint)dj.x + (uint)x0 * RAWSIZE, ydword);
}

// ---- cs_post_mh: cs_post_matrix + cs_h_f32 in one pass ----
// RGB tensor -> quantized Y raw + horizontally resampled chroma fp32 (2 planes
// cw*h), without the full-res chroma round trip. A group row covers POST_CO
// chroma outputs: their mirrored source span's chroma and their weights sit in
// groupshared; values and summation order are cs_post_matrix's and cs_h_f32's.
// di = {w, h, taps, cw}, dj.x = y row stride bytes. t0/t1 = the horizontal
// pass's starts/weights. d0 = tensor in, d1 = y raw out, d2 = chroma out.
// Host guarantees taps <= POST_TAPS and every group's span <= POST_SPAN.
#define POST_CO 64
#define POST_SPAN 192
#define POST_TAPS 16
groupshared float sh_y[8 * POST_SPAN];
groupshared float sh_u[8 * POST_SPAN];
groupshared float sh_v[8 * POST_SPAN];
groupshared float sh_w[POST_CO * POST_TAPS];
groupshared int sh_s[POST_CO];

[numthreads(32, 8, 1)]
void cs_post_mh(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    int w = di.x, h = di.y, taps = di.z, cw = di.w;
    int cx0 = (int)gid.x * POST_CO;
    int y = (int)gid.y * 8 + (int)tid.y;
    uint flat = tid.y * 32u + tid.x;
    int nco = min(POST_CO, cw - cx0);
    // transposed ([tap][output]): a warp's 32 outputs read 32 banks
    for (uint i = flat; i < (uint)(nco * taps); i += 256u)
        sh_w[(i % (uint)taps) * POST_CO + i / (uint)taps] = weights[(uint)cx0 * (uint)taps + i];
    if (flat < (uint)nco)
        sh_s[flat] = starts[cx0 + (int)flat];
    int s_lo = starts[cx0];
    int span = starts[cx0 + nco - 1] + taps - s_lo;
    uint plane = (uint)w * (uint)h;
    uint srow = tid.y * POST_SPAN;
    if (y < h) {
        for (int i = (int)tid.x; i < span; i += 32) {
            uint idx = (uint)y * (uint)w + (uint)mirr(s_lo + i, w);
            float r = TLOAD(d0, idx);
            float g = TLOAD(d0, plane + idx);
            float b = TLOAD(d0, 2u * plane + idx);
            float Y = kr * r + (1.0f - kr - kb) * g + kb * b;
            sh_y[srow + i] = Y;
            sh_u[srow + i] = (b - Y) / (2.0f * (1.0f - kb));
            sh_v[srow + i] = (r - Y) / (2.0f * (1.0f - kr));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (y >= h)
        return;
    int xend = min(2 * (cx0 + POST_CO), w);
    for (int x0 = 2 * cx0 + (int)tid.x * TPX; x0 < xend; x0 += 32 * TPX) {
        uint ydword = 0u;
        [unroll]
        for (int k = 0; k < TPX; k++) {
            int x = min(x0 + k, w - 1);   // clamp: spill goes to row padding
            int sl = x - s_lo;            // in the span unmirrored: reuse its Y
            float Y;
            if (sl >= 0 && sl < span) {
                Y = sh_y[srow + sl];
            } else {
                uint idx = (uint)y * (uint)w + x;
                float r = TLOAD(d0, idx);
                float g = TLOAD(d0, plane + idx);
                float b = TLOAD(d0, 2u * plane + idx);
                Y = kr * r + (1.0f - kr - kb) * g + kb * b;
            }
            uint q = (uint)quant(Y * yscale + yoff, qdiv, qmax);
#if T16
            ydword |= (q & 0xffffu) << (k * 16);
#else
            ydword |= (q & 0xffu) << (k * 8);
#endif
        }
        d1.Store((uint)y * (uint)dj.x + (uint)x0 * RAWSIZE, ydword);
    }
    uint cplane = (uint)cw * (uint)h;
    for (int o = (int)tid.x; o < nco; o += 32) {
        uint b0 = srow + (uint)(sh_s[o] - s_lo);
        float a = 0.0f, c = 0.0f;
        for (int j = 0; j < taps; j++) {
            float wt = sh_w[j * POST_CO + o];
            a += wt * sh_u[b0 + j];
            c += wt * sh_v[b0 + j];
        }
        uint e = (uint)y * (uint)cw + (uint)(cx0 + o);
        d2.Store(e * 4u, asuint(a));
        d2.Store((cplane + e) * 4u, asuint(c));
    }
}

// ---- cs_h_f32: horizontal resample of N planar fp32 planes ----
// di = {src w, dst w, taps, rows}. d0 = f32 in, d1 = f32 out. z = plane.
[numthreads(32, 8, 1)]
void cs_h_f32(uint3 id : SV_DispatchThreadID)
{
    int x = id.x, y = id.y;
    if (x >= di.y || y >= di.w)
        return;
    uint sp = id.z * (uint)di.x * (uint)di.w + (uint)y * (uint)di.x;
    uint dp = id.z * (uint)di.y * (uint)di.w;
    int s0 = starts[x];
    float a = 0.0f;
    for (int j = 0; j < di.z; j++)
        a += weights[x * di.z + j] * load_f32e(d0, sp + mirr(s0 + j, di.x));
    d1.Store((dp + (uint)y * (uint)di.y + x) * 4u, asuint(a));
}

// ---- cs_uv_v_store: vertical chroma resample + quantize + interleave ----
// TPX chroma px per thread (2 for u8, 1 for u16: one dword UV store).
// di = {cw, src rows(h), taps, dst rows(ch)}, dj.x = uv row stride bytes.
// d0 = uvf f32 (2 planes cw*h), d1 = uv raw out.
[numthreads(32, 8, 1)]
void cs_uv_v_store(uint3 id : SV_DispatchThreadID)
{
    int cw = di.x;
    int x0 = id.x * TPX, y = id.y;
    if (x0 >= cw || y >= di.w)
        return;
    uint plane = (uint)cw * (uint)di.y;
    int s0 = starts[y];
    uint dword = 0u;
    [unroll]
    for (int k = 0; k < TPX; k++) {
        int x = min(x0 + k, cw - 1);  // clamp: spill goes to row padding
        float u = 0.0f, v = 0.0f;
        for (int j = 0; j < di.z; j++) {
            uint row = (uint)mirr(s0 + j, di.y) * (uint)cw + x;
            float w = weights[y * di.z + j];
            u += w * load_f32e(d0, row);
            v += w * load_f32e(d0, plane + row);
        }
        uint qu = (uint)quant(u * cscale + coff, qdiv, qmax);
        uint qv = (uint)quant(v * cscale + coff, qdiv, qmax);
#if T16
        dword = qu | (qv << 16u);
#else
        dword |= (qu | (qv << 8u)) << (k * 16);
#endif
    }
    d1.Store((uint)y * (uint)dj.x + (uint)x0 * 2u * RAWSIZE, dword);
}

// ---- cs_rs_h: horizontal resize, tensor -> planar f32, 3 planes ----
// di = {src w, dst w, taps, rows}. d0 = tensor in, d1 = f32 out. z = plane.
[numthreads(32, 8, 1)]
void cs_rs_h(uint3 id : SV_DispatchThreadID)
{
    int x = id.x, y = id.y;
    if (x >= di.y || y >= di.w)
        return;
    uint sp = id.z * (uint)di.x * (uint)di.w + (uint)y * (uint)di.x;
    uint dp = id.z * (uint)di.y * (uint)di.w;
    int s0 = starts[x];
    float a = 0.0f;
    for (int j = 0; j < di.z; j++)
        a += weights[x * di.z + j] * TLOAD(d0, sp + mirr(s0 + j, di.x));
    d1.Store((dp + (uint)y * (uint)di.y + x) * 4u, asuint(a));
}

// ---- cs_rs_v: vertical resize, planar f32 -> tensor, 3 planes ----
// 2 px per thread (x covers w/2; w is always even).
// di = {w, src rows, taps, dst rows}. d0 = f32 in, d1 = tensor out.
[numthreads(32, 8, 1)]
void cs_rs_v(uint3 id : SV_DispatchThreadID)
{
    int w = di.x;
    int x0 = id.x * 2, y = id.y;
    if (x0 >= w || y >= di.w)
        return;
    uint sp = id.z * (uint)w * (uint)di.y;
    uint dp = id.z * (uint)w * (uint)di.w;
    int s0 = starts[y];
    float a[2];
    [unroll]
    for (int k = 0; k < 2; k++) {
        a[k] = 0.0f;
        for (int j = 0; j < di.z; j++)
            a[k] += weights[y * di.z + j] *
                    load_f32e(d0, sp + (uint)mirr(s0 + j, di.y) * (uint)w +
                                  (uint)(x0 + k));
    }
    uint e = dp + (uint)y * (uint)w + (uint)x0;
#if IO16
    d1.Store(e * 2u, f32tof16(a[0]) | (f32tof16(a[1]) << 16u));
#else
    d1.Store(e * 4u, asuint(a[0]));
    d1.Store((e + 1u) * 4u, asuint(a[1]));
#endif
}
)hlsl"
R"hlsl(// ---- cs_frame_diff: aji_frame_diff's 8x8 tiles (k_tile_diff) ----
// One thread per 8x8 tile of a plane with C interleaved components (each
// component its own tile): the tile's mean |b - a| (the larger of the C),
// max-reduced over the group and folded into the accumulator with one
// InterlockedMax on the float's bits (they order like the floats for
// values >= 0). The mean is float(sum) * weights[n] for a tile of n
// pixels, where the host computed weights[n] = scale / (float)n exactly as
// k_tile_diff computes its inv, so both backends give the same floats.
// With regions, each tile's signed sum also goes to its cell of the 4x4
// grid (region rx holds tiles tx * 4 / tiles_x == rx), summed per group in
// groupshared memory (|sum| < 2^31 for 256 tiles of 16-bit samples).
// cs_5_0 has no 64-bit atomics, so the group's sum s is added as two
// halves: its low 16 bits (unsigned) and s >> 16 (arithmetic); the host
// recombines hi * 65536 + lo.
// di = {w, h, C, regions}, dj = {pitch a, pitch b, sample kind: 0 u8,
// 1 u16, 2 packed R10G10B10A2 (C = 3)}. weights = the scale / n table
// (t1). d0 = plane a, d1 = plane b, d2 = accumulator: dword 0 the max
// bits, 1-16 the low halves, 17-32 the high halves (zeroed by the host).
groupshared float fd_max[256];
groupshared int fd_rsum[16];

uint fd_load(RWByteAddressBuffer b, uint row, uint x, uint k, uint c)
{
    uint kind = (uint)dj.z;
    if (kind == 2u)
        return (b.Load(row + x * 4u) >> (k * 10u)) & 0x3ffu;
    if (kind == 1u)
        return load_u16(b, row + (x * c + k) * 2u);
    return load_u8(b, row + x * c + k);
}

[numthreads(32, 8, 1)]
void cs_frame_diff(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
    if (gi < 16u)
        fd_rsum[gi] = 0;
    GroupMemoryBarrierWithGroupSync();

    const uint w = (uint)di.x, h = (uint)di.y, c = (uint)di.z;
    const uint tiles_x = (w + 7u) >> 3, tiles_y = (h + 7u) >> 3;
    float m = 0.0f;
    if (id.x < tiles_x && id.y < tiles_y) {
        const uint x0 = id.x * 8u, y0 = id.y * 8u;
        const uint nx = min(8u, w - x0), ny = min(8u, h - y0);
        uint asum[3] = {0u, 0u, 0u};
        int ssum = 0;
        for (uint y = 0; y < ny; y++) {
            const uint ra = (y0 + y) * (uint)dj.x, rb = (y0 + y) * (uint)dj.y;
            for (uint x = 0; x < nx; x++) {
                for (uint k = 0; k < c; k++) {
                    const int d = (int)fd_load(d1, rb, x0 + x, k, c) -
                                  (int)fd_load(d0, ra, x0 + x, k, c);
                    asum[k] += (uint)abs(d);
                    ssum += d;
                }
            }
        }
        const float inv = weights[nx * ny];
        for (uint k = 0; k < c; k++)
            m = max(m, (float)asum[k] * inv);
        if (di.w != 0 && ssum != 0) {
            const uint r = (id.y * 4u / tiles_y) * 4u + id.x * 4u / tiles_x;
            InterlockedAdd(fd_rsum[r], ssum);
        }
    }
    fd_max[gi] = m;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint n = 128; n > 0; n >>= 1) {
        if (gi < n)
            fd_max[gi] = max(fd_max[gi], fd_max[gi + n]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0u && fd_max[0] > 0.0f)
        d2.InterlockedMax(0, asuint(fd_max[0]));
    if (di.w != 0 && gi < 16u && fd_rsum[gi] != 0) {
        const int s = fd_rsum[gi];
        d2.InterlockedAdd((1u + gi) * 4u, (uint)s & 0xffffu);
        d2.InterlockedAdd((17u + gi) * 4u, (uint)(s >> 16));
    }
}
)hlsl";

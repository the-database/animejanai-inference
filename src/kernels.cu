/*
 * Pre/post-processing and resize CUDA kernels for the aji shim.
 *
 * pre:    NV12/P010 -> fp16 NCHW RGB, Spline36 chroma upsample + matrix
 * post:   fp16 NCHW RGB -> NV12/P010, matrix + Spline36 chroma downsample (one kernel,
 *         k_post_fused, where the 2x downsample's tiles fit; else three)
 * resize: Spline36 on fp16 NCHW RGB (chain resize steps)
 *
 * Resampling replicates zimg's compute_filter (what VapourSynth resize —
 * the reference pipeline — uses): per-output-pixel weight tables built
 * host-side in double precision, kernel stretched by 1/scale on downscale,
 * taps = max(ceil(2*support/step), 1), positions mirrored then clamped at
 * the borders, weights normalized to 1. Intermediates are fp32; values are
 * only clamped at final integer quantization (P010 at true 10-bit depth).
 */

#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "aji.h"
#include "frame_graph.h"
#include "frame_diff.h"
#include "kernels.h"
#include "resample.h"

extern "C" aji_csp aji_make_csp(int format, int matrix, int range)
{
    return aji_resample::make_csp(format, matrix, range);
}

/* -------- weight tables (zimg compute_filter; math in resample.h) -------- */

namespace {

using aji_resample::chroma_shifts;

constexpr int BLOCK_X = 32;
constexpr int BLOCK_Y = 8;

struct pass {
    int taps = 0, src = 0, dst = 0;
    const int *start = nullptr;   // [dst] first source index per output
    const float *wt = nullptr;    // [dst * taps], normalized
};

bool upload_pass(pass *p, const aji_resample::weights &w)
{
    int *d_start = nullptr;
    float *d_wt = nullptr;
    if (cudaMalloc(&d_start, w.dst * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&d_wt, w.wt.size() * sizeof(float)) != cudaSuccess) {
        cudaFree(d_start);
        return false;
    }
    cudaMemcpy(d_start, w.start.data(), w.dst * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_wt, w.wt.data(), w.wt.size() * sizeof(float),
               cudaMemcpyHostToDevice);
    p->taps = w.taps;
    p->src = w.src;
    p->dst = w.dst;
    p->start = d_start;
    p->wt = d_wt;
    return true;
}

bool build_pass(pass *p, int src, int dst, double shift, int filter)
{
    return upload_pass(p, aji_resample::compute(src, dst, shift, filter));
}

bool build_pre_vertical(pass *p, const aji_resample::weights &w, int &tile_rows)
{
    int max_advance = 0;
    for (size_t y = 0; y < w.start.size(); ++y) {
        if (y && w.start[y] < w.start[y - 1]) {
            fprintf(stderr, "[aji-trt] fused input plan: vertical tap start decreases at row %zu\n", y);
            return false;
        }
        const size_t first = y - y % BLOCK_Y;
        const int64_t advance = int64_t(w.start[y]) - w.start[first];
        if (advance > BLOCK_Y / 2) {
            fprintf(stderr, "[aji-trt] fused input plan: vertical tap span exceeds %d rows of advance at row %zu\n",
                    BLOCK_Y / 2, y);
            return false;
        }
        max_advance = std::max(max_advance, int(advance));
    }
    tile_rows = w.taps + max_advance;
    return upload_pass(p, w);
}

void free_pass(pass *p)
{
    cudaFree((void *)p->start);
    cudaFree((void *)p->wt);
    *p = {};
}

} // namespace

struct aji_plan {
    enum Kind { PRE, POST, RESIZE } kind;
    int format = 0;
    int w = 0, h = 0;          // pre/post luma dims; resize: src dims
    int dw = 0, dh = 0;        // resize: dst dims
    pass ph, pv;
    int pre_rows = 0;          // maximum verified tap range of a fused input tile
    float *tmp0 = nullptr;     // after the first pass
    float *tmp1 = nullptr;     // after the horizontal pass (post only)
    // post in one kernel (k_post_fused): per tile column / row the luma range its taps read ([lo, hi],
    // mirrored indices included), and the widest / tallest; null: the three-kernel path
    int *fx = nullptr, *fy = nullptr;
    int frw = 0, frh = 0;
};

/* ---------------- device helpers ---------------- */

__device__ __forceinline__ int mirr(int i, int n)
{
    i = i < 0 ? -i - 1 : i;
    i = i >= n ? 2 * n - 1 - i : i;
    return min(max(i, 0), n - 1);
}

__device__ __forceinline__ float quant(float v, float qdiv, float qmax)
{
    return fminf(fmaxf(rintf(v / qdiv), 0.0f), qmax) * qdiv;
}

/* ---------------- pre: NV12/P010 -> RGB fp16 ---------------- */

// Each block owns a tile of RGB pixels. Store one fp32 horizontal sum per column and
// unmirrored chroma row in the tile's vertical tap range (including its halo).
template <typename T>
__global__ void k_pre_fused(const uint8_t *y_plane, ptrdiff_t y_stride,
                            const uint8_t *uv_plane, ptrdiff_t uv_stride,
                            pass px, pass py, aji_csp csp, __half *dst)
{
    extern __shared__ float2 horizontal[];
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y0 = blockIdx.y * blockDim.y, y = y0 + threadIdx.y;
    const int first = py.start[y0];
    const int last_y = min(y0 + (int)blockDim.y, py.dst) - 1;
    const int rows = py.start[last_y] - first + py.taps;
    if (x < px.dst) {
        const int s0 = px.start[x];
        const float *wt = px.wt + (size_t)x * px.taps;
        for (int r = threadIdx.y; r < rows; r += blockDim.y) {
            const int sy = mirr(first + r, py.src);
            const T *row = (const T *)(uv_plane + (size_t)sy * uv_stride);
            float u = 0.0f, v = 0.0f;
            for (int j = 0; j < px.taps; ++j) {
                const int sx = mirr(s0 + j, px.src);
                u += wt[j] * row[2 * sx];
                v += wt[j] * row[2 * sx + 1];
            }
            horizontal[r * blockDim.x + threadIdx.x] = make_float2(u, v);
        }
    }
    __syncthreads();
    if (x >= px.dst || y >= py.dst) return;

    const int row0 = py.start[y] - first;
    const float *wt = py.wt + (size_t)y * py.taps;
    float u = 0.0f, v = 0.0f;
    for (int j = 0; j < py.taps; ++j) {
        const float2 uv = horizontal[(row0 + j) * blockDim.x + threadIdx.x];
        u += wt[j] * uv.x;
        v += wt[j] * uv.y;
    }
    const size_t plane = (size_t)px.dst * py.dst, idx = (size_t)y * px.dst + x;

    const T *yrow = (const T *)(y_plane + (size_t)y * y_stride);
    const float Y = ((float)yrow[x] - csp.yoff) / csp.yscale;
    const float U = (u - csp.coff) / csp.cscale;
    const float V = (v - csp.coff) / csp.cscale;

    const float kg = 1.0f - csp.kr - csp.kb;
    const float r = Y + 2.0f * (1.0f - csp.kr) * V;
    const float b = Y + 2.0f * (1.0f - csp.kb) * U;
    const float g = Y - (2.0f * csp.kb * (1.0f - csp.kb) * U +
                         2.0f * csp.kr * (1.0f - csp.kr) * V) / kg;

    dst[idx]             = __float2half(r);
    dst[plane + idx]     = __float2half(g);
    dst[2 * plane + idx] = __float2half(b);
}

/* ---------------- post: RGB fp16 -> NV12/P010 ---------------- */

// matrix + luma quantize; chroma (normalized units) to 2 planar fp32
template <typename T>
__global__ void k_post_matrix(const __half *src, int w, int h, aji_csp csp,
                              float qdiv, float qmax,
                              uint8_t *y_plane, ptrdiff_t y_stride, float *uvf)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    const size_t plane = (size_t)w * h, idx = (size_t)y * w + x;

    const float r = __half2float(src[idx]);
    const float g = __half2float(src[plane + idx]);
    const float b = __half2float(src[2 * plane + idx]);

    const float Y = csp.kr * r + (1.0f - csp.kr - csp.kb) * g + csp.kb * b;
    T *yrow = (T *)(y_plane + (size_t)y * y_stride);
    yrow[x] = (T)quant(Y * csp.yscale + csp.yoff, qdiv, qmax);

    uvf[idx]         = (b - Y) / (2.0f * (1.0f - csp.kb));
    uvf[plane + idx] = (r - Y) / (2.0f * (1.0f - csp.kr));
}

// horizontal resample of N planar fp32 planes (gridDim.z = N)
__global__ void k_h_f32(const float *src, int h, pass px, float *dst)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= px.dst || y >= h)
        return;
    const float *sp = src + (size_t)blockIdx.z * px.src * h +
                      (size_t)y * px.src;
    const float *wt = px.wt + (size_t)x * px.taps;
    const int s0 = px.start[x];
    float a = 0.0f;
    for (int j = 0; j < px.taps; j++)
        a += wt[j] * sp[mirr(s0 + j, px.src)];
    dst[(size_t)blockIdx.z * px.dst * h + (size_t)y * px.dst + x] = a;
}

// vertical chroma resample + quantize + interleave
template <typename T>
__global__ void k_uv_v_store(const float *src, int cw, pass py, aji_csp csp,
                             float qdiv, float qmax,
                             uint8_t *uv, ptrdiff_t uv_stride)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= cw || y >= py.dst)
        return;
    const size_t plane = (size_t)cw * py.src;
    const float *wt = py.wt + (size_t)y * py.taps;
    const int s0 = py.start[y];
    float u = 0.0f, v = 0.0f;
    for (int j = 0; j < py.taps; j++) {
        const size_t row = (size_t)mirr(s0 + j, py.src) * cw + x;
        u += wt[j] * src[row];
        v += wt[j] * src[plane + row];
    }
    T *uvrow = (T *)(uv + (size_t)y * uv_stride);
    uvrow[2 * x]     = (T)quant(u * csp.cscale + csp.coff, qdiv, qmax);
    uvrow[2 * x + 1] = (T)quant(v * csp.cscale + csp.coff, qdiv, qmax);
}

// The three kernels above in one, per tile of PF_TX x PF_TY chroma samples. The luma region the tile's taps
// read (fx / fy: [lo, hi] per tile column / row) goes through in groups of PF_RG rows: the matrix on each
// pixel once (Y stored for the tile's own pixels, chroma into shared memory as fp32), then the group's
// horizontal pass into the tile's columns; then the vertical pass. The same operations in the same order as
// the three kernels: the same output.
constexpr int PF_TX = 32, PF_TY = 16, PF_RG = 8;
template <typename T>
__global__ void __launch_bounds__(256) k_post_fused(const __half *src, int w, int h, aji_csp csp, float qdiv, float qmax,
                                                    uint8_t *y_plane, ptrdiff_t y_stride, uint8_t *uv, ptrdiff_t uv_stride,
                                                    pass px, pass py, const int *fx, const int *fy, int frw)
{
    extern __shared__ float pf_sm[];
    const int cw = px.dst, ch = py.dst;
    const int cx0 = blockIdx.x * PF_TX, cy0 = blockIdx.y * PF_TY;
    const int ntx = min(PF_TX, cw - cx0), nty = min(PF_TY, ch - cy0);
    const int lx = fx[2 * blockIdx.x], rw = fx[2 * blockIdx.x + 1] - lx + 1;
    const int ly = fy[2 * blockIdx.y], rh = fy[2 * blockIdx.y + 1] - ly + 1;
    float *us = pf_sm, *vs = us + PF_RG * frw;           // [PF_RG][frw]: a row group's chroma
    float *hu = vs + PF_RG * frw, *hv = hu + PF_TX * rh;  // [rh][PF_TX]: after the horizontal pass
    // this tile's own luma pixels (the last tile column / row also takes an odd width's / height's last one)
    const int ox0 = 2 * cx0, ox1 = blockIdx.x == gridDim.x - 1 ? w : 2 * (cx0 + ntx);
    const int oy0 = 2 * cy0, oy1 = blockIdx.y == gridDim.y - 1 ? h : 2 * (cy0 + nty);
    const size_t plane = (size_t)w * h;
    for (int r0 = 0; r0 < rh; r0 += PF_RG) {
        const int ng = min(PF_RG, rh - r0);
        for (int i = threadIdx.x; i < ng * rw; i += blockDim.x) {
            const int ry = i / rw, rx = i % rw, x = lx + rx, y = ly + r0 + ry;
            const size_t idx = (size_t)y * w + x;
            const float r = __half2float(src[idx]);
            const float g = __half2float(src[plane + idx]);
            const float b = __half2float(src[2 * plane + idx]);
            const float Y = csp.kr * r + (1.0f - csp.kr - csp.kb) * g + csp.kb * b;
            if (x >= ox0 && x < ox1 && y >= oy0 && y < oy1) {
                T *yrow = (T *)(y_plane + (size_t)y * y_stride);
                yrow[x] = (T)quant(Y * csp.yscale + csp.yoff, qdiv, qmax);
            }
            us[ry * frw + rx] = (b - Y) / (2.0f * (1.0f - csp.kb));
            vs[ry * frw + rx] = (r - Y) / (2.0f * (1.0f - csp.kr));
        }
        __syncthreads();
        for (int i = threadIdx.x; i < ng * ntx; i += blockDim.x) {
            const int ry = i / ntx, xc = i % ntx, x = cx0 + xc;
            const float *wt = px.wt + (size_t)x * px.taps;
            const int s0 = px.start[x];
            float a = 0.0f, c = 0.0f;
            for (int j = 0; j < px.taps; j++) {
                const int k = ry * frw + mirr(s0 + j, px.src) - lx;
                a += wt[j] * us[k];
                c += wt[j] * vs[k];
            }
            hu[(r0 + ry) * PF_TX + xc] = a;
            hv[(r0 + ry) * PF_TX + xc] = c;
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < nty * ntx; i += blockDim.x) {
        const int yc = i / ntx, xc = i % ntx, y = cy0 + yc, x = cx0 + xc;
        const float *wt = py.wt + (size_t)y * py.taps;
        const int s0 = py.start[y];
        float u = 0.0f, v = 0.0f;
        for (int j = 0; j < py.taps; j++) {
            const int k = (mirr(s0 + j, py.src) - ly) * PF_TX + xc;
            u += wt[j] * hu[k];
            v += wt[j] * hv[k];
        }
        T *uvrow = (T *)(uv + (size_t)y * uv_stride);
        uvrow[2 * x]     = (T)quant(u * csp.cscale + csp.coff, qdiv, qmax);
        uvrow[2 * x + 1] = (T)quant(v * csp.cscale + csp.coff, qdiv, qmax);
    }
}

/* -------- 4:4:4 16-bit planar: pure matrix, no resampling -------- */

__global__ void k_post444(const __half *src, int w, int h, aji_csp csp,
                          float qdiv, float qmax,
                          uint8_t *yp, ptrdiff_t ys,
                          uint8_t *cbp, ptrdiff_t cbs,
                          uint8_t *crp, ptrdiff_t crs)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    const size_t plane = (size_t)w * h, idx = (size_t)y * w + x;

    const float r = __half2float(src[idx]);
    const float g = __half2float(src[plane + idx]);
    const float b = __half2float(src[2 * plane + idx]);

    const float Y = csp.kr * r + (1.0f - csp.kr - csp.kb) * g + csp.kb * b;
    const float U = (b - Y) / (2.0f * (1.0f - csp.kb));
    const float V = (r - Y) / (2.0f * (1.0f - csp.kr));

    ((uint16_t *)(yp  + (size_t)y * ys))[x]  =
        (uint16_t)quant(Y * csp.yscale + csp.yoff, qdiv, qmax);
    ((uint16_t *)(cbp + (size_t)y * cbs))[x] =
        (uint16_t)quant(U * csp.cscale + csp.coff, qdiv, qmax);
    ((uint16_t *)(crp + (size_t)y * crs))[x] =
        (uint16_t)quant(V * csp.cscale + csp.coff, qdiv, qmax);
}

extern "C" int aji_run_post444(int format, int w, int h, const void *src_f16,
                               const aji_csp *csp,
                               void *y_plane, ptrdiff_t y_stride,
                               void *cb_plane, ptrdiff_t cb_stride,
                               void *cr_plane, ptrdiff_t cr_stride,
                               void *stream)
{
    const float qdiv = format == AJI_FMT_YUV444P10MSB ? 64.0f :
                       format == AJI_FMT_YUV444P12MSB ? 16.0f : 1.0f;
    const float qmax = format == AJI_FMT_YUV444P10MSB ? 1023.0f :
                       format == AJI_FMT_YUV444P12MSB ? 4095.0f : 65535.0f;
    k_post444<<<dim3((w + 31) / 32, (h + 7) / 8), dim3(32, 8), 0,
                (cudaStream_t)stream>>>(
        (const __half *)src_f16, w, h, *csp, qdiv, qmax,
        (uint8_t *)y_plane, y_stride, (uint8_t *)cb_plane, cb_stride,
        (uint8_t *)cr_plane, cr_stride);
    return (int)cudaGetLastError();
}

__global__ void k_pre444(const uint8_t *yp, ptrdiff_t ys,
                         const uint8_t *cbp, ptrdiff_t cbs,
                         const uint8_t *crp, ptrdiff_t crs,
                         int w, int h, aji_csp csp, __half *dst)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    const size_t plane = (size_t)w * h, idx = (size_t)y * w + x;

    const float Y = (((const uint16_t *)(yp  + (size_t)y * ys))[x]
                     - csp.yoff) / csp.yscale;
    const float U = (((const uint16_t *)(cbp + (size_t)y * cbs))[x]
                     - csp.coff) / csp.cscale;
    const float V = (((const uint16_t *)(crp + (size_t)y * crs))[x]
                     - csp.coff) / csp.cscale;

    const float kg = 1.0f - csp.kr - csp.kb;
    dst[idx]             = __float2half(Y + 2.0f * (1.0f - csp.kr) * V);
    dst[2 * plane + idx] = __float2half(Y + 2.0f * (1.0f - csp.kb) * U);
    dst[plane + idx]     = __float2half(
        Y - (2.0f * csp.kb * (1.0f - csp.kb) * U +
             2.0f * csp.kr * (1.0f - csp.kr) * V) / kg);
}

extern "C" int aji_run_pre444(int w, int h,
                              const void *y_plane, ptrdiff_t y_stride,
                              const void *cb_plane, ptrdiff_t cb_stride,
                              const void *cr_plane, ptrdiff_t cr_stride,
                              const aji_csp *csp, void *dst_f16, void *stream)
{
    k_pre444<<<dim3((w + 31) / 32, (h + 7) / 8), dim3(32, 8), 0,
               (cudaStream_t)stream>>>(
        (const uint8_t *)y_plane, y_stride, (const uint8_t *)cb_plane,
        cb_stride, (const uint8_t *)cr_plane, cr_stride, w, h, *csp,
        (__half *)dst_f16);
    return (int)cudaGetLastError();
}

/* -------- packed 8-bit RGBA/BGRA: no matrix, no resampling -------- */

// Captured window content is full-range gamma-encoded RGB, which is what the
// models take after the video path's matrix: scale to [0, 1] and back only.
// dw x dh >= w x h: the extra columns/rows repeat the last ones (edge padding
// for odd frame sizes; the post kernel crops it off again).
__global__ void k_pre_packed8(const uint8_t *src, ptrdiff_t stride, int w, int h,
                              int dw, int dh, int bgr, __half *dst)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh)
        return;
    const int sx = x < w ? x : w - 1, sy = y < h ? y : h - 1;
    const uchar4 p = ((const uchar4 *)(src + (size_t)sy * stride))[sx];
    const size_t plane = (size_t)dw * dh, idx = (size_t)y * dw + x;
    const float k = 1.0f / 255.0f;
    dst[idx]             = __float2half((bgr ? p.z : p.x) * k);
    dst[plane + idx]     = __float2half(p.y * k);
    dst[2 * plane + idx] = __float2half((bgr ? p.x : p.z) * k);
}

// src is sw x sh; writes the top-left w x h of it (w <= sw, h <= sh).
__global__ void k_post_packed8(const __half *src, int sw, int sh, int w, int h, int bgr,
                               uint8_t *dst, ptrdiff_t stride)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    const size_t plane = (size_t)sw * sh, idx = (size_t)y * sw + x;
    const unsigned char r = (unsigned char)quant(__half2float(src[idx]) * 255.0f, 1.0f, 255.0f);
    const unsigned char g = (unsigned char)quant(__half2float(src[plane + idx]) * 255.0f, 1.0f, 255.0f);
    const unsigned char b = (unsigned char)quant(__half2float(src[2 * plane + idx]) * 255.0f, 1.0f, 255.0f);
    ((uchar4 *)(dst + (size_t)y * stride))[x] =
        bgr ? make_uchar4(b, g, r, 255) : make_uchar4(r, g, b, 255);
}

extern "C" int aji_run_pre_packed8(int format, int w, int h, const void *src,
                                   ptrdiff_t stride, int dw, int dh, void *dst_f16,
                                   void *stream)
{
    k_pre_packed8<<<dim3((dw + 31) / 32, (dh + 7) / 8), dim3(32, 8), 0,
                    (cudaStream_t)stream>>>(
        (const uint8_t *)src, stride, w, h, dw, dh, format == AJI_FMT_BGRA8,
        (__half *)dst_f16);
    return (int)cudaGetLastError();
}

extern "C" int aji_run_post_packed8(int format, int sw, int sh, const void *src_f16,
                                    int w, int h, void *dst, ptrdiff_t stride, void *stream)
{
    k_post_packed8<<<dim3((w + 31) / 32, (h + 7) / 8), dim3(32, 8), 0,
                     (cudaStream_t)stream>>>(
        (const __half *)src_f16, sw, sh, w, h, format == AJI_FMT_BGRA8, (uint8_t *)dst,
        stride);
    return (int)cudaGetLastError();
}

/* ---------------- resize: RGB fp16 -> RGB fp16 ---------------- */

__global__ void k_rs_h(const __half *src, int h, pass px, float *dst)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= px.dst || y >= h)
        return;
    const __half *sp = src + (size_t)blockIdx.z * px.src * h +
                       (size_t)y * px.src;
    const float *wt = px.wt + (size_t)x * px.taps;
    const int s0 = px.start[x];
    float a = 0.0f;
    for (int j = 0; j < px.taps; j++)
        a += wt[j] * __half2float(sp[mirr(s0 + j, px.src)]);
    dst[(size_t)blockIdx.z * px.dst * h + (size_t)y * px.dst + x] = a;
}

__global__ void k_rs_v(const float *src, int w, pass py, __half *dst)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= py.dst)
        return;
    const float *sp = src + (size_t)blockIdx.z * w * py.src;
    const float *wt = py.wt + (size_t)y * py.taps;
    const int s0 = py.start[y];
    float a = 0.0f;
    for (int j = 0; j < py.taps; j++)
        a += wt[j] * sp[(size_t)mirr(s0 + j, py.src) * w + x];
    dst[(size_t)blockIdx.z * w * py.dst + (size_t)y * w + x] =
        __float2half(a);
}

/* ---------------- plans ---------------- */

static void plan_destroy_inner(aji_plan *p)
{
    free_pass(&p->ph);
    free_pass(&p->pv);
    cudaFree(p->tmp0);
    cudaFree(p->tmp1);
    cudaFree(p->fx);
    cudaFree(p->fy);
    p->tmp0 = p->tmp1 = nullptr;
    p->fx = p->fy = nullptr;
}

extern "C" void aji_plan_destroy(aji_plan *p)
{
    if (!p)
        return;
    plan_destroy_inner(p);
    delete p;
}

extern "C" aji_plan *aji_pre_plan_create(int format, int w, int h, int siting,
                                         int filter)
{
    aji_plan *p = new aji_plan();
    p->kind = aji_plan::PRE;
    p->format = format;
    p->w = w;
    p->h = h;
    const int cw = w >> 1, ch = h >> 1;
    double sx, sy;
    chroma_shifts(siting, true, &sx, &sy);
    if (!build_pass(&p->ph, cw, w, sx, filter) ||
        !build_pre_vertical(&p->pv, aji_resample::compute(ch, h, sy, filter), p->pre_rows)) {
        aji_plan_destroy(p);
        return nullptr;
    }
    return p;
}

namespace {

int mirr_host(int i, int n)
{
    i = i < 0 ? -i - 1 : i;
    i = i >= n ? 2 * n - 1 - i : i;
    return i < 0 ? 0 : i >= n ? n - 1 : i;
}

// Per tile of `tile` outputs: the source range [lo, hi] its taps read (mirrored), into lohi (2 per tile);
// the largest range; false where a tile's range doesn't cover its own source pixels (2 per output, the
// last tile to the end) or would be larger than `cap`.
bool post_ranges(const aji_resample::weights &wt, int tile, int cap, std::vector<int> *lohi, int *maxr)
{
    const int nt = (wt.dst + tile - 1) / tile;
    lohi->assign((size_t)nt * 2, 0);
    *maxr = 0;
    for (int t = 0; t < nt; t++) {
        const int x0 = t * tile, x1 = std::min(wt.dst, x0 + tile);
        int lo = wt.src, hi = -1;
        for (int x = x0; x < x1; x++)
            for (int j = 0; j < wt.taps; j++) {
                const int k = mirr_host(wt.start[x] + j, wt.src);
                lo = std::min(lo, k);
                hi = std::max(hi, k);
            }
        const int own1 = t == nt - 1 ? wt.src - 1 : 2 * x1 - 1;
        if (lo > 2 * x0 || hi < own1 || hi - lo + 1 > cap) return false;
        (*lohi)[2 * t] = lo;
        (*lohi)[2 * t + 1] = hi;
        *maxr = std::max(*maxr, hi - lo + 1);
    }
    return true;
}

} // namespace

extern "C" aji_plan *aji_post_plan_create(int format, int w, int h, int siting,
                                          int filter)
{
    aji_plan *p = new aji_plan();
    p->kind = aji_plan::POST;
    p->format = format;
    p->w = w;
    p->h = h;
    const int cw = w >> 1, ch = h >> 1;
    double sx, sy;
    chroma_shifts(siting, false, &sx, &sy);
    if (!build_pass(&p->ph, w, cw, sx, filter) ||
        !build_pass(&p->pv, h, ch, sy, filter)) {
        aji_plan_destroy(p);
        return nullptr;
    }
    // the fused kernel where its tiles' regions are those of a 2x downsample (2 * tile + taps, up to 32
    // taps) and cover the tiles' own luma; else the three kernels and their fp32 intermediates
    std::vector<int> lx, ly;
    int rw = 0, rh = 0;
    const aji_resample::weights wx = aji_resample::compute(w, cw, sx, filter), wy = aji_resample::compute(h, ch, sy, filter);
    if (cw > 0 && ch > 0 && post_ranges(wx, PF_TX, 2 * PF_TX + 34, &lx, &rw) && post_ranges(wy, PF_TY, 2 * PF_TY + 34, &ly, &rh)) {
        if (cudaMalloc(&p->fx, lx.size() * sizeof(int)) != cudaSuccess || cudaMalloc(&p->fy, ly.size() * sizeof(int)) != cudaSuccess) {
            aji_plan_destroy(p);
            return nullptr;
        }
        cudaMemcpy(p->fx, lx.data(), lx.size() * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(p->fy, ly.data(), ly.size() * sizeof(int), cudaMemcpyHostToDevice);
        p->frw = rw;
        p->frh = rh;
        return p;
    }
    if (cudaMalloc(&p->tmp0, (size_t)2 * w * h * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&p->tmp1, (size_t)2 * cw * h * sizeof(float)) != cudaSuccess) {
        aji_plan_destroy(p);
        return nullptr;
    }
    return p;
}

extern "C" aji_plan *aji_resize_plan_create(int sw, int sh, int dw, int dh)
{
    aji_plan *p = new aji_plan();
    p->kind = aji_plan::RESIZE;
    p->w = sw;
    p->h = sh;
    p->dw = dw;
    p->dh = dh;
    if (!build_pass(&p->ph, sw, dw, 0.0, AJI_FILTER_SPLINE36) ||
        !build_pass(&p->pv, sh, dh, 0.0, AJI_FILTER_SPLINE36) ||
        cudaMalloc(&p->tmp0, (size_t)3 * dw * sh * sizeof(float)) != cudaSuccess) {
        aji_plan_destroy(p);
        return nullptr;
    }
    return p;
}

/* ---------------- runs ---------------- */

#define GRID(w, h, d) dim3(((w) + BLOCK_X - 1) / BLOCK_X, \
                           ((h) + BLOCK_Y - 1) / BLOCK_Y, (d)), \
                      dim3(BLOCK_X, BLOCK_Y)

extern "C" int aji_run_pre(aji_plan *p,
                           const void *y_plane, ptrdiff_t y_stride,
                           const void *uv_plane, ptrdiff_t uv_stride,
                           const aji_csp *csp, void *dst_f16, void *stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    const size_t shared_bytes = size_t(p->pre_rows) * BLOCK_X * sizeof(float2);
    if (p->format == AJI_FMT_NV12)
        k_pre_fused<uint8_t><<<GRID(p->w, p->h, 1), shared_bytes, s>>>(
            (const uint8_t *)y_plane, y_stride, (const uint8_t *)uv_plane, uv_stride,
            p->ph, p->pv, *csp, (__half *)dst_f16);
    else
        k_pre_fused<uint16_t><<<GRID(p->w, p->h, 1), shared_bytes, s>>>(
            (const uint8_t *)y_plane, y_stride, (const uint8_t *)uv_plane, uv_stride,
            p->ph, p->pv, *csp, (__half *)dst_f16);
    return (int)cudaGetLastError();
}

extern "C" int aji_run_post(aji_plan *p, const void *src_f16,
                            const aji_csp *csp,
                            void *y_plane, ptrdiff_t y_stride,
                            void *uv_plane, ptrdiff_t uv_stride, void *stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    const int w = p->w, h = p->h, cw = w >> 1, ch = h >> 1;
    const bool p010 = p->format == AJI_FMT_P010;
    const float qdiv = p010 ? 64.0f : 1.0f;
    const float qmax = p010 ? 1023.0f : 255.0f;
    if (p->fx) {
        const dim3 grid((cw + PF_TX - 1) / PF_TX, (ch + PF_TY - 1) / PF_TY);
        const size_t sm = (size_t)(2 * PF_RG * p->frw + 2 * PF_TX * p->frh) * sizeof(float);
        if (p010)
            k_post_fused<uint16_t><<<grid, 256, sm, s>>>((const __half *)src_f16, w, h, *csp, qdiv, qmax, (uint8_t *)y_plane, y_stride,
                                                         (uint8_t *)uv_plane, uv_stride, p->ph, p->pv, p->fx, p->fy, p->frw);
        else
            k_post_fused<uint8_t><<<grid, 256, sm, s>>>((const __half *)src_f16, w, h, *csp, qdiv, qmax, (uint8_t *)y_plane, y_stride,
                                                        (uint8_t *)uv_plane, uv_stride, p->ph, p->pv, p->fx, p->fy, p->frw);
        return (int)cudaGetLastError();
    }
    if (p010) {
        k_post_matrix<uint16_t><<<GRID(w, h, 1), 0, s>>>(
            (const __half *)src_f16, w, h, *csp, qdiv, qmax,
            (uint8_t *)y_plane, y_stride, p->tmp0);
    } else {
        k_post_matrix<uint8_t><<<GRID(w, h, 1), 0, s>>>(
            (const __half *)src_f16, w, h, *csp, qdiv, qmax,
            (uint8_t *)y_plane, y_stride, p->tmp0);
    }
    k_h_f32<<<GRID(cw, h, 2), 0, s>>>(p->tmp0, h, p->ph, p->tmp1);
    if (p010) {
        k_uv_v_store<uint16_t><<<GRID(cw, ch, 1), 0, s>>>(
            p->tmp1, cw, p->pv, *csp, qdiv, qmax,
            (uint8_t *)uv_plane, uv_stride);
    } else {
        k_uv_v_store<uint8_t><<<GRID(cw, ch, 1), 0, s>>>(
            p->tmp1, cw, p->pv, *csp, qdiv, qmax,
            (uint8_t *)uv_plane, uv_stride);
    }
    return (int)cudaGetLastError();
}

namespace ajigraph {

template<int Arg, class Signature, size_t... J>
constexpr bool has_plane_pitches(std::index_sequence<J...>)
{
    return ((std::is_pointer_v<std::tuple_element_t<Arg + 2 * J, Signature>> &&
             std::is_same_v<std::tuple_element_t<Arg + 2 * J + 1, Signature>, ptrdiff_t>) && ...);
}

template<int Arg, int FirstPlane, int Planes, class... Args>
static PlaneKernel plane_kernel(void (*fn)(Args...), bool output, bool expected)
{
    static_assert(Arg + 2 * Planes <= sizeof...(Args) && sizeof...(Args) <= KernelArgs{}.size());
    static_assert(has_plane_pitches<Arg, std::tuple<Args...>>(std::make_index_sequence<Planes>{}),
                  "Each caller plane must be a pointer followed by a ptrdiff_t byte pitch");
    PlaneKernel kernel{reinterpret_cast<const void *>(fn), (int)sizeof...(Args), Arg, FirstPlane, Planes, output, expected};
    kernel.size = {(unsigned short)sizeof(Args)...};
    kernel.align = {(unsigned short)alignof(Args)...};
    return kernel;
}

template<class T>
static void add_420_kernels(std::vector<PlaneKernel> &kernels, bool input, bool output, bool fused)
{
    kernels.push_back(plane_kernel<0, 0, 2>(k_pre_fused<T>, false, input));
    kernels.push_back(plane_kernel<6, 0, 2>(k_post_fused<T>, true, output && fused));
    kernels.push_back(plane_kernel<6, 0, 1>(k_post_matrix<T>, true, output && !fused));
    kernels.push_back(plane_kernel<6, 1, 1>(k_uv_v_store<T>, true, output && !fused));
}

// These are all kernels that touch caller planes. The RGB/model kernels see only internal buffers.
std::vector<PlaneKernel> conversion_kernels(int in_fmt, int out_fmt, const aji_plan *post)
{
    std::vector<PlaneKernel> kernels;
    const bool fused = post && post->fx;
    add_420_kernels<uint8_t>(kernels, in_fmt == AJI_FMT_NV12, out_fmt == AJI_FMT_NV12, fused);
    add_420_kernels<uint16_t>(kernels, in_fmt == AJI_FMT_P010, out_fmt == AJI_FMT_P010, fused);
    kernels.push_back(plane_kernel<0, 0, 3>(k_pre444, false, aji_format_is_444(in_fmt)));
    kernels.push_back(plane_kernel<6, 0, 3>(k_post444, true, aji_format_is_444(out_fmt)));
    return kernels;
}

}  // namespace ajigraph

extern "C" int aji_run_resize(aji_plan *p, const void *src_f16, void *dst_f16,
                              void *stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    k_rs_h<<<GRID(p->dw, p->h, 3), 0, s>>>(
        (const __half *)src_f16, p->h, p->ph, p->tmp0);
    k_rs_v<<<GRID(p->dw, p->dh, 3), 0, s>>>(
        p->tmp0, p->dw, p->pv, (__half *)dst_f16);
    return (int)cudaGetLastError();
}

/* ---------------- RIFE helpers ---------------- */

// The four constant planes of the RIFE v1 input layout (vsmlrt
// get_rife_input): mesh X = 2x/(w-1)-1, mesh Y = 2y/(h-1)-1, then the
// constant multipliers 2/(w-1) and 2/(h-1).
__global__ void k_rife_consts(__half *meshx, __half *meshy, __half *mulw,
                              __half *mulh, int w, int h)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    const size_t idx = (size_t)y * w + x;
    meshx[idx] = __float2half(2.0f * x / (w - 1) - 1.0f);
    meshy[idx] = __float2half(2.0f * y / (h - 1) - 1.0f);
    mulw[idx] = __float2half(2.0f / (w - 1));
    mulh[idx] = __float2half(2.0f / (h - 1));
}

extern "C" int aji_rife_fill_consts(void *meshx_f16, void *meshy_f16,
                                    void *mulw_f16, void *mulh_f16,
                                    int w, int h, void *stream)
{
    k_rife_consts<<<GRID(w, h, 1), 0, (cudaStream_t)stream>>>(
        (__half *)meshx_f16, (__half *)meshy_f16, (__half *)mulw_f16,
        (__half *)mulh_f16, w, h);
    return (int)cudaGetLastError();
}

__global__ void k_fill_f16(__half *dst, size_t count, float value)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = __float2half(value);
}

extern "C" int aji_fill_f16(void *dst_f16, size_t count, float value,
                            void *stream)
{
    const int block = 256;
    const size_t grid = (count + block - 1) / block;
    k_fill_f16<<<(unsigned)grid, block, 0, (cudaStream_t)stream>>>(
        (__half *)dst_f16, count, value);
    return (int)cudaGetLastError();
}

__global__ void k_f16_to_f32(const __half *src, float *dst, size_t count)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = __half2float(src[i]);
}

__global__ void k_f32_to_f16(const float *src, __half *dst, size_t count)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = __float2half(src[i]);
}

extern "C" int aji_f16_to_f32(const void *src_f16, void *dst_f32, size_t count,
                              void *stream)
{
    const int block = 256;
    const size_t grid = (count + block - 1) / block;
    k_f16_to_f32<<<(unsigned)grid, block, 0, (cudaStream_t)stream>>>(
        (const __half *)src_f16, (float *)dst_f32, count);
    return (int)cudaGetLastError();
}

extern "C" int aji_f32_to_f16(const void *src_f32, void *dst_f16, size_t count,
                              void *stream)
{
    const int block = 256;
    const size_t grid = (count + block - 1) / block;
    k_f32_to_f16<<<(unsigned)grid, block, 0, (cudaStream_t)stream>>>(
        (const float *)src_f32, (__half *)dst_f16, count);
    return (int)cudaGetLastError();
}

template <typename T>
__global__ void k_fill_plane(uint8_t *plane, ptrdiff_t stride, int w, int h,
                             unsigned value)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    ((T *)(plane + (size_t)y * stride))[x] = (T)value;
}

extern "C" int aji_fill_plane(int format, void *plane, ptrdiff_t stride,
                              int w, int h, unsigned value, void *stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    if (format == AJI_FMT_NV12) {
        k_fill_plane<uint8_t><<<GRID(w, h, 1), 0, s>>>(
            (uint8_t *)plane, stride, w, h, value);
    } else {
        k_fill_plane<uint16_t><<<GRID(w, h, 1), 0, s>>>(
            (uint8_t *)plane, stride, w, h, value);
    }
    return (int)cudaGetLastError();
}

// Block-reduced sum of |Ya - Yb| / peak; one atomicAdd per block.
template <typename T>
__global__ void k_scd_diff(const uint8_t *ya, ptrdiff_t sa,
                           const uint8_t *yb, ptrdiff_t sb, int w, int h,
                           float norm, float *accum)
{
    __shared__ float partial[BLOCK_X * BLOCK_Y];
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;

    float d = 0.0f;
    if (x < w && y < h) {
        const float a = ((const T *)(ya + (size_t)y * sa))[x];
        const float b = ((const T *)(yb + (size_t)y * sb))[x];
        d = fabsf(a - b) * norm;
    }
    partial[tid] = d;
    __syncthreads();
    for (int n = BLOCK_X * BLOCK_Y / 2; n > 0; n >>= 1) {
        if (tid < n)
            partial[tid] += partial[tid + n];
        __syncthreads();
    }
    if (tid == 0)
        atomicAdd(accum, partial[0]);
}

extern "C" int aji_scd_diff(int format, const void *ya, ptrdiff_t stride_a,
                            const void *yb, ptrdiff_t stride_b, int w, int h,
                            float *accum_dev, void *stream)
{
    cudaStream_t s = (cudaStream_t)stream;
    if (format == AJI_FMT_NV12) {
        k_scd_diff<uint8_t><<<GRID(w, h, 1), 0, s>>>(
            (const uint8_t *)ya, stride_a, (const uint8_t *)yb, stride_b,
            w, h, 1.0f / 255.0f, accum_dev);
    } else {
        const float peak = aji_make_csp(format, AJI_MATRIX_BT709,
                                        AJI_RANGE_FULL).yscale;
        k_scd_diff<uint16_t><<<GRID(w, h, 1), 0, s>>>(
            (const uint8_t *)ya, stride_a, (const uint8_t *)yb, stride_b,
            w, h, 1.0f / peak, accum_dev);
    }
    return (int)cudaGetLastError();
}

/* ---------------- frame difference (aji_frame_diff) ---------------- */

namespace {

// The device accumulator behind AJI_FRAME_DIFF_ACC_BYTES.
struct fdiff_acc {
    unsigned long long region[16];  // signed luma sums (two's complement)
    unsigned int max_bits;          // bits of the largest tile mean (>= 0)
};
static_assert(sizeof(fdiff_acc) <= AJI_FRAME_DIFF_ACC_BYTES,
              "AJI_FRAME_DIFF_ACC_BYTES too small");

} // namespace

// One thread per 8x8 tile of a plane with C interleaved components (each
// component its own tile): the tile's mean |b - a| (the larger of the C),
// max-reduced over the block and folded into acc->max_bits with one
// atomicMax on the float's bits, which order like the floats for values
// >= 0. With regions (luma only, C == 1) each tile's signed sum also goes
// to its cell of the 4x4 grid (region rx holds tiles tx * 4 / tiles_x ==
// rx), summed per block in shared memory first.
template <typename T, int C>
__global__ void k_tile_diff(const uint8_t *a, ptrdiff_t sa, const uint8_t *b,
                            ptrdiff_t sb, int w, int h, float scale,
                            int regions, fdiff_acc *acc)
{
    __shared__ float bmax[BLOCK_X * BLOCK_Y];
    __shared__ unsigned long long rsum[16];
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 16)
        rsum[tid] = 0;
    __syncthreads();

    const int tiles_x = (w + 7) >> 3, tiles_y = (h + 7) >> 3;
    const int tx = blockIdx.x * blockDim.x + threadIdx.x;
    const int ty = blockIdx.y * blockDim.y + threadIdx.y;
    float m = 0.0f;
    if (tx < tiles_x && ty < tiles_y) {
        const int x0 = tx * 8, y0 = ty * 8;
        const int nx = min(8, w - x0), ny = min(8, h - y0);
        unsigned int asum[C] = {};
        int ssum = 0;
        for (int y = 0; y < ny; y++) {
            const T *ra = (const T *)(a + (size_t)(y0 + y) * sa) + (size_t)x0 * C;
            const T *rb = (const T *)(b + (size_t)(y0 + y) * sb) + (size_t)x0 * C;
            for (int x = 0; x < nx; x++) {
#pragma unroll
                for (int k = 0; k < C; k++) {
                    const int d = (int)rb[x * C + k] - (int)ra[x * C + k];
                    asum[k] += (unsigned int)abs(d);
                    ssum += d;
                }
            }
        }
        const float inv = aji_frame_diff_tile_inv(scale, nx * ny);
#pragma unroll
        for (int k = 0; k < C; k++)
            m = fmaxf(m, (float)asum[k] * inv);
        if (regions && ssum) {
            const int r = (ty * 4 / tiles_y) * 4 + tx * 4 / tiles_x;
            atomicAdd(&rsum[r], (unsigned long long)(long long)ssum);
        }
    }
    bmax[tid] = m;
    __syncthreads();
    for (int n = BLOCK_X * BLOCK_Y / 2; n > 0; n >>= 1) {
        if (tid < n)
            bmax[tid] = fmaxf(bmax[tid], bmax[tid + n]);
        __syncthreads();
    }
    if (tid == 0 && bmax[0] > 0.0f)
        atomicMax(&acc->max_bits, __float_as_uint(bmax[0]));
    if (regions && tid < 16 && rsum[tid])
        atomicAdd(&acc->region[tid], rsum[tid]);
}

extern "C" int aji_frame_diff_launch(const aji_frame *a, const aji_frame *b,
                                     void *acc_dev, void *stream)
{
    if (!a || !b || !acc_dev || a->format != b->format ||
        a->width != b->width || a->height != b->height || a->width < 1 ||
        a->height < 1)
        return -1;
    const int f = a->format;
    const bool f444 = aji_format_is_444(f) != 0;
    if (f != AJI_FMT_NV12 && f != AJI_FMT_P010 && !f444)
        return -1;
    const bool wide = f != AJI_FMT_NV12;
    const float scale = aji_frame_diff_scale(f);
    cudaStream_t s = (cudaStream_t)stream;
    fdiff_acc *acc = (fdiff_acc *)acc_dev;
    cudaError_t e = cudaMemsetAsync(acc, 0, sizeof(fdiff_acc), s);
    if (e != cudaSuccess)
        return (int)e;

    const int np = f444 ? 3 : 2;
    for (int p = 0; p < np; p++) {
        // 4:2:0's second plane is CbCr interleaved at half size
        const bool uv = !f444 && p == 1;
        const int w = uv ? (a->width + 1) / 2 : a->width;
        const int h = uv ? (a->height + 1) / 2 : a->height;
        const int tx = (w + 7) / 8, ty = (h + 7) / 8;
        const uint8_t *pa = (const uint8_t *)a->plane[p];
        const uint8_t *pb = (const uint8_t *)b->plane[p];
        const ptrdiff_t sa = a->stride[p], sb = b->stride[p];
        const int regions = p == 0;
        if (!wide && !uv)
            k_tile_diff<uint8_t, 1><<<GRID(tx, ty, 1), 0, s>>>(
                pa, sa, pb, sb, w, h, scale, regions, acc);
        else if (!wide)
            k_tile_diff<uint8_t, 2><<<GRID(tx, ty, 1), 0, s>>>(
                pa, sa, pb, sb, w, h, scale, regions, acc);
        else if (!uv)
            k_tile_diff<uint16_t, 1><<<GRID(tx, ty, 1), 0, s>>>(
                pa, sa, pb, sb, w, h, scale, regions, acc);
        else
            k_tile_diff<uint16_t, 2><<<GRID(tx, ty, 1), 0, s>>>(
                pa, sa, pb, sb, w, h, scale, regions, acc);
        e = cudaGetLastError();
        if (e != cudaSuccess)
            return (int)e;
    }
    return 0;
}

extern "C" void aji_frame_diff_finish(const aji_frame *a, const void *acc_host,
                                      aji_frame_diff_result *out)
{
    fdiff_acc acc;
    memcpy(&acc, acc_host, sizeof(acc));
    float m;
    memcpy(&m, &acc.max_bits, sizeof(m));
    out->max_tile = m;
    long long sum[16];
    for (int i = 0; i < 16; i++)
        sum[i] = (long long)acc.region[i];
    aji_frame_diff_regions(a->width, a->height, a->format, 1, sum,
                           out->region_mean);
}

/* ---------------- temporal (multi-frame) models ---------------- */

// Block-reduced sum of |a - b| over the 3 fp16 RGB planes, averaged per
// pixel; one atomicAdd per block.
__global__ void k_rgb_diff(const __half *a, const __half *b, int w, int h,
                           float *accum)
{
    __shared__ float partial[BLOCK_X * BLOCK_Y];
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;

    float d = 0.0f;
    if (x < w && y < h) {
        const size_t plane = (size_t)w * h;
        const size_t i = (size_t)y * w + x;
        for (int c = 0; c < 3; c++)
            d += fabsf(__half2float(a[c * plane + i]) -
                       __half2float(b[c * plane + i]));
        d *= 1.0f / 3.0f;
    }
    partial[tid] = d;
    __syncthreads();
    for (int n = BLOCK_X * BLOCK_Y / 2; n > 0; n >>= 1) {
        if (tid < n)
            partial[tid] += partial[tid + n];
        __syncthreads();
    }
    if (tid == 0)
        atomicAdd(accum, partial[0]);
}

extern "C" int aji_rgb_diff(const void *a_f16, const void *b_f16, int w,
                            int h, float *accum_dev, void *stream)
{
    k_rgb_diff<<<GRID(w, h, 1), 0, (cudaStream_t)stream>>>(
        (const __half *)a_f16, (const __half *)b_f16, w, h, accum_dev);
    return (int)cudaGetLastError();
}

// Window position z reads the nearest frame on the center's side of the
// first scene cut between it and the center, so no frame from another
// scene reaches the model (edge replication, like a clip boundary).
__global__ void k_temporal_gather(aji_gather_args args, int t, float thresh,
                                  float inv_area, int w, int h, int pw,
                                  int ph, __half *dst)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z;
    if (x >= pw || y >= ph)
        return;

    const int center = (t - 1) / 2;
    int e = center;
    if (thresh > 0.0f) {
        if (z > center) {
            for (int k = center; k < z; k++) {
                const float *cut = args.cut[k];
                if (cut && *cut * inv_area > thresh)
                    break;
                e = k + 1;
            }
        } else {
            for (int k = center - 1; k >= z; k--) {
                const float *cut = args.cut[k];
                if (cut && *cut * inv_area > thresh)
                    break;
                e = k;
            }
        }
    } else {
        e = z;
    }

    const __half *src = (const __half *)args.src[e];
    const int sx = min(x, w - 1);
    const int sy = min(y, h - 1);
    const size_t splane = (size_t)w * h;
    const size_t dplane = (size_t)pw * ph;
    const size_t si = (size_t)sy * w + sx;
    const size_t di = (size_t)y * pw + x;
    for (int c = 0; c < 3; c++)
        dst[(size_t)(z * 3 + c) * dplane + di] = src[c * splane + si];
}

// sel[z] = ent[e] for the frame e that window position z reads (k_temporal_gather's rule).
__global__ void k_temporal_select(aji_select_args args, int t, float thresh,
                                  float inv_area, int *sel)
{
    const int z = threadIdx.x;
    if (z >= t)
        return;
    const int center = (t - 1) / 2;
    int e = center;
    if (thresh > 0.0f) {
        if (z > center) {
            for (int k = center; k < z; k++) {
                const float *cut = args.cut[k];
                if (cut && *cut * inv_area > thresh)
                    break;
                e = k + 1;
            }
        } else {
            for (int k = center - 1; k >= z; k--) {
                const float *cut = args.cut[k];
                if (cut && *cut * inv_area > thresh)
                    break;
                e = k;
            }
        }
    } else {
        e = z;
    }
    sel[z] = args.ent[e];
}

extern "C" int aji_temporal_select(const aji_select_args *args, int t,
                                   float thresh, int w, int h, int *sel_dev,
                                   void *stream)
{
    if (t < 1 || t > AJI_TEMPORAL_MAX)
        return (int)cudaErrorInvalidValue;
    k_temporal_select<<<1, 32, 0, (cudaStream_t)stream>>>(
        *args, t, thresh, 1.0f / ((float)w * h), sel_dev);
    return (int)cudaGetLastError();
}

extern "C" int aji_temporal_gather(const aji_gather_args *args, int t,
                                   float thresh, int w, int h, int pw, int ph,
                                   void *dst_f16, void *stream)
{
    if (t < 1 || t > AJI_TEMPORAL_MAX || pw < w || ph < h)
        return (int)cudaErrorInvalidValue;
    k_temporal_gather<<<GRID(pw, ph, t), 0, (cudaStream_t)stream>>>(
        *args, t, thresh, 1.0f / ((float)w * h), w, h, pw, ph,
        (__half *)dst_f16);
    return (int)cudaGetLastError();
}

#ifndef AJI_KERNELS_H
#define AJI_KERNELS_H

#include <stddef.h>

#include "aji.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Colorspace constants, computed host-side from (format, matrix, range).
 * Normalization works in raw container units (P010 values are MSB-aligned
 * u16, so its scales include the <<6). */
typedef struct aji_csp {
    float kr, kb;          /* matrix coefficients */
    float yoff, yscale;    /* y = (raw - yoff) / yscale */
    float coff, cscale;    /* c = (raw - coff) / cscale */
} aji_csp;

aji_csp aji_make_csp(int format, int matrix, int range);

/* Precomputed separable Spline36 resampling plans, matching VapourSynth/
 * zimg resize semantics (the reference pipeline): kernel stretched by
 * 1/scale when downscaling, mirror boundary handling, fp32 intermediates
 * between passes, nothing clamped until final integer quantization
 * (out-of-gamut RGB flows through to the model, as zimg lets it).
 * Geometry and chroma siting are baked into the plan; matrix/range
 * constants are applied per run. P010 output is quantized at true 10-bit
 * depth, then shifted (low 6 bits zero).
 *
 * format: enum aji_format; siting: enum aji_siting (aji.h values).
 * All creates cudaMalloc against the current CUDA context; run/destroy
 * must be called with the same context current. Runs return 0 or a
 * cudaError_t. */
typedef struct aji_plan aji_plan;

/* Resampling kernel selection. The upscale chain uses Spline36 (what the
 * reference pipeline's resize.Spline36 calls do); the RIFE wrapper uses
 * Bilinear (resize.Bilinear in rife_cuda.py). */
enum {
    AJI_FILTER_SPLINE36 = 0,
    AJI_FILTER_BILINEAR = 1,
};

aji_plan *aji_pre_plan_create(int format, int w, int h, int siting, int filter);
aji_plan *aji_post_plan_create(int format, int w, int h, int siting, int filter);
aji_plan *aji_resize_plan_create(int sw, int sh, int dw, int dh);
void aji_plan_destroy(aji_plan *p);

/* NV12/P010 -> fp16 NCHW RGB at the plan's WxH. */
int aji_run_pre(aji_plan *p,
                const void *y_plane, ptrdiff_t y_stride,
                const void *uv_plane, ptrdiff_t uv_stride,
                const aji_csp *csp, void *dst_f16, void *stream);

/* fp16 NCHW RGB at the plan's WxH -> NV12/P010. */
int aji_run_post(aji_plan *p, const void *src_f16, const aji_csp *csp,
                 void *y_plane, ptrdiff_t y_stride,
                 void *uv_plane, ptrdiff_t uv_stride, void *stream);

/* fp16 NCHW RGB -> 4:4:4 planar YUV in 16-bit containers. Quantizes to
 * format's depth/alignment; no resampling, so no plan is involved. */
int aji_run_post444(int format, int w, int h, const void *src_f16, const aji_csp *csp,
                    void *y_plane, ptrdiff_t y_stride,
                    void *cb_plane, ptrdiff_t cb_stride,
                    void *cr_plane, ptrdiff_t cr_stride, void *stream);

/* 16-bit 4:4:4 planar YUV -> fp16 NCHW RGB (RIFE consumes 4:4:4 chain
 * output; no resampling, no plan). */
int aji_run_pre444(int w, int h,
                   const void *y_plane, ptrdiff_t y_stride,
                   const void *cb_plane, ptrdiff_t cb_stride,
                   const void *cr_plane, ptrdiff_t cr_stride,
                   const aji_csp *csp, void *dst_f16, void *stream);

/* AJI_FMT_BGRA8 / AJI_FMT_RGBA8 (one packed plane) <-> fp16 NCHW RGB in
 * [0, 1]: a scale only, no matrix or plan. Output alpha is 255.
 * pre: w x h frame into a dw x dh tensor (dw >= w, dh >= h), the extra
 * columns/rows repeating the frame's last ones. post: the top-left w x h of an
 * sw x sh tensor. */
int aji_run_pre_packed8(int format, int w, int h, const void *src,
                        ptrdiff_t stride, int dw, int dh, void *dst_f16, void *stream);
int aji_run_post_packed8(int format, int sw, int sh, const void *src_f16,
                         int w, int h, void *dst, ptrdiff_t stride, void *stream);

/* Spline36 resize of fp16 NCHW RGB (3 planes), plan's SWxSH -> DWxDH. */
int aji_run_resize(aji_plan *p, const void *src_f16, void *dst_f16,
                   void *stream);

/* RIFE helpers. */

/* Fill the four constant fp16 planes of the RIFE v1 input layout
 * (channels 7..10: mesh X, mesh Y, 2/(w-1), 2/(h-1)), each w*h. */
int aji_rife_fill_consts(void *meshx_f16, void *meshy_f16, void *mulw_f16,
                         void *mulh_f16, int w, int h, void *stream);

/* Fill count fp16 elements with value (the per-call timestep plane). */
int aji_fill_f16(void *dst_f16, size_t count, float value, void *stream);

/* Element-wise casts between the chain's fp16 tensors and the I/O of a model
 * exported with fp32 inputs/outputs. */
int aji_f16_to_f32(const void *src_f16, void *dst_f32, size_t count,
                   void *stream);
int aji_f32_to_f16(const void *src_f32, void *dst_f16, size_t count,
                   void *stream);

/* Fill a (strided) u8/u16 plane with a constant (pad border init). */
int aji_fill_plane(int format, void *plane, ptrdiff_t stride, int w, int h,
                   unsigned value, void *stream);

/* Mean absolute luma difference, normalized to [0,1] (misc.SCDetect's
 * metric). Accumulates into *accum_dev (one float, caller zeroes it);
 * divide by w*h after sync to get the mean. */
int aji_scd_diff(int format, const void *ya, ptrdiff_t stride_a,
                 const void *yb, ptrdiff_t stride_b, int w, int h,
                 float *accum_dev, void *stream);

/* aji_frame_diff (held-frame reuse in aji_encode). Two frames of the same
 * format and size are compared on every plane (Y, Cb, Cr; interleaved CbCr
 * as two components): the mean |b - a| of each 8x8 tile, in that plane's
 * own resolution, in 8-bit units (16-bit containers / 256), and the
 * largest of them. Luma also gets the signed mean (b - a) of each region of
 * a 4x4 grid of tiles (region rx holds the tiles tx with tx * 4 / tiles_x ==
 * rx, so regions follow tile edges), for slow fades that stay under the
 * tile threshold. aji_frame_diff_launch zeroes the device accumulator
 * (AJI_FRAME_DIFF_ACC_BYTES) and enqueues the kernels on stream; after a
 * copy of the accumulator to the host and a sync, aji_frame_diff_finish
 * turns it into the result. Launch returns a cudaError_t, or -1 for a
 * format it can't read (RGB10A2) or frames that don't match. */
#define AJI_FRAME_DIFF_ACC_BYTES (17 * 8)
int aji_frame_diff_launch(const aji_frame *a, const aji_frame *b,
                          void *acc_dev, void *stream);
void aji_frame_diff_finish(const aji_frame *a, const void *acc_host,
                           aji_frame_diff_result *out);

/* Temporal (multi-frame) models. */

#define AJI_TEMPORAL_MAX 15

/* Mean absolute RGB difference of two fp16 NCHW frames: accumulates the
 * per-pixel sum into *accum_dev (caller zeroes it); divide by w*h for the
 * mean, on the same [0,1] scale as aji_scd_diff. */
int aji_rgb_diff(const void *a_f16, const void *b_f16, int w, int h,
                 float *accum_dev, void *stream);

/* src[j]: the fp16 NCHW frame at window position j (0..t-1, oldest first;
 * missing frames already replaced by the nearest present one). cut[j]: the
 * aji_rgb_diff accumulator between positions j and j+1, or NULL when
 * unknown (no cut). */
typedef struct aji_gather_args {
    const void *src[AJI_TEMPORAL_MAX];
    const float *cut[AJI_TEMPORAL_MAX];
} aji_gather_args;

/* Build the [1, 3t, ph, pw] model input from a t-frame window: positions
 * across a scene cut (mean diff > thresh; thresh <= 0 disables) replicate
 * the nearest frame on the center's side, and the w x h frames are padded to
 * pw x ph by edge replication. */
int aji_temporal_gather(const aji_gather_args *args, int t, float thresh,
                        int w, int h, int pw, int ph, void *dst_f16,
                        void *stream);

/* For models that keep per-frame work (native TemporalFix): ent[j] is the
 * cache slot of window position j's own frame, cut[] as for the gather;
 * writes sel[z] (device, t ints) = the slot position z reads under the
 * gather's scene-cut rule. */
typedef struct aji_select_args {
    int ent[AJI_TEMPORAL_MAX];
    const float *cut[AJI_TEMPORAL_MAX];
} aji_select_args;
int aji_temporal_select(const aji_select_args *args, int t, float thresh,
                        int w, int h, int *sel_dev, void *stream);

#ifdef __cplusplus
}
#endif

#endif

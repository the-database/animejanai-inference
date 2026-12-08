/*
 * native/conv.h — hand-written tensor-core convolutions for small super-resolution convnets
 * (SPAN, SPANF3, SRVGG Compact and similar), the building blocks of the native executor.
 *
 * One kernel family: a 3x3 convolution (stride 1, pad 1) at the input resolution, on fp16 NHWC
 * activations, computed with mma.sync m16n8k16 and fp16 accumulation. Everything a model does
 * around the conv is folded into it:
 *   - input:  NHWC, or the model's NCHW RGB input (optionally pixel-unshuffled by 2), or the
 *     concat of an NHWC map at half the conv's resolution, upsampled 2x bilinearly as it is
 *     loaded, and the model's NCHW RGB input (SPANF3's full-resolution tail);
 *   - epilogue: bias, then an activation (ReLU, PReLU, SiLU; LeakyReLU is a PReLU with a
 *     constant slope), or a SPAN-style gate with the block residual
 *     ((x + o) * tanh(W o + b), (x + o) * (sigmoid(o) - 0.5), or x + o);
 *   - output: NHWC, or depth-to-space by 2 or 4 into NCHW RGB, optionally adding the
 *     nearest-upsampled model input (SRVGG's global skip).
 * plus a 1x1 convolution over the virtual concatenation of up to four NHWC tensors (SPAN's
 * conv_cat), so the concat is never materialised, and SPANF3's full-resolution tail (the UpConcat
 * conv with ReLU and the depth-to-space 2 conv after it) as one kernel, whose intermediate map
 * stays in shared memory.
 *
 * Weights are packed once, on the host, into mma B-fragment order (pack.cpp), so each lane
 * fetches a fragment pair with one 16-byte load. Each op has a few tile-shape variants;
 * tile_variant chooses one from the op's shape and the GPU generation (no timing at load).
 *
 * Requires compute capability 8.0 or newer (device_supported). Internal to the CUDA backends:
 * no ABI of its own.
 */
#ifndef AJI_NATIVE_CONV_H
#define AJI_NATIVE_CONV_H

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "native/ops.h"
#include "native/pack.h"

namespace ajinative {

// Fragment-packed weights in device memory (owned; release() frees).
struct Weights {
    void *frag = nullptr;   // uint4[taps][cin_pad/16][cout_pad/16][32] (pack.h; 24-channel shapes: pack_fragments8)
    void *bias = nullptr;   // half2[cout_pad/2]
    void *slope = nullptr;  // half2[cout_pad/2], PReLU only
    int taps = 0, cin = 0, cin_pad = 0, cout = 0, cout_pad = 0;
};

// Pack (pack.h: w is [taps][cin][cout] fp16 bit patterns, ONNX OIHW transposed to HWIO) and upload. bias has cout floats; slope (PReLU) has cout floats or is null.
cudaError_t upload(Weights &out, const uint16_t *w, const float *bias, const float *slope,
                   int taps, int cin, int cin_pad, int cout, int cout_pad);
void release(Weights &w);

// One fused 3x3 convolution. Channel counts are the logical ones: an NCHW3 input has cin 3,
// an unshuffled one 12; a DepthToSpace1 / 2 / 3 / 4 output has cout 3 / 12 / 27 / 48.
struct Conv3x3 {
    Input in = Input::NHWC;
    Act act = Act::None;
    Gate gate = Gate::None;      // gates take no activation
    Output out = Output::NHWC;
    int cin = 0, cout = 0;
    const Weights *w = nullptr;
    const Weights *att = nullptr;  // Gate::Tanh1x1: the 1x1 attention conv (taps 1)
    // NCHW inputs: the model input normalized as it is loaded, (x - in_mean[c]) * in_scale[c]
    bool in_norm = false;
    float in_mean[3] = {0.f, 0.f, 0.f}, in_scale[3] = {1.f, 1.f, 1.f};
    bool out_clamp = false;  // depth-to-space outputs: clamp to [0, 1]
    // Input::UpConcat: the upsampled map's channels (the first up_c inputs, then RGB: cin = up_c + 3)
    // and the channels per pixel of its NHWC buffer (src_c >= up_c: a widened map)
    int up_c = 0, src_c = 0;
    bool reverse_tile_rows = false;
    bool read_only_residual = false;  // 64-channel HD gates with distinct residual and destination
};

// H, W: the conv's resolution (an unshuffled input is 2H x 2W). src: NHWC [H][W][cin] or NCHW
// [3][H][W] ([3][2H][2W] unshuffled; UpConcat: the NHWC map [H/2][W/2][src_c], H and W even).
// resid: Gate inputs take the block input x as NHWC [H][W][cout]; DepthToSpace outputs take the
// NCHW model input [3][H][W] to add, or null. image: UpConcat's NCHW RGB input [3][H][W].
// dst: NHWC [H][W][cout] or NCHW [3][R*H][R*W].
struct Tensors {
    const void *src = nullptr;
    const void *resid = nullptr;
    void *dst = nullptr;
    const void *image = nullptr;
};

// 1x1 convolution over the channel concatenation of nsrc NHWC tensors of c channels each
// (weights cin = nsrc * c), bias only, NHWC output with c channels.
struct ConcatConv1x1 {
    int c = 0, nsrc = 0;
    const Weights *w = nullptr;
};

bool device_supported(int device, std::string *why = nullptr);

// Whether this build has kernels for op; why explains a refusal.
bool supported(const Conv3x3 &op, std::string *why = nullptr);
bool supported(const ConcatConv1x1 &op, std::string *why = nullptr);
int variant_count(const Conv3x3 &op);
int variant_count(const ConcatConv1x1 &op);
const char *variant_name(const Conv3x3 &op, int variant);

cudaError_t launch(const Conv3x3 &op, const Tensors &t, int H, int W, int variant, cudaStream_t s);
cudaError_t launch(const ConcatConv1x1 &op, const void *const *srcs, void *dst, int npx, int variant, cudaStream_t s);
// SPANF3's full-resolution tail as one kernel: a (UpConcat 24 + 3 -> 24, ReLU, NHWC) and then b
// (NHWC 24 -> 12, depth-to-space 2), at H x W (even), b's output written to t.dst; t.src and
// t.image as for a alone. The same results as launching a and b, without a's output.
bool upcat_tail_supported(const Conv3x3 &a, const Conv3x3 &b, std::string *why = nullptr);
cudaError_t launch_upcat_tail(const Conv3x3 &a, const Conv3x3 &b, const Tensors &t, int H, int W, cudaStream_t s);
cudaError_t span_gate_project(const Conv3x3 &op, const Tensors &io, const ConcatConv1x1 &project,
                                const void *const *maps, const void *fp8_weights, int height, int width,
                                cudaStream_t stream);

// The tile variant to run op with, from its shape (AJI_NATIVE_CONV_VARIANT=n overrides).
int tile_variant(const Conv3x3 &op);

// Time every variant of op on stream s (writes t.dst) and return the fastest, or -1 on error. For
// benchmarks and tests: timed alone, an op's fastest tile is not always the fastest in a network.
// Not inside stream capture.
int pick_variant(const Conv3x3 &op, const Tensors &t, int H, int W, cudaStream_t s, float *best_ms = nullptr);

}  // namespace ajinative

#endif

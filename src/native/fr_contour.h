/*
 * native/fr_contour.h — FlashRelay's native-lattice contour head (upstream e5c2fa6, schema 12) and its smoothed
 * query (native/flashrelay.cpp). The head runs on the LR grid of the unpadded input (w x h); its two 3x3 convs
 * replicate the border, so their maps carry a one-pixel border of their own: E = (w + 2) x (h + 2).
 */
#ifndef AJI_NATIVE_FR_CONTOUR_H
#define AJI_NATIVE_FR_CONTOUR_H

#include <cuda_runtime.h>

namespace ajinative {

// The sampling basis: 16 sites (the 3x3 ring at 1, then at 3, row-major) x 16 modes. The outer sites' first 8 are zero.
struct ContourBasis {
    float b[16][16];
};
// nat [E][64] fp16: [0, 32) = depth-to-space(ctx) (ctx [hc*wc][128], wc = Wp / 2), [32, 48) = xf's [16, 32) (xf [Hp*Wp][32]),
// [48, 64) the signed local cues of the input (8 of luma, 4 of R - G, 4 of B - G).
cudaError_t fr_contour_weave(const void *ctx, const void *xf, int Wp, const void *in, bool in_f32, int w, int h, const ContourBasis &cb, void *nat,
                             cudaStream_t s);
// nat in place from mix [E][96] = [p 32 | t 32 | a 16 | b 16]: [0, 32) += act(p) (1 + tanh t), [48, 64) = act(a) (1 + tanh b),
// act = 0.75 gelu + 0.25 x. The border takes the nearest inner pixel's mix.
cudaError_t fr_contour_codes(void *nat, const void *mix, int w, int h, cudaStream_t s);
// out (NCHW RGB, 2w x 2h) = bicubic 2x of the input + the colour transport of the commands q [E][sq] fp16 (136 used).
cudaError_t fr_contour_out(const void *q, int sq, const void *in, bool in_f32, int w, int h, const ContourBasis &cb, void *out, bool out_f32,
                           cudaStream_t s);
// The transport's luma alone, with a free colour residual of no luma (traiNNer-redux's chroma_path "only"): q [E][sq] holds the commands
// 0..67 and, at 68, 70; cc [Hp*Wp][16] fp16: R - G at the 4 phases, then B - G (Wp: its width).
cudaError_t fr_contour_out_y(const void *q, int sq, const void *cc, int Wp, const void *in, bool in_f32, int w, int h, const ContourBasis &cb, void *out,
                             bool out_f32, cudaStream_t s);
// One head's stored q (24 columns at q of [h*w][sq] fp16) blended with its mean over the token's 32 x 32 window (mirrored
// past the bottom and right): q += lam (mean - q), lam = sigmoid(LN(x) . g + b). a [128] = the LayerNorm's gain times g
// (device), asum its sum, b0 = b + (the LayerNorm's bias) . g; x [h*w][sx] fp16, 128 channels.
cudaError_t fr_smooth_q(void *q, int sq, const void *x, int sx, const float *a, float asum, float b0, float eps, int w, int h, cudaStream_t s, int C = 128);

}  // namespace ajinative

#endif

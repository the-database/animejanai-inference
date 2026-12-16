// native/rvsr_kernels.h — the recurrent wrapper's own kernels (internal; see rvsr.h).
//
// The trunk runs at H/2 x W/2 (the 2x models' pixel-unshuffle). The trunk concat buffer B is NHWC
// fp16 with stride 144: [0, 96) the features, [96, 128) the hidden state (warped, then reset),
// [128, 131) the occlusion residual, the rest zero. The flow F1 is fp32 [h][w][2] at the trunk size,
// in trunk pixels; the full-resolution flow is 2 * up(F1) (Resize linear, half_pixel).
#ifndef AJI_NATIVE_RVSR_KERNELS_H
#define AJI_NATIVE_RVSR_KERNELS_H

#include <cuda_runtime.h>

namespace ajinative {

// Per trunk pixel: |x_t - warp(x_anchor, 2 up(F1))| per channel (x_t, x_anchor: 3 fp16 planes of an
// H x W frame), averaged over the pixel's 2x2 block at trunk stride 2, into B[t][off .. off + 2] (stride bs).
cudaError_t rv_frame_occ(const float *F1, const void *xt, const void *xa, int H, int W, void *B, int bs, int off, cudaStream_t s,
                         int stride = 2);
// B[t][off + c] = warp(h, flow)[c] (h: NHWC fp16 stride hs, C channels, C % 8 == 0) at hh x ww, zero
// outside the valid vh x vw corner; the flow is F1 at trunk stride 2, 2 up(F1) at stride 1.
cudaError_t rv_warp_h(const float *F1, const void *h, int hs, int C, int hh, int ww, int vh, int vw, void *B, int bs, int off,
                      cudaStream_t s, int stride = 2);
// B[t][off + c] *= sigmoid(R[t][c]) (R stride rs), C channels, M tokens.
cudaError_t rv_reset(const void *R, int rs, void *B, int bs, int off, int C, int M, cudaStream_t s);
// h_next[t][c] = ((1 - z) hr + z tanh(g)) * valid, z = sigmoid(GZ[t][C + c]), g = GZ[t][c], hr = B[t][off + c];
// h_next stride C, at hh x ww, valid the vh x vw corner.
cudaError_t rv_gru(const void *GZ, const void *B, int bs, int off, void *hn, int C, int hh, int ww, int vh, int vw, cudaStream_t s);

}  // namespace ajinative

#endif

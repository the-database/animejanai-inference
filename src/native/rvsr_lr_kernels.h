// native/rvsr_lr_kernels.h — kernels of the RVSR video model (internal; see rvsr_lr.cpp).
//
// Frames are 3 fp16 planes at the padded size W x H (multiples of 32); the trunk is W/2 x H/2. Feature maps
// are NHWC fp16. Flows are fp32 [h][w][2] (x, then y, in pixels); the frame flow is 2 up(F1) (Resize linear,
// half_pixel), F1 at the trunk size. Warps sample bilinearly at (x + fx, y + fy) with each corner index clamped
// (traiNNer's warp_frame). A reset flag (int, device) zeroes the memory and makes the frame its own anchor.
#ifndef AJI_NATIVE_RVSR_LR_KERNELS_H
#define AJI_NATIVE_RVSR_LR_KERNELS_H

#include <cuda_runtime.h>

namespace ajinative {

constexpr int kRlMaxCuts = 40;
struct RlCuts {
    const float *d[kRlMaxCuts];  // scene metrics of the frames since the anchor
    int n;
    int host_reset;              // the host found no anchor (stream start, a seek, a gap)
    float thr;                   // the scene threshold (<= 0: no scene cuts)
};
// *flag = host_reset || any d[i] > thr.
cudaError_t rl_flag(const RlCuts &c, int *flag, cudaStream_t s);

// The ring frame (3 fp16 planes, w x h) padded to W x H as traiNNer's pad_frame: reflect, or replicate when a
// pad reaches the frame's size.
cudaError_t rl_pad(const void *src, int w, int h, void *dst, int W, int H, cudaStream_t s);

// dst[t][0, C) (stride ds) = (flag && *flag ? b : a)[t][0, C) (stride ss), M pixels (a flow concat's slice).
cudaError_t rl_cat_sel(const void *a, const void *b, const int *flag, int C, int ss, void *dst, int ds, int M, cudaStream_t s);
// tf_up_warp with the source chosen as rl_cat_sel's.
cudaError_t rl_up_warp_sel(const float *F, int h, int w, const void *fa, const void *fb, const int *flag, int fs, int C, void *dst,
                           int ds, int uoff, float *U, cudaStream_t s);
// The frame flow u = 2 up(F1) into FF (float2 per pixel) and Q[p][qo..qo+1] (fp16), the photometric error
// |xt - warp(sel(xa, xb), u)| into Q[p][qo+2..qo+4], zeros to qo+16 (Q stride qs).
cudaError_t rl_occ(const float *F1, const void *xt, const void *xa, const void *xb, const int *flag, int H, int W, float *FF,
                   void *Q, int qs, int qo, cudaStream_t s);
// Q[p][qo + c] = keep * warp(h, FF[p])[c], C channels (h stride C), keep = !*flag.
cudaError_t rl_hwarp(const float *FF, const void *h, int C, const int *flag, int H, int W, void *Q, int qs, int qo, cudaStream_t s);
// Q[p][qo + c] = Q[p][qi + c] * valid(p) (the flow alignment's h_al), valid: y < vh, x < vw.
cudaError_t rl_mask_copy(void *Q, int qs, int qi, int qo, int C, int H, int W, int vh, int vw, cudaStream_t s);

// traiNNer RVSR's flow-guided modulated deformable conv (torchvision deform_conv2d, 3x3, pad 1, 64 channels in
// and out, 8 offset groups) with the offset net's outputs tap-major, OFF[p][24 k + (0 dy, 8 dx, 16 mask) + g]:
// offsets maxres tanh(dy, dx) + (fy, fx), mask sigmoid; zero padding; out = (conv + bias) * valid into Q[p][qo..qo+63]. wt: [9][64 in][64 out] fp16 bits, bias fp32.
// h is read times keep = !*flag.
cudaError_t rl_dcn(const void *h, const int *flag, const float *FF, const void *OFF, int os, const void *wt, const float *bias, float maxres,
                   int H, int W, int vh, int vw, void *Q, int qs, int qo, cudaStream_t s);

// r = sigmoid(R[p][c]); hr = r * Q[p][qa + c]; G[p][go + c] = hr; FIN[trunk(p)][fo + 4c + 2(y&1) + (x&1)] = hr. C = 64.
cudaError_t rl_reset_apply(const void *R, const void *Q, int qs, int qa, void *G, int gs, int go, void *FIN, int fs, int fo, int H, int W,
                           cudaStream_t s);
// G[p][c] = deep[trunk(p)][4c + 2(y&1) + (x&1)] for c < Cd (pixel_shuffle 2; deep stride ds), zeros to go.
cudaError_t rl_shuffle_deep(const void *deep, int ds, int Cd, void *G, int gs, int go, int H, int W, cudaStream_t s);
// hn = ((1 - z) hr + z tanh(cand)) * valid, cand = GZ[p][c], z = sigmoid(GZ[p][C + c]), hr = G[p][go + c]. The memory
// (hn here, h in rl_hwarp and rl_dcn) is group-planar: channel c of pixel p at ((c / 8) H W + p) 8 + c % 8.
cudaError_t rl_gru(const void *GZ, const void *G, int gs, int go, void *hn, int C, int H, int W, int vh, int vw, cudaStream_t s);

// The look-ahead's cell input at the trunk (h x w, 32 channels): LC[t] = [e 32 | occ 3, zeros to 48 | b_al 32] and
// LG[t][0, 32) = e, b_al = warp(state, BF) * valid * keep (zeros without a state; occ zeros without BO),
// keep = !(cut && thr > 0 && *cut > thr).
cudaError_t rl_look_in(const void *E, const void *BO, const void *state, const float *BF, const float *cut, float thr, int h, int w,
                       int vh, int vw, void *LC, void *LG, cudaStream_t s);
// LG[t][32 + c] = sigmoid(R[t][c]) * LC[t][48 + c]
cudaError_t rl_look_reset(const void *R, const void *LC, void *LG, int M, cudaStream_t s);
// st[t][c] = (1 - z) bh + z tanh(cand), cand = GZ[t][c], z = sigmoid(GZ[t][32 + c]), bh = LG[t][32 + c]
cudaError_t rl_look_cell(const void *GZ, const void *LG, void *st, int M, cudaStream_t s);
// FIN[t][c] = sigmoid(R[t][c]) * LC[t][48 + c], c < 32 (FIN stride fs)
cudaError_t rl_look_out(const void *R, const void *LC, void *FIN, int fs, int M, cudaStream_t s);

}  // namespace ajinative

#endif

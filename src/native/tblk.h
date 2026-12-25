// native/tblk.h — fused transformer-block GEMMs on an fp16 token stream (reusable: any window /
// routed-attention block whose stream is 128 or 192 channels wide).
//
// out = act(LN(z) W2 + b2), z the stream x, or with the pre-GEMM z = x + A1 W1 + b1 (stored over x):
// the attention's projection, the residual and the FFN's first layer in one kernel. Each warp keeps 16
// tokens' rows in registers (the LayerNorm is a quad reduction, the projection's accumulators become
// the second GEMM's A fragments in place), the weights stream through shared memory in 64-column
// chunks. Optionally the output columns [oln_c0, N) are LayerNormed before they are stored (an SGFN's
// gate half), from the fp32 values.
#ifndef AJI_NATIVE_TBLK_H
#define AJI_NATIVE_TBLK_H
#include <cuda_runtime.h>

#include "native/tfm.h"

namespace ajinative {

struct TBlk {
    // pre-GEMM (or null): w1 K = the stream's padded width, N = the same; a1 [M][sa1] fp16
    const void *a1 = nullptr;
    int sa1 = 0;
    const TMat *w1 = nullptr;
    void *x = nullptr;  // the stream, [M][sx] fp16 (padding past C zero); written with w1
    int sx = 0, M = 0;
    void *xo = nullptr;  // with w1: z written here instead of over x (x then only read), [M][sx]
    const float *ln_g = nullptr, *ln_b = nullptr;  // LayerNorm over the first C channels
    float ln_eps = 1e-5f;
    int C = 0;
    const TMat *w2 = nullptr;  // K = the stream's padded width
    void *out = nullptr;
    int so = 0;
    TAct act = TAct::None;
    const float *oln_g = nullptr, *oln_b = nullptr;  // LayerNorm of output columns [oln_c0, w2.N), or null
    float oln_eps = 1e-5f;
    int oln_c0 = 0;
    // fp16 accumulation: the tensor cores' full rate on GeForce, where fp32 sums run at half (FlashRelay's own
    // TensorRT plugins accumulate in fp16)
    bool acc16 = false;
    // without w1 and ln_g: a plain GEMM, out = (x - asub) W2 + b2 (+ add1), asub [M][sx] fp16 or null, add1
    // [M][s1] fp16 or null (may be out)
    const void *asub = nullptr, *add1 = nullptr;
    int s1 = 0;
    // a plain GEMM's A as FlashRelay's unpack-and-shift of a packed (1, 1) stream x (unz_w: the map's width):
    // channel 4 c + 2 sy + sx of token (i, k) is channel 4 c + 2 (1 - sy) + (1 - sx) of token (i + sy - 1,
    // k + sx - 1), zero outside the map; 0: x as it is
    int unz_w = 0;
    // the token rows' blocks in reverse order: a kernel that follows one which ended at the last rows starts on
    // what is still in L2 (FlashRelay's block alternates qkvg forward, attention back, proj forward, FFN back)
    bool rev = false;
    // w2's columns [w2_c0, w2_c0 + w2_n) only (multiples of 64; 0: all), written from out's column 0 (oln_c0 counts
    // from w2_c0)
    int w2_c0 = 0, w2_n = 0;
    // with w1 (the FFN's gate half alone): a1 times sigmoid(LN(x) gw[:, gw_c0 .. + 128) + its bias) first, the
    // LayerNorm g_ln_* over all C channels of x (FlashRelay's attention gate, recomputed instead of stored)
    const TMat *gw = nullptr;
    int gw_c0 = 0;
    const float *g_ln_g = nullptr, *g_ln_b = nullptr;
    float g_ln_eps = 1e-5f;
    // FlashRelay v2. qk_heads > 0: the Q/K norm on the output (qkvg's store, w2_c0 0: per head h [q 24 | k 24 | v 32] at
    // 80 h; each q and k run times sqrt(2) / sqrt(1 + mean(run^2)), head h's q mean taken as stored times qk_qf[h],
    // 1 / its pre-scale squared: the attention scale, times a Q/K gain's 4^tanh(p) where the model has one). rms_in: a
    // plain GEMM's A (no asub) is x / sqrt(1 + mean(x^2)) over its C channels first; tblk_cross: g16 is that of gelu(sso).
    int qk_heads = 0;
    float qk_qf[6] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
    bool rms_in = false;
};
// cudaErrorNotSupported (nothing launched) for shapes without an instantiation. Its weights (w1, w2) must be
// permuted with tblk_permute before tmat_upload; streams and outputs 16-byte aligned, strides multiples of 8.
cudaError_t tblk(const TBlk &b, cudaStream_t s);
// FlashRelay's PhaseCrossing update in one kernel: J = LN(x) W2 + b2 (b: ln_g, ln_b, w2 128 -> 128, x [w * h][128]),
// then sso (fp16 [w * h][128]) = ss + pack11(depth-to-space(J)) and g16 = gelu(sso) (g16 null: none), as tblk then
// fr_cross_add (sso may be ss); with b.rms_in, g16 = R(gelu(sso)) (FlashRelay v2's RMS conditioning, TBlk::rms_in).
// FlashRelay's FFN after tblk wrote g' = LN_g(gelu(fc1_g(LN2(z)))) to g (w2_c0 = w2_n = 128):
// out = z + fc2((dw(g') + dwb) * gelu(fc1_a(LN2(z)))), with the a half in registers (never stored). z and g [M][128]
// fp16 (out may be z); fc1 the block's (tblk layout, N 256: its first 128 columns), fc2 in tblk layout (K = N = 128);
// dw [128][9] then [8][9][16] fp32 (Loader::dw's), C 128; or C 192 (FlashRelayFull; fc1 N 384, fc2 192 -> 192), or C 64
// (FlashRelay tiny; fc1 N 128, fc2 64 -> 64). Any W.
// cudaErrorNotSupported otherwise.
struct TFfn2 {
    const void *z = nullptr, *g = nullptr;
    void *out = nullptr;
    int H = 0, W = 0;
    const float *ln_g = nullptr, *ln_b = nullptr;
    float ln_eps = 1e-5f;
    int C = 0;
    const TMat *fc1 = nullptr, *fc2 = nullptr;
    const float *dw = nullptr, *dwb = nullptr;
    bool rev = false;  // tiles in reverse order (TBlk::rev)
};
cudaError_t tffn2(const TFfn2 &f, cudaStream_t s);
cudaError_t tblk_cross(const TBlk &b, const void *ss, void *sso, void *g16, int w, int h, cudaStream_t s);
// out = (a0 - sub0) W0 + (a1 - sub1) W1 (+ add): W C -> C (128 or 192; "128" below) without bias (tblk_permute'd); a source's first ka
// columns at stride sa (multiples of 8; the rest of its 128 rows of W meet zeros), sub null or at the same stride;
// add (may be out) and out [M][128] fp16.
struct TapSrc {
    const void *a = nullptr, *sub = nullptr;
    int sa = 128, ka = 128;
    const TMat *w = nullptr;
};
cudaError_t tblk_tap2(const TapSrc &x0, const TapSrc &x1, const void *add, void *out, int M, bool acc16, cudaStream_t s);
// A tblk weight before its upload, in place: w [K][N] floats (host), bias N floats or null; K and N multiples
// of 32 (false otherwise). The rows and columns are permuted for tblk's 16-byte fragment I/O.
bool tblk_permute(float *w, float *bias, int K, int N);

}  // namespace ajinative
#endif

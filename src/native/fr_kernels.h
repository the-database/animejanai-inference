/*
 * native/fr_kernels.h — FlashRelay's own small kernels (native/flashrelay.cpp): the dual-origin
 * packing and unpacking between the half-resolution token grids and the LR grid, the regional
 * token dictionary (Flash-ATD), the Haar exit tower's source, the phase head's gate and the output
 * with its bicubic skip. Token maps are NHWC; "LR" maps are Hp x Wp (the input padded to 4), the
 * token grids h x w = Hp / 2 x Wp / 2.
 */
#ifndef AJI_NATIVE_FR_KERNELS_H
#define AJI_NATIVE_FR_KERNELS_H

#include <cuda_runtime.h>

namespace ajinative {

// xf [Hp*Wp][32] fp16: 0..2 x - mean, 16..31 gelu(conv3x3(x - mean)) (zero padded: "full"), the rest zero. x: the NCHW
// input (w x h) reflect-padded to Wp x Hp. w: [16][3][3][3] (OIHW), b [16], m: the mean [3] (host floats, passed by value).
// and from it, in the same pass, the two pixel-unshuffled 19-channel streams, [h*w][80] fp16 (76 used): origin (0, 0)
// and origin (1, 1) (the LR map shifted by one pixel, its last row / column reflected; p11 null: not made). Wp, Hp even.
struct StemW {
    float w[432], b[16], m[3];
};
cudaError_t fr_stem_pack(const void *in, bool in_f32, int w, int h, int Wp, int Hp, const StemW &sw, void *xf, void *p00, void *p11, cudaStream_t s);
// ss ([M][128], fp32 or fp16) += pack11(depth-to-space(j)), and g16 = gelu(ss) (PhaseCrossing's update input).
cudaError_t fr_cross_add(const void *j, int sj, void *ss, bool ss_f32, void *g16, int w, int h, cudaStream_t s);
// dst[Y][X][c] (LR, c < C) = depth-to-space(src) moved by (1, 1), the top row and left column from base[Y][X][c];
// avg: 0.5 (base + that). src [h*w][ss] fp16 (4C channels), base and dst fp16; base_packed: base is depth-to-space of
// a [h*w][sb] map (4C channels) like src, read in place.
cudaError_t fr_unpack_fill(const void *src, int ss, int C, const void *base, int sb, bool base_packed, void *dst, int sd, bool avg, int w, int h,
                           cudaStream_t s);
// The exit tower's source ([h*w][C], C 128 or (fp16 only) 64; g and src fp32, or both fp16): sqrt(7/8) LN(g) + sqrt(1/8) perm(LN(haar(k))), k the LR map
// [t_act 0..15 | p_bar 0..7 | full 0..7] (full: xf channels 16..23), LNs without affine (eps 1e-5).
cudaError_t fr_src(const void *g, const void *tact, int st, const void *pb, int sp, const void *xf, int sx, const int *perm, const float *sgn, void *src,
                   bool f32, int w, int h, cudaStream_t s, int C = 128);
// d16 = a - b ([M][C], both fp32 or both fp16; fp16 out).
cudaError_t fr_sub(const void *a, const void *b, bool f32, void *d16, int M, int C, cudaStream_t s);
// fr_gate with C = 48 and bln = LN(bin) (gamma lg, beta lb; bin [Wp*Hp][sbn], channels 0..47) made in the kernel.
cudaError_t fr_gate_ln(const void *ab, int sab, const void *bin, int sbn, const float *lg, const float *lb, float eps, const float *dw, const float *dwb,
                       void *v, int sv, int Wp, int Hp, cudaStream_t s);
// v = gelu(ab[..][c]) * sigmoid(dw3x3(bln)[c] + dwb[c]) for c < C (LR maps; dw [C][9]).
cudaError_t fr_gate(const void *ab, int sab, const void *bln, int sb, const float *dw, const float *dwb, void *v, int sv, int Wp, int Hp, int C,
                    cudaStream_t s);
// Regional Flash-ATD on the fp16 stream x [h*w][sx] in place: 64 atoms pooled per 32 x 32 tile (reflected past
// the edge) over each 3 x 3 tile neighbourhood, read back per token. dkhat, dv [64][128], gate [128] (device);
// num / atoms [tiles][64][128], den [tiles][64], cs [h*w][64] scratch (fp32).
cudaError_t fr_atd(void *x, int sx, int w, int h, const float *dkhat, const float *dv, float spool, float sread, const float *gate, float *num,
                   float *den, float *atoms, float *cs, cudaStream_t s, int C = 128);
// out (NCHW RGB, 2w x 2h) = depth-to-space(to) + bicubic 2x of the input (w x h, NCHW). to: LR [Hp*Wp][st]
// fp16, channel c * 4 + dy * 2 + dx.
cudaError_t fr_out(const void *to, int st, int Wp, const void *in, bool in_f32, int w, int h, void *out, bool out_f32, cudaStream_t s);

// out = conv3x3(in) + bias (+ r1): kin (128 or 80) -> 128 channels, zero padding, fp16 sums (acc32: fp32, bias and r1 added in fp32); wfrag from
// fr_conv128_pack (device), bias gconv's half2[64]. NHWC fp16, strides multiples of 8.
// rs (kin 128, not with gelu_in): the input times rs[pixel] ([h*w] floats, fr_rms's), FlashRelay v2's RMS conditioning.
// rep: the border replicated instead of zero padding.
cudaError_t fr_conv128(const void *wfrag, const void *bias, const void *in, int sin, void *out, int so, const void *r1, int s1, int w, int h, bool acc32,
                       cudaStream_t s, bool gelu_in = false, int kin = 128, const float *rs = nullptr, bool rep = false);
// out = x sigmoid(x G + g), x = conv3x3(in) + bias (32 -> 128 channels, zero padding, fp16 sums): wfrag in fr_conv128's layout, gfrag
// pack_fragments' of G [128][128], biases half2[64]. shuf: out is the pixel shuffle by 2 of that, [2h * 2w][32], else [h * w][128].
cudaError_t fr_convgate128(const void *wfrag, const void *bias, const void *gfrag, const void *gbias, const void *in, int sin, void *out, int so, int w, int h,
                           bool shuf, cudaStream_t s);
// Half of a 192 -> 192 conv3x3 with the RMS conditioning (FlashRelayFull): 96 output channels, wfrag [k16 (12)][tap][n16 pair (6)][lane],
// otherwise as fr_conv128 with rs.
cudaError_t fr_conv96(const void *wfrag, const void *bias, const void *in, int sin, void *out, int so, const void *r1, int s1, int w, int h, bool acc32,
                      const float *rs, cudaStream_t s);
// FlashRelayFull's half-size path (128 channels at w x h, the body at 2w x 2h): ss += pixel-unshuffle(j[..][0 .. 31]) and
// g16 = R(gelu(ss)); and up [2h * 2w][32] = pixel-shuffle(ss).
cudaError_t fr_side_in(const void *j, int sj, void *ss, void *g16, int w, int h, cudaStream_t s);
cudaError_t fr_side_up(const void *ss, void *up, int w, int h, cudaStream_t s);
// out (NCHW RGB, S w x S h) = to (fp16 NHWC, 16 channels, Wo pixels a row) + the input's bicubic upscale by S.
cudaError_t fr_out_scaled(const void *to, int Wo, int S, const void *in, bool in_f32, int w, int h, void *out, bool out_f32, cudaStream_t s);
// FlashRelay v2's RMS conditioning R(x) = x / sqrt(1 + mean(x^2)) (fp32 of the fp16 values) of x [M][sx] fp16, C (64, 128 or 192)
// channels: r[pixel] = 1 / sqrt(1 + mean(x^2)) (or null), out [M][so] = R(x) fp16 (or null).
cudaError_t fr_rms(const void *x, int sx, int C, int M, float *r, void *out, int so, cudaStream_t s);

// The tail's LR inputs (strides multiples of 8). TM [Hp*Wp][48]: [0, 32) = d2s(o), or with r16 d2s(r16) one pixel up and
// left (d2s(o) in the first row and column); [32, 48) = xf's channels [16, 32) (xf [Hp*Wp][32]). o, r16: [h*w][ss].
cudaError_t fr_tail_tm(const void *o, const void *r16, int ss, const void *xf, void *dst, int w, int h, cudaStream_t s);
// PHIN [Hp*Wp][64]: [0, 32) = tact + d2s(dv) / 8, [32, 48) = xf's [16, 32), [48, 64) = pb ([Hp*Wp][16]).
cudaError_t fr_tail_phin(const void *tact, int st, const void *dv, int sdv, const void *xf, const void *pb, void *dst, int w, int h, cudaStream_t s);

}  // namespace ajinative

#endif

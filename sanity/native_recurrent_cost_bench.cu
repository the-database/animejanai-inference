// sanity/native_recurrent_cost_bench.cu — what RecurrentWrapper would cost around any native SISR
// backbone (built on request). The step is assembled as native/rvsr runs it, with random weights: the
// backbone's own SISR run (ImgNet, the whole frame) for conv_first + body + upsampler, plus the
// wrapper's work at the backbone's trunk size (W/S x H/S) and width C: the frame encoder and
// coarse-to-fine flow, the occlusion residual, the hidden-state warp, the reset gate, fuse_in and the
// ConvGRU (hidden 32). conv_first's output and the deep features are the SISR run's own cost here.
// Serial, and with the next frame's encoder + flow on a second stream beside the backbone.
//
// usage: aji_native_recurrent_cost_bench <sisr.onnx> <W> <H> <S: trunk stride 1|2> <C: trunk channels>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "native/imgnet.h"
#include "native/netres.h"
#include "native/onnx_graph.h"
#include "native/rvsr_kernels.h"
#include "native/tfdat_kernels.h"

using namespace ajinative;
using onnxread::pad16;

namespace {

__device__ __forceinline__ void src2(int o, int n, int *i0, int *i1, float *f)
{
    float x = (o + 0.5f) * 0.5f - 0.5f;
    x = fminf(fmaxf(x, 0.f), (float)(n - 1));
    const int a = (int)x;
    *i0 = a;
    *i1 = min(a + 1, n - 1);
    *f = x - a;
}
__device__ __forceinline__ float2 upflow(const float2 *f, int h, int w, int y, int x)
{
    int y0, y1, x0, x1;
    float fy, fx;
    src2(y, h, &y0, &y1, &fy);
    src2(x, w, &x0, &x1, &fx);
    const float2 a = f[y0 * w + x0], b = f[y0 * w + x1], c = f[y1 * w + x0], d = f[y1 * w + x1];
    return make_float2(2.f * ((a.x * (1 - fx) + b.x * fx) * (1 - fy) + (c.x * (1 - fx) + d.x * fx) * fy),
                       2.f * ((a.y * (1 - fx) + b.y * fx) * (1 - fy) + (c.y * (1 - fx) + d.y * fx) * fy));
}
__device__ __forceinline__ float bilerp(const half *p, int y, int x, float2 u, int H, int W)
{
    const float fx0 = floorf(u.x), fy0 = floorf(u.y), ax = u.x - fx0, ay = u.y - fy0;
    const int xa = x + (int)fx0, ya = y + (int)fy0;
    const int x0 = min(max(xa, 0), W - 1), x1 = min(max(xa + 1, 0), W - 1), y0 = min(max(ya, 0), H - 1), y1 = min(max(ya + 1, 0), H - 1);
    return (1 - ax) * (1 - ay) * __half2float(p[y0 * W + x0]) + ax * (1 - ay) * __half2float(p[y0 * W + x1]) +
           (1 - ax) * ay * __half2float(p[y1 * W + x0]) + ax * ay * __half2float(p[y1 * W + x1]);
}

// trunk stride 1: the occlusion residual per full-resolution pixel
__global__ void k_occ1(const float2 *F1, const half *xt, const half *xa, int H, int W, half *B, int bs, int off)
{
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= H * W) return;
    const int y = q / W, x = q % W;
    const float2 u = upflow(F1, H / 2, W / 2, y, x);
    for (int c = 0; c < 3; c++)
        B[(size_t)q * bs + off + c] = __float2half(fabsf(__half2float(xt[(size_t)c * H * W + q]) - bilerp(xa + (size_t)c * H * W, y, x, u, H, W)));
}
// trunk stride 1: the hidden state (C channels) warped by the full-resolution flow
__global__ void k_warph1(const float2 *F1, const half *hp, int C, int H, int W, half *B, int bs, int off)
{
    const int G = C / 8, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * W * G) return;
    const int g = i % G, p = i / G, y = p / W, x = p % W;
    const float2 u = upflow(F1, H / 2, W / 2, y, x);
    const float fx0 = floorf(u.x), fy0 = floorf(u.y), ax = u.x - fx0, ay = u.y - fy0;
    const int xa = x + (int)fx0, ya = y + (int)fy0;
    const int x0 = min(max(xa, 0), W - 1), x1 = min(max(xa + 1, 0), W - 1), y0 = min(max(ya, 0), H - 1), y1 = min(max(ya + 1, 0), H - 1);
    const int idx[4] = {y0 * W + x0, y0 * W + x1, y1 * W + x0, y1 * W + x1};
    const float wt[4] = {(1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay};
    float a[8] = {};
    for (int k = 0; k < 4; k++) {
        const uint4 v = *reinterpret_cast<const uint4 *>(hp + (size_t)idx[k] * C + g * 8);
        const half *hv = reinterpret_cast<const half *>(&v);
        for (int j = 0; j < 8; j++) a[j] += wt[k] * __half2float(hv[j]);
    }
    for (int j = 0; j < 8; j++) B[(size_t)p * bs + off + g * 8 + j] = __float2half(a[j]);
}

bool load(const char *path, OnnxGraph *g)
{
    std::ifstream f(path, std::ios::binary);
    std::vector<char> d((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::string err;
    if (d.empty() || !parse_onnx(d.data(), d.size(), g, &err)) {
        fprintf(stderr, "%s: %s\n", path, err.c_str());
        return false;
    }
    return true;
}

template <class F>
float time_ms(cudaStream_t s, int iters, F &&fn)
{
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < 20; i++) fn(i);
    cudaEventRecord(a, s);
    for (int i = 0; i < iters; i++) fn(i);
    cudaEventRecord(b, s);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    return ms / iters;
}

std::vector<uint16_t> rnd_taps(int cin, int cout)
{
    std::vector<uint16_t> w((size_t)9 * cin * cout);
    for (auto &v : w) {
        const __half h = __float2half(((float)rand() / RAND_MAX - 0.5f) * 0.02f);
        v = *reinterpret_cast<const uint16_t *>(&h);
    }
    return w;
}
std::vector<float> rnd(size_t n)
{
    std::vector<float> v(n);
    for (auto &x : v) x = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;
    return v;
}

}  // namespace

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); return 1; } } while (0)

int main(int argc, char **argv)
{
    if (argc < 6) {
        fprintf(stderr, "usage: %s <sisr.onnx> <W> <H> <trunk stride 1|2> <trunk channels>\n", argv[0]);
        return 2;
    }
    const int W = atoi(argv[2]), H = atoi(argv[3]), S = atoi(argv[4]), C = atoi(argv[5]), CH = 32;
    const int BS = pad16(C + CH + 3), KF = C + CH;
    if (W % 32 || H % 32 || (S != 1 && S != 2) || C % 16) return fprintf(stderr, "W, H multiples of 32; S 1 or 2; C a multiple of 16\n"), 2;
    OnnxGraph g;
    if (!load(argv[1], &g)) return 1;
    cudaStream_t s, side;
    CK(cudaStreamCreate(&s));
    CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    cudaEvent_t ev_fork, ev_join;
    cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming);
    std::string why;
    auto net = ImgNet::create(g, W, H, s, &why);
    if (!net) return fprintf(stderr, "sisr: %s\n", why.c_str()), 1;
    printf("backbone: %s; trunk %dx%d x %d channels\n", net->describe().c_str(), W / S, H / S, C);

    // the wrapper's weights (random) and buffers
    DevRes r;
    srand(1);
    GOp enc[6], d3[3], d2[3], d1[3];
    const int ecin[6] = {3, 32, 32, 64, 64, 96}, ecout[6] = {32, 32, 64, 64, 96, 96};
    for (int i = 0; i < 6; i++) enc[i].w = r.gup(rnd_taps(ecin[i], ecout[i]), rnd(ecout[i]), ecin[i], pad16(ecin[i]), ecout[i], ecout[i]);
    constexpr int CS1 = 80, CS2 = 144, CS3 = 192;
    struct Dec { int cin, ch, cin_pad; GOp *ops; } decs[3] = {{192, 96, CS3, d3}, {130, 64, CS2, d2}, {66, 32, CS1, d1}};
    for (auto &d : decs) {
        d.ops[0].w = r.gup(rnd_taps(d.cin, d.ch), rnd(d.ch), d.cin, d.cin_pad, d.ch, d.ch);
        d.ops[1].w = r.gup(rnd_taps(d.ch, d.ch), rnd(d.ch), d.ch, d.ch, d.ch, d.ch);
        d.ops[2].w = r.gup(rnd_taps(d.ch, 2), rnd(2), d.ch, d.ch, 2, 16);
    }
    std::vector<float> wb;
    TMat *rgate = r.mat(rnd((size_t)BS * CH), &(wb = rnd(CH)), BS, CH);
    TMat *fuse = r.mat(rnd((size_t)KF * C), &(wb = rnd(C)), KF, C);
    TMat *gru = r.mat(rnd((size_t)KF * 2 * CH), &(wb = rnd(2 * CH)), KF, 2 * CH);
    const int w1 = W / 2, h1 = H / 2, w2 = W / 4, h2 = H / 4, w3 = W / 8, h3 = H / 8, M1 = w1 * h1, M2 = w2 * h2, M3 = w3 * h3;
    const int wt = W / S, ht = H / S, MT = wt * ht;
    const size_t plane = (size_t)W * H;
    auto Bf = [&](size_t n, int ch) { return r.alloc(n * ch * 2); };
    void *X[2], *C1[2], *C2[2], *C3[2], *HS[2];
    for (int k = 0; k < 2; k++) X[k] = Bf(plane, 3), C1[k] = Bf(M1, CS1), C2[k] = Bf(M2, CS2), C3[k] = Bf(M3, CS3), HS[k] = Bf(MT, CH);
    void *E1a = Bf(M1, 32), *E2a = Bf(M2, 64), *E3a = Bf(M3, 96), *D3a = Bf(M3, 96), *D3b = Bf(M3, 96), *D3 = Bf(M3, 16);
    void *D2a = Bf(M2, 64), *D2b = Bf(M2, 64), *D2 = Bf(M2, 16), *D1a = Bf(M1, 32), *D1b = Bf(M1, 32), *D1 = Bf(M1, 16);
    float *F3 = (float *)r.alloc(M3 * 8), *U2 = (float *)r.alloc(M2 * 8), *F2 = (float *)r.alloc(M2 * 8), *U1 = (float *)r.alloc(M1 * 8),
          *F1 = (float *)r.alloc(M1 * 8);
    void *B = Bf(MT, BS), *R = Bf(MT, CH), *X0 = Bf(MT, C), *GZ = Bf(MT, 2 * CH), *OUT = Bf(plane * 4, 3);
    if (r.failed) return fprintf(stderr, "out of memory\n"), 1;
    float *wsp[2] = {nullptr, nullptr};
    size_t ws_floats = 0;
    auto off = [](void *p, int halfs) { return (void *)((uint16_t *)p + halfs); };
    auto act = [](GConvArgs a) { a.act = GAct::LRelu; a.slope = 0.2f; return a; };
    auto s2 = [](GConvArgs a) { a.stride = 2; return a; };

    // the next frame's encoder + flow (stream st, workspace ws); collect: gather the gconvs instead
    auto front = [&](int k, cudaStream_t st, float *ws, std::vector<std::pair<GOp *, GConvArgs>> *col) -> cudaError_t {
        const int prev = k ^ 1;
        auto Gc = [&](GOp &op, GConvArgs a) -> cudaError_t {
            a.ws = ws;
            a.ws_floats = ws_floats;
            if (col) return col->push_back({&op, a}), cudaSuccess;
            return glaunch(*op.w, a, op.variant, st);
        };
        auto dec = [&](GOp *ops, const void *cin, int cs, void *a, void *b, void *d, int ch, int hh, int ww) {
            Gc(ops[0], act(ga(cin, cs, hh, ww, a, ch, hh, ww)));
            Gc(ops[1], act(ga(a, ch, hh, ww, b, ch, hh, ww)));
            return Gc(ops[2], ga(b, ch, hh, ww, d, 16, hh, ww));
        };
        GConvArgs a = s2(act(ga(X[k], (int)plane, H, W, E1a, 32, h1, w1)));
        a.nchw = true;
        Gc(enc[0], a);
        Gc(enc[1], act(ga(E1a, 32, h1, w1, off(C1[k], 32), CS1, h1, w1)));
        Gc(enc[2], s2(act(ga(off(C1[k], 32), CS1, h1, w1, E2a, 64, h2, w2))));
        Gc(enc[3], act(ga(E2a, 64, h2, w2, off(C2[k], 64), CS2, h2, w2)));
        Gc(enc[4], s2(act(ga(off(C2[k], 64), CS2, h2, w2, E3a, 96, h3, w3))));
        Gc(enc[5], act(ga(E3a, 96, h3, w3, off(C3[k], 96), CS3, h3, w3)));
        if (!col) cudaMemcpy2DAsync(C3[k], CS3 * 2, off(C3[prev], 96), CS3 * 2, 96 * 2, M3, cudaMemcpyDeviceToDevice, st);
        dec(d3, C3[k], CS3, D3a, D3b, D3, 96, h3, w3);
        if (!col) tf_flow_add(nullptr, D3, 16, F3, M3, st), tf_up_warp(F3, h3, w3, off(C2[prev], 64), CS2, 64, C2[k], CS2, 128, U2, st);
        dec(d2, C2[k], CS2, D2a, D2b, D2, 64, h2, w2);
        if (!col) tf_flow_add(U2, D2, 16, F2, M2, st), tf_up_warp(F2, h2, w2, off(C1[prev], 32), CS1, 32, C1[k], CS1, 64, U1, st);
        dec(d1, C1[k], CS1, D1a, D1b, D1, 32, h1, w1);
        if (!col) tf_flow_add(U1, D1, 16, F1, M1, st);
        return cudaGetLastError();
    };
    std::vector<std::pair<GOp *, GConvArgs>> ops;
    front(0, s, nullptr, &ops);
    ws_floats = gworkspace_max(ops);
    if (ws_floats) wsp[0] = (float *)r.alloc(ws_floats * 4), wsp[1] = (float *)r.alloc(ws_floats * 4);
    ops.clear();
    front(0, s, wsp[0], &ops);
    if (!gprepare(ops, s, &why)) return fprintf(stderr, "%s\n", why.c_str()), 1;

    auto gemm = [&](const TMat &m, const void *a, int sa, void *o, int so, const void *add, int sadd) {
        TGemm gg;
        gg.a = a; gg.sa = sa; gg.M = MT; gg.out = o; gg.so = so;
        if (add) gg.add1 = add, gg.s1 = sadd;
        return tgemm(m, gg, s);
    };
    // one step on frame X[cur]; lookahead: the next frame's front on the side stream
    auto step = [&](int cur, bool look) {
        const int prev = cur ^ 1;
        if (!look) front(cur, s, wsp[0], nullptr);
        if (S == 2) {
            rv_frame_occ(F1, X[cur], X[prev], H, W, B, BS, C + CH, s);
            rv_warp_h(F1, HS[prev], CH, CH, ht, wt, ht, wt, B, BS, C, s);
        } else {
            k_occ1<<<(MT + 255) / 256, 256, 0, s>>>((const float2 *)F1, (const half *)X[cur], (const half *)X[prev], H, W, (half *)B, BS, C + CH);
            k_warph1<<<(MT * CH / 8 + 255) / 256, 256, 0, s>>>((const float2 *)F1, (const half *)HS[prev], CH, H, W, (half *)B, BS, C);
        }
        if (look) {
            cudaEventRecord(ev_fork, s);
            cudaStreamWaitEvent(side, ev_fork, 0);
            front(prev, side, wsp[1], nullptr);
            cudaEventRecord(ev_join, side);
        }
        gemm(*rgate, B, BS, R, CH, nullptr, 0);
        rv_reset(R, CH, B, BS, C, CH, MT, s);
        gemm(*fuse, B, BS, X0, C, B, BS);
        net->run(X[cur], false, OUT, false, W, H, s);  // conv_first + body + upsampler
        gemm(*gru, B, BS, GZ, 2 * CH, nullptr, 0);
        rv_gru(GZ, B, BS, C, HS[cur], CH, ht, wt, ht, wt, s);
        if (look) cudaStreamWaitEvent(s, ev_join, 0);
    };
    std::vector<uint16_t> noise(plane * 3);
    for (auto &v : noise) {
        const __half h = __float2half((float)rand() / RAND_MAX);
        v = *reinterpret_cast<const uint16_t *>(&h);
    }
    for (auto &p : X) CK(cudaMemcpy(p, noise.data(), plane * 6, cudaMemcpyHostToDevice));
    // each variant captured as one graph over two steps (both parities)
    auto graphed = [&](auto &&body) -> float {
        cudaGraph_t gg;
        cudaGraphExec_t ge;
        cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        body();
        if (cudaStreamEndCapture(s, &gg) != cudaSuccess || cudaGraphInstantiate(&ge, gg, 0) != cudaSuccess) return -1.f;
        const float t = time_ms(s, 200, [&](int) { cudaGraphLaunch(ge, s); });
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(gg);
        return t;
    };
    const float t_sisr = graphed([&] { net->run(X[0], false, OUT, false, W, H, s); net->run(X[1], false, OUT, false, W, H, s); }) / 2;
    const float t_ser = graphed([&] { step(0, false); step(1, false); }) / 2;
    const float t_look = graphed([&] { step(0, true); step(1, true); }) / 2;
    CK(cudaGetLastError());
    printf("%dx%d, ms per frame: SISR %.3f | recurrent serial %.3f (%.2fx, +%.3f) | lookahead %.3f (%.2fx, +%.3f)\n", W, H, t_sisr, t_ser,
           t_ser / t_sisr, t_ser - t_sisr, t_look, t_look / t_sisr, t_look - t_sisr);
    return 0;
}

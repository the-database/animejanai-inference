// sanity/native_rvsr_bench.cu — the native recurrent model (native/rvsr) against a reference, and its
// step time against the same backbone's SISR model on the native kernels (built on request).
//
// usage: aji_native_rvsr_bench <recurrent.onnx> <sisr.onnx | -> <W> <H> <VW> <VH> [<frames.f16> <ref.f32> <N>]
//   sisr.onnx "-": the recurrent model's own backbone (its step without the wrapper).
//   W x H: the padded frame (multiples of 32); VW x VH: the picture in it (the SISR model runs at that).
//   frames.f16: N frames fp16 [3][H][W]; ref.f32: the reference outputs fp32 [3][2H][2W] (frame 0 a reset).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "native/imgnet.h"
#include "native/onnx_graph.h"
#include "native/recbackbone.h"
#include "native/rvsr.h"

using namespace ajinative;

static bool load(const char *path, OnnxGraph *g)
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

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); return 1; } } while (0)

template <class F>
static float time_ms(cudaStream_t s, int iters, F &&fn)
{
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < std::min(20, iters); i++) fn(i);
    cudaEventRecord(a, s);
    for (int i = 0; i < iters; i++) fn(i);
    cudaEventRecord(b, s);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    return ms / iters;
}

int main(int argc, char **argv)
{
    if (argc < 7) {
        fprintf(stderr, "usage: %s <recurrent.onnx> <sisr.onnx> <W> <H> <VW> <VH> [<frames.f16> <ref.f32> <N>]\n", argv[0]);
        return 2;
    }
    const int W = atoi(argv[3]), H = atoi(argv[4]), VW = atoi(argv[5]), VH = atoi(argv[6]);
    OnnxGraph gr, gs;
    std::string why;
    if (!load(argv[1], &gr)) return 1;
    if (std::string(argv[2]) == "-") {
        if (!recurrent_backbone_graph(gr, &gs, &why)) {
            fprintf(stderr, "backbone graph: %s\n", why.c_str());
            return 1;
        }
    } else if (!load(argv[2], &gs)) {
        return 1;
    }
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    auto rec = RecNet::create(gr, W, H, VW, VH, s, &why);
    if (!rec) {
        fprintf(stderr, "recurrent: %s\n", why.c_str());
        return 1;
    }
    printf("recurrent: %s, %.1f MB\n", rec->describe().c_str(), rec->device_bytes() / 1048576.0);
    const size_t inN = (size_t)3 * W * H, outN = inN * 4;
    void *din[2], *dout;
    for (auto &p : din) CK(cudaMalloc(&p, inN * 2));
    CK(cudaMalloc(&dout, outN * 2));

    int bad = 0;
    if (argc >= 10) {
        const int N = atoi(argv[9]);
        std::ifstream ff(argv[7], std::ios::binary), fr(argv[8], std::ios::binary);
        std::vector<uint16_t> fin(inN);
        std::vector<std::vector<float>> ref(N, std::vector<float>(outN));
        std::vector<void *> dev(N);
        for (int t = 0; t < N; t++) {
            if (!ff.read((char *)fin.data(), inN * 2) || !fr.read((char *)ref[t].data(), outN * 4)) {
                fprintf(stderr, "short reference files at frame %d\n", t);
                return 1;
            }
            CK(cudaMalloc(&dev[t], inN * 2));
            CK(cudaMemcpy(dev[t], fin.data(), inN * 2, cudaMemcpyHostToDevice));
        }
        std::vector<__half> got(outN);
        for (int look = 0; look < 2; look++) {
            double worst = 1e9;
            for (int t = 0; t < N; t++) {
                CK(rec->step(dev[t], look && t + 1 < N ? dev[t + 1] : nullptr, dout, t == 0, s));
                CK(cudaStreamSynchronize(s));
                CK(cudaMemcpy(got.data(), dout, outN * 2, cudaMemcpyDeviceToHost));
                // over the picture (the padded border is cropped away)
                double se = 0, mx = 0;
                size_t n = 0;
                for (int c = 0; c < 3; c++)
                    for (int y = 0; y < 2 * VH; y++)
                        for (int x = 0; x < 2 * VW; x++) {
                            const size_t i = ((size_t)c * 2 * H + y) * 2 * W + x;
                            const double d = (double)__half2float(got[i]) - ref[t][i];
                            se += d * d;
                            mx = std::fmax(mx, std::fabs(d));
                            n++;
                        }
                const double psnr = 10 * std::log10(1.0 / std::fmax(se / n, 1e-20));
                worst = std::fmin(worst, psnr);
                printf("%s frame %2d: %.2f dB vs reference, max |diff| %.4f\n", look ? "lookahead" : "serial   ", t, psnr, mx);
            }
            if (worst < 40) bad = 1;
            printf("%s worst %.2f dB%s\n", look ? "lookahead" : "serial   ", worst, worst < 40 ? " (FAIL: below 40 dB)" : "");
        }
        for (void *p : dev) cudaFree(p);
    }

    // timing: steady-state steps on two alternating frames (the step graph replays)
    std::vector<uint16_t> noise(inN);
    srand(1);
    for (auto &v : noise) {
        const __half h = __float2half((float)rand() / RAND_MAX);
        v = *reinterpret_cast<const uint16_t *>(&h);
    }
    for (auto &p : din) CK(cudaMemcpy(p, noise.data(), inN * 2, cudaMemcpyHostToDevice));
    CK(rec->step(din[0], nullptr, dout, true, s));
    // ~2 s per timing (heavy backbones run a few hundred ms a frame)
    CK(rec->step(din[1], nullptr, dout, false, s));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, s);
    CK(rec->step(din[0], nullptr, dout, false, s));
    cudaEventRecord(e1, s);
    cudaEventSynchronize(e1);
    float one = 1;
    cudaEventElapsedTime(&one, e0, e1);
    const int iters = std::max(10, std::min(300, (int)(2000 / std::max(one, 0.01f))));
    const float t_step = time_ms(s, iters, [&](int i) { rec->step(din[i & 1], nullptr, dout, false, s); });
    const float t_look = time_ms(s, iters, [&](int i) { rec->step(din[i & 1], din[(i + 1) & 1], dout, false, s); });
    const float t_reset = time_ms(s, std::max(10, iters / 3), [&](int i) { rec->step(din[i & 1], nullptr, dout, true, s); });
    CK(cudaGetLastError());

    // SISR baseline on the same kernels, at the picture size and at the padded size, graph-replayed
    auto sisr_time = [&](int w, int h, float *direct) -> float {
        std::string w2;
        auto net = ImgNet::create(gs, w, h, s, &w2);
        if (!net) {
            fprintf(stderr, "sisr %dx%d: %s\n", w, h, w2.c_str());
            return -1;
        }
        static bool said = false;
        if (!said) printf("sisr: %s\n", net->describe().c_str()), said = true;
        *direct = time_ms(s, iters, [&](int) { net->run(din[0], false, dout, false, w, h, s); });
        cudaGraph_t g;
        cudaGraphExec_t ge;
        cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        net->run(din[0], false, dout, false, w, h, s);
        cudaStreamEndCapture(s, &g);
        cudaGraphInstantiate(&ge, g, 0);
        const float t = time_ms(s, iters, [&](int) { cudaGraphLaunch(ge, s); });
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
        return t;
    };
    // the backbone alone (its three phases back to back, as built for the recurrent step) at the padded size
    float t_bb = -1;
    {
        std::string w2;
        auto bb = RecBackbone::create(gs, W, H, s, &w2);
        if (bb) {
            auto run = [&] { bb->rec_shallow(din[0], s); bb->rec_body(s); bb->rec_tail(dout, s); };
            cudaGraph_t g;
            cudaGraphExec_t ge;
            cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
            run();
            cudaStreamEndCapture(s, &g);
            cudaGraphInstantiate(&ge, g, 0);
            t_bb = time_ms(s, iters, [&](int) { cudaGraphLaunch(ge, s); });
            cudaGraphExecDestroy(ge);
            cudaGraphDestroy(g);
        } else {
            fprintf(stderr, "backbone: %s\n", w2.c_str());
        }
    }
    float d1 = 0, d2 = 0;
    const float t_sisr = sisr_time(VW, VH, &d1), t_sisr_pad = sisr_time(W, H, &d2);
    CK(cudaGetLastError());
    printf("\n%dx%d -> 2x (recurrent padded to %dx%d), ms per frame:\n", VW, VH, W, H);
    printf("  SISR            %7.3f (graph)  %7.3f (direct)\n", t_sisr, d1);
    printf("  SISR padded     %7.3f (graph)  %7.3f (direct)\n", t_sisr_pad, d2);
    printf("  backbone alone  %7.3f (graph, padded, as the recurrent step builds it)\n", t_bb);
    printf("  recurrent step  %7.3f   = %.2fx SISR (serial)\n", t_step, t_step / t_sisr);
    printf("  recurrent step  %7.3f   = %.2fx SISR (lookahead: next frame's encoder + flow beside the backbone)\n", t_look, t_look / t_sisr);
    printf("  recurrent reset %7.3f   (shot start: no flow)\n", t_reset);
    printf("  held frame       0        (output reused, state unchanged)\n");
    return bad;
}

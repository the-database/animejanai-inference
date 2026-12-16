// sanity/native_rvsr_run.cu — the native RVSR (native/rvsr_lr.cpp) over a clip, stepped as aji_trt's temporal
// stage steps it, its outputs against a reference, and its step time (built on request).
//
// usage: aji_native_rvsr_run <rvsr.onnx> <frames.f16> <W> <H> <N> <out.f16|-> [resets] [skips] [ref.f32] [VW VH]
//   frames.f16: N frames fp16 [3][H][W] (W, H multiples of 32); out.f16: the outputs fp16 [N][3][2H][2W];
//   resets, skips: comma-separated frame indices ("-": none): a scene cut before the frame; a held frame (not
//   stepped: the previous output again, as a player reusing it). ref.f32: reference outputs fp32 [N][3][2H][2W].
//   VW x VH: the picture in the frames (default all of it).
//   AJI_RVSR_TIME=n: then n more passes over the clip without resets, timed per step.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "native/onnx_graph.h"
#include "native/vidnet.h"

using namespace ajinative;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); return 1; } } while (0)

static std::set<int> list(const char *s)
{
    std::set<int> r;
    if (!s || !strcmp(s, "-")) return r;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) r.insert(std::atoi(t.c_str()));
    return r;
}

int main(int argc, char **argv)
{
    if (argc < 7) {
        fprintf(stderr, "usage: %s <rvsr.onnx> <frames.f16> <W> <H> <N> <out.f16|-> [resets] [skips] [ref.f32] [VW VH]\n", argv[0]);
        return 2;
    }
    const int W = atoi(argv[3]), H = atoi(argv[4]), N = atoi(argv[5]);
    const std::set<int> resets = list(argc > 7 ? argv[7] : nullptr), skips = list(argc > 8 ? argv[8] : nullptr);
    const char *refp = argc > 9 && strcmp(argv[9], "-") ? argv[9] : nullptr;
    const int VW = argc > 11 ? atoi(argv[10]) : W, VH = argc > 11 ? atoi(argv[11]) : H;
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<char> d((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    OnnxGraph g;
    std::string why;
    if (d.empty() || !parse_onnx(d.data(), d.size(), &g, &why)) {
        fprintf(stderr, "%s: %s\n", argv[1], why.c_str());
        return 1;
    }
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    const int PW = (W + 31) / 32 * 32, PH = (H + 31) / 32 * 32;
    std::unique_ptr<VidNet> net = VidNet::create(g, PW, PH, s, &why);
    if (!net || net->rec_lookahead() < 0) {
        fprintf(stderr, "not built: %s\n", why.c_str());
        return 1;
    }
    const int K = net->rec_lookahead(), S = net->scale();
    printf("%s\n", net->describe().c_str());
    // the frames at VW x VH (the ring's), the outputs
    const size_t fin = (size_t)3 * VW * VH, fpl = (size_t)3 * W * H, fo = (size_t)3 * S * PW * S * PH, fov = (size_t)3 * S * VW * S * VH;
    std::vector<__half> host((size_t)N * fpl);
    {
        std::ifstream in(argv[2], std::ios::binary);
        in.read((char *)host.data(), host.size() * 2);
        if (!in) {
            fprintf(stderr, "short %s\n", argv[2]);
            return 1;
        }
    }
    std::vector<__half> crop((size_t)N * fin);
    for (int t = 0; t < N; t++)
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < VH; y++)
                std::copy_n(&host[t * fpl + ((size_t)c * H + y) * W], VW, &crop[t * fin + ((size_t)c * VH + y) * VW]);
    void *dfr, *dout, *dall;
    float *diff;
    CK(cudaMalloc(&dfr, crop.size() * 2));
    CK(cudaMemcpy(dfr, crop.data(), crop.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dout, fo * 2));
    CK(cudaMalloc(&dall, (size_t)N * fov * 2));
    CK(cudaMalloc(&diff, N * 4));
    std::vector<float> hd(N, 0.f);
    for (int r : resets)
        if (r >= 0 && r < N) hd[r] = 1.f;
    CK(cudaMemcpy(diff, hd.data(), N * 4, cudaMemcpyHostToDevice));
    auto frame = [&](int t) { return (const void *)((const __half *)dfr + (size_t)t * fin); };
    int64_t last = -1;
    uint64_t pass = 0;
    std::vector<float> times;
    auto step = [&](int t, bool timed) -> cudaError_t {
        RecStep st;
        st.cur = frame(t);
        st.cur_gen = pass * N + t + 1;
        for (int i = 1; i <= K && t + i < N; i++) {
            st.fut[i - 1] = frame(t + i);
            st.fut_gen[i - 1] = pass * N + t + i + 1;
            st.cut_fut[i - 1] = diff + t + i;
            st.nfut = i;
        }
        st.cont = last >= 0 && t > last;
        for (int64_t j = last + 1; st.cont && j <= t; j++) st.cut_cur[st.ncut++] = diff + j;
        st.thr = 0.5f;
        st.vw = VW, st.vh = VH;
        cudaEvent_t a, b;
        if (timed) cudaEventCreate(&a), cudaEventCreate(&b), cudaEventRecord(a, s);
        cudaError_t e = net->run_rec(st, dout, s);
        if (timed) {
            cudaEventRecord(b, s);
            cudaEventSynchronize(b);
            float ms;
            cudaEventElapsedTime(&ms, a, b);
            times.push_back(ms);
            cudaEventDestroy(a), cudaEventDestroy(b);
        }
        last = t;
        return e;
    };
    for (int t = 0; t < N; t++) {
        void *o = (__half *)dall + (size_t)t * fov;
        if (skips.count(t) && t > 0 && !resets.count(t)) {
            CK(cudaMemcpyAsync(o, (__half *)dall + (size_t)(t - 1) * fov, fov * 2, cudaMemcpyDeviceToDevice, s));
            continue;
        }
        CK(step(t, false));
        CK(cudaMemcpy2DAsync(o, (size_t)S * VW * 2, dout, (size_t)S * PW * 2, (size_t)S * VW * 2, (size_t)3 * S * VH, cudaMemcpyDeviceToDevice, s));
    }
    CK(cudaStreamSynchronize(s));
    std::vector<__half> out((size_t)N * fov);
    CK(cudaMemcpy(out.data(), dall, out.size() * 2, cudaMemcpyDeviceToHost));
    if (strcmp(argv[6], "-")) std::ofstream(argv[6], std::ios::binary).write((const char *)out.data(), out.size() * 2);
    if (refp) {
        std::vector<float> ref((size_t)N * fov);
        std::ifstream rf(refp, std::ios::binary);
        rf.read((char *)ref.data(), ref.size() * 4);
        if (!rf) {
            fprintf(stderr, "short %s\n", refp);
            return 1;
        }
        double tmax = 0, tsum = 0;
        for (int t = 0; t < N; t++) {
            double mx = 0, sum = 0;
            size_t over = 0;
            for (size_t i = 0; i < fov; i++) {
                const float a = std::clamp(__half2float(out[t * fov + i]), 0.f, 1.f), b = std::clamp(ref[t * fov + i], 0.f, 1.f);
                const double e = std::fabs(a - b) * 255.0;
                mx = std::max(mx, e), sum += e, over += e > 1.0;
            }
            tmax = std::max(tmax, mx), tsum += sum / fov;
            if (t < 4 || t % 8 == 0 || t == N - 1 || resets.count(t) || mx > 2.0)
                printf("frame %3d%s%s: max %.3f mean %.4f >1: %.4f%%\n", t, resets.count(t) ? " (reset)" : "", skips.count(t) ? " (held)" : "", mx,
                       sum / fov, 100.0 * over / fov);
        }
        printf("all %d frames: max %.3f, mean %.4f levels\n", N, tmax, tsum / N);
    }
    if (const char *tv = getenv("AJI_RVSR_TIME")) {
        const int passes = std::max(1, atoi(tv));
        for (int p = 0; p < passes; p++) {
            pass++;
            last = -1;
            for (int t = 0; t < N; t++) CK(step(t, true));
        }
        std::vector<float> ts(times.begin() + std::min<size_t>(times.size(), 8), times.end());
        std::sort(ts.begin(), ts.end());
        if (!ts.empty()) printf("step %dx%d: median %.3f ms (min %.3f) over %zu steps\n", PW, PH, ts[ts.size() / 2], ts.front(), ts.size());
    }
    size_t fr, tot;
    cudaMemGetInfo(&fr, &tot);
    printf("model device bytes %.1f MB\n", net->device_bytes() / 1048576.0);
    return 0;
}

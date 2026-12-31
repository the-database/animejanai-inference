// aji_native_gconv_bench: time every variant of one gconv shape on the current GPU.
// Usage: aji_native_gconv_bench cin cout stride IH IW nchw R iters [variants...]
// Example: aji_native_gconv_bench 64 64 1 272 480 0 0 50
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#include "native/gconv.h"
#include "native/pack.h"

using namespace ajinative;

static uint16_t h(float f) { return float_to_half_bits(f); }

int main(int argc, char **argv)
{
    if (argc < 9) {
        printf("usage: %s cin cout stride IH IW nchw R iters [variants...]\n", argv[0]);
        return 2;
    }
    const int cin = atoi(argv[1]), cout = atoi(argv[2]), stride = atoi(argv[3]);
    const int IH = atoi(argv[4]), IW = atoi(argv[5]);
    const bool nchw = atoi(argv[6]) != 0;
    const int R = atoi(argv[7]), iters = atoi(argv[8]);
    const bool pstack = argc > 9 && strcmp(argv[9], "ps") == 0;
    std::vector<int> variants;
    for (int i = pstack ? 10 : 9; i < argc; i++) variants.push_back(atoi(argv[i]));
    const int cin_pad = (cin + 15) / 16 * 16;
    const int cout_pad = (cout + 15) / 16 * 16;
    const int OH = stride == 2 ? (IH + 1) / 2 : IH;
    const int OW = stride == 2 ? (IW + 1) / 2 : IW;
    const int CH = R ? (pstack ? cout_pad / (R * R) : cout_pad / R) : 0;
    const int DH = R ? R * OH : OH, DW = R ? R * OW : OW;
    const int dstride = R ? CH : cout_pad;
    const int sstride = nchw ? IH * IW : cin_pad;

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> u(-0.5f, 0.5f);
    std::vector<uint16_t> w((size_t)9 * cin * cout);
    for (auto &x : w) x = h(u(rng));
    std::vector<float> b(cout);
    for (auto &x : b) x = u(rng);
    GWeights gw;
    if (gupload(gw, w.data(), b.data(), cin, cin_pad, cout, cout_pad) != cudaSuccess) {
        printf("upload failed\n");
        return 1;
    }
    const size_t insz = nchw ? (size_t)3 * IH * IW : (size_t)IH * IW * sstride;
    std::vector<uint16_t> in(insz);
    for (auto &x : in) x = h(u(rng));
    void *dsrc = nullptr, *ddst = nullptr;
    cudaMalloc(&dsrc, insz * 2);
    cudaMalloc(&ddst, (size_t)DH * DW * dstride * 2);
    cudaMemcpy(dsrc, in.data(), insz * 2, cudaMemcpyHostToDevice);
    cudaMemset(ddst, 0, (size_t)DH * DW * dstride * 2);

    GConvArgs a;
    a.src = dsrc;
    a.src_stride = sstride;
    a.IH = IH;
    a.IW = IW;
    a.dst = ddst;
    a.dst_stride = dstride;
    a.H = OH;
    a.W = OW;
    a.act = GAct::LRelu;
    a.slope = 0.2f;
    a.stride = stride;
    a.nchw = nchw;
    a.R = R;
    a.phase_stack = pstack ? 2 : 0;
    if (getenv("AJI_BENCH_R1")) {
        a.r1 = dsrc;
        a.r1_stride = sstride;
        a.c1 = 1.f;
    }
    const int nl = pstack ? 1 : (R ? R : 1);  // launches per iteration (stacked phases: one)
    if (R || getenv("AJI_BENCH_WS")) {
        a.ws_floats = gworkspace(gw, a, R != 0);
        if (a.ws_floats) {
            cudaMalloc(&a.ws, a.ws_floats * 4);
            cudaMemset(a.ws, 0, a.ws_floats * 4);
        }
    }
    std::string why;
    if (!gsupported(gw, a, &why)) {
        printf("unsupported: %s\n", why.c_str());
        return 1;
    }
    const int nv = gvariant_count();
    if (variants.empty())
        for (int v = 0; v < nv; v++) variants.push_back(v);
    printf("shape cin=%d cout=%d s=%d %dx%d nchw=%d R=%d out=%dx%d default_variant=%d\n", cin, cout, stride, IW, IH,
           nchw ? 1 : 0, R, OW, OH, gvariant_for(gw, a));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    // round-robin over variants, keep every round's time so drift affects all variants alike
    const int rounds = 7;
    std::vector<std::vector<float>> times(nv);
    for (int v : variants) {
        if (v < 0 || v >= nv) continue;
        for (int sy = 0; sy < nl; sy++) {
            a.sy = pstack ? 0 : sy;
            if (glaunch(gw, a, v, nullptr) != cudaSuccess) {
                printf("v%d launch failed: %s\n", v, cudaGetErrorString(cudaGetLastError()));
                variants.clear();
                break;
            }
        }
    }
    cudaDeviceSynchronize();
    for (int r = 0; r < rounds; r++)
        for (int v : variants) {
            if (v < 0 || v >= nv) continue;
            cudaEventRecord(e0);
            for (int i = 0; i < iters; i++)
                for (int sy = 0; sy < nl; sy++) {
                    a.sy = pstack ? 0 : sy;
                    glaunch(gw, a, v, nullptr);
                }
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            times[v].push_back(ms / iters);
        }
    for (int v : variants) {
        if (v < 0 || v >= nv || times[v].empty()) continue;
        auto t = times[v];
        std::sort(t.begin(), t.end());
        printf("v%-2d  min %.4f  med %.4f ms  (%.4f per launch)\n", v, t.front(), t[t.size() / 2],
               t[t.size() / 2] / nl);
    }
    return 0;
}

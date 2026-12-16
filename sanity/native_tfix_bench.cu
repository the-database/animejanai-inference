// sanity/native_tfix_bench.cu — TemporalFix's steady-state cost per output frame on the native kernels:
// the full 7-frame window per output frame, and the player's steady state (one new encode + a cached window).
// usage: aji_native_tfix_bench <temporalfix.onnx> <W> <H>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "native/onnx_graph.h"
#include "native/vidnet.h"

using namespace ajinative;

int main(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: %s <temporalfix.onnx> <W> <H>\n", argv[0]), 2;
    const int W = atoi(argv[2]), H = atoi(argv[3]);
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<char> d((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    OnnxGraph g;
    std::string why;
    if (!parse_onnx(d.data(), d.size(), &g, &why)) return fprintf(stderr, "%s\n", why.c_str()), 1;
    cudaStream_t s;
    cudaStreamCreate(&s);
    auto net = VidNet::create(g, W, H, s, &why);
    if (!net) return fprintf(stderr, "tfix: %s\n", why.c_str()), 1;
    const int n = net->frames(), ents = net->cache_entries();
    printf("%s, %d frames, %d cache entries, %.1f MB\n", net->describe().c_str(), n, ents, net->device_bytes() / 1048576.0);
    const size_t plane = (size_t)3 * W * H;
    void *in, *out;
    cudaMalloc(&in, plane * 2 * n);
    cudaMalloc(&out, plane * 2 * net->scale() * net->scale());
    cudaMemset(in, 0x3c, plane * 2 * n);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    auto time = [&](auto &&fn) {
        for (int i = 0; i < 10; i++) fn(i);
        cudaEventRecord(a, s);
        for (int i = 0; i < 100; i++) fn(i);
        cudaEventRecord(b, s);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        return ms / 100;
    };
    const float full = time([&](int) { net->run(in, out, s); });
    printf("%dx%d: full window run %.3f ms\n", W, H, full);
    // the player's steady state: encode the newest frame into the oldest cache entry, then the
    // window from cached encodings (selection in device memory, as aji_temporal_select writes it)
    int *dsel;
    cudaMalloc(&dsel, sizeof(int) * n);
    std::vector<int> sel(n);
    for (int e = 0; e < n; e++) net->encode(e, in, s);
    const float cached = time([&](int i) {
        net->encode(i % n, in, s);
        for (int k = 0; k < n; k++) sel[k] = (i + 1 + k) % n;
        cudaMemcpyAsync(dsel, sel.data(), sizeof(int) * n, cudaMemcpyHostToDevice, s);
        net->run_cached(dsel, out, s);
    });
    printf("%dx%d: steady state (encode newest + cached run) %.3f ms\n", W, H, cached);
    printf("%s\n", cudaGetErrorString(cudaGetLastError()));
    return 0;
}

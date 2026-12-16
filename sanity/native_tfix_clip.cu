// sanity/native_tfix_clip.cu — TemporalFix on the native kernels over a whole clip (for offline comparisons).
// usage: aji_native_tfix_clip <temporalfix.onnx> <W> <H> <N> <in.f16> <scene_starts.u8> <out.f16>
//   in/out: N frames fp16 [3][H][W]; scene_starts: N bytes, 1 where a scene begins. Each output frame is the
//   7-frame window around it (centre +-3), clamped to its scene.
#include <algorithm>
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
    if (argc < 8) return fprintf(stderr, "usage: %s <onnx> <W> <H> <N> <in.f16> <scene_starts.u8> <out.f16>\n", argv[0]), 2;
    const int W = atoi(argv[2]), H = atoi(argv[3]), N = atoi(argv[4]);
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<char> d((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    OnnxGraph g;
    std::string why;
    if (!parse_onnx(d.data(), d.size(), &g, &why)) return fprintf(stderr, "%s\n", why.c_str()), 1;
    cudaStream_t s;
    cudaStreamCreate(&s);
    auto net = VidNet::create(g, W, H, s, &why);
    if (!net) return fprintf(stderr, "tfix: %s\n", why.c_str()), 1;
    const int NF = net->frames(), R = NF / 2;
    const size_t fb = (size_t)3 * W * H * 2;
    std::vector<char> host((size_t)N * fb);
    std::vector<unsigned char> start(N);
    if (!std::ifstream(argv[5], std::ios::binary).read(host.data(), host.size()) ||
        !std::ifstream(argv[6], std::ios::binary).read((char *)start.data(), N))
        return fprintf(stderr, "short input\n"), 1;
    std::vector<int> s0(N), s1(N);
    for (int i = 0, b = 0; i < N; i++) s0[i] = b = (start[i] || i == 0) ? i : b;
    for (int i = N - 1, e = N; i >= 0; i--) {
        s1[i] = e;
        if (start[i]) e = i;
    }
    char *clip, *win, *out;
    if (cudaMalloc(&clip, host.size()) || cudaMalloc(&win, fb * NF) || cudaMalloc(&out, (size_t)N * fb))
        return fprintf(stderr, "out of memory\n"), 1;
    cudaMemcpy(clip, host.data(), host.size(), cudaMemcpyHostToDevice);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, s);
    for (int i = 0; i < N; i++) {
        for (int k = 0; k < NF; k++) {
            const int j = std::min(std::max(i + k - R, s0[i]), s1[i] - 1);
            cudaMemcpyAsync(win + k * fb, clip + j * fb, fb, cudaMemcpyDeviceToDevice, s);
        }
        if (cudaError_t e = net->run(win, out + i * fb, s)) return fprintf(stderr, "run: %s\n", cudaGetErrorString(e)), 1;
    }
    cudaEventRecord(b, s);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaMemcpy(host.data(), out, host.size(), cudaMemcpyDeviceToHost);
    std::ofstream(argv[7], std::ios::binary).write(host.data(), host.size());
    printf("%s: %d frames %dx%d, %.3f ms per frame (window copies included)\n", net->describe().c_str(), N, W, H, ms / N);
    return 0;
}

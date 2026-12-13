// aji_native_img_run MODEL.onnx IN.f16 W H OUT.f16 [ITERS]
// Runs a native image model (src/native/imgnet.h) on one raw fp16 NCHW RGB tile, writes the fp16
// NCHW output and prints the median GPU time over ITERS runs (default 10). Built on request.
// AJI_IMG_RUN_FRAME=1: through the video path's whole-frame wrapper (native/framenet.h) instead,
// which pads W x H to the model's size rule.
// AJI_IMG_RUN_GRAPH=1: after the first run, replay it as a CUDA graph (as the image path's tile graph does).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "native/framenet.h"
#include "native/imgnet.h"
#include "native/onnx_graph.h"

using namespace ajinative;

static std::vector<char> slurp(const char *p)
{
    std::ifstream f(p, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(int argc, char **argv)
{
    if (argc < 6) {
        fprintf(stderr, "usage: %s MODEL.onnx IN.f16 W H OUT.f16 [ITERS]\n", argv[0]);
        return 2;
    }
    const int W = atoi(argv[3]), H = atoi(argv[4]), iters = argc > 6 ? atoi(argv[6]) : 10;
    std::vector<char> model = slurp(argv[1]), in = slurp(argv[2]);
    if (in.size() != (size_t)3 * W * H * 2) {
        fprintf(stderr, "input is %zu bytes, expected %zu\n", in.size(), (size_t)6 * W * H);
        return 1;
    }
    OnnxGraph g;
    std::string why;
    if (!parse_onnx(model.data(), model.size(), &g, &why)) {
        fprintf(stderr, "parse: %s\n", why.c_str());
        return 1;
    }
    cudaStream_t s;
    cudaStreamCreate(&s);
    cudaFree(nullptr);
    size_t free0 = 0, free_low = 0, total = 0;
    cudaMemGetInfo(&free0, &total);  // VRAM: free before the build less the lowest free seen, I/O buffers excluded
    free_low = free0;
    const bool frame = getenv("AJI_IMG_RUN_FRAME") && atoi(getenv("AJI_IMG_RUN_FRAME"));
    std::unique_ptr<ImgNet> n;
    std::unique_ptr<FrameNet> fn;
    if (frame)
        fn = FrameNet::image(g, W, H, s, &why);
    else
        n = ImgNet::create(g, W, H, s, &why);
    if (!n && !fn) {
        printf("refused: %s\n", why.c_str());
        return 3;
    }
    const int S = n ? n->scale() : fn->out_w() / W;
    void *din, *dout;
    cudaMalloc(&din, in.size());
    cudaMalloc(&dout, (size_t)3 * W * H * S * S * 2);
    cudaMemcpy(din, in.data(), in.size(), cudaMemcpyHostToDevice);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    std::vector<float> ms;
    const bool use_graph = std::getenv("AJI_IMG_RUN_GRAPH") != nullptr;
    cudaGraphExec_t gx = nullptr;
    for (int i = 0; i < iters + 2; i++) {
        if (use_graph && i == 1) {
            cudaGraph_t gr = nullptr;
            cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
            const cudaError_t e = n ? n->run(din, false, dout, false, W, H, s) : fn->run(din, dout, s);
            if (cudaStreamEndCapture(s, &gr) != cudaSuccess || e != cudaSuccess || cudaGraphInstantiate(&gx, gr, 0) != cudaSuccess) {
                fprintf(stderr, "graph capture failed: %s\n", cudaGetErrorString(e));
                return 1;
            }
            cudaGraphDestroy(gr);
        }
        cudaEventRecord(a, s);
        cudaError_t e = gx ? cudaGraphLaunch(gx, s) : n ? n->run(din, false, dout, false, W, H, s) : fn->run(din, dout, s);
        cudaEventRecord(b, s);
        if (e != cudaSuccess || cudaEventSynchronize(b) != cudaSuccess) {
            fprintf(stderr, "run failed: %s\n", cudaGetErrorString(e != cudaSuccess ? e : cudaGetLastError()));
            return 1;
        }
        float m = 0;
        cudaEventElapsedTime(&m, a, b);
        if (i >= 2) ms.push_back(m);
        size_t f = 0;
        cudaMemGetInfo(&f, &total);
        free_low = std::min(free_low, f + in.size() + (size_t)3 * W * H * S * S * 2);
    }
    std::sort(ms.begin(), ms.end());
    std::vector<char> out((size_t)3 * W * H * S * S * 2);
    cudaMemcpy(out.data(), dout, out.size(), cudaMemcpyDeviceToHost);
    std::ofstream(argv[5], std::ios::binary).write(out.data(), out.size());
    printf("%s: %s, %.1f MB; median %.3f ms (min %.3f); VRAM %.0f MiB\n", argv[1], (n ? n->describe() : fn->describe()).c_str(),
           (n ? n->device_bytes() : fn->device_bytes()) / 1e6,
           ms[ms.size() / 2], ms[0], (double)(free0 - free_low) / (1 << 20));
    return 0;
}

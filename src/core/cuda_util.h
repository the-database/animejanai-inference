/*
 * core/cuda_util.h — CUDA helpers shared by the CUDA backends (aji_trt,
 * aji_trtrtx and aji_cuda). Nothing here includes TensorRT headers, so
 * aji_cuda (the native kernels without TensorRT) builds against it alone.
 */

#ifndef AJI_CORE_CUDA_UTIL_H
#define AJI_CORE_CUDA_UTIL_H

#include <memory>
#include <string>

#include <cuda.h>
#include <cuda_runtime.h>

namespace ajicore {

typedef void (*log_fn)(void *opaque, int level, const char *msg);

// Pushes a CUcontext current for the guard's lifetime.
struct CtxGuard {
    CUcontext ctx;
    bool ok;
    explicit CtxGuard(CUcontext c) : ctx(c), ok(cuCtxPushCurrent(c) == CUDA_SUCCESS) {}
    ~CtxGuard() {
        if (ok) {
            CUcontext dummy;
            cuCtxPopCurrent(&dummy);
        }
    }
};

struct CudaFree {
    void operator()(void *p) const { cudaFree(p); }
};
using CudaPtr = std::unique_ptr<void, CudaFree>;

// "1234 of 8188 MB of GPU memory free", for out-of-memory messages.
std::string gpu_memory_note();

// W,H of a trtexec shape flag (input:NxCxHxW) in `settings` (plain string
// parsing: aji_cuda clamps to the conf's --maxShapes as aji_trt does).
bool parse_shape_wh(const std::string &settings, const char *key, int *w, int *h);

}  // namespace ajicore

#endif

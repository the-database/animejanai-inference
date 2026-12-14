#pragma once
#include "aji_analysis.h"
#include <cuda_runtime_api.h>
#include <memory>
#include <vector>

namespace ajinative {
// Fixed, hash-verified IS-Net IS graph only. All GPU resources belong to
// the observer and are created and released in its source CUDA context.
class ISNet {
    struct Plan;
    std::unique_ptr<Plan> plan;
public:
    ISNet(const std::vector<char> &model, aji_observer_cancel_fn cancel, void *opaque);
    ~ISNet();
    void run(const float *input, float *mask, cudaStream_t stream);
};
} // namespace ajinative

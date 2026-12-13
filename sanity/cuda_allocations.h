// The allocator's live pointers give a process-local baseline, even when another
// process uses the GPU or the driver retains pages after cudaFree.
#pragma once

#include <cuda_runtime_api.h>
#include <cupti.h>

#include <cstdio>
#include <map>

struct Allocations {
    std::map<void *, size_t> live;
    size_t allocations = 0;
    bool failed_free = false;
};

static void CUPTIAPI allocation(void *user, CUpti_CallbackDomain, CUpti_CallbackId id, const void *data)
{
    const auto &cb = *static_cast<const CUpti_CallbackData *>(data);
    if (cb.callbackSite != CUPTI_API_EXIT) return;
    auto &state = *static_cast<Allocations *>(user);
    if (*static_cast<const cudaError_t *>(cb.functionReturnValue) != cudaSuccess) {
        if (id == CUPTI_RUNTIME_TRACE_CBID_cudaFree_v3020) state.failed_free = true;
        return;
    }
    if (id == CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020) {
        const auto &p = *static_cast<const cudaMalloc_v3020_params *>(cb.functionParams);
        state.live[*p.devPtr] = p.size;
        ++state.allocations;
    } else if (id == CUPTI_RUNTIME_TRACE_CBID_cudaFree_v3020) {
        const auto &p = *static_cast<const cudaFree_v3020_params *>(cb.functionParams);
        state.live.erase(p.devPtr);
    }
}

static bool trace_allocations(Allocations &state, CUpti_SubscriberHandle &sub)
{
    auto rc = cuptiSubscribe(&sub, allocation, &state);
    if (rc == CUPTI_SUCCESS)
        rc = cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020);
    if (rc == CUPTI_SUCCESS)
        rc = cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaFree_v3020);
    const bool ok = rc == CUPTI_SUCCESS;
    if (!ok) std::fprintf(stderr, "CUPTI allocation tracing failed (%d)\n", (int)rc);
    return ok;
}

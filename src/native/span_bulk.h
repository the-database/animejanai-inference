#pragma once

#include <cstdint>

#include "native/conv.h"

struct aji_csp;
struct aji_frame;
namespace ajigraph { struct PlaneKernel; }

namespace ajinative {

// Fixed internal feature addresses only. Map 0 reads the halo, 1 writes the output,
// 2 reads the residual and 3..5 read the external inputs of the fused projection.
// MSVC cannot pass over-aligned CUtensorMap objects by value.
struct SpanMaps {
    uint64_t item[6][16];
};

// The last convolution reads the fused projection's immutable feature address.
// The caller's three planes and pitches stay separate for CUDA graph updates.
struct Span444 {
    uint64_t tile[16];
    const void *weights = nullptr;
    const void *bias = nullptr;
};

bool prepare_span444(Span444 &tail, const Conv3x3 &op, const void *src, int h, int w);
cudaError_t span444(const Span444 &tail, const aji_frame &out, const aji_csp &csp, cudaStream_t stream);
ajigraph::PlaneKernel span444_kernel();

bool span_bulk_available();
bool prepare_span_maps(SpanMaps &maps, const Conv3x3 &op, const Tensors &t, int h, int w,
                       const void *const *features);
cudaError_t span_bulk(const SpanMaps &maps, const Conv3x3 &op, int h, int w, cudaStream_t stream,
                      const ConcatConv1x1 *project, bool direct);

}  // namespace ajinative

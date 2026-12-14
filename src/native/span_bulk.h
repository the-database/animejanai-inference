#pragma once

#include <cstdint>

#include "native/conv.h"

namespace ajinative {

// Fixed internal feature addresses only. Map 0 reads the halo, 1 writes the output,
// 2 reads the residual and 3..5 read the external inputs of the fused projection.
// MSVC cannot pass over-aligned CUtensorMap objects by value.
struct SpanMaps {
    uint64_t item[6][16];
};

bool span_bulk_available();
bool prepare_span_maps(SpanMaps &maps, const Conv3x3 &op, const Tensors &t, int h, int w,
                       const void *const *features);
cudaError_t span_bulk(const SpanMaps &maps, const Conv3x3 &op, int h, int w, cudaStream_t stream,
                      const ConcatConv1x1 *project);

}  // namespace ajinative

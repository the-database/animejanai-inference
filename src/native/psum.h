// native/psum.h — deterministic sums of per-CTA partial sums.
//
// The native kernels' channel sums and statistics (HAT's and DAT's channel gates, DAT's and FDAT's
// channel attention, TFDAT's fusion gate) used to add each CTA's partial into the result with float
// atomics, whose order follows the CTAs' scheduling: the same input gave outputs a level apart from
// run to run. Now each CTA stores its partial in a row of its own and psum adds the rows in a fixed
// order, so a run gives the same bits every time (on one GPU, at one size).
#pragma once
#include <cstddef>

#include <cuda_runtime.h>

namespace ajinative {

// out[c] = sum over i < n of parts[i * width + c] for c < width, the rows added in a fixed order.
// parts (n * width floats, device) is overwritten; out (width floats, device) is written, not added to.
cudaError_t psum(float *parts, int n, int width, float *out, cudaStream_t s);

}  // namespace ajinative

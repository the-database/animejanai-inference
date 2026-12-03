// native/psum.cu — see psum.h.
#include "native/psum.h"

namespace ajinative {
namespace {

constexpr int PS_COLS = 32;   // columns per CTA (a warp's coalesced row)
constexpr int PS_ROWS = 16;   // threads per column
constexpr int PS_SEG = 128;   // rows per CTA in the first pass

// Pass 1: CTA (x, y) adds rows [y * PS_SEG, y * PS_SEG + PS_SEG) of its columns, each thread a strided
// subset in row order, then the threads' sums in thread order. With one segment it writes out; else the
// segment's sum goes to its own first row, which only this CTA reads (and it has read it by then).
__global__ void __launch_bounds__(PS_COLS * PS_ROWS) k_psum1(float *parts, int n, int width, float *out)
{
    __shared__ float sh[PS_ROWS][PS_COLS + 1];
    const int col = blockIdx.x * PS_COLS + threadIdx.x;
    const int i0 = blockIdx.y * PS_SEG, i1 = min(n, i0 + PS_SEG);
    float acc = 0.f;
    if (col < width)
        for (int i = i0 + threadIdx.y; i < i1; i += PS_ROWS) acc += parts[(size_t)i * width + col];
    sh[threadIdx.y][threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.y || col >= width) return;
    float t = 0.f;
#pragma unroll
    for (int r = 0; r < PS_ROWS; r++) t += sh[r][threadIdx.x];
    if (gridDim.y == 1) out[col] = t;
    else parts[(size_t)i0 * width + col] = t;
}

// Pass 2: the segments' sums in segment order.
__global__ void k_psum2(const float *parts, int segs, int width, float *out)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    float t = 0.f;
    for (int g = 0; g < segs; g++) t += parts[(size_t)g * PS_SEG * width + col];
    out[col] = t;
}

}  // namespace

cudaError_t psum(float *parts, int n, int width, float *out, cudaStream_t s)
{
    if (width <= 0) return cudaSuccess;
    if (n <= 0) return cudaMemsetAsync(out, 0, (size_t)width * sizeof(float), s);
    const int segs = (n + PS_SEG - 1) / PS_SEG;
    k_psum1<<<dim3((width + PS_COLS - 1) / PS_COLS, segs), dim3(PS_COLS, PS_ROWS), 0, s>>>(parts, n, width, out);
    if (segs > 1) k_psum2<<<(width + 127) / 128, 128, 0, s>>>(parts, segs, width, out);
    return cudaGetLastError();
}

}  // namespace ajinative

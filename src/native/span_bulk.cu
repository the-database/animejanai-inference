// Optional SM120 HD frame path. Tensor maps move the FP16 halo, residual,
// projection inputs and output. The same FP16 MMA and activation helpers as
// k_conv3x3 preserve the tap, channel and source accumulation order.
#include "native/conv.h"
#include "native/conv_kernels.cuh"

#include <cuda.h>
#include <cstring>

namespace ajinative {
namespace {
using namespace dev;

// Passing the descriptor array first keeps their positions
// aligned in the kernel parameter bank. MSVC cannot pass over-aligned structs
// by value, so encode into aligned CUtensorMap objects and pass their bytes.
struct SpanMap { uint64_t words[16]; };
template<int N> struct MapSet { SpanMap item[N]; };
static_assert(sizeof(SpanMap) == sizeof(CUtensorMap));

#if __CUDA_ARCH__ == 1200
// FP16 HD tiles only. A 128-byte swizzle permutes the eight channel groups
// by the low three bits of the physical shared-memory row.
__device__ __forceinline__ half *swizzled_span(half *tile, int pixel, int group)
{
    const unsigned base = unsigned(__cvta_generic_to_shared(tile)) >> 7;
    return tile + pixel * 64 + (group ^ ((base + pixel) & 7)) * 8;
}

template<int BYTES>
__device__ __forceinline__ void load_span_tile(half *tile, const void *map, int x, int y, uint64_t *barrier)
{
    const unsigned bar = unsigned(__cvta_generic_to_shared(barrier));
    if (threadIdx.x == 0) {
        // This copy stays in the CTA. Cluster addressing on SM120 can grow
        // the per-thread CUDA stack and reserve gigabytes across the device.
        const unsigned dst = unsigned(__cvta_generic_to_shared(tile));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                     "fence.proxy.async.shared::cta;\n"
                     "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                     "[%1], [%2, {0, %3, %4}], [%0];\n"
                     "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %5;"
                     :: "r"(bar), "r"(dst), "l"(map), "r"(x), "r"(y), "n"(BYTES) : "memory");
    }
}

__device__ __forceinline__ void wait_span_tile(uint64_t *barrier)
{
    const unsigned bar = unsigned(__cvta_generic_to_shared(barrier));
    __syncthreads();
    asm volatile("{\n .reg .pred ready;\n"
                 "wait_span:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], 0;\n"
                 "@!ready bra wait_span;\n}"
                 :: "r"(bar) : "memory");
}

__device__ __forceinline__ void store_span_tile(half *tile, const void *map, int x, int y)
{
    // Each thread must publish its shared stores to the asynchronous proxy.
    // Finish all in-place residual reads across the CTA before issuing the store.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned src = unsigned(__cvta_generic_to_shared(tile));
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {0, %1, %2}], [%3];\n"
                     "cp.async.bulk.commit_group;\n"
                     "cp.async.bulk.wait_group.read 0;"
                     :: "l"(map), "r"(x), "r"(y), "r"(src) : "memory");
    }
}
#endif

template<int C, int WR, bool GATED, bool REVERSE, bool PROJECT>
__global__ void __launch_bounds__(128) k_span_bulk(
    const __grid_constant__ MapSet<PROJECT ? 6 : GATED ? 3 : 2> maps, ConvParams p,
    const uint4 *project_w, const half2 *project_bias)
{
#if __CUDA_ARCH__ == 1200
    __shared__ __align__(8) uint64_t barrier[PROJECT ? 5 : GATED ? 2 : 1];
    constexpr int TH = 4 * WR, K = C / 16, N = C / 8;
    extern __shared__ __align__(128) unsigned char raw[];
    half *sm = reinterpret_cast<half *>(raw);
    const int lane = threadIdx.x % 32, row = (threadIdx.x / 32) * WR;
    const int x0 = blockIdx.x * 16;
    const int y0 = (REVERSE ? gridDim.y - 1 - blockIdx.y : blockIdx.y) * TH;
    load_span_tile<(TH + 2) * 18 * 64 * 2>(sm, &maps.item[0], x0 - 1, y0 - 1, &barrier[0]);
    wait_span_tile(&barrier[0]);

    // The same tap order, K chunks and half accumulators as k_conv3x3.
    uint32_t out[WR][N][2] = {};
    constexpr int taps = GATED ? 3 : 9;
#pragma unroll taps
    for (int t = 0; t < 9; ++t) {
#pragma unroll
        for (int k = 0; k < K; ++k) {
            uint4 w[K];
#pragma unroll
            for (int j = 0; j < K; ++j) w[j] = __ldg(p.w + ((t * K + k) * K + j) * 32 + lane);
#pragma unroll
            for (int i = 0; i < WR; ++i) {
                const int px = (row + i + t / 3) * 18 + (lane & 15) + t % 3;
                const int v = k * 2 + (lane >> 4);
                uint32_t a[4];
                ldsm_x4(a, swizzled_span(sm, px, v));
#pragma unroll
                for (int j = 0; j < K; ++j) {
                    mma16816(out[i][2 * j], a, w[j].x, w[j].y);
                    mma16816(out[i][2 * j + 1], a, w[j].z, w[j].w);
                }
            }
        }
    }
    __syncthreads();
    const int pair = lane % 4;
    if constexpr (GATED)
        load_span_tile<TH * 16 * 64 * 2>(sm, &maps.item[2], x0, y0, &barrier[1]);
#pragma unroll
    for (int i = 0; i < WR; ++i)
#pragma unroll
        for (int n = 0; n < N; ++n)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                half2 v = __hadd2(u2h(out[i][n][h]), __ldg(p.bias + n * 4 + pair));
                if constexpr (!GATED) v = __hmax2(v, __float2half2_rn(0.f));
                out[i][n][h] = h2u(v);
            }

    if constexpr (GATED) {
        uint32_t att[WR][N][2] = {};
#pragma unroll
        for (int k = 0; k < K; ++k) {
#pragma unroll
            for (int j = 0; j < K; ++j) {
                const uint4 b = __ldg(p.watt + (k * K + j) * 32 + lane);
#pragma unroll
                for (int i = 0; i < WR; ++i) {
                    const uint32_t a[4] = {out[i][2 * k][0], out[i][2 * k][1], out[i][2 * k + 1][0], out[i][2 * k + 1][1]};
                    mma16816(att[i][2 * j], a, b.x, b.y);
                    mma16816(att[i][2 * j + 1], a, b.z, b.w);
                }
            }
        }
        wait_span_tile(&barrier[1]);
#pragma unroll
        for (int i = 0; i < WR; ++i)
#pragma unroll
            for (int j = 0; j < K; ++j) {
                uint32_t skip[4];
                ldsm_x4(skip, swizzled_span(sm, (row + i) * 16 + (lane & 15), j * 2 + (lane >> 4)));
#pragma unroll
                for (int a = 0; a < 4; ++a) {
                    const int n = j * 2 + a / 2, h = a % 2;
                    const half2 v = u2h(skip[a]);
                    const half2 g = __hadd2(u2h(att[i][n][h]), __ldg(p.batt + n * 4 + pair));
                    out[i][n][h] = h2u(__hmul2(__hadd2(v, u2h(out[i][n][h])), tanh_h2(g)));
                }
            }
    }
    if constexpr (PROJECT) {
        // Source 1 is already in registers. Fetch source 2 while multiplying
        // that register tile. Always accumulate sources 0, 1, 2, 3 in order.
        uint32_t result[WR][N][2] = {};
#pragma unroll
        for (int src = 0; src < 4; ++src) {
            // Maps 3, 4 and 5 hold the three external projection sources.
            const int external = src == 0 ? 0 : src == 3 ? 2 : 1;
            if (src != 2) {
                __syncthreads();
                load_span_tile<TH * 16 * 64 * 2>(sm, &maps.item[3 + external], x0, y0, &barrier[2 + external]);
            }
            if (src != 1) wait_span_tile(&barrier[2 + external]);
#pragma unroll
            for (int k = 0; k < K; ++k) {
                uint4 weight[K];
#pragma unroll
                for (int j = 0; j < K; ++j)
                    weight[j] = __ldg(project_w + ((src * K + k) * K + j) * 32 + lane);
#pragma unroll
                for (int i = 0; i < WR; ++i) {
                    uint32_t a[4];
                    if (src == 1) {
                        a[0] = out[i][2 * k][0];
                        a[1] = out[i][2 * k][1];
                        a[2] = out[i][2 * k + 1][0];
                        a[3] = out[i][2 * k + 1][1];
                    } else {
                        ldsm_x4(a, swizzled_span(sm, (row + i) * 16 + (lane & 15), 2 * k + (lane >> 4)));
                    }
#pragma unroll
                    for (int j = 0; j < K; ++j) {
                        mma16816(result[i][2 * j], a, weight[j].x, weight[j].y);
                        mma16816(result[i][2 * j + 1], a, weight[j].z, weight[j].w);
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < WR; ++i)
#pragma unroll
            for (int n = 0; n < N; ++n)
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    out[i][n][h] = h2u(__hadd2(u2h(result[i][n][h]), __ldg(project_bias + n * 4 + pair)));
    }
    // Retire all shared reads before switching from tensor loads to stores.
    if constexpr (GATED) __syncthreads();
#pragma unroll
    for (int i = 0; i < WR; ++i)
#pragma unroll
        for (int n = 0; n < N; n += 2) {
            half *dst = swizzled_span(sm, (row + i) * 16 + (lane & 15), n + (lane >> 4));
            const unsigned addr = unsigned(__cvta_generic_to_shared(dst));
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                         :: "r"(addr), "r"(out[i][n][0]), "r"(out[i][n][1]),
                            "r"(out[i][n + 1][0]), "r"(out[i][n + 1][1]) : "memory");
        }
    store_span_tile(sm, &maps.item[1], x0, y0);
#else
    __trap();
#endif
}

cudaError_t encode_span_map(SpanMap &map, const half *data, int w, int h, int c, int width, int rows,
                            int channels)
{
    // Use the runtime's driver entry point so that standalone tests still link with cudart alone.
    static const auto encode = [] {
        void *fn = nullptr;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault) != cudaSuccess)
            return decltype(&cuTensorMapEncodeTiled)(nullptr);
        return reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(fn);
    }();
    if (!encode) return cudaErrorNotSupported;
    const cuuint64_t dim[] = {unsigned(c), unsigned(w), unsigned(h)};
    const cuuint64_t strides[] = {2ull * c, 2ull * c * w};
    const cuuint32_t box[] = {unsigned(channels), unsigned(width), unsigned(rows)}, step[] = {1, 1, 1};
    alignas(128) CUtensorMap desc{};
    const CUresult rc = encode(&desc, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<half *>(data),
                               dim, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                               CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (rc != CUDA_SUCCESS) return cudaErrorInvalidValue;
    std::memcpy(&map, &desc, sizeof(map));
    return cudaSuccess;
}

template<int C, int WR, bool GATED, bool PROJECT = false>
cudaError_t run_span_bulk(const dev::ConvParams &p, const Conv3x3 &op, cudaStream_t s,
                          const ConcatConv1x1 *project = nullptr, const void *const *features = nullptr)
{
    constexpr int rows = 4 * WR;
    // Use one 128-byte shared row per pixel. Hardware zero-fills the halo
    // and channels 48..63 for C == 48. Only C channels are stored.
    constexpr int bytes = (rows + 2) * 18 * 64 * 2;
    static_assert(bytes >= rows * 16 * 64 * 2 && bytes <= 48 * 1024);
    MapSet<PROJECT ? 6 : GATED ? 3 : 2> maps;
    cudaError_t err = encode_span_map(maps.item[0], p.src, p.W, p.H, C, 18, rows + 2, 64);
    if (err != cudaSuccess) return err;
    err = encode_span_map(maps.item[1], p.dst, p.W, p.H, C, 16, rows, C);
    if (err != cudaSuccess) return err;
    if constexpr (GATED) {
        err = encode_span_map(maps.item[2], p.resid, p.W, p.H, C, 16, rows, 64);
        if (err != cudaSuccess) return err;
    }
    const uint4 *weights = nullptr;
    const half2 *bias = nullptr;
    if constexpr (PROJECT) {
        weights = static_cast<const uint4 *>(project->w->frag);
        bias = static_cast<const half2 *>(project->w->bias);
        for (int k = 0; k < 3; ++k) {
            const half *src = static_cast<const half *>(features[k == 0 ? 0 : k + 1]);
            err = encode_span_map(maps.item[3 + k], src, p.W, p.H, C, 16, rows, 64);
            if (err != cudaSuccess) return err;
        }
    }
    const dim3 grid((p.W + 15) / 16, (p.H + rows - 1) / rows);
    if (op.reverse_tile_rows)
        k_span_bulk<C, WR, GATED, true, PROJECT><<<grid, 128, bytes, s>>>(maps, p, weights, bias);
    else
        k_span_bulk<C, WR, GATED, false, PROJECT><<<grid, 128, bytes, s>>>(maps, p, weights, bias);
    return cudaGetLastError();
}

}  // namespace

// A multi-arch build also contains compute_80 PTX. If the driver is
// using that image on an SM120 device, the bulk kernels are unavailable.
bool span_bulk_available()
{
    cudaFuncAttributes attr{};
    return cudaFuncGetAttributes(&attr, k_span_bulk<64, 3, false, false, false>) == cudaSuccess &&
           attr.ptxVersion == 120;
}

cudaError_t span_bulk(const Conv3x3 &op, const Tensors &t, int h, int w, cudaStream_t stream,
                      const ConcatConv1x1 *project, const void *const *maps)
{
    dev::ConvParams p{};
    p.src = static_cast<const half *>(t.src);
    p.dst = static_cast<half *>(t.dst);
    p.w = static_cast<const uint4 *>(op.w->frag);
    p.bias = static_cast<const half2 *>(op.w->bias);
    p.H = h;
    p.W = w;
    if (op.gate == Gate::None) {
        if (op.cin == 64) return run_span_bulk<64, 3, false>(p, op, stream);
        return run_span_bulk<48, 4, false>(p, op, stream);
    }
    p.resid = static_cast<const half *>(t.resid);
    p.watt = static_cast<const uint4 *>(op.att->frag);
    p.batt = static_cast<const half2 *>(op.att->bias);
    if (project) {
        if (op.cin == 64) return run_span_bulk<64, 3, true, true>(p, op, stream, project, maps);
        return run_span_bulk<48, 3, true, true>(p, op, stream, project, maps);
    }
    if (op.cin == 64) return run_span_bulk<64, 3, true>(p, op, stream);
    return run_span_bulk<48, 3, true>(p, op, stream);
}

}  // namespace ajinative

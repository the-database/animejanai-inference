// SM120 HD frame path. Tensor maps move the FP16 halo, residual,
// projection inputs and output. The same FP16 MMA and activation helpers as
// k_conv3x3 preserve the tap, channel and source accumulation order.
#include "native/span_bulk.h"
#include "frame_graph.h"
#include "kernels.h"
#include "native/device.h"
#include "native/conv_kernels.cuh"

#include <cuda.h>
#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace ajinative {
namespace {
using namespace dev;

static_assert(sizeof(SpanMaps::item[0]) == sizeof(CUtensorMap));
static_assert(offsetof(SpanMaps, item) == 0);
static_assert(sizeof(SpanMaps::item[0]) % 64 == 0);

#if __CUDA_ARCH__ == 1200
// FP16 HD tiles only. A 128-byte swizzle permutes the eight channel groups
// by the low three bits of the physical shared-memory row.
__device__ __forceinline__ half *swizzled_span(half *tile, int pixel, int group)
{
    const unsigned base = unsigned(__cvta_generic_to_shared(tile)) >> 7;
    return tile + pixel * 64 + (group ^ ((base + pixel) & 7)) * 8;
}

template<int BYTES, bool DIRECT>
__device__ __forceinline__ void load_span_tile(half *tile, const void *map, int x, int y, uint64_t *barrier)
{
    const unsigned bar = unsigned(__cvta_generic_to_shared(barrier));
    if (threadIdx.x == 0) {
        // This copy stays in the CTA. Cluster addressing on SM120 can grow
        // the per-thread CUDA stack and reserve gigabytes across the device.
        const unsigned dst = unsigned(__cvta_generic_to_shared(tile));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                     "fence.proxy.async.shared::cta;" :: "r"(bar) : "memory");
        // Favor new output over input on the direct path. This is an L2 eviction
        // preference, including for maps that a later residual or projection reuses.
        if constexpr (DIRECT) {
            asm volatile("{ .reg .b64 policy; createpolicy.fractional.L2::evict_first.b64 policy, 1.0;\n"
                         "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
                         "[%1], [%2, {0, %3, %4}], [%0], policy; }"
                         :: "r"(bar), "r"(dst), "l"(map), "r"(x), "r"(y) : "memory");
        } else {
            asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                         "[%1], [%2, {0, %3, %4}], [%0];"
                         :: "r"(bar), "r"(dst), "l"(map), "r"(x), "r"(y) : "memory");
        }
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     :: "r"(bar), "n"(BYTES) : "memory");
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

template<bool DIRECT>
__device__ __forceinline__ void store_span_tile(half *tile, const void *map, int x, int y)
{
    // Each thread must publish its shared stores to the asynchronous proxy.
    // Finish all in-place residual reads across the CTA before issuing the store.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned src = unsigned(__cvta_generic_to_shared(tile));
        if constexpr (DIRECT) {
            asm volatile("{ .reg .b64 policy; createpolicy.fractional.L2::evict_last.b64 policy, 1.0;\n"
                         "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint "
                         "[%0, {0, %1, %2}], [%3], policy; }"
                         :: "l"(map), "r"(x), "r"(y), "r"(src) : "memory");
        } else {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {0, %1, %2}], [%3];"
                         :: "l"(map), "r"(x), "r"(y), "r"(src) : "memory");
        }
        asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group.read 0;" ::: "memory");
    }
}

// Shared by the body and the direct 48-to-48 depth-to-space tail.
template<int C, int WR, bool GATED>
__device__ __forceinline__ void span_mma(half *sm, const uint4 *weights, int lane, int row,
                                        uint32_t (&out)[WR][C / 8][2])
{
    constexpr int K = C / 16;
    constexpr int taps = GATED ? 3 : 9;
#pragma unroll taps
    for (int t = 0; t < 9; ++t) {
#pragma unroll
        for (int k = 0; k < K; ++k) {
            uint4 w[K];
#pragma unroll
            for (int j = 0; j < K; ++j) w[j] = __ldg(weights + ((t * K + k) * K + j) * 32 + lane);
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
}
#endif

// Keep maps as kernel parameter 0. Its base and each CUtensorMap must be 64-byte aligned.
template<int C, int WR, bool GATED, bool REVERSE, bool PROJECT, bool DIRECT = false>
__global__ void __launch_bounds__(128) k_span_bulk(
    const __grid_constant__ SpanMaps maps, ConvParams p,
    const uint4 *project_w, const half2 *project_bias)
{
#if __CUDA_ARCH__ == 1200
    __shared__ __align__(8) uint64_t barrier[PROJECT ? 5 : GATED ? 2 : 1];
    constexpr int TH = 4 * WR, N = C / 8;
    extern __shared__ __align__(128) unsigned char raw[];
    half *sm = reinterpret_cast<half *>(raw);
    const int lane = threadIdx.x % 32, row = (threadIdx.x / 32) * WR;
    const int x0 = blockIdx.x * 16;
    const int y0 = (REVERSE ? gridDim.y - 1 - blockIdx.y : blockIdx.y) * TH;
    load_span_tile<(TH + 2) * 18 * C * 2, DIRECT>(sm, &maps.item[0], x0 - 1, y0 - 1, &barrier[0]);
    wait_span_tile(&barrier[0]);

    // The same tap order, K chunks and half accumulators as k_conv3x3.
    uint32_t out[WR][N][2] = {};
    span_mma<C, WR, GATED>(sm, p.w, lane, row, out);
    __syncthreads();
    const int pair = lane % 4;
    if constexpr (GATED)
        load_span_tile<TH * 16 * C * 2, DIRECT>(sm, &maps.item[2], x0, y0, &barrier[1]);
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
        constexpr int K = C / 16;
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
        constexpr int K = C / 16;
        uint32_t result[WR][N][2] = {};
#pragma unroll
        for (int src = 0; src < 4; ++src) {
            // Maps 3, 4 and 5 hold the three external projection sources.
            const int external = src == 0 ? 0 : src == 3 ? 2 : 1;
            if (src != 2) {
                __syncthreads();
                load_span_tile<TH * 16 * C * 2, DIRECT>(sm, &maps.item[3 + external], x0, y0, &barrier[2 + external]);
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
    store_span_tile<DIRECT>(sm, &maps.item[1], x0, y0);
#else
    __trap();
#endif
}

constexpr int tail_w = 960, tail_h = 540;
constexpr int tail_rows = 3, tail_height = 4 * tail_rows;
static_assert(tail_w % 16 == 0 && tail_h % tail_height == 0);
static_assert(sizeof(Span444::tile) == sizeof(CUtensorMap) && offsetof(Span444, tile) == 0);

#if __CUDA_ARCH__ == 1200
// k_post444 with qdiv=1, qmax=65535: round to nearest even, then saturate.
__device__ __forceinline__ uint32_t to_u16(float x)
{
    uint32_t v;
    asm("cvt.rni.sat.u16.f32 %0,%1;" : "=r"(v) : "f"(x));
    return v;
}

__device__ __forceinline__ void store_pair(uint8_t *ptr, uint32_t v)
{
    // A legal 16-bit plane or pitch need not be four-byte aligned.
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0) {
        asm volatile("st.global.b32 [%0],%1;" :: "l"(ptr), "r"(v) : "memory");
    } else {
        reinterpret_cast<uint16_t *>(ptr)[0] = uint16_t(v);
        reinterpret_cast<uint16_t *>(ptr)[1] = uint16_t(v >> 16);
    }
}
#endif

// A 48-channel CRD shuffle gives each lane adjacent pixels of all three
// colors. Keep the half bias rounding before converting the pair to YUV.
__global__ void __launch_bounds__(128) k_tail444(
    const __grid_constant__ Span444 p, aji_csp csp,
    uint8_t *yp, ptrdiff_t ys, uint8_t *cbp, ptrdiff_t cbs, uint8_t *crp, ptrdiff_t crs)
{
#if __CUDA_ARCH__ == 1200
    __shared__ __align__(8) uint64_t barrier;
    extern __shared__ __align__(128) unsigned char raw[];
    half *sm = reinterpret_cast<half *>(raw);
    const int lane = threadIdx.x % 32, row = (threadIdx.x / 32) * tail_rows;
    const int x0 = blockIdx.x * 16, y0 = blockIdx.y * tail_height;
    load_span_tile<(tail_height + 2) * 18 * 48 * 2, true>(sm, &p.tile, x0 - 1, y0 - 1, &barrier);
    wait_span_tile(&barrier);
    uint32_t acc[tail_rows][6][2] = {};
    span_mma<48, tail_rows, false>(sm, static_cast<const uint4 *>(p.weights), lane, row, acc);

    const int pair = lane % 4;
    const auto bias = static_cast<const half2 *>(p.bias);
    half2 bias_pair[6];
#pragma unroll
    for (int j = 0; j < 6; ++j) bias_pair[j] = __ldg(bias + j * 4 + pair);
#pragma unroll
    for (int i = 0; i < tail_rows; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int x = 4 * (x0 + (lane >> 2) + 8 * h) + 2 * (pair & 1);
                const int y = 4 * (y0 + row + i) + 2 * j + (pair >> 1);
                float2 rgb[3];
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    const int n = 2 * c + j;
                    rgb[c] = __half22float2(__hadd2(u2h(acc[i][n][h]), bias_pair[n]));
                }
                uint32_t y2 = 0, u2 = 0, v2 = 0;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float r = e ? rgb[0].y : rgb[0].x;
                    const float g = e ? rgb[1].y : rgb[1].x;
                    const float b = e ? rgb[2].y : rgb[2].x;
                    const float Y = csp.kr * r + (1.0f - csp.kr - csp.kb) * g + csp.kb * b;
                    const float U = (b - Y) / (2.0f * (1.0f - csp.kb));
                    const float V = (r - Y) / (2.0f * (1.0f - csp.kr));
                    y2 |= to_u16(Y * csp.yscale + csp.yoff) << (16 * e);
                    u2 |= to_u16(U * csp.cscale + csp.coff) << (16 * e);
                    v2 |= to_u16(V * csp.cscale + csp.coff) << (16 * e);
                }
                store_pair(yp + y * ys + 2 * x, y2);
                store_pair(cbp + y * cbs + 2 * x, u2);
                store_pair(crp + y * crs + 2 * x, v2);
            }
#else
    __trap();
#endif
}

// Resolve once through cudart so standalone tests do not need to link the driver.
auto span_encoder()
{
    static const auto encode = [] {
        void *fn = nullptr;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault) != cudaSuccess) {
            cudaGetLastError();  // The fallback launch checks the runtime's last error.
            return decltype(&cuTensorMapEncodeTiled)(nullptr);
        }
        return reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(fn);
    }();
    return encode;
}

constexpr int rows_per_warp(int channels, bool gated) { return channels == 48 && !gated ? 4 : 3; }

template<int C, bool GATED, bool PROJECT = false, bool DIRECT = false>
cudaError_t run_span_bulk(const SpanMaps &maps, const dev::ConvParams &p, const Conv3x3 &op, cudaStream_t s,
                          const ConcatConv1x1 *project = nullptr)
{
    constexpr int WR = rows_per_warp(C, GATED), rows = 4 * WR;
    constexpr int bytes = (rows + 2) * 18 * 64 * 2;
    static_assert(bytes >= rows * 16 * 64 * 2 && bytes <= 48 * 1024);
    const uint4 *weights = nullptr;
    const half2 *bias = nullptr;
    if constexpr (PROJECT) {
        weights = static_cast<const uint4 *>(project->w->frag);
        bias = static_cast<const half2 *>(project->w->bias);
    }
    const dim3 grid((p.W + 15) / 16, (p.H + rows - 1) / rows);
    if (op.reverse_tile_rows)
        k_span_bulk<C, WR, GATED, true, PROJECT, DIRECT><<<grid, 128, bytes, s>>>(maps, p, weights, bias);
    else
        k_span_bulk<C, WR, GATED, false, PROJECT, DIRECT><<<grid, 128, bytes, s>>>(maps, p, weights, bias);
    return cudaGetLastError();
}

}  // namespace

bool span_bulk_available()
{
    const char *tile = std::getenv("AJI_NATIVE_CONV_VARIANT");
    if ((tile && *tile) || current_cuda_sm() != 120 || !span_encoder()) return false;
    // A multi-arch build may be using its compute_80 PTX even on an SM120 device.
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, k_span_bulk<64, 3, false, false, false>) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return attr.ptxVersion == 120;
}

static bool encode_span_map(uint64_t *dst, const void *base, int c, int h, int w, int width, int height)
{
    const cuuint64_t dim[] = {unsigned(c), unsigned(w), unsigned(h)};
    const cuuint64_t strides[] = {2ull * c, 2ull * c * w};
    const cuuint32_t step[] = {1, 1, 1};
    const auto encode = span_encoder();
    const cuuint32_t box[] = {unsigned(c), unsigned(width), unsigned(height)};
    alignas(128) CUtensorMap desc{};
    if (encode(&desc, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<void *>(base),
               dim, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
               CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return false;
    std::memcpy(dst, &desc, sizeof(desc));
    return true;
}

bool prepare_span444(Span444 &tail, const Conv3x3 &op, const void *src, int h, int w)
{
    if (w != tail_w || h != tail_h || op.in != Input::NHWC || op.out != Output::DepthToSpace4 ||
        op.cin != 48 || op.cout != 48 || op.gate != Gate::None || op.act != Act::None || op.out_clamp)
        return false;
    // Each 48-channel feature map occupies about 47.5 MiB. Keep the existing
    // path on smaller caches until the combined policy is measured there.
    int device = 0, l2 = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) != cudaSuccess ||
        l2 < (96 << 20))
        return false;
    if (!encode_span_map(tail.tile, src, 48, h, w, 18, tail_height + 2)) return false;
    tail.weights = op.w->frag;
    tail.bias = op.w->bias;
    return true;
}

cudaError_t span444(const Span444 &tail, const aji_frame &out, const aji_csp &csp, cudaStream_t stream)
{
    const dim3 grid(tail_w / 16, tail_h / tail_height);
    constexpr int bytes = (tail_height + 2) * 18 * 128; // swizzled shared pitch
    k_tail444<<<grid, 128, bytes, stream>>>(tail, csp,
        static_cast<uint8_t *>(out.plane[0]), out.stride[0],
        static_cast<uint8_t *>(out.plane[1]), out.stride[1],
        static_cast<uint8_t *>(out.plane[2]), out.stride[2]);
    return cudaGetLastError();
}

ajigraph::PlaneKernel span444_kernel()
{
    static_assert(sizeof(Span444) + sizeof(aji_csp) + 6 * sizeof(void *) <= sizeof(ajigraph::ArgValues));
    return ajigraph::plane_kernel<2, 0, 3>(k_tail444, true, true);
}

bool prepare_span_maps(SpanMaps &maps, const Conv3x3 &op, const Tensors &t, int h, int w,
                       const void *const *features)
{
    const int c = op.cin;
    const bool gated = op.gate == Gate::Tanh1x1;
    const int rows = 4 * rows_per_warp(c, gated);
    auto map = [&](int index, const void *base, int width, int height) {
        return encode_span_map(maps.item[index], base, c, h, w, width, height);
    };
    // CUDA Programming Guide, Asynchronous Data Copies, "Swizzling" (inner dimension):
    // The 48-channel maps transfer 96 bytes per pixel in both directions.
    // Keep the full 128-byte row for the shared layout and count only the
    // payload bytes in each load barrier.
    if (!map(0, t.src, 18, rows + 2) || !map(1, t.dst, 16, rows)) return false;
    if (gated && !map(2, t.resid, 16, rows)) return false;
    if (features)
        for (int i = 0; i < 3; ++i)
            if (!map(3 + i, features[i], 16, rows)) return false;
    return true;
}

cudaError_t span_bulk(const SpanMaps &maps, const Conv3x3 &op, int h, int w, cudaStream_t stream,
                      const ConcatConv1x1 *project, bool direct)
{
    dev::ConvParams p{};
    p.w = static_cast<const uint4 *>(op.w->frag);
    p.bias = static_cast<const half2 *>(op.w->bias);
    p.H = h;
    p.W = w;
    if (op.gate == Gate::None) {
        if (op.cin == 64) return run_span_bulk<64, false>(maps, p, op, stream);
        if (direct) return run_span_bulk<48, false, false, true>(maps, p, op, stream);
        return run_span_bulk<48, false>(maps, p, op, stream);
    }
    p.watt = static_cast<const uint4 *>(op.att->frag);
    p.batt = static_cast<const half2 *>(op.att->bias);
    if (project) {
        if (op.cin == 64) return run_span_bulk<64, true, true>(maps, p, op, stream, project);
        if (direct) return run_span_bulk<48, true, true, true>(maps, p, op, stream, project);
        return run_span_bulk<48, true, true>(maps, p, op, stream, project);
    }
    if (op.cin == 64) return run_span_bulk<64, true>(maps, p, op, stream);
    if (direct) return run_span_bulk<48, true, false, true>(maps, p, op, stream);
    return run_span_bulk<48, true>(maps, p, op, stream);
}

}  // namespace ajinative

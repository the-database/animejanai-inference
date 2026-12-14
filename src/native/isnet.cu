// Native executor for the exact IS-Net IS export verified in aji_analysis.cpp.
// Every intermediate is square. Convs use AJI's tensor-core kernels. ReLU
// folds into the convolution and a resize feeds either a concat or the mask.
#include "native/isnet.h"
#include "core/env_switch.h"
#include "native/gconv.h"
#include "native/gconv.cuh"
#include "native/device.h"
#include "native/lifetime_plan.h"
#include "native/onnx_read.h"
#include <cuda_fp16.h>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <stdexcept>

namespace ajinative {
namespace {
void check(cudaError_t status)
{
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

constexpr int threads = 256;
int blocks(int count) { return (count + threads - 1) / threads; }

__global__ void to_half(const float *src, half *dst, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

// A 3x3 dilation d samples the same (x mod d, y mod d) phase at every tap.
// Tile the phases into one image with zero gutters between tiles. One plain
// 3x3 convolution now covers all d*d phases, including their zero padding.
template<bool unpack>
__global__ void phases(const uint4 *src, uint4 *dst, int side, int groups, int d)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= side * side * groups) return;
    const int x = (i / groups) % side, y = i / groups / side;
    const int pitch = side / d + 1;
    const int px = (x % d) * pitch + x / d, py = (y % d) * pitch + y / d;
    const int j = (py * (side + d - 1) + px) * groups + i % groups;
    if (unpack) dst[i] = src[j];
    else dst[j] = src[i];
}

__global__ void pool2(const half2 *src, half2 *dst, int side, int groups)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= side * side * groups) return;
    const int x = i / groups % side, y = i / groups / side;
    const int j = (y * 4 * side + 2 * x) * groups + i % groups;
    const int k = j + 2 * side * groups;
    dst[i] = __hmax2(__hmax2(src[j],src[j+groups]), __hmax2(src[k],src[k+groups]));
}

__global__ void add(const half2 *a, const half2 *b, half2 *dst, int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = __hadd2(a[i],b[i]);
}

// ONNX Resize, pytorch_half_pixel, scale 2. The closest pixel contributes
// 3/4 on each axis. Clamp samples along the source border.
__device__ float interpolate(float a, float b, float c, float d)
{
    return (9*a + 3*(b+c) + d) * (1.f/16);
}

__device__ float up2(const half *src, int x, int y, int side, int stride)
{
    const int x0 = x/2, y0 = y/2;
    const int x1 = min(side-1, max(0, x0 + (x%2 ? 1 : -1)));
    const int y1 = min(side-1, max(0, y0 + (y%2 ? 1 : -1)));
    const float a = __half2float(src[(y0*side+x0)*stride]);
    const float b = __half2float(src[(y0*side+x1)*stride]);
    const float c = __half2float(src[(y1*side+x0)*stride]);
    const float d = __half2float(src[(y1*side+x1)*stride]);
    return interpolate(a, b, c, d);
}

// All concatenations in the pinned graph join equal, aligned channel groups.
// Copy eight channels from each input and reuse the resize coordinates.
struct alignas(16) Half8 { half v[8]; };

__global__ void concat(const Half8 *a, const Half8 *b, Half8 *out, int side, int groups, bool scale)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= side * side * groups) return;
    const int p = i / groups, c = i % groups;
    const int dst = i + p * groups;
    out[dst + groups] = b[i];
    if (!scale) {
        out[dst] = a[i];
        return;
    }
    const int x = p % side, y = p / side, src_side = side / 2;
    const int x0 = x/2, y0 = y/2;
    const int x1 = min(src_side-1, max(0, x0 + (x%2 ? 1 : -1)));
    const int y1 = min(src_side-1, max(0, y0 + (y%2 ? 1 : -1)));
    const Half8 q00 = a[(y0*src_side+x0)*groups+c];
    const Half8 q01 = a[(y0*src_side+x1)*groups+c];
    const Half8 q10 = a[(y1*src_side+x0)*groups+c];
    const Half8 q11 = a[(y1*src_side+x1)*groups+c];
    Half8 result;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        result.v[j] = __float2half(interpolate(q00.v[j], q01.v[j], q10.v[j], q11.v[j]));
    out[dst] = result;
}

__global__ void finish_mask(const half *logits, float *mask)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Last 3x3 convolution writes one logit per 16-channel padded pixel.
    mask[i] = 1.f/(1.f+expf(-up2(logits,i%1024,i/1024,512,16)));
}

// Small feature maps need more independent blocks. One warp computes 16 pixels
// by 16 output channels without splitting the FP32 sum. Read dilated taps
// directly, keeping gconv's 64-channel chunk, tap and K-fragment order.
constexpr int pixel_stride = 64 + 8;  // Shared memory padding for ldmatrix.

__global__ void __launch_bounds__(32) warp_conv(const half *__restrict__ in, half *__restrict__ out,
    const uint4 *__restrict__ weights, const half2 *__restrict__ bias, int side,
    int cin, int cout, int d, bool relu)
{
#if AJI_GCONV_ARCH_OK
    extern __shared__ __align__(16) unsigned char smem[];
    half *sm = reinterpret_cast<half *>(smem);
    const int lane = threadIdx.x, row = blockIdx.y, x0 = blockIdx.x*16, c0 = blockIdx.z*16;
    const int wide = 16 + 2*d, pitch = wide * pixel_stride;

    // Each group of eight lanes copies one pixel. At d <= 8 the row plus
    // both halos fits in eight rounds of four pixels. Zero-fill the border.
    auto prefetch = [&](int slot, int y, int ch) {
        const bool valid = unsigned(y) < unsigned(side) && ch < cin;
        const int k = (lane % 8) * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int sx = j*4 + lane/8, x = x0 - d + sx;
            if (j < 4 || sx < wide) {
                const bool ok = valid && unsigned(x) < unsigned(side);
                gdev::g_cp16(sm + slot*pitch + sx*pixel_stride + k,
                             ok ? in + (y*side+x)*cin + ch+k : in, ok ? 16 : 0);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    // Packed [output chunk of 64][tap][K/16][output tile of 16][lane].
    const int ktiles = cin/16;
    weights += ((c0/64)*9*ktiles*4 + (c0%64)/16)*32 + lane;
    float sums[2][4] = {};
    prefetch(0, row-d, 0);
    int slot = 0;
#pragma unroll 1
    for (int ch = 0; ch < cin; ch += 64) {
#pragma unroll 1
        for (int dy = 0; dy < 3; ++dy) {
            // Overlap the next row with this one, wrapping to the next chunk.
            prefetch(1-slot, dy == 2 ? row-d : row+d*dy, dy == 2 ? ch+64 : ch);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncwarp();
            const half *a0 = sm + slot*pitch + (lane&15)*pixel_stride + (lane>>4)*8;
#pragma unroll
            for (int dx = 0; dx < 3; ++dx) {
#pragma unroll
                for (int kc = 0; kc < 4; ++kc) {
                    uint32_t a[4];
                    gdev::g_ldsm_x4(a, a0 + dx*d*pixel_stride + kc*16);
                    const int tile = (3*dy+dx)*ktiles + ch/16 + kc;
                    const uint4 b = __ldg(weights + tile*4*32);
                    gdev::g_mma32(sums[0], a, b.x, b.y);
                    gdev::g_mma32(sums[1], a, b.z, b.w);
                }
            }
            __syncwarp();  // All lanes have finished reading this slot.
            slot = 1-slot;
        }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const int c = c0 + n*8 + (lane&3)*2;
        const float2 b = __half22float2(bias[c/2]);
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const int x = x0 + (lane>>2) + pair*8;
            half2 v = __floats2half2_rn(sums[n][pair*2] + b.x, sums[n][pair*2+1] + b.y);
            if (relu) v = __hmax2(v, __float2half2_rn(0));
            *reinterpret_cast<half2 *>(out + (row*side+x)*cout + c) = v;
        }
    }
#endif
}

struct Tensor {
    int side = 0, channels = 0, first = 0, last = 0;
    void *ptr = nullptr;
    half *data() const { return static_cast<half *>(ptr); }
    half2 *pairs() const { return static_cast<half2 *>(ptr); }
    int size() const { return side*side*channels; }
};

struct Step {
    enum Kind { Conv, Pool, Concat, Add } kind;
    Tensor *a = nullptr, *b = nullptr, *out = nullptr;
    GWeights weights;
    GConvArgs args;
    int variant = 0, dilation = 1;
    bool warp = false;
    void *tiled = nullptr, *result = nullptr;
    ~Step() { if (weights.frag) grelease(weights); }
};
} // namespace

struct ISNet::Plan {
    // Keep tensor pointers and arena binding locations stable while lowering.
    std::deque<Tensor> tensors;
    std::deque<Step> steps;
    Tensor *logits = nullptr;
    void *arena = nullptr;
    cudaGraphExec_t replay = nullptr;
    bool capture = false;
    const float *captured_input = nullptr;
    float *captured_mask = nullptr;
    void enqueue(const float *input, float *mask, cudaStream_t stream);
    ~Plan() {
        if (replay) cudaGraphExecDestroy(replay);
        if (arena) cudaFree(arena);
    }
};

ISNet::~ISNet() = default;

ISNet::ISNet(const std::vector<char> &model, aji_observer_cancel_fn cancel, void *opaque)
    : plan(std::make_unique<Plan>())
{
    OnnxGraph graph;
    std::string error;
    if (!parse_onnx(model.data(), model.size(), &graph, &error)) throw std::runtime_error(error);
    // The hash gate fixes the topology, strides, resize modes and inputs.
    auto &ts = plan->tensors;
    auto &steps = plan->steps;
    ts.push_back({1024, 3});
    std::map<std::string,Tensor *> values{{"img", &ts.front()}};
    LifetimePlan memory;
    const bool sm120 = current_cuda_sm() == 120;
    plan->capture = sm120 && ajicore::env_switch(std::getenv("AJI_NO_GRAPH")) != ajicore::EnvSwitch::On;
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
        if (cancel && cancel(opaque)) throw std::runtime_error("Analysis setup cancelled.");
        const auto &n = graph.nodes[i];
        Tensor *a = values.at(n.in[0]);
        const int index = static_cast<int>(steps.size());
        a->last = index;
        if (n.op == "Resize") {
            values[n.out[0]] = a; // The consumer performs the 2x resize.
            continue;
        }
        if (n.op == "Sigmoid") {
            plan->logits = a;
            break;
        }
        auto &op = steps.emplace_back();
        op.a = a;
        auto &out = ts.emplace_back();
        op.out = &out;
        out.first = out.last = index;
        out.side = a->side;
        out.channels = a->channels;
        if (n.op == "Conv") {
            op.kind = Step::Conv;
            onnxread::Conv c;
            const auto &w = graph.inits.at(n.in[1]);
            c.cout = int(w.dims[0]);
            c.cin = int(w.dims[1]);
            if (c.cin != a->channels || !w.floats(&c.w) || !graph.inits.at(n.in[2]).floats(&c.b))
                throw std::runtime_error("Invalid native IS-Net weights.");
            out.channels = onnxread::pad16(c.cout);
            const auto packed = onnxread::conv_taps(c,nullptr);
            check(gupload(op.weights,packed.data(),c.b.data(),c.cin,onnxread::pad16(c.cin),c.cout,out.channels));
            auto &g = op.args;
            g.nchw = (i == 0);
            g.stride = g.nchw ? 2 : 1;
            g.acc32 = !g.nchw;
            out.side /= g.stride;
            const auto *dilations = n.attr("dilations");
            if (!dilations || dilations->ints.size() != 2 || dilations->ints[0] != dilations->ints[1] ||
                dilations->ints[0] < 1 || a->side % dilations->ints[0] != 0)
                throw std::runtime_error("Invalid native IS-Net dilation.");
            const int d = op.dilation = int(dilations->ints[0]);
            g.IH = g.IW = a->side + d - 1;
            g.H = g.W = out.side + d - 1;
            g.src_stride = g.nchw ? a->side*a->side : a->channels;
            g.dst_stride = out.channels;
            if (i + 1 < graph.nodes.size() && graph.nodes[i+1].op == "Relu") {
                g.act = GAct::Relu;
                ++i;
            }
            if (!gsupported(op.weights,g,&error)) throw std::runtime_error(error);
            op.variant = gvariant_for(op.weights,g);
            // The native table uses 64-channel chunks for variants 0-5
            // on these shapes. Keep the same K order as the existing kernel.
            op.warp = sm120 && g.acc32 && a->side <= 64 && a->side % 16 == 0 &&
                      d <= 8 && a->channels % 64 == 0 && op.weights.coutp == 64 && op.variant < 6;
            if (d > 1 && !op.warp) {
                memory.add(&op.tiled, 2*g.IH*g.IW*a->channels, {{index,index}});
                memory.add(&op.result, 2*g.H*g.W*out.channels, {{index,index}});
            }
        } else if (n.op == "MaxPool") {
            op.kind = Step::Pool;
            out.side /= 2;
        } else if (n.op == "Concat" || n.op == "Add") {
            op.b = values.at(n.in[1]);
            op.b->last = index;
            op.kind = n.op == "Concat" ? Step::Concat : Step::Add;
            out.side = op.b->side;
            if (op.kind == Step::Concat) {
                if (a->channels != op.b->channels || a->channels % 8)
                    throw std::runtime_error("Invalid native IS-Net concatenation.");
                out.channels += op.b->channels;
            }
        } else throw std::runtime_error("Unsupported native IS-Net operation.");
        values[graph.nodes[i].out[0]] = &out;
    }
    if (!plan->logits) throw std::runtime_error("Missing native IS-Net output.");
    for (auto &t : ts) memory.add(&t.ptr,t.size()*sizeof(half),{{t.first,t.last}});
    check(cudaMalloc(&plan->arena,memory.arrange()));
    memory.bind(plan->arena);
}

void ISNet::Plan::enqueue(const float *input, float *mask, cudaStream_t stream)
{
    const Tensor &first = tensors.front();
    to_half<<<blocks(first.size()),threads,0,stream>>>(input,first.data(),first.size());
    check(cudaGetLastError());
    for (const auto &op : steps) {
        const auto &a = *op.a, &out = *op.out;
        const int n = out.size();
        switch (op.kind) {
        case Step::Conv: {
            auto g = op.args;
            if (op.warp) {
                const int d = op.dilation;
                const dim3 grid(a.side / 16, a.side, out.channels / 16);
                const size_t shared = 2 * (16 + 2*d) * pixel_stride * sizeof(half);
                warp_conv<<<grid, 32, shared, stream>>>(a.data(), out.data(),
                    static_cast<const uint4 *>(op.weights.frag), static_cast<const half2 *>(op.weights.bias),
                    a.side, a.channels, out.channels, d, g.act == GAct::Relu);
                break;
            }
            g.src = a.ptr;
            g.dst = out.ptr;
            if (op.dilation > 1) {
                check(cudaMemsetAsync(op.tiled,0,2*g.IH*g.IW*a.channels,stream));
                phases<false><<<blocks(a.size()/8),threads,0,stream>>>(
                    (const uint4 *)a.ptr,(uint4 *)op.tiled,a.side,a.channels/8,op.dilation);
                check(cudaGetLastError());
                g.src = op.tiled;
                g.dst = op.result;
            }
            check(glaunch(op.weights,g,op.variant,stream));
            if (op.dilation > 1)
                phases<true><<<blocks(n/8),threads,0,stream>>>(
                    (const uint4 *)op.result,(uint4 *)out.ptr,out.side,out.channels/8,op.dilation);
            break;
        }
        case Step::Pool:
            pool2<<<blocks(n/2),threads,0,stream>>>(a.pairs(),out.pairs(),out.side,out.channels/2);
            break;
        case Step::Concat:
            concat<<<blocks(n/16),threads,0,stream>>>(static_cast<const Half8 *>(a.ptr),
                static_cast<const Half8 *>(op.b->ptr), static_cast<Half8 *>(out.ptr),
                out.side, a.channels/8, a.side != out.side);
            break;
        case Step::Add:
            add<<<blocks(n/2),threads,0,stream>>>(a.pairs(),op.b->pairs(),out.pairs(),n/2);
            break;
        }
        check(cudaGetLastError());
    }
    finish_mask<<<1024*1024/threads,threads,0,stream>>>(logits->data(),mask);
    check(cudaGetLastError());
}

void ISNet::run(const float *input, float *mask, cudaStream_t stream)
{
    // Only the fixed IS-Net body uses the graph. Source planes, crops and
    // the readback stay outside it. The observer owns both device buffers.
    if (plan->capture) {
        plan->capture = false;
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            cudaGraph_t graph = nullptr;
            try {
                plan->enqueue(input, mask, stream);
            } catch (...) {
                cudaStreamEndCapture(stream, &graph);
                if (graph) cudaGraphDestroy(graph);
                throw;
            }
            const auto status = cudaStreamEndCapture(stream, &graph);
            cudaGraphExec_t replay = nullptr;
            if (status == cudaSuccess && graph && cudaGraphInstantiate(&replay, graph, 0) == cudaSuccess) {
                plan->replay = replay;
                plan->captured_input = input;
                plan->captured_mask = mask;
            }
            if (graph) cudaGraphDestroy(graph);
        }
        if (!plan->replay) cudaGetLastError();
    }
    if (plan->replay && input == plan->captured_input && mask == plan->captured_mask)
        check(cudaGraphLaunch(plan->replay, stream));
    else
        plan->enqueue(input, mask, stream);
}
} // namespace ajinative

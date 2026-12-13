// Native executor for the exact IS-Net IS export verified in aji_analysis.cpp.
// Every intermediate is square. Convs use AJI's tensor-core kernels. ReLU
// folds into the convolution and a resize feeds either a concat or the mask.
#include "native/isnet.h"
#include "native/gconv.h"
#include "native/lifetime_plan.h"
#include "native/onnx_read.h"
#include <cuda_fp16.h>
#include <cmath>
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
__device__ float up2(const half *src, int x, int y, int side, int stride)
{
    const int x0 = x/2, y0 = y/2;
    const int x1 = min(side-1, max(0, x0 + (x%2 ? 1 : -1)));
    const int y1 = min(side-1, max(0, y0 + (y%2 ? 1 : -1)));
    const float a = __half2float(src[(y0*side+x0)*stride]);
    const float b = __half2float(src[(y0*side+x1)*stride]);
    const float c = __half2float(src[(y1*side+x0)*stride]);
    const float d = __half2float(src[(y1*side+x1)*stride]);
    return (9*a + 3*(b+c) + d) * (1.f/16);
}

__global__ void concat(const half *a, const half *b, half *out, int side, int ca, int cb, bool scale)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= side * side * (ca+cb)) return;
    const int p = i/(ca+cb), c = i%(ca+cb);
    if (c >= ca) out[i] = b[p*cb + c-ca];
    else if (scale) out[i] = __float2half(up2(a+c,p%side,p/side,side/2,ca));
    else out[i] = a[p*ca+c];
}

__global__ void finish_mask(const half *logits, float *mask)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Last 3x3 convolution writes one logit per 16-channel padded pixel.
    mask[i] = 1.f/(1.f+expf(-up2(logits,i%1024,i/1024,512,16)));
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
    ~Plan() { if (arena) cudaFree(arena); }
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
            if (d > 1) {
                memory.add(&op.tiled, 2*g.IH*g.IW*a->channels, {{index,index}});
                memory.add(&op.result, 2*g.H*g.W*out.channels, {{index,index}});
            }
            if (i + 1 < graph.nodes.size() && graph.nodes[i+1].op == "Relu") {
                g.act = GAct::Relu;
                ++i;
            }
            if (!gsupported(op.weights,g,&error)) throw std::runtime_error(error);
            op.variant = gvariant_for(op.weights,g);
        } else if (n.op == "MaxPool") {
            op.kind = Step::Pool;
            out.side /= 2;
        } else if (n.op == "Concat" || n.op == "Add") {
            op.b = values.at(n.in[1]);
            op.b->last = index;
            op.kind = n.op == "Concat" ? Step::Concat : Step::Add;
            out.side = op.b->side;
            if (op.kind == Step::Concat) out.channels += op.b->channels;
        } else throw std::runtime_error("Unsupported native IS-Net operation.");
        values[graph.nodes[i].out[0]] = &out;
    }
    if (!plan->logits) throw std::runtime_error("Missing native IS-Net output.");
    for (auto &t : ts) memory.add(&t.ptr,t.size()*sizeof(half),{{t.first,t.last}});
    check(cudaMalloc(&plan->arena,memory.arrange()));
    memory.bind(plan->arena);
}

void ISNet::run(const float *input, float *mask, cudaStream_t stream)
{
    const Tensor &first = plan->tensors.front();
    to_half<<<blocks(first.size()),threads,0,stream>>>(input,first.data(),first.size());
    check(cudaGetLastError());
    for (const auto &op : plan->steps) {
        const auto &a = *op.a, &out = *op.out;
        const int n = out.size();
        switch (op.kind) {
        case Step::Conv: {
            auto g = op.args;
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
            concat<<<blocks(n),threads,0,stream>>>(a.data(),op.b->data(),out.data(),out.side,
                                                  a.channels,op.b->channels,a.side != out.side);
            break;
        case Step::Add:
            add<<<blocks(n/2),threads,0,stream>>>(a.pairs(),op.b->pairs(),out.pairs(),n/2);
            break;
        }
        check(cudaGetLastError());
    }
    finish_mask<<<1024*1024/threads,threads,0,stream>>>(plan->logits->data(),mask);
    check(cudaGetLastError());
}
} // namespace ajinative

/*
 * native/lower.h — turn an ONNX graph into a plan of fused native kernel launches, or say why not.
 *
 * Lowering works op by op on the graph's data path (the tensors computed from the model input;
 * shape-only plumbing such as Shape/Gather/Concat-of-sizes is ignored) and folds what follows
 * each Conv into that Conv:
 *   - Relu / PRelu / LeakyRelu / SiLU (Sigmoid x Mul) after a conv -> its activation;
 *   - SPAN gates on a conv output o with the block input x:
 *       Mul(Add(x, o), Tanh(Conv1x1(o)))           -> Gate::Tanh1x1 (SPANF3)
 *       Mul(Add(o, x), Sub(Sigmoid(o), 0.5))        -> Gate::SigmoidHalf (SPAN)
 *       Add(x, o)                                   -> Gate::Residual;
 *   - Conv1x1(Concat(f1..fn)), n = 2..4             -> the concat kernel;
 *   - the model input, optionally normalized per channel by constants (Sub / Add / Mul / Div,
 *     as SPAN's (x - mean) * 255) and pixel-unshuffled (Reshape/Transpose/Reshape or
 *     SpaceToDepth), into the first conv: the normalization is applied where that conv loads
 *     the input, so its zero padding stays zero in normalized space;
 *   - DepthToSpace (CRD or DCR, by 1 to 4, or a last conv of 3 channels as the output itself)
 *     after the last conv, optionally plus the nearest-upsampled model input (SRVGG's skip: a
 *     Resize that is pixel replication, nearest_replicates in onnx_graph.h) and a final
 *     Clip(0, 1), into the output;
 *   - SPANF3's full-resolution tail, Conv3x3(Concat(Resize(f), x)) with f a feature map at the
 *     pixel-unshuffled resolution, the Resize bilinear 2x (linear, half_pixel or
 *     pytorch_half_pixel) and x the model input (either order) -> a conv with an UpConcat input
 *     at the input resolution (res 2), and the convs after it there too.
 * Casts between float types, Identity / Dropout, and Pad / Slice used to align the input to the unshuffle factor
 * and crop the output back, pass through (the executor then requires aligned sizes). Any other
 * op on the data path refuses the model. Host only.
 */
#ifndef AJI_NATIVE_LOWER_H
#define AJI_NATIVE_LOWER_H

#include <cstdint>
#include <string>
#include <vector>

#include "native/onnx_graph.h"
#include "native/ops.h"

namespace ajinative {

// Conv weights as the kernels take them: w is [taps][cin][cout] fp16 bits.
struct PlanWeights {
    int taps = 0, cin = 0, cout = 0;
    std::vector<uint16_t> w;
    std::vector<float> bias;   // cout
    std::vector<float> slope;  // cout (PReLU / LeakyReLU), else empty
};

// Tensor ids: >= 0 feature maps (NHWC fp16 at the resolution of the step writing them,
// Plan::channels[id] channels), or the model input / output (NCHW fp16 RGB).
constexpr int kModelInput = -2, kModelOutput = -3;

struct PlanStep {
    enum Kind { CONV = 0, CONCAT = 1 } kind = CONV;
    // CONV: values of Input / Act / Gate / Output (native/ops.h)
    int in = 0, act = 0, gate = 0, out = 0;
    int cin = 0, cout = 0;
    // The step runs at res times the plan's conv resolution: 1, or 2 for the steps after an
    // UpConcat input (SPANF3's full-resolution tail: the model input's resolution). Its NHWC
    // output is a feature map at that resolution.
    int res = 1;
    PlanWeights w, att;
    int src = -1, resid = -1, dst = -1;
    // CONV reading the model input: it is (x - in_mean[c]) * in_scale[c] (Plan's normalization)
    bool in_norm = false;
    float in_mean[3] = {0.f, 0.f, 0.f}, in_scale[3] = {1.f, 1.f, 1.f};
    // CONV writing the model output: clamp it to [0, 1] (a final Clip(0, 1))
    bool out_clamp = false;
    // CONCAT: 1x1 over the concat of nsrc feature maps of c channels each. CONV with an UpConcat
    // input: src is the half-resolution feature map, c its model channels (the first c of the
    // conv's inputs; the RGB input follows them, cin = c + 3)
    int c = 0, nsrc = 0;
    int srcs[4] = {-1, -1, -1, -1};
};

struct Plan {
    std::vector<PlanStep> steps;
    std::vector<int> channels;   // per feature id
    std::vector<int> model_channels;  // the model's own, when narrower ones were widened to a kernel width (else empty)
    int unshuffle = 1;           // the input is pixel-unshuffled by this before the first conv
    int depth_to_space = 1;      // output / conv resolution: the last conv's depth-to-space times its res
    bool aligned_only = false;   // the graph pads/crops to the unshuffle factor: sizes must be multiples
    bool fp32_weights = false;   // the model was exported in fp32 (the kernels compute in fp16)
    bool in_norm = false;        // the input is normalized per channel (the steps reading it carry it)
    bool out_clamp = false;      // the output is clamped to [0, 1] (the output step carries it)
    // output = input * depth_to_space / unshuffle
};

// The feature widths the backends' conv kernels are built for (native/conv.cu's kConv and kConcat;
// the Vulkan shaders): a narrower feature map is widened to the next one with zero weights.
inline const std::vector<int> &kernel_widths_vulkan()
{
    static const std::vector<int> w = {32, 48, 64};
    return w;
}
inline const std::vector<int> &kernel_widths_cuda()
{
    static const std::vector<int> w = {24, 32, 48, 64};
    return w;
}

bool lower(const OnnxGraph &g, Plan *plan, std::string *why, const std::vector<int> &widths = kernel_widths_vulkan());

// One line for the log, e.g. "18 kernels, 48 ch, pixel-unshuffle 2, depth-to-space 4".
std::string describe(const Plan &plan);
std::string describe(const Plan &plan, size_t kernel_count);

}  // namespace ajinative

#endif

/*
 * native/layout.h — the backend-neutral half of instantiating a lowered model (native/lower.h)
 * for one input size: the size checks, each step's channel padding, and the feature buffers
 * (one per live tensor, a buffer reused once its tensor's last reader has run). Host only: the
 * CUDA executor (native/executor) allocates and uploads from it, and so can any other backend.
 */
#ifndef AJI_NATIVE_LAYOUT_H
#define AJI_NATIVE_LAYOUT_H

#include <cstddef>
#include <string>
#include <vector>

#include "native/lower.h"

namespace ajinative {

struct Layout {
    int u = 1;                      // the plan's pixel-unshuffle factor
    int W = 0, H = 0;               // the conv resolution (input / u)
    int out_w = 0, out_h = 0;       // the model output (W, H times depth-to-space)
    // Per plan step, the padded channel counts its weights are packed to. A conv reading the
    // NCHW model input pads cin to 16, a depth-to-space 2 output (12 channels) pads cout to 16;
    // concats and attention weights are not padded.
    std::vector<int> cin_pad, cout_pad;
    // Per feature id (Plan::channels), the buffer that holds it, or -1 if no step writes it.
    std::vector<int> buffer;
    // Physical bytes per buffer, in the order buffers are first needed.
    std::vector<size_t> buffer_bytes;

    // Can these two feature slots hold the input and output NCHW FP16 frames?
    bool fits_rgb(int input, int output) const
    {
        return input >= 0 && output >= 0 && buffer[input] >= 0 && buffer[output] >= 0 &&
               buffer_bytes[buffer[input]] >= size_t(3) * W * H * u * u * 2 &&
               buffer_bytes[buffer[output]] >= size_t(3) * out_w * out_h * 2;
    }
};

// Fails (false, *why says why) for an empty plan or a size the plan can't take.
bool layout(const Plan &plan, int in_w, int in_h, Layout *out, std::string *why);

// Apply once to a fresh CUDA layout. Only slots used exclusively by packed maps can shrink.
// In-place gates and four-input projections read a dying FP16 map before overwriting its pixels.
void reuse_cuda_gate_buffers(const Plan &plan, Layout &layout, const std::vector<bool> &packed = {});

}  // namespace ajinative

#endif

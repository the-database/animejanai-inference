/*
 * native/rvsr.h — recurrent video models on native kernels: traiNNer-redux's RecurrentWrapper
 * (recurrent_wrapper_arch) around any native SISR backbone the wrapper can split (FDAT, HAT, DAT,
 * and the lowered SPANF3: native/recbackbone.h), as scripts/onnx/export_recurrent_onnx.py exports
 * its streaming step.
 *
 * Per frame: a 3-level flow pyramid of the frame (kept as the next frame's anchor), a coarse-to-fine
 * flow from the anchor (the previous frame) to this one, the hidden state warped to this frame and
 * gated by an occlusion-aware reset gate, fused into the backbone's shallow features, the backbone's
 * body and upsampler, and a ConvGRU update of the hidden state from the deep features. The hidden state
 * lives at the backbone's trunk size (half the frame with the pixel-unshuffle trunk, else the frame).
 *
 * The state (previous frame, its pyramid, the hidden state) lives in the model. step() with reset
 * starts a new shot (hidden state zero: the output is then the backbone's own SISR output); a frame the
 * caller reuses the previous output for (a held frame) is simply not stepped, which leaves the state as
 * it was. Frames are fp16 [3][h][w] at the size create() was given (a multiple of 32); the hidden state
 * is masked to the valid vw x vh corner (the real picture before padding). Output fp16 [3][S h][S w], S = scale().
 */
#ifndef AJI_NATIVE_RVSR_H
#define AJI_NATIVE_RVSR_H

#include <memory>
#include <string>

#include <cuda_runtime.h>

namespace ajinative {

struct OnnxGraph;

class RecNet {
public:
    virtual ~RecNet() = default;
    // next: the frame the following step() will take (not a reset), or null. Its encoder and flow then run
    // beside this frame's backbone on a second stream, and the following step skips them.
    virtual cudaError_t step(const void *in, const void *next, void *out, bool reset, cudaStream_t s) = 0;
    virtual int scale() const = 0;
    virtual std::string describe() const = 0;
    virtual size_t device_bytes() const = 0;

    // w, h: the padded frame size (multiples of 32); vw, vh: the picture inside it.
    static std::unique_ptr<RecNet> create(const OnnxGraph &g, int w, int h, int vw, int vh, cudaStream_t s, std::string *why);
};

}  // namespace ajinative

#endif

/*
 * native/recbackbone.h — an SISR model on native kernels as the backbone of a recurrent wrapper
 * (native/rvsr.h): its run split at the two points traiNNer-redux's RecurrentWrapper uses,
 *   shallow  = extract_features(x)      (the input normalisation and conv_first)
 *   deep     = forward_body(shallow)    (the body, conv_after and the shallow residual)
 *   y        = forward_tail(deep, x)    (the upsampler)
 * The wrapper fuses its hidden state into the shallow features in place (feat()) between the first
 * two, and reads the deep features (deep()) between the last two. Both are NHWC fp16 at the trunk
 * size (the frame / trunk_stride()) with feat_stride() halfs per pixel, the channels past
 * channels() zero.
 *
 * Families: FDAT, HAT and DAT (their native/imgnet builders) and the lowered conv nets (SPAN,
 * SPANF3: native/lower + native/executor, tuned as the video path tunes them).
 */
#ifndef AJI_NATIVE_RECBACKBONE_H
#define AJI_NATIVE_RECBACKBONE_H

#include <memory>
#include <string>

#include <cuda_runtime.h>

namespace ajinative {

struct OnnxGraph;

class RecBackbone {
public:
    virtual ~RecBackbone() = default;
    virtual int channels() const = 0;
    virtual int feat_stride() const = 0;
    virtual int trunk_stride() const = 0;
    virtual int scale() const = 0;
    // One frame at the size built for: in fp16 [3][h][w] -> feat()
    virtual cudaError_t rec_shallow(const void *in, cudaStream_t s) = 0;
    // feat() -> deep()
    virtual cudaError_t rec_body(cudaStream_t s) = 0;
    // deep() -> out fp16 [3][scale h][scale w]
    virtual cudaError_t rec_tail(void *out, cudaStream_t s) = 0;
    virtual void *feat() = 0;
    virtual const void *deep() = 0;
    virtual std::string rec_describe() const = 0;
    virtual size_t rec_device_bytes() const = 0;

    // The backbone of a w x h SISR graph (as recurrent_backbone_graph() gives it), or null and why.
    static std::unique_ptr<RecBackbone> create(const OnnxGraph &sisr, int w, int h, cudaStream_t s, std::string *why);
};

// The SISR graph inside a recurrent step export (export_recurrent_onnx.py): x_t -> y_t with the
// hidden-state fusion (the Add of /fuse_in/Conv into the shallow features) taken out, so the
// family builders and the lowering see the backbone as its own SISR export.
bool recurrent_backbone_graph(const OnnxGraph &g, OnnxGraph *sisr, std::string *why);

}  // namespace ajinative

#endif

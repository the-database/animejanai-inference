/*
 * native/vidnet.h — temporal (multi-frame) video models on native kernels, for libaji's temporal
 * stages (aji_trt): today TFDAT (bndl animefilm: per-neighbour flow alignment, temporal fusion,
 * the FDAT body) and TemporalFix (pifroggi's temporal stabiliser, same-size output). create()
 * recognises the model from its ONNX graph and builds it for one padded frame size; anything else
 * is refused with a reason and the caller builds a TensorRT engine.
 * run() takes the stage's model input (fp16 [3 * frames][h][w], frames oldest first) and writes
 * its output (fp16 [3][scale * h][scale * w]).
 * Models whose per-frame work does not depend on the frame's place in the window (TemporalFix's
 * encoder) can also keep it per frame: cache_entries() > 0 slots, encode() fills one from a frame
 * (fp16 [3][h][w]), and run_cached() runs a window from the slots that sel (on the device, one per
 * window position, oldest first) names. Which frame is in which slot is the caller's bookkeeping.
 * Recurrent models (traiNNer-redux's RVSR: rec_lookahead() >= 0) carry a memory from frame to frame instead
 * of reading a past window: run_rec() steps the model to the next output frame (see RecStep). Their declared
 * frame count is 2 max(k, 1) + 1 for look-ahead k, so the stage's radius covers the frames they read ahead.
 */
#ifndef AJI_NATIVE_VIDNET_H
#define AJI_NATIVE_VIDNET_H

#include <cstdint>
#include <memory>
#include <string>

#include <cuda_runtime.h>

namespace ajinative {

struct OnnxGraph;

// One recurrent step (VidNet::run_rec): the output frame and the frames after it the model reads ahead, as the
// stage's ring holds them (3 fp16 planes at vw x vh; the model pads them). gen: the ring store that put the frame
// there (never reused), which keys the model's per-frame work. cont: the model's memory continues from the last
// frame it stepped (no seek, no gap, no reset since); without it the frame starts a new scene. The scene metrics
// (device floats, against the frame before) of the frames since the last step (cut_cur) and of the look-ahead
// frames (cut_fut[i]: frame i + 1 after the output) decide resets on the device: a metric above thr (> 0) is a cut.
constexpr int kRecMaxAhead = 4, kRecMaxCuts = 40;
struct RecStep {
    const void *cur = nullptr;
    uint64_t cur_gen = 0;
    const void *fut[kRecMaxAhead] = {};
    uint64_t fut_gen[kRecMaxAhead] = {};
    int nfut = 0;
    bool cont = false;
    const float *cut_cur[kRecMaxCuts] = {};
    int ncut = 0;
    const float *cut_fut[kRecMaxAhead] = {};
    float thr = 0.f;
    int vw = 0, vh = 0;
};

class VidNet {
public:
    virtual ~VidNet() = default;
    virtual cudaError_t run(const void *in, void *out, cudaStream_t s) = 0;
    virtual int frames() const = 0;
    virtual int scale() const = 0;
    virtual std::string describe() const = 0;
    virtual size_t device_bytes() const = 0;
    virtual int cache_entries() const { return 0; }
    virtual cudaError_t encode(int entry, const void *frame, cudaStream_t s)
    {
        (void)entry, (void)frame, (void)s;
        return cudaErrorNotSupported;
    }
    virtual cudaError_t run_cached(const int *sel, void *out, cudaStream_t s)
    {
        (void)sel, (void)out, (void)s;
        return cudaErrorNotSupported;
    }
    // Recurrent models: the look-ahead (>= 0), and one step into out (3 fp16 planes, scale x the padded size).
    virtual int rec_lookahead() const { return -1; }
    virtual cudaError_t run_rec(const RecStep &st, void *out, cudaStream_t s)
    {
        (void)st, (void)out, (void)s;
        return cudaErrorNotSupported;
    }

    static std::unique_ptr<VidNet> create(const OnnxGraph &g, int w, int h, cudaStream_t s, std::string *why);
};

}  // namespace ajinative

#endif

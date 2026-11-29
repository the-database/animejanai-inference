/* Internal: animejanai.conf model, ported from animejanai_config.py. */
#pragma once

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "native/ops.h"

struct AjiModelConf {
    std::string name;                          // onnx base name; empty = none
    double resize_factor_before_upscale = 100.0;
    double resize_height_before_upscale = 0.0;
    int frames = 0;                            // temporal window size;
                                               // 0 = from the onnx input
    double temporal_scene_threshold = 0.150;   // temporal models: neighbors
                                               // across a cut (mean RGB diff
                                               // above this) are replaced by
                                               // the nearest same-scene
                                               // frame; 0 disables
};

struct AjiChainConf {
    int index = 0;                             // chain_N, for logging
    double min_px = 0.0, max_px = 1e300;
    double min_fps = 0.0, max_fps = 1e300;
    std::string min_resolution = "0x0";
    std::string max_resolution = "infxinf";
    std::vector<AjiModelConf> models;          // steps to run: none when
                                               // upscale=no, then the
                                               // temporal fix model if set
    bool rife = false;
    int rife_factor_num = 1;                   // output fps multiplier
    int rife_factor_den = 1;
    int rife_model = 414;                      // e.g. 414 = rife_v4.14
    bool rife_ensemble = false;
    double rife_scd_threshold = 0.150;         // misc.SCDetect threshold
    bool rife_scene_detect_enhanced = false;  // opt-in caller-side detector
    bool rife_before_upscale = true;           // interpolate at the source
                                               // resolution, then upscale every
                                               // frame (default; faster than
                                               // interpolating upscaled frames)
};

struct AjiSlotConf {
    std::string profile_name = "New Profile";
    ajinative::SpanPrecision span_precision = ajinative::SpanPrecision::Default;
    std::vector<AjiChainConf> chains;          // ordered by chain number
};

struct AjiConf {
    std::string backend = "TensorRT";
    bool logging = true;
    std::string trt_engine_settings;           // empty = code default
    bool native = true;                        // run supported models on the native kernels
                                               // (src/native) instead of TensorRT, falling
                                               // back per model; [global] native=off disables
    bool reuse_held_frames = true;             // players: reuse a held frame's upscale
                                               // (aji_held_*); [global] reuse_held_frames=no
    std::map<int, AjiSlotConf> slots;
};

// One step of a chain's log (aji_current_log): a numbered line, and an optional detail printed
// under it, indented and unnumbered, saying how the step runs ("native kernels: <what>", or the
// backend a model uses instead and why). Only steps are numbered, so one model is one number.
struct AjiLogStep {
    std::string text, detail;
    AjiLogStep(std::string t, std::string d = {}) : text(std::move(t)), detail(std::move(d)) {}
    AjiLogStep(const char *t) : text(t) {}
};

// A step's detail when the native kernels run it: "native kernels: <what>".
std::string aji_native_detail(const std::string &what);
// ... and when they don't: "<backend> (native kernels not used: <why>)".
std::string aji_fallback_detail(const std::string &backend, const std::string &why);
// The steps as the log shows them, one line each, the detail under its step:
//   1. Applied Model: <model>;    New Video Resolution: WxH
//      native kernels: <what>
//   2. Applied RIFE v422 Interpolation 2.000x;    New Video FPS: 47.952
std::string aji_format_steps(const std::vector<AjiLogStep> &steps);

// ONNX basename for a RIFE selector. An empty result means the combination is unsupported.
std::string aji_rife_model_name(int code, bool ensemble);

// Loads path (missing file = built-in defaults only). Returns false only on
// hard errors; *err gets the message.
bool aji_conf_load(const char *path, AjiConf *out, std::string *err);

// Returns the first model in the chain whose <name>.onnx is absent from
// model_dir, or "" if all are present (empty names are no-op steps). Chain
// selection uses this to skip a chain with a missing model file so a stale
// config reference degrades to passthrough instead of failing playback.
std::string aji_chain_missing_model(const std::string &model_dir,
                                    const AjiChainConf &chain);

// The chain aji_configure() activates for a w x h stream at fps on slot: the
// first whose resolution and fps ranges match and whose model files exist.
// Each matching chain skipped for a missing model adds a line to *skipped (if
// given). nullptr = none (passthrough; slot 0 is bypass and matches nothing).
const AjiChainConf *aji_select_chain(const AjiConf &conf, int slot,
                                     const std::string &model_dir, int w,
                                     int h, double fps,
                                     std::vector<std::string> *skipped);

/*
 * aji_trt — TensorRT backend for the aji C ABI (see include/aji.h).
 * Also built as aji_trtrtx (AJI_TRTRTX, TensorRT for RTX): the engine
 * plumbing differences live in core/trt_engine. And as aji_cuda
 * (AJI_NO_TRT): the native kernels alone, with no TensorRT to load, for
 * machines and packages without it. There every model and RIFE runs on
 * the native kernels or the configure fails with why; nothing is built.
 *
 * Conf mode executes animejanai.conf chains: per-model Catmull-Rom resize
 * steps + 2x model steps, all on fp16 NCHW RGB ping-pong buffers, with
 * static per-resolution engines built on first use via trtexec (cache key
 * compatible with the Python pipeline: {onnx}.{crc32(settings)}.trt-{ver}
 * .gpu-{name-smN}.engine, plus stale-engine cleanup).
 *
 * Context model: all CUDA work happens with the caller's CUcontext pushed
 * current; the CUDA runtime binds to the current driver context.
 */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <errno.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <cuda.h>
#include <cuda_runtime.h>
#ifdef _WIN32
#include <d3d11.h>
#include <cuda_d3d11_interop.h>
#endif
#ifndef AJI_NO_TRT
#include <NvInfer.h>
#endif

#include "aji.h"
#include "aji_cuda_init.h"
#include "aji_conf.h"
#include "frame_graph.h"
#include "kernels.h"
#include "onnx_shape.h"
#include "core/env_switch.h"
#include "core/fileio.h"
#ifdef AJI_NO_TRT
#include "core/cuda_util.h"
#else
#include "core/trt_engine.h"
#endif
#include "native/executor.h"
#include "native/framenet.h"
#include "native/guard.h"
#include "native/lower.h"
#include "native/onnx_graph.h"
#include "native/rife.h"
#include "native/vidnet.h"
#include "native/temporal_workspace.h"

namespace fs = std::filesystem;

namespace {

// TRT 11: strongly-typed is the default (--stronglyTyped is a no-op), and sanitize_settings_trt11
// strips --inputIOFormats/--outputIOFormats/--tacticSources anyway (types come from the network;
// the cuDNN/cuBLAS tactic sources are gone). So the only flags worth carrying are the builder
// optimization level, the build shape profile, and skip-inference (we do the inference ourselves).
const char *DEFAULT_TRT_ENGINE_SETTINGS =
    "--builderOptimizationLevel=5 --optShapes=input:%video_resolution% "
    "--skipInference";

using ajicore::CtxGuard;
using ajicore::CudaPtr;
using ajicore::file_exists;
using ajicore::file_size;
using ajicore::parse_shape_wh;
using ajicore::read_file_bytes;
using ajicore::remove_file;
#ifdef AJI_NO_TRT
constexpr bool kTensorRT = false;
// aji_cuda: what the chain code reads of an engine, never filled (no model
// runs on one). TensorRT is still the name in the logs: it is what a model
// the native kernels can't run would need.
#define AJI_TRT_PRODUCT "TensorRT"
struct ModelEngine {
    int out_w = 0, out_h = 0;
};
struct Logger {
    ajicore::log_fn fn = nullptr;
    void *opaque = nullptr;
};
#else
constexpr bool kTensorRT = true;
using ajicore::BuildSpec;
using ajicore::ModelEngine;
using ajicore::engine_path_for;
using ajicore::run_build_spec;
using ajicore::shapes_label;
using ajicore::short_engine_path_for;
using Logger = ajicore::TrtLogger;
#endif


struct Step {
    enum Kind { RESIZE, MODEL, TEMPORAL, NATIVE } kind;
    int out_w, out_h;
    int engine_idx;             // MODEL, TEMPORAL: engines[] (TEMPORAL on native kernels: -1); NATIVE: natives[]
    aji_plan *plan = nullptr;   // RESIZE
};

// A model lowered for the native kernels, or why it can't be; for models the lowering refuses,
// whether the image models (native/imgnet.h) refused it whatever the frame size.
struct NativePlan {
    bool ok = false;
    std::string why;
    ajinative::Plan plan;
    bool img_refused = false;
    std::string img_why;
};

} // namespace

struct aji_ctx {
    Logger logger;
    CUcontext cu_ctx = nullptr;
    bool owns_primary = false;
    // The device cu_ctx lives on, which need not be device 0 (mpv adopts
    // the hwdec device, i.e. the Vulkan VO's GPU). cuda_dev is the runtime
    // API ordinal: it names engines and is trtexec's --device.
    CUdevice cu_dev = 0;
    int cuda_dev = 0;
    std::string gpu_name;   // cu_dev's name, for the "GPU:" line of the log

#ifdef AJI_NO_TRT
    // why the native kernels can't run the model being configured (for the
    // error that it needs TensorRT)
    std::string no_native_why;
    bool warned_native_off = false;
#else
    std::unique_ptr<nvinfer1::IRuntime> runtime;
#endif

    // conf mode
    bool conf_mode = false;
    std::string conf_path, model_dir, trtexec, trtexec_env, rife_model_dir;
    AjiConf conf;
    int slot = 1;
    ajinative::SpanPrecision span_precision = ajinative::SpanPrecision::Default;  // configured slot
    bool engines_cleaned = false;
    std::vector<ModelEngine> engines;
    std::vector<std::unique_ptr<ajinative::FrameNet>> natives;  // NATIVE steps
    std::map<std::string, NativePlan> native_plans;              // by ONNX path
    std::vector<Step> steps;
    bool active = false;
    int in_w = 0, in_h = 0, out_w = 0, out_h = 0;
    // The caller's frame size, for packed RGB frames: odd sizes are padded to
    // the even in_w x in_h above and cropped back to user_out_w x user_out_h.
    int user_in_w = 0, user_in_h = 0, user_out_w = 0, user_out_h = 0;
    std::string current_log;
    std::vector<std::string> log_info;
    std::vector<AjiLogStep> log_steps;

    // direct mode
    ModelEngine direct;
    int scale = 0;
    int max_w = 0, max_h = 0;

    void *buf[2] = {nullptr, nullptr};
    size_t buf_bytes[2] = {};

    // Background engine builds (async_build): one trtexec at a time on a
    // worker thread that touches no ctx state beyond build's atomics. The
    // caller thread owns build.epath/failed_builds (written only while no
    // worker is running / in aji_poll).
    bool async_build = false;
    bool check_engines_only = false;
#ifndef AJI_NO_TRT
    ajicore::AsyncBuild build;
    std::set<std::string> failed_builds;
#endif
#ifdef AJI_TRTRTX
    // engines built by this context: one that then fails to load is an
    // error, not a stale cache entry to rebuild (which would loop)
    std::set<std::string> built_engines;
    // async: engines warmed up on the worker this session (built or
    // warm-only jobs), so their caller-thread load is cheap
    std::set<std::string> warmed;
    bool build_warm_only = false;   // the running AsyncBuild job's kind
    // failures already reported as an error (for the dispatcher's
    // TensorRT fallback); if it comes back anyway (no fallback possible),
    // the next configure degrades to passthrough as aji_trt does
    std::set<std::string> reported_failures;
#endif

    // resampling plans: per-step resize plans live in steps[]; pre/post are
    // (re)built lazily per frame key since siting arrives with frames
    aji_plan *pre_plan = nullptr, *post_plan = nullptr;
    int pre_key[4] = {0}, post_key[4] = {0};

    // Pre-RIFE downscale (rife-first only): the first model's "resize before
    // upscale" is hoisted ahead of RIFE so interpolation runs on the smaller
    // frame. work_w/h is the post-resize ("work") resolution at which RIFE and
    // the upscale chain run; the filter applies the downscale to source frames
    // via aji_resize. aji_resize keeps its OWN pre/post plans so it doesn't
    // thrash run_chain's per-frame plan keys.
    bool has_pre_resize = false;
    int pre_src_w = 0, pre_src_h = 0;               // aji_resize input dims
    int work_w = 0, work_h = 0;                      // aji_resize output dims
    aji_plan *pre_resize_plan = nullptr;            // source -> work, Spline36
    aji_plan *pr_pre_plan = nullptr, *pr_post_plan = nullptr;
    int pr_pre_key[4] = {0}, pr_post_key[4] = {0};

    // aji_resize_frame (aji_encode's final resize): any size to any size,
    // with its own plans and RGB buffers, apart from the chain's.
    aji_plan *fr_pre_plan = nullptr, *fr_resize_plan = nullptr,
             *fr_post_plan = nullptr;
    int fr_pre_key[4] = {0}, fr_resize_key[4] = {0}, fr_post_key[4] = {0};
    void *fr_buf[2] = {nullptr, nullptr};
    size_t fr_buf_bytes[2] = {0, 0};

    // aji_frame_diff: device accumulator + pinned readback
    void *fd_acc = nullptr, *fd_host = nullptr;

    // RIFE (phase 1.5): interpolation between already-upscaled frames,
    // replicating animejanai_core's pad/crop + rife_cuda.py's bilinear 709
    // conversions + the vsmlrt v1 11-channel model input. Geometry state
    // is set at configure; format-dependent staging/plans build lazily on
    // the first aji_infer_rife (frames carry the format).
    struct {
        bool enabled = false;
        bool before_upscale = false; // interpolate at source res, before the
                                     // upscale models (else: after, the default)
        int num = 1, den = 1;
        double scd_threshold = 0.150;
        bool scene_detect_enhanced = false;
        ModelEngine engine;
        int w = 0, h = 0;            // unpadded; chain output dims, or the
                                     // source dims when before_upscale
        int pw = 0, ph = 0;          // padded to mod-64
        int pad_l = 0, pad_t = 0;    // centered, rounded down to even
        int format = 0;              // staging/plans built for this format
        aji_plan *pre = nullptr;     // padded YUV -> RGB, bilinear, 709
        aji_plan *post = nullptr;    // RGB -> padded YUV, bilinear, 709
        void *pad_a = nullptr, *pad_b = nullptr, *pad_o = nullptr;
        void *in_tensor = nullptr;   // 11 * pw*ph fp16
        void *out_tensor = nullptr;  // 3 * pw*ph fp16
        float *scd = nullptr;        // device diff accumulator
        std::shared_ptr<ajinative::Rife> native;  // native kernels in place of the engine
        // aji_infer_rife_ids: the caller's ids of the frames in_tensor's planes (and the native
        // features) hold, for the format and range they were converted with; -1: none
        int64_t id_a = -1, id_b = -1;
        int id_fmt = 0, id_range = -1;
    } rife;

    // A caller-plane conversion node, updated through the driver API: the runtime's node
    // parameters name kernels by host stub address, which cudart resolves through its fatbin
    // registry. That registry outlives this DLL across an unload and reload (the dispatcher
    // frees the backend with each context), so a later context's update could resolve stale
    // entries and crash. The node owns its argument values too; only the plane arguments
    // point at the caller's frame, and only for the duration of the update.
    struct FrameNode {
        CUgraphNode node{};
        CUDA_KERNEL_NODE_PARAMS params{};
        ajigraph::PlaneKernel kernel{};
        ajigraph::ArgValues values{};
    };
    struct FrameGraph {
        cudaGraph_t source = nullptr;
        cudaGraphExec_t exec = nullptr;
        std::vector<FrameNode> nodes;
        void clear() {
            if (exec) cudaGraphExecDestroy(exec);
            if (source) cudaGraphDestroy(source);
            exec = nullptr;
            source = nullptr;
            nodes.clear();
        }
    } frame_graph;
    ajigraph::FrameKey graph_key{};
    bool graphs_enabled = true, update_ok = true, staged_ok = true;
    cudaGraphExec_t staged_exec = nullptr;
    // Packed RGB frames (AJI_FMT_BGRA8/RGBA8): one graph captured against the
    // caller's plane pointers, replayed while they stay the same (always, for
    // aji_infer_d3d11's own buffers). Callers that rotate buffers fall back to
    // plain launches after a few recaptures.
    cudaGraphExec_t packed_exec = nullptr;
    void *packed_key[6] = {};
    int packed_recaptures = 0;
    bool packed_graph_ok = true;
    // aji_infer_d3d11's linear copies of the mapped textures
    void *d3d_in = nullptr, *d3d_out = nullptr;
    size_t d3d_in_bytes = 0, d3d_out_bytes = 0;
    void *stage_in = nullptr, *stage_out = nullptr;
    size_t stage_in_bytes = 0, stage_out_bytes = 0;

    // Completion tickets (aji_flush/done/wait): an event ring on the
    // caller's stream. Tickets complete in submission order, so any
    // fired event also retires every earlier ticket (tick_completed
    // watermark). The ring bounds in-flight tickets; reusing a slot
    // synchronizes its previous recording first, which never blocks in
    // practice (callers queue 2-4 frames, the ring holds 8).
    static constexpr int TICK_RING = 8;

    // Temporal (multi-frame) model steps, one stage per temporal model. Each
    // stage keeps a history ring of frames at its step's input resolution:
    // stage 0's ring is filled by aji_ingest (which runs the steps before it
    // once per source frame), stage i+1's by running stage i (and the steps
    // between the two) once per frame, on demand. aji_infer_seq gathers the
    // last stage's 2r+1 window into the padded model input, runs the model,
    // crops, and runs the steps after it.
    struct TemporalStage {
        int t = 1, r = 0;
        size_t step_idx = 0;         // index of the TEMPORAL step in steps[]
        int w = 0, h = 0;            // ring frame dims (step input)
        int pw = 0, ph = 0;          // model input dims, padded
        int ow = 0, oh = 0;          // step output dims, cropped
        int pow = 0, poh = 0;        // model output dims
        float threshold = 0.0f;
        int nslots = 0;
        void *ring = nullptr;        // nslots * 3*w*h fp16
        float *diff = nullptr;       // per slot: rgb diff vs seq-1
        std::vector<int64_t> seq;    // per slot, -1 = empty
        std::vector<uint64_t> gen;   // per slot: which store put the frame there (never reused)
        std::vector<int> matrix, range;
        void *in_tensor = nullptr;   // one padded RGB frame with sel, a full window otherwise
        void *out_tensor = nullptr;  // 3 * pow*poh fp16
        std::shared_ptr<ajinative::VidNet> native;  // native kernels in place of the engine
        // native models that keep per-frame work (TemporalFix's encoder): the gen of the frame
        // in each of its cache entries (0 = none), and the window's entries on the device
        std::vector<uint64_t> cgen;
        int *sel = nullptr;
        // recurrent native models (VidNet::rec_lookahead() >= 0): the last frame stepped (-1: none since a
        // reset), whose output out_tensor still holds
        int64_t rec_last = -1;
        uint64_t runs = 0;           // model runs (AJI_TEMPORAL_STATS)
    };
    struct {
        bool enabled = false;
        int r = 0;                   // total radius: the sum over stages
        uint64_t ingests = 0;        // AJI_TEMPORAL_STATS
        uint64_t encodes = 0;        // AJI_TEMPORAL_STATS: frames a native cache encoded
        uint64_t gen_next = 1;       // the next ring store's gen
        std::vector<TemporalStage> st;
    } temporal;

    // ONNX input frame counts, keyed by path, valid while size/mtime match
    struct OnnxFrames {
        long long size = -1;
        int64_t mtime = 0;
        int frames = 1;
        bool rank5 = false;
        int elem_type = 0;
        bool dynamic_input = false;
    };
    std::map<std::string, OnnxFrames> onnx_frames;
    cudaEvent_t tick_ev[TICK_RING] = {};
    uint64_t tick_next = 1;
    uint64_t tick_completed = 0;

    char errbuf[512] = {0};

    void set_error(const char *fmt, ...) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(errbuf, sizeof(errbuf), fmt, ap);
        va_end(ap);
        if (logger.fn)
            logger.fn(logger.opaque, /*kERROR*/ 1, errbuf);
    }
    void verbose(const char *fmt, ...) {
        char buf[512];
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(buf, sizeof(buf), fmt, ap);
        va_end(ap);
        if (logger.fn)
            logger.fn(logger.opaque, /*kINFO*/ 3, buf);
    }
};

namespace {

aji_csp make_csp(const aji_frame *f)
{
    return aji_make_csp(f->format, f->matrix, f->range);
}

#ifdef AJI_NO_TRT
// aji_cuda keeps no engines, and must not run the stale cleanup: with no
// TensorRT version of its own it would take aji_trt's engines for stale.
void clean_stale_engines(aji_ctx *) {}

// The detail under a model's step when the native kernels can't run it.
std::string fallback_detail(aji_ctx *c, const std::string &why)
{
    c->no_native_why = why;
    return "needs " AJI_TRT_PRODUCT ", which this backend (aji_cuda) doesn't have "
           "(native kernels not used: " + why + ")";
}

// A model (or RIFE) the native kernels can't run: an error, since there is no
// TensorRT to build an engine with. The step stays in the log with why.
int ensure_engine(aji_ctx *c, const std::string &name, const std::string &,
                  const std::string &, ModelEngine *, int, int, int,
                  const std::string * = nullptr, int = 0)
{
    c->log_steps.push_back("Not applied: " + name);
    c->set_error("%s: the native kernels can't run this model (%s), and this "
                 "backend (aji_cuda) has no " AJI_TRT_PRODUCT,
                 name.c_str(), c->no_native_why.c_str());
    return -1;
}

void release_engine(ModelEngine &me) { me = {}; }

std::string engine_path_for(const std::string &, const std::string &,
                            const std::string &, int)
{
    return {};
}
#else
std::string fallback_detail(aji_ctx *, const std::string &why)
{
    return aji_fallback_detail(AJI_TRT_PRODUCT, why);
}

void release_engine(ModelEngine &me)
{
    me.exec.reset();
    me.engine.reset();
}

// Both engine directories: the models' and RIFE's (its own folder when
// rife_model_dir is set), with the same rules.
void clean_stale_engines(aji_ctx *c)
{
    std::vector<std::string> removed;
    ajicore::clean_stale_engines(c->model_dir, c->cuda_dev, &removed);
    if (!c->rife_model_dir.empty() && c->rife_model_dir != c->model_dir)
        ajicore::clean_stale_engines(c->rife_model_dir, c->cuda_dev, &removed);
    for (const std::string &name : removed) {
        c->log_steps.push_back(
            "Removed stale " AJI_TRT_PRODUCT " engine (different GPU or "
            AJI_TRT_PRODUCT " version): " + name);
        c->verbose("removed stale engine %s", name.c_str());
    }
}

bool make_build_spec(aji_ctx *c, const std::string &onnx_name,
                     const std::string &settings,
                     const std::string &engine_path, const std::string *dir,
                     BuildSpec *spec)
{
    std::string err;
    if (!ajicore::make_build_spec(c->trtexec, c->trtexec_env,
                                  dir ? *dir : c->model_dir, onnx_name,
                                  settings, engine_path, c->cuda_dev, spec,
                                  &err)) {
        c->set_error("%s", err.c_str());
        return false;
    }
    return true;
}

bool build_engine(aji_ctx *c, const std::string &onnx_name,
                  const std::string &settings, const std::string &engine_path,
                  const std::string *dir = nullptr)
{
    BuildSpec spec;
    if (!make_build_spec(c, onnx_name, settings, engine_path, dir, &spec))
        return false;
    c->verbose("building engine: %s", spec.cmdline.c_str());
    c->log_steps.push_back("Building " AJI_TRT_PRODUCT " engine for " + onnx_name +
                           " for " + spec.res +
                           " (first play at this resolution)");
    if (!run_build_spec(spec, &c->build.child)) {
#ifdef AJI_TRTRTX
        c->set_error("TensorRT-RTX engine build failed for %s (see %s)",
#else
        c->set_error("trtexec failed building engine for %s (see %s)",
#endif
                     onnx_name.c_str(), spec.log_path.c_str());
        return false;
    }
#ifdef AJI_TRTRTX
    c->built_engines.insert(engine_path);
#endif
    return true;
}

// rank5_t > 0: the input is [1, rank5_t, 3, H, W] (in_ch is then ignored).
// *keep: see ajicore::load_engine.
bool load_engine(aji_ctx *c, const std::string &engine_path, ModelEngine *me,
                 int in_w, int in_h, int in_ch = 3, int rank5_t = 0,
                 bool *keep = nullptr)
{
    std::string err;
    if (!ajicore::load_engine(c->runtime.get(), engine_path, me, in_w, in_h,
                              in_ch, rank5_t, &err, keep)) {
        c->set_error("%s", err.c_str());
        return false;
    }
    if (me->in_fp32 || me->out_fp32)
        c->verbose("%s: fp32 model I/O, cast to/from the fp16 chain",
                   engine_path.c_str());
    return true;
}
#endif  // AJI_NO_TRT


int round_even(double v)
{
    int i = (int)(v + 0.5);
    return i & ~1;
}

// scale_to_1080: fit into (box_w, box_h) preserving aspect.
void fit_box(int w, int h, double box_w, double box_h, int *ow, int *oh)
{
    if ((double)w / h > 16.0 / 9.0) {
        *ow = round_even(box_w);
        *oh = round_even(box_w * h / w);
    } else {
        *ow = round_even(box_h * w / h);
        *oh = round_even(box_h);
    }
}

// Fit (w,h) within an arbitrary (box_w, box_h) box preserving aspect, flooring
// to even so the result never EXCEEDS the box. Unlike fit_box this does not
// assume a 16:9 box — used to clamp to a dynamic engine's max build shape,
// where any overshoot would fail enqueue.
void fit_within(int w, int h, int box_w, int box_h, int *ow, int *oh)
{
    double s = std::min((double)box_w / w, (double)box_h / h);
    *ow = (int)(w * s) & ~1;
    *oh = (int)(h * s) & ~1;
}

// Compose the FIRST model's "resize before upscale" target from (w,h): factor
// then explicit height, exactly as the configure model loop applies them.
// Returns true + fills (ow,oh) when an explicit resize is set and changes the
// size (the maxShapes/auto cap is deliberately NOT part of this — only an
// explicit resize is hoisted ahead of RIFE).
bool first_resize_target(const AjiModelConf &m, int w, int h, int *ow, int *oh)
{
    int cw = w, ch = h;
    double factor = m.resize_factor_before_upscale;
    if (m.resize_height_before_upscale != 0)
        factor = 100;
    if (factor != 100) {
        int nw = round_even(cw * factor / 100.0);
        int nh = round_even(ch * factor / 100.0);
        if (nw >= 2 && nh >= 2) {
            cw = nw;
            ch = nh;
        }
    }
    if (m.resize_height_before_upscale != 0 &&
        (int)m.resize_height_before_upscale != ch) {
        int nw, nh;
        fit_box(cw, ch, m.resize_height_before_upscale * 16.0 / 9.0,
                m.resize_height_before_upscale, &nw, &nh);
        cw = nw;
        ch = nh;
    }
    *ow = cw;
    *oh = ch;
    return cw != w || ch != h;
}

// Called with the context current and previous work drained, before its plans/buffers can change.
void reset_chain_graphs(aji_ctx *c)
{
    c->frame_graph.clear();
    if (c->staged_exec) cudaGraphExecDestroy(c->staged_exec);
    c->staged_exec = nullptr;
    if (c->packed_exec) cudaGraphExecDestroy(c->packed_exec);
    c->packed_exec = nullptr;
    memset(c->packed_key, 0, sizeof(c->packed_key));
    c->packed_graph_ok = true;
    c->packed_recaptures = 0;
    if (c->stage_in) cudaFree(c->stage_in);
    if (c->stage_out) cudaFree(c->stage_out);
    c->stage_in = c->stage_out = nullptr;
    c->stage_in_bytes = c->stage_out_bytes = 0;
    c->graph_key = {};
    c->update_ok = c->staged_ok = true;
}

bool ensure_buffers(aji_ctx *c, size_t first_bytes, size_t second_bytes)
{
    if (first_bytes <= c->buf_bytes[0] && second_bytes <= c->buf_bytes[1] && c->buf[0] && c->buf[1])
        return true;
    for (auto &b : c->buf) {
        cudaFree(b);
        b = nullptr;
    }
    if (cudaMalloc(&c->buf[0], first_bytes) != cudaSuccess ||
        cudaMalloc(&c->buf[1], second_bytes) != cudaSuccess) {
        cudaFree(c->buf[0]);
        c->buf[0] = nullptr;
        c->buf_bytes[0] = c->buf_bytes[1] = 0;
        c->set_error("cudaMalloc failed for chain buffers (%zu and %zu bytes)", first_bytes, second_bytes);
        return false;
    }
    c->buf_bytes[0] = first_bytes;
    c->buf_bytes[1] = second_bytes;
    return true;
}

#ifndef AJI_NO_TRT
// Kick a background build of one engine; the configure that called this
// returns passthrough, and aji_poll() tells the caller when to reconfigure.
void start_async_build(aji_ctx *c, const BuildSpec &spec)
{
    c->log_steps.push_back("Building " AJI_TRT_PRODUCT " engine for " + spec.name +
                           " for " + spec.res +
                           " (first play at this resolution)");
    c->verbose("background engine build: %s", spec.cmdline.c_str());
#ifdef AJI_TRTRTX
    c->build_warm_only = false;
#endif
    c->build.start(spec);
}

#ifdef AJI_TRTRTX
// TensorRT-RTX, async: a cached engine not yet warmed this session is
// loaded and warmed on the worker first (after a driver update the JIT can
// take seconds); the configure that called this plays passthrough until
// aji_poll() fires. With warm caches the job is a fraction of a second.
// Returns true if the caller must defer (0).
bool defer_to_warm_up(aji_ctx *c, const std::string &name,
                      const std::string &settings, const std::string &path)
{
    if (c->warmed.count(path) || c->built_engines.count(path) ||
        file_size(path) <= 0)
        return false;
    const std::string line = "Preparing " AJI_TRT_PRODUCT " engine for " +
                             name + " for " + shapes_label(settings) +
                             " (first use this session)";
    c->log_steps.push_back(line);
    if (c->build.running.load())
        return true;  // one job at a time; poll() -> reconfigure cascades
    BuildSpec spec;
    spec.warm_only = true;
    spec.engine_path = path;
    spec.log_path = path + ".warm.log";
    spec.name = name;
    spec.res = shapes_label(settings);
    spec.dev = c->cuda_dev;
    spec.cmdline = "warm-up of " + path;
    c->verbose("background engine warm-up: %s", path.c_str());
    c->build_warm_only = true;
    c->build.start(spec);
    return true;
}
#endif

// Build-if-missing + load, with a self-healing retry: a cached engine that
// fails to deserialize (e.g. built by a different trtexec version than the
// loaded TensorRT runtime) is deleted and rebuilt once instead of wedging
// playback until someone clears the cache by hand.
// Returns 1 loaded, 0 deferred to a background build (async_build; the
// chain stays inactive and the build is logged), -1 failure.
int ensure_engine(aji_ctx *c, const std::string &name,
                  const std::string &settings, const std::string &epath,
                  ModelEngine *me, int w, int h, int ch,
                  const std::string *dir = nullptr, int rank5_t = 0)
{
#ifdef AJI_TRTRTX
    if (c->check_engines_only) {
        c->set_error("AJN_ENGINE_POLICY_UNSUPPORTED: TensorRT-RTX does not support cached-only engines");
        return -1;
    }
#endif
    const std::string model_dir = dir ? *dir : c->model_dir;
    const std::string short_epath =
        short_engine_path_for(model_dir, name, settings, c->cuda_dev);
    // A cached engine built from a different ONNX than the one under this
    // name now (re-exported, or another model copied over it) is stale:
    // removed, so it gets rebuilt. Returns true if it was.
    const std::string onnx_path =
        (fs::u8path(model_dir) / fs::u8path(name + ".onnx")).u8string();
    auto drop_if_model_changed = [&](const std::string &path) -> bool {
        // (cached-only checks report it in try_cached and delete nothing)
        if (c->check_engines_only || !file_exists(path) ||
            ajicore::engine_matches_onnx(path, onnx_path))
            return false;
        c->log_steps.push_back("Model " + name +
                               " changed since its engine was built; rebuilding");
        c->verbose("model changed since engine was built, removing: %s",
                   path.c_str());
        ajicore::remove_engine_files(path);
        return true;
    };
    drop_if_model_changed(epath);
    if (short_epath != epath)
        drop_if_model_changed(short_epath);
#ifdef AJI_TRTRTX
    // a failure already reported (and not replaced by the TensorRT
    // fallback): passthrough, as aji_trt does for a failed build
    for (const std::string *p : {&epath, &short_epath}) {
        if (c->async_build && c->failed_builds.count(*p) &&
            c->reported_failures.count(*p)) {
            c->log_steps.push_back(
                "Engine FAILED for " + name + " for " + shapes_label(settings) +
                " (see " + *p + ".build.log); playing without this chain");
            return 0;
        }
    }
    if (c->async_build) {
        const std::string &cached_path = file_exists(epath) ? epath : short_epath;
        if (file_exists(cached_path) &&
            defer_to_warm_up(c, name, settings, cached_path))
            return 0;
    }
#endif

    // Backwards compatibility: 3.5.0 and earlier cached engines used the
    // full ONNX basename in the filename. Try that legacy path first so
    // upgraders do not rebuild engines that already exist.
    auto try_cached = [&](const std::string &path) -> int {
        if (!file_exists(path))
            return 0;
        if (file_size(path) <= 0) {
            if (c->check_engines_only) {
                c->set_error("AJN_ENGINE_INCOMPATIBLE: model=%s; path=%s; empty engine", name.c_str(), path.c_str());
                return -1;
            }
            // an interrupted build from before builds went through a temp
            // file: not an error, just rebuild (deserializing it would only
            // print a TensorRT API error first)
            c->verbose("removing incomplete cached engine: %s", path.c_str());
            remove_file(path);
            return -1;
        }
        if (c->check_engines_only &&
            !ajicore::engine_matches_onnx(path, onnx_path)) {
            c->set_error("AJN_ENGINE_INCOMPATIBLE: model=%s; path=%s; model "
                         "changed since the engine was built",
                         name.c_str(), path.c_str());
            return -1;
        }
#ifdef AJI_TRTRTX
        bool keep = false;
        if (load_engine(c, path, me, w, h, ch, rank5_t, &keep))
            return 1;
        if (keep || c->built_engines.count(path)) {
            // the file is fine (context/warm-up failed) or was just built:
            // an error to report, not a stale entry to delete and rebuild
            if (c->async_build) {
                c->failed_builds.insert(path);
                c->reported_failures.insert(path);
            }
            return -2;  // errbuf has why
        }
#else
        if (load_engine(c, path, me, w, h, ch, rank5_t))
            return 1;
#endif
        if (c->check_engines_only) {
            c->set_error("AJN_ENGINE_INCOMPATIBLE: model=%s; path=%s", name.c_str(), path.c_str());
            return -1;
        }
        c->verbose("cached engine unusable, rebuilding: %s", path.c_str());
        remove_file(path);
        return -1;
    };

    int cached = try_cached(epath);
    int legacy_cached = cached;
    if (cached == 1)
        return 1;
    if (cached == -2)
        return -1;
    if (short_epath != epath) {
        cached = try_cached(short_epath);
        if (cached < 0 && c->check_engines_only)
            return -1;
        if (cached == 1)
            return 1;
        if (cached == -2)
            return -1;
    }

    // New builds use a short filename. This avoids MAX_PATH failures for
    // portable installs while keeping the model/settings/GPU/TRT cache key.
    const std::string &build_epath = short_epath;
    if (c->check_engines_only) {
        if (legacy_cached < 0) return -1;
        c->set_error("AJN_ENGINE_MISSING: model=%s; expected=%s", name.c_str(), build_epath.c_str());
        return -1;
    }
    if (c->async_build) {
        if (c->failed_builds.count(build_epath)) {
#ifdef AJI_TRTRTX
            // an error once, so the dispatcher can fall back to TensorRT;
            // after that (no fallback possible) the passthrough below
            if (c->reported_failures.insert(build_epath).second) {
                c->set_error("TensorRT-RTX engine build failed for %s (see "
                             "%s.build.log)", name.c_str(), build_epath.c_str());
                return -1;
            }
#endif
            // permanent (until reconfigure changes the cache key):
            // play passthrough instead of failing the filter
            c->log_steps.push_back(
                "Engine build FAILED for " + name + " for " +
                shapes_label(settings) + " (see " + build_epath +
                ".build.log); playing without this chain");
            return 0;
        }
        if (c->build.running.load()) {
            // one build at a time; multi-engine chains cascade through
            // repeated poll() -> reconfigure cycles
            c->log_steps.push_back("Building " AJI_TRT_PRODUCT " engine for " +
                                   name + " for " +
                                   shapes_label(settings) +
                                   " (first play at this resolution)");
            return 0;
        }
        BuildSpec spec;
        if (!make_build_spec(c, name, settings, build_epath, dir, &spec))
            return -1;
        start_async_build(c, spec);
        return 0;
    }
    if (!build_engine(c, name, settings, build_epath, dir))
        return -1;
    return load_engine(c, build_epath, me, w, h, ch, rank5_t) ? 1 : -1;
}
#endif  // AJI_NO_TRT

void rife_teardown(aji_ctx *c)
{
    auto &R = c->rife;
    aji_plan_destroy(R.pre);
    aji_plan_destroy(R.post);
    cudaFree(R.pad_a);
    cudaFree(R.pad_b);
    cudaFree(R.pad_o);
    cudaFree(R.in_tensor);
    cudaFree(R.out_tensor);
    cudaFree(R.scd);
    release_engine(R.engine);
    R.native.reset();
    R = {};
}

// Configure-time RIFE setup: geometry, engine (build on first play), the
// constant input planes. Format-dependent staging builds lazily in
// aji_infer_rife. Requires the CUDA context to be current.
bool setup_rife(aji_ctx *c, const AjiChainConf *chain, int w, int h,
                double fps, bool before_upscale)
{
    auto &R = c->rife;
    R.w = w;
    R.h = h;
    R.pw = (w + 63) / 64 * 64;
    R.ph = (h + 63) / 64 * 64;
    // centered like animejanai_core's AddBorders split, but rounded down
    // to even so 4:2:0 chroma stays aligned (odd borders are an error in
    // the reference pipeline)
    R.pad_l = ((R.pw - w) / 2) & ~1;
    R.pad_t = ((R.ph - h) / 2) & ~1;
    R.num = chain->rife_factor_num;
    R.den = chain->rife_factor_den;
    R.scd_threshold = chain->rife_scd_threshold;
    R.scene_detect_enhanced = chain->rife_scene_detect_enhanced;

    const std::string model =
        aji_rife_model_name(chain->rife_model, chain->rife_ensemble);
    if (model.empty()) {
        c->set_error("unsupported RIFE model code %d%s", chain->rife_model, chain->rife_ensemble ? " with ensemble" : "");
        return false;
    }
    char dims[64];
    snprintf(dims, sizeof(dims), "1x11x%dx%d", R.ph, R.pw);
    // strongly-typed build from the fp16-typed rife onnx (the shipped
    // models keep the sampling-grid math fp32 in-graph); no cuDNN/cuBLAS
    const std::string settings = std::string(
        "--stronglyTyped --optShapes=input:") + dims +
        " --inputIOFormats=fp16:chw --outputIOFormats=fp16:chw"
        " --tacticSources=-CUDNN,-CUBLAS,-CUBLAS_LT --skipInference";
    // Native kernels first (native=on, the default): no engine to build.
    std::string detail;  // under the RIFE step: native kernels, or why not
    if (c->conf.native) {
        std::string why;
        const std::string path =
            (fs::u8path(c->rife_model_dir) / fs::u8path(model + ".onnx")).u8string();
        std::vector<char> bytes;
        ajinative::OnnxGraph g;
        if (!ajinative::device_supported(c->cuda_dev, &why)) {
        } else if (!read_file_bytes(path, &bytes)) {
            why = "cannot read the model";
        } else if (ajinative::guarded(&why, [&] { return ajinative::parse_onnx(bytes.data(), bytes.size(), &g, &why); })) {
            cudaStream_t s = nullptr;
            if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess) {
                ajinative::guarded(&why, [&] {
                    R.native = std::shared_ptr<ajinative::Rife>(
                        ajinative::Rife::create(g, R.pw, R.ph, s, &why).release());
                    return R.native != nullptr;
                });
                cudaStreamDestroy(s);
            } else {
                why = "cannot create a CUDA stream";
            }
        }
        detail = R.native ? aji_native_detail(R.native->describe())
                          : fallback_detail(c, why);
    }
    if (!R.native) {
        const std::string epath =
            engine_path_for(c->rife_model_dir, model, settings, c->cuda_dev);
        const size_t logged = c->log_steps.size();
        int er = ensure_engine(c, model, settings, epath, &R.engine, R.pw, R.ph,
                               11, &c->rife_model_dir);
        if (er <= 0 && c->log_steps.size() > logged)
            c->log_steps.back().detail = detail;  // under its "Building ..." step
        if (er < 0)
            return false;
        if (er == 0)
            return true;  // building in the background; chain runs without
                          // rife until aji_poll() triggers a reconfigure
    }

    const size_t plane = (size_t)R.pw * R.ph;
    if (cudaMalloc(&R.in_tensor, plane * 11 * 2) != cudaSuccess ||
        cudaMalloc(&R.out_tensor, plane * 3 * 2) != cudaSuccess ||
        cudaMalloc(&R.scd, sizeof(float)) != cudaSuccess) {
        c->set_error("rife buffer allocation failed");
        return false;
    }
    // constant channels 7..10 (mesh + multipliers); one-time fill, default
    // stream + device sync so non-blocking infer streams see it
    char *t = (char *)R.in_tensor;
    aji_rife_fill_consts(t + plane * 7 * 2, t + plane * 8 * 2,
                         t + plane * 9 * 2, t + plane * 10 * 2,
                         R.pw, R.ph, nullptr);
    cudaDeviceSynchronize();

    char buf[200];
    const double factor = (double)R.num / R.den;
    if (R.pw != w || R.ph != h) {
        snprintf(buf, sizeof(buf),
                 "Padded to %dx%d, applied RIFE v%d Interpolation %.3fx, "
                 "cropped back to %dx%d;    New Video FPS: %.3f",
                 R.pw, R.ph, chain->rife_model, factor, w, h, fps * factor);
    } else {
        snprintf(buf, sizeof(buf),
                 "Applied RIFE v%d Interpolation %.3fx;    "
                 "New Video FPS: %.3f",
                 chain->rife_model, factor, fps * factor);
    }
    // RIFE-first runs after any hoisted pre-RIFE resize but before the upscale
    // models, so its step goes right after the pre-resize line (if one was
    // pushed at index 0); the default (rife-after) appends it last.
    if (before_upscale)
        c->log_steps.insert(c->log_steps.begin() + (c->has_pre_resize ? 1 : 0),
                            AjiLogStep(buf, detail));
    else
        c->log_steps.push_back(AjiLogStep(buf, detail));
    R.enabled = true;
    return true;
}

// Append a RESIZE step with its Spline36 plan; advances *cw/*ch to nw x nh.
// Requires the CUDA context to be current (plan creation allocates).
bool push_resize_step(aji_ctx *c, int *cw, int *ch, int nw, int nh)
{
    Step st{Step::RESIZE, nw, nh, -1};
    st.plan = aji_resize_plan_create(*cw, *ch, nw, nh);
    if (!st.plan) {
        c->set_error("resize plan %dx%d -> %dx%d allocation failed",
                     *cw, *ch, nw, nh);
        return false;
    }
    c->steps.push_back(st);
    *cw = nw;
    *ch = nh;
    return true;
}

// The model `name` on the native kernels at w x h, or null with *why (the caller
// then uses TensorRT): the lowered conv nets (SPAN, SPANF3, Compact) on the executor, else the
// image models (ESRGAN, FDAT, HAT, DAT) on whole frames when they fit in memory. Lowering, and an
// image-model refusal that is not about the size, are cached per ONNX path for the context's lifetime.
std::unique_ptr<ajinative::FrameNet> try_native(aji_ctx *c, const std::string &name, int w, int h,
                                                std::string *why, std::string *what)
{
    const std::string path = (fs::u8path(c->model_dir) / fs::u8path(name + ".onnx")).u8string();
    auto it = c->native_plans.find(path);
    if (it == c->native_plans.end()) {
        NativePlan np;
        std::vector<char> bytes;
        ajinative::OnnxGraph g;
        if (!read_file_bytes(path, &bytes))
            np.why = "cannot read the model";
        else
            np.ok = ajinative::guarded(&np.why, [&] {
                return ajinative::parse_onnx(bytes.data(), bytes.size(), &g, &np.why) && ajinative::lower(g, &np.plan, &np.why, ajinative::kernel_widths_cuda());
            });
        it = c->native_plans.emplace(path, std::move(np)).first;
    }
    NativePlan &np = it->second;
    if (!np.ok && np.img_refused) {
        *why = np.img_why;
        return nullptr;
    }
    cudaStream_t s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
        *why = "cannot create a CUDA stream";
        return nullptr;
    }
    std::unique_ptr<ajinative::FrameNet> n;
    if (np.ok) {
        ajinative::guarded(why, [&] {
            n = ajinative::FrameNet::lowered(np.plan, w, h, s, why, c->span_precision);
            return n != nullptr;
        });
    } else {
        // not a conv net the lowering takes: an image model on the whole frame
        std::vector<char> bytes;
        ajinative::OnnxGraph g;
        bool size_only = false;
        if (!read_file_bytes(path, &bytes))
            *why = "cannot read the model";
        else
            ajinative::guarded(why, [&] {
                if (!ajinative::parse_onnx(bytes.data(), bytes.size(), &g, why))
                    return false;
                bytes.clear();
                bytes.shrink_to_fit();
                n = ajinative::FrameNet::image(g, w, h, s, why, &size_only);
                return n != nullptr;
            });
        if (!n && !size_only) {
            np.img_refused = true;
            np.img_why = *why;
        }
    }
    cudaStreamDestroy(s);
    if (n)
        *what = n->describe();
    else
        cudaGetLastError();  // a failed allocation is not sticky; don't leave it for the next check
    return n;
}

// The temporal model `name` on the native kernels at its padded input size, or null with *why.
std::shared_ptr<ajinative::VidNet> try_native_temporal(aji_ctx *c, const std::string &name, int w, int h, int frames,
                                                      std::string *why)
{
    const std::string path = (fs::u8path(c->model_dir) / fs::u8path(name + ".onnx")).u8string();
    std::vector<char> bytes;
    ajinative::OnnxGraph g;
    if (!ajinative::device_supported(c->cuda_dev, why)) return nullptr;
    if (!read_file_bytes(path, &bytes)) {
        *why = "cannot read the model";
        return nullptr;
    }
    if (!ajinative::guarded(why, [&] { return ajinative::parse_onnx(bytes.data(), bytes.size(), &g, why); })) return nullptr;
    cudaStream_t s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
        *why = "cannot create a CUDA stream";
        return nullptr;
    }
    std::shared_ptr<ajinative::VidNet> n;
    ajinative::guarded(why, [&] {
        n.reset(ajinative::VidNet::create(g, w, h, s, why).release());
        return n != nullptr;
    });
    cudaStreamDestroy(s);
    if (n && n->frames() != frames) {
        *why = "frame count differs from the model input";
        n.reset();
    }
    return n;
}

void finalize_log(aji_ctx *c)
{
    std::string out;
    for (auto &l : c->log_info)
        out += l + "\n";
    out += "\n";
    c->current_log = out + aji_format_steps(c->log_steps);
}

// Input frame count of <model_dir>/<name>.onnx (1 = single-frame model),
// cached while the file's size/mtime are unchanged.
aji_ctx::OnnxFrames onnx_frames(aji_ctx *c, const std::string &name)
{
    const std::string path =
        (fs::u8path(c->model_dir) / fs::u8path(name + ".onnx")).u8string();
    long long size = -1, mtime = 0;
    ajicore::file_stamp(path, &size, &mtime);
    auto it = c->onnx_frames.find(path);
    if (it != c->onnx_frames.end() && it->second.size == size &&
        it->second.mtime == mtime)
        return it->second;

    aji_ctx::OnnxFrames f;
    f.size = size;
    f.mtime = mtime;
    std::vector<char> blob;
    AjiOnnxInput in;
    if (read_file_bytes(path, &blob) &&
        aji_onnx_input(blob.data(), blob.size(), &in)) {
        f.frames = aji_onnx_temporal_frames(in);
        f.rank5 = in.dims.size() == 5;
        f.elem_type = in.elem_type;
        f.dynamic_input = std::any_of(in.dims.begin(), in.dims.end(),
                                     [](int64_t d) { return d < 0; });
    }
    c->onnx_frames[path] = f;
    return f;
}

void temporal_teardown(aji_ctx *c)
{
    auto &TT = c->temporal;
    if (TT.enabled && getenv("AJI_TEMPORAL_STATS")) {
        fprintf(stderr, "aji temporal stats: %llu ingested",
                (unsigned long long)TT.ingests);
        for (size_t i = 0; i < TT.st.size(); i++)
            fprintf(stderr, "; stage %zu (%d frames): %llu runs", i,
                    TT.st[i].t, (unsigned long long)TT.st[i].runs);
        if (TT.encodes)
            fprintf(stderr, "; %llu native frame encodes",
                    (unsigned long long)TT.encodes);
        fprintf(stderr, "\n");
    }
    for (auto &T : TT.st) {
        cudaFree(T.ring);
        cudaFree(T.diff);
        cudaFree(T.in_tensor);
        cudaFree(T.out_tensor);
        cudaFree(T.sel);
    }
    TT = {};
}

// Allocate the history rings and model tensors for the configured temporal
// stages. Requires the CUDA context to be current.
bool setup_temporal(aji_ctx *c)
{
    auto &TT = c->temporal;
    TT.r = 0;
    for (const auto &T : TT.st)
        TT.r += T.r;
    for (auto &T : TT.st) {
        // Stage 0 keeps the last 2R+5 frames ingested (R: the total radius;
        // callers ingest up to R+4 ahead of the next output, see aji.h).
        // Later stages are filled in order, on demand, and only ever need
        // their own window held.
        T.nslots = &T == &TT.st[0] ? 2 * TT.r + 5 : T.t + 4;
        const size_t frame = (size_t)3 * T.w * T.h * 2;
        static const bool fcache = !getenv("AJI_NATIVE_FRAME_CACHE") || strcmp(getenv("AJI_NATIVE_FRAME_CACHE"), "off") != 0;
        // The cached path gathers a single RGB frame at offset zero. encode() consumes it
        // on this stream before the next gather. Held frames and run_cached use entry IDs
        // and persistent features. The uncached gather/run path needs the full window.
        const auto input = ajinative::temporal_input_layout(T.t, T.native ? T.native->cache_entries() : 0, fcache);
        if (cudaMalloc(&T.ring, frame * T.nslots) != cudaSuccess ||
            cudaMalloc((void **)&T.diff, sizeof(float) * T.nslots) !=
                cudaSuccess ||
            cudaMalloc(&T.in_tensor, (size_t)3 * input.input_frames * T.pw * T.ph * 2) !=
                cudaSuccess ||
            cudaMalloc(&T.out_tensor, (size_t)3 * T.pow * T.poh * 2) !=
                cudaSuccess) {
            c->set_error("temporal buffer allocation failed");
            return false;
        }
        cudaMemset(T.diff, 0, sizeof(float) * T.nslots);
        T.seq.assign(T.nslots, -1);
        T.gen.assign(T.nslots, 0);
        if (input.cache_entries) {
            if (cudaMalloc((void **)&T.sel, sizeof(int) * T.t) != cudaSuccess) {
                c->set_error("temporal buffer allocation failed");
                return false;
            }
            T.cgen.assign(input.cache_entries, 0);
        }
        T.matrix.assign(T.nslots, AJI_MATRIX_BT709);
        T.range.assign(T.nslots, AJI_RANGE_LIMITED);
    }
    TT.enabled = true;
    return true;
}

std::string fmt_num(double v)
{
    if (v >= 1e300)
        return "inf";
    char buf[32];
    snprintf(buf, sizeof(buf), "%g", v);
    return buf;
}

} // namespace

extern "C" AJI_EXPORT aji_ctx *aji_create(const aji_create_params *params)
{
    if (!params || params->api_version != AJI_API_VERSION)
        return nullptr;

    auto c = std::make_unique<aji_ctx>();
    c->logger.fn = params->log;
    c->logger.opaque = params->log_opaque;
    // AJI_NO_GRAPH=1 (or yes, on, ...) runs eagerly; unset, empty, 0, off, no or false replay.
    c->graphs_enabled = ajicore::env_switch(getenv("AJI_NO_GRAPH")) != ajicore::EnvSwitch::On;

    if (cuInit(0) != CUDA_SUCCESS) {
        c->set_error("cuInit failed");
        return nullptr;
    }
    cudaError_t initialized = aji_initialize_cuda_runtime();
    if (initialized != cudaSuccess) {
        c->set_error("failed to initialize CUDA runtime (error %d)", (int)initialized);
        return nullptr;
    }
    if (params->cuda_context) {
        c->cu_ctx = (CUcontext)params->cuda_context;
    } else {
        CUdevice dev;
        if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS ||
            cuDevicePrimaryCtxRetain(&c->cu_ctx, dev) != CUDA_SUCCESS) {
            c->set_error("failed to retain primary CUDA context");
            return nullptr;
        }
        c->owns_primary = true;
        c->cu_dev = dev;
    }
    {
        CtxGuard guard(c->cu_ctx);
        // cudaGetDevice reports the current (pushed) context's device as a
        // runtime ordinal, the numbering cudaGetDeviceProperties and
        // trtexec --device use
        int driver_query = guard.ok ? (int)cuCtxGetDevice(&c->cu_dev) : -1;
        int runtime_query = driver_query == CUDA_SUCCESS ? (int)cudaGetDevice(&c->cuda_dev) : -1;
        if (!guard.ok || driver_query != CUDA_SUCCESS || runtime_query != cudaSuccess) {
            const char *message = runtime_query >= 0 ? cudaGetErrorString((cudaError_t)runtime_query) : "not called";
            c->set_error("failed to query the CUDA context's device: driver=%d, runtime=%d (%s)",
                driver_query, runtime_query, message ? message : "unavailable");
            if (c->owns_primary)
                cuDevicePrimaryCtxRelease(c->cu_dev);
            return nullptr;
        }
        char name[256];
        if (cuDeviceGetName(name, sizeof(name), c->cu_dev) == CUDA_SUCCESS)
            c->gpu_name = name;
    }

#ifdef AJI_NO_TRT
    {
        // The native kernels are all there is: a GPU they don't support can
        // run nothing, so say so once here rather than per model.
        std::string why;
        if (!ajinative::device_supported(c->cuda_dev, &why)) {
            c->set_error("the CUDA native kernels can't run on this GPU (%s), and "
                         "this backend (aji_cuda) has no " AJI_TRT_PRODUCT,
                         why.c_str());
            if (c->owns_primary)
                cuDevicePrimaryCtxRelease(c->cu_dev);
            return nullptr;
        }
    }
#else
    c->runtime.reset(nvinfer1::createInferRuntime(c->logger));
#ifdef AJI_TRTRTX
    if (ajicore::forced_failure("create"))
        c->runtime.reset();
#endif
    if (!c->runtime) {
        c->set_error("createInferRuntime failed");
        return nullptr;
    }
#endif

    if (params->conf_path && params->conf_path[0]) {
        c->conf_mode = true;
        c->conf_path = params->conf_path;
        c->model_dir = params->model_dir ? params->model_dir : ".";
        c->trtexec = params->trtexec ? params->trtexec : "trtexec";
        c->trtexec_env = params->trtexec_env ? params->trtexec_env : "";
        c->slot = params->slot >= 0 ? params->slot : 1;
        c->rife_model_dir =
            params->rife_model_dir ? params->rife_model_dir : "";
        c->async_build = params->async_build != 0;
        c->check_engines_only = params->async_build == 2;
        return c.release();
    }

    // direct mode
#ifdef AJI_NO_TRT
    c->set_error("direct mode (engine_path) needs " AJI_TRT_PRODUCT
                 ", which this backend (aji_cuda) doesn't have");
    if (c->owns_primary)
        cuDevicePrimaryCtxRelease(c->cu_dev);
    return nullptr;
#else
    if (!params->engine_path || params->max_width < 2 || params->max_height < 2) {
        c->set_error("direct mode requires engine_path and max dims");
        return nullptr;
    }
    c->max_w = params->max_width;
    c->max_h = params->max_height;
    {
        CtxGuard guard(c->cu_ctx);
        if (!guard.ok) {
            c->set_error("cuCtxPushCurrent failed");
            return nullptr;
        }
        // Probe at max dims, not a fixed small shape: static engines
        // (the default trt_engine_settings build) accept only their one
        // resolution.
        const int pw = c->max_w >= 2 ? c->max_w : 64;
        const int ph = c->max_h >= 2 ? c->max_h : 64;
        if (!load_engine(c.get(), params->engine_path, &c->direct, pw, ph))
            return nullptr;
        c->scale = c->direct.out_w / pw;
        const size_t bytes =
            (size_t)3 * c->max_w * c->max_h * 2 * c->scale * c->scale;
        if (!ensure_buffers(c.get(), bytes, bytes))
            return nullptr;
    }
    return c.release();
#endif
}

extern "C" AJI_EXPORT int aji_set_slot(aji_ctx *c, int slot)
{
    // slot 0 = bypass: configure() finds no such slot and reports
    // passthrough, which is exactly the wanted "off" behavior.
    if (!c || slot < 0)
        return AJI_ERR;
    c->slot = slot;
    return AJI_OK;
}

static int configure_even(aji_ctx *c, int w, int h, double fps, int *out_w, int *out_h);

// aji_configure: even sizes only, as always (YUV callers rely on the refusal
// to pass odd-sized video through).
extern "C" AJI_EXPORT int aji_configure(aji_ctx *c, int w, int h, double fps,
                                        int *out_w, int *out_h)
{
    if (!c || w < 2 || h < 2 || (w & 1) || (h & 1))
        return AJI_ERR_SHAPE;
    const int r = configure_even(c, w, h, fps, out_w, out_h);
    if (r >= 0) {
        c->user_in_w = c->in_w;
        c->user_in_h = c->in_h;
        c->user_out_w = c->out_w;
        c->user_out_h = c->out_h;
    }
    return r;
}

// aji_configure_any: odd sizes too, for packed RGB frames. Configure the even
// size one larger and remember the caller's, so frames are edge-padded in and
// cropped out.
extern "C" AJI_EXPORT int aji_configure_any(aji_ctx *c, int w, int h, double fps,
                                            int *out_w, int *out_h)
{
    if (!c || w < 2 || h < 2)
        return AJI_ERR_SHAPE;
    const int pw = (w + 1) & ~1, ph = (h + 1) & ~1;
    int ow = 0, oh = 0;
    const int r = configure_even(c, pw, ph, fps, &ow, &oh);
    if (r < 0)
        return r;
    c->user_in_w = c->in_w;
    c->user_in_h = c->in_h;
    c->user_out_w = c->out_w;
    c->user_out_h = c->out_h;
    bool resizes = false;
    for (const Step &st : c->steps)
        resizes = resizes || st.kind == Step::RESIZE;
    if (pw != w || ph != h) {
        // a resize would blend the padding into the picture, and its output
        // size isn't a whole multiple of the input's
        if (r == 1 && (c->in_w != pw || c->in_h != ph || resizes)) {
            c->active = false;
            c->set_error("odd sizes (%dx%d) need a chain without a resize before the "
                         "upscale", w, h);
            return AJI_ERR_SHAPE;
        }
        c->user_in_w = w;
        c->user_in_h = h;
        c->user_out_w = (int)lround((double)c->out_w * w / pw);
        c->user_out_h = (int)lround((double)c->out_h * h / ph);
        ow = r == 1 ? c->user_out_w : w;
        oh = r == 1 ? c->user_out_h : h;
    }
    if (out_w) *out_w = ow;
    if (out_h) *out_h = oh;
    return r;
}

static int configure_even(aji_ctx *c, int w, int h, double fps, int *out_w, int *out_h)
{
    if (!c || w < 2 || h < 2 || (w & 1) || (h & 1))
        return AJI_ERR_SHAPE;

    // Drain before changing TRT shapes or releasing any captured plan, model or chain buffer.
    CtxGuard guard(c->cu_ctx);
    if (!guard.ok || cudaDeviceSynchronize() != cudaSuccess) {
        c->set_error("could not drain the CUDA context for configure");
        return AJI_ERR_CUDA;
    }
    reset_chain_graphs(c);
#ifndef AJI_NO_TRT  // (aji_cuda has no direct mode: aji_create refuses it)
    if (!c->conf_mode) {
        if (w > c->max_w || h > c->max_h) {
            c->set_error("input %dx%d exceeds direct-mode max %dx%d", w, h,
                         c->max_w, c->max_h);
            return AJI_ERR_SHAPE;
        }
        if (!c->direct.exec->setInputShape(c->direct.in_name,
                                           nvinfer1::Dims4{1, 3, h, w})) {
            c->set_error("engine rejects input %dx%d", w, h);
            return AJI_ERR_SHAPE;
        }
        nvinfer1::Dims od = c->direct.exec->getTensorShape(c->direct.out_name);
        c->in_w = w; c->in_h = h;
        c->out_w = (int)od.d[3]; c->out_h = (int)od.d[2];
        c->active = true;
        if (out_w) *out_w = c->out_w;
        if (out_h) *out_h = c->out_h;
        return 1;
    }
#endif

    // Conf mode: re-read the conf each configure so edits apply without
    // restarting the player (matches the Python init() behavior).
    std::string err;
    aji_conf_load(c->conf_path.c_str(), &c->conf, &err);
#ifdef AJI_NO_TRT
    if (!c->conf.native) {
        // A warning, once per context: the conf asks for TensorRT only, and
        // there is no TensorRT here, so the setting can't do what it says.
        if (!c->warned_native_off && c->logger.fn) {
            c->warned_native_off = true;
            c->logger.fn(c->logger.opaque, /*kWARNING*/ 2,
                         "native=off ignored: TensorRT isn't available (aji_cuda), "
                         "so the native kernels run every model they can");
        }
        c->conf.native = true;
    }
#endif

    c->engines.clear();
    c->natives.clear();
    for (Step &st : c->steps)
        aji_plan_destroy(st.plan);
    c->steps.clear();
    aji_plan_destroy(c->pre_resize_plan);
    aji_plan_destroy(c->pr_pre_plan);
    aji_plan_destroy(c->pr_post_plan);
    c->pre_resize_plan = c->pr_pre_plan = c->pr_post_plan = nullptr;
    c->has_pre_resize = false;
    c->pre_src_w = c->pre_src_h = 0;
    c->work_w = c->work_h = 0;
    rife_teardown(c);
    temporal_teardown(c);
    c->log_info.clear();
    c->log_steps.clear();
    c->active = false;
    c->in_w = w; c->in_h = h;
    c->out_w = w; c->out_h = h;

    auto sit = c->conf.slots.find(c->slot);
    c->span_precision = sit == c->conf.slots.end() ? ajinative::SpanPrecision::Default : sit->second.span_precision;
    std::string profile = sit != c->conf.slots.end()
                              ? sit->second.profile_name : "(missing slot)";
    if (c->slot == 0)
        profile = "Off";  // slot 0 = bypass, deliberately matches nothing
    else if (c->slot < 10)
        profile = std::to_string(c->slot) + ". " + profile;
    c->log_info.push_back("Upscale Profile: " + profile);
    if (!c->gpu_name.empty())
        c->log_info.push_back("GPU: " + c->gpu_name);
    {
        char buf[128];
        snprintf(buf, sizeof(buf),
                 "Original Video Resolution: %dx%d;    Original Video FPS: %.3f",
                 w, h, fps);
        c->log_info.push_back(buf);
    }

    const AjiChainConf *chain = aji_select_chain(c->conf, c->slot, c->model_dir,
                                                 w, h, fps, &c->log_info);
    if (!chain) {
        c->log_info.push_back("No Chains Activated");
        finalize_log(c);
        if (out_w) *out_w = w;
        if (out_h) *out_h = h;
        return 0;
    }

    c->log_info.push_back(
        "Active Upscale Chain: " + std::to_string(chain->index) +
        ";    Resolution Range: " + chain->min_resolution + " - " +
        chain->max_resolution + ";    FPS Range: " + fmt_num(chain->min_fps) +
        " - " + fmt_num(chain->max_fps));

    if (!c->engines_cleaned && !c->check_engines_only) {
        clean_stale_engines(c);
        c->engines_cleaned = true;
    }

    std::string settings_tpl = c->conf.trt_engine_settings.empty()
                                   ? DEFAULT_TRT_ENGINE_SETTINGS
                                   : c->conf.trt_engine_settings;

    int cw = w, ch = h;

    // Temporal models: frame counts per model step (conf override, else the
    // onnx input shape). Each one becomes a temporal stage.
    std::vector<aji_ctx::OnnxFrames> model_frames(chain->models.size());
    int n_temporal = 0;
    for (size_t mi = 0; mi < chain->models.size(); mi++) {
        const auto &m = chain->models[mi];
        if (m.name.empty())
            continue;
        model_frames[mi] = onnx_frames(c, m.name);
        if (m.frames > 0)
            model_frames[mi].frames = m.frames;
        const int t = model_frames[mi].frames;
        // Without a shape profile trtexec replaces dynamic dimensions with
        // 1, creating an unusable engine that gets rebuilt on every retry.
        // Temporal models get an explicit shape below regardless of preset.
        // (aji_cuda builds no engines, so the settings don't apply there.)
        if (kTensorRT && t <= 1 && model_frames[mi].dynamic_input &&
            settings_tpl.find("--minShapes=") == std::string::npos &&
            settings_tpl.find("--optShapes=") == std::string::npos &&
            settings_tpl.find("--maxShapes=") == std::string::npos) {
            c->set_error("%s: Static ONNX requires a model with fixed input "
                         "dimensions. This model has dynamic dimensions; "
                         "select Static or Dynamic in the TensorRT engine "
                         "settings (or set --optShapes=input:%%video_resolution%%).",
                         m.name.c_str());
            finalize_log(c);
            return AJI_ERR_CONF;
        }
        if (t <= 1)
            continue;
        if (t % 2 == 0 || t > AJI_TEMPORAL_MAX) {
            c->set_error("%s: temporal models need an odd frame count up to "
                         "%d (got %d)", m.name.c_str(), AJI_TEMPORAL_MAX, t);
            finalize_log(c);
            return AJI_ERR_CONF;
        }
        if (model_frames[mi].elem_type == 1 /* FLOAT */) {
            c->set_error("%s: model input is fp32; temporal models need fp16 "
                         "I/O (traiNNer-redux convert_to_onnx: io_dtype: fp16)",
                         m.name.c_str());
            finalize_log(c);
            return AJI_ERR_CONF;
        }
        n_temporal++;
    }
    // RIFE-first would feed interpolated frames into the temporal model's
    // window; interpolate the upscaled frames instead.
    const bool rife_before = chain->rife_before_upscale && n_temporal == 0;
    if (chain->rife && chain->rife_before_upscale && n_temporal)
        c->log_steps.push_back("RIFE before upscale is not supported with a "
                               "temporal model; interpolating after upscale");

    // Pre-RIFE downscale: in rife-first mode, hoist the FIRST model's explicit
    // "resize before upscale" ahead of RIFE so interpolation runs on the
    // smaller frame (order: resize -> RIFE -> upscale). The filter applies it
    // to source frames via aji_resize; the upscale chain then starts here at
    // the work resolution. Rife-after and no-RIFE paths are unaffected.
    const bool rife_first_mode = chain->rife && !c->rife_model_dir.empty() &&
                                 rife_before;
    if (rife_first_mode && !chain->models.empty()) {
        int ww, wh;
        if (first_resize_target(chain->models[0], w, h, &ww, &wh)) {
            c->pre_resize_plan = aji_resize_plan_create(w, h, ww, wh);
            if (!c->pre_resize_plan) {
                c->set_error("pre-rife resize plan %dx%d -> %dx%d allocation "
                             "failed", w, h, ww, wh);
                return AJI_ERR_CUDA;
            }
            c->has_pre_resize = true;
            c->pre_src_w = w;
            c->pre_src_h = h;
            c->work_w = ww;
            c->work_h = wh;
            cw = ww;
            ch = wh;
            char buf[160];
            snprintf(buf, sizeof(buf),
                     "Applied Resize Before Upscale: %dx%d (before RIFE)",
                     ww, wh);
            c->log_steps.push_back(buf);
        }
    }
    // RIFE-first interpolates at this resolution (work res if a pre-RIFE
    // downscale was hoisted, else source); the model loop advances cw/ch.
    const int rife_in_w = cw, rife_in_h = ch;

    size_t max_bytes = (size_t)3 * cw * ch * 2;
    if (c->has_pre_resize)  // source-res RGB also passes through aji_resize
        max_bytes = std::max(max_bytes, (size_t)3 * w * h * 2);
    bool any_model = false;

    for (size_t mi = 0; mi < chain->models.size(); mi++) {
        const auto &m = chain->models[mi];
        // model[0]'s explicit "resize before upscale" is hoisted ahead of RIFE
        // (rife-first) and applied by the filter via aji_resize; suppress it
        // here so it isn't re-applied as an upscale step. The maxShapes cap
        // below still guards model[0]'s (work-res) input on dynamic engines.
        const bool skip_resize = (mi == 0 && c->has_pre_resize);
        double factor = m.resize_factor_before_upscale;
        if (m.resize_height_before_upscale != 0 || skip_resize)
            factor = 100;

        char buf[160];
        if (factor != 100) {
            int nw = round_even(cw * factor / 100.0);
            int nh = round_even(ch * factor / 100.0);
            if (nw >= 2 && nh >= 2 && (nw != cw || nh != ch)) {
                if (!push_resize_step(c, &cw, &ch, nw, nh))
                    return AJI_ERR_CUDA;
                snprintf(buf, sizeof(buf),
                         "Applied Resize Factor Before Upscale: %g%%;    "
                         "New Video Resolution: %dx%d", factor, cw, ch);
                c->log_steps.push_back(buf);
            }
        }
        if (!skip_resize && m.resize_height_before_upscale != 0 &&
            (int)m.resize_height_before_upscale != ch) {
            int nw, nh;
            fit_box(cw, ch, m.resize_height_before_upscale * 16.0 / 9.0,
                    m.resize_height_before_upscale, &nw, &nh);
            if (!push_resize_step(c, &cw, &ch, nw, nh))
                return AJI_ERR_CUDA;
            snprintf(buf, sizeof(buf),
                     "Applied Resize Height Before Upscale: %gpx;    "
                     "New Video Resolution: %dx%d",
                     m.resize_height_before_upscale, cw, ch);
            c->log_steps.push_back(buf);
        } else {
            // Dynamic engines (custom trt_engine_settings carrying --maxShapes)
            // can't accept an input larger than their build shape, so clamp to
            // it. Static engines — the default, --optShapes only — are built per
            // resolution and need no cap; large sources upscale natively. (This
            // replaces a hard-coded "downscale anything over 1080p", which only
            // mattered back when every engine was dynamic.)
            int maxW, maxH;
            if (parse_shape_wh(settings_tpl, "--maxShapes", &maxW, &maxH) &&
                (cw > maxW || ch > maxH)) {
                int nw, nh;
                fit_within(cw, ch, maxW, maxH, &nw, &nh);
                if (nw >= 2 && nh >= 2 && (nw != cw || nh != ch)) {
                    if (!push_resize_step(c, &cw, &ch, nw, nh))
                        return AJI_ERR_CUDA;
                    snprintf(buf, sizeof(buf),
                             "Applied Resize to fit dynamic engine max shape;"
                             "    New Video Resolution: %dx%d", cw, ch);
                    c->log_steps.push_back(buf);
                }
            }
        }
        max_bytes = std::max(max_bytes, (size_t)3 * cw * ch * 2);

        if (m.name.empty())
            continue;

        // Temporal models are built static at the input padded to mod 32:
        // the exported graphs only accept their alignment (TFDAT: 8-32 by
        // scale), and the output is cropped back.
        const int t = model_frames[mi].frames;

        // The native kernels when they can run this model (unless native=off), else TensorRT below.
        // detail goes under the model's step: which of the two runs it, and why not native.
        std::string detail;
        if (c->conf.native && t <= 1) {
            std::string why, what;
            auto ex = try_native(c, m.name, cw, ch, &why, &what);
            if (ex) {
                cw = ex->out_w(); ch = ex->out_h();
                c->natives.push_back(std::move(ex));
                c->steps.push_back({Step::NATIVE, cw, ch, (int)c->natives.size() - 1});
                snprintf(buf, sizeof(buf),
                         "Applied Model: %s;    New Video Resolution: %dx%d",
                         m.name.c_str(), cw, ch);
                any_model = true;
                c->log_steps.push_back(AjiLogStep(buf, aji_native_detail(what)));
                max_bytes = std::max(max_bytes, (size_t)3 * cw * ch * 2);
                continue;
            }
            detail = fallback_detail(c, why);
        }

        const bool rank5 = t > 1 && model_frames[mi].rank5;
        const int bw = t > 1 ? (cw + 31) / 32 * 32 : cw;
        const int bh = t > 1 ? (ch + 31) / 32 * 32 : ch;
        // Temporal models on the native kernels when they can (unless native=off), else TensorRT below
        std::shared_ptr<ajinative::VidNet> tnative;
        if (c->conf.native && t > 1) {
            std::string why;
            tnative = try_native_temporal(c, m.name, bw, bh, t, &why);
            detail = tnative ? aji_native_detail(tnative->describe()) : fallback_detail(c, why);
            if (!tnative && why.rfind("RVSR", 0) == 0) {
                c->set_error("%s: %s", m.name.c_str(), why.c_str());
                finalize_log(c);
                return AJI_ERR_CONF;
            }
        }
        if (tnative) {
            const int sc = tnative->scale();
            c->temporal.st.emplace_back();
            auto &T = c->temporal.st.back();
            T.t = t;
            T.r = (t - 1) / 2;
            T.w = cw; T.h = ch;
            T.pw = bw; T.ph = bh;
            T.pow = bw * sc; T.poh = bh * sc;
            T.ow = cw * sc; T.oh = ch * sc;
            T.threshold = (float)m.temporal_scene_threshold;
            T.step_idx = c->steps.size();
            T.native = tnative;
            c->steps.push_back({Step::TEMPORAL, T.ow, T.oh, -1});
            max_bytes = std::max(max_bytes, (size_t)3 * T.ow * T.oh * 2);
            cw = T.ow; ch = T.oh;
            if (T.threshold > 0)
                snprintf(buf, sizeof(buf),
                         "Applied Temporal Model: %s (%d frames, scene "
                         "threshold %g);    New Video Resolution: %dx%d",
                         m.name.c_str(), t, T.threshold, cw, ch);
            else
                snprintf(buf, sizeof(buf),
                         "Applied Temporal Model: %s (%d frames);    "
                         "New Video Resolution: %dx%d",
                         m.name.c_str(), t, cw, ch);
            any_model = true;
            c->log_steps.push_back(AjiLogStep(buf, detail));
            continue;
        }
        char dims[64];
        if (rank5)
            snprintf(dims, sizeof(dims), "1x%dx3x%dx%d", t, bh, bw);
        else
            snprintf(dims, sizeof(dims), "1x%dx%dx%d", 3 * t, bh, bw);
        std::string settings = settings_tpl;
        if (t > 1 && settings.find("%video_resolution%") == std::string::npos)
            settings = DEFAULT_TRT_ENGINE_SETTINGS;  // custom 1x3 shapes
        size_t pos;
        while ((pos = settings.find("%video_resolution%")) != std::string::npos)
            settings.replace(pos, strlen("%video_resolution%"), dims);

        const std::string epath =
            engine_path_for(c->model_dir, m.name, settings, c->cuda_dev);
        ModelEngine me;
        const size_t logged = c->log_steps.size();
        int er = ensure_engine(c, m.name, settings, epath, &me, bw, bh, 3 * t,
                               nullptr, rank5 ? t : 0);
        if (er <= 0 && c->log_steps.size() > logged)
            c->log_steps.back().detail = detail;  // under its "Building ..." step
        if (er < 0) {
            finalize_log(c);
            return AJI_ERR_ENGINE;
        }
        if (er == 0) {
            // building in the background: passthrough until aji_poll()
            // says to reconfigure
            finalize_log(c);
            if (out_w) *out_w = w;
            if (out_h) *out_h = h;
            return 0;
        }
        if (t > 1) {
            c->temporal.st.emplace_back();
            auto &T = c->temporal.st.back();
            const int sx = me.out_w / bw, sy = me.out_h / bh;
            if (sx < 1 || sy < 1 || me.out_w != sx * bw ||
                me.out_h != sy * bh) {
                c->set_error("%s: output %dx%d is not an integer scale of the "
                             "input %dx%d", m.name.c_str(), me.out_w,
                             me.out_h, bw, bh);
                finalize_log(c);
                return AJI_ERR_ENGINE;
            }
            T.t = t;
            T.r = (t - 1) / 2;
            T.w = cw; T.h = ch;
            T.pw = bw; T.ph = bh;
            T.pow = me.out_w; T.poh = me.out_h;
            T.ow = cw * sx; T.oh = ch * sy;
            T.threshold = (float)m.temporal_scene_threshold;
            T.step_idx = c->steps.size();
            c->engines.push_back(std::move(me));
            c->steps.push_back({Step::TEMPORAL, T.ow, T.oh,
                                (int)c->engines.size() - 1});
            max_bytes = std::max(max_bytes, (size_t)3 * T.ow * T.oh * 2);
            cw = T.ow; ch = T.oh;
            if (T.threshold > 0)
                snprintf(buf, sizeof(buf),
                         "Applied Temporal Model: %s (%d frames, scene "
                         "threshold %g);    New Video Resolution: %dx%d",
                         m.name.c_str(), t, T.threshold, cw, ch);
            else
                snprintf(buf, sizeof(buf),
                         "Applied Temporal Model: %s (%d frames);    "
                         "New Video Resolution: %dx%d",
                         m.name.c_str(), t, cw, ch);
        } else {
            cw = me.out_w; ch = me.out_h;
            c->engines.push_back(std::move(me));
            c->steps.push_back({Step::MODEL, cw, ch,
                                (int)c->engines.size() - 1});
            snprintf(buf, sizeof(buf),
                     "Applied Model: %s;    New Video Resolution: %dx%d",
                     m.name.c_str(), cw, ch);
        }
        any_model = true;
        c->log_steps.push_back(AjiLogStep(buf, detail));
        max_bytes = std::max(max_bytes, (size_t)3 * cw * ch * 2);
    }

    if (chain->rife) {
        if (!c->rife_model_dir.empty()) {
            // RIFE-first interpolates at the work resolution (source, or the
            // hoisted pre-RIFE downscale); the upscale models then run on every
            // frame. The default (rife-after) interpolates the already-upscaled
            // frames (cw, ch). aji_infer_rife validates its inputs against these
            // configured dims either way.
            const int rw = rife_before ? rife_in_w : cw;
            const int rh = rife_before ? rife_in_h : ch;
            if (!setup_rife(c, chain, rw, rh, fps, rife_before)) {
                finalize_log(c);
                return AJI_ERR_ENGINE;
            }
            c->rife.before_upscale = rife_before;
        } else {
            c->log_steps.push_back(
                "RIFE requested by the chain but no rife model dir is "
                "configured; interpolation disabled");
        }
    }

    finalize_log(c);

    if (!any_model && c->steps.empty() && !c->has_pre_resize) {
        if (out_w) *out_w = w;
        if (out_h) *out_h = h;
        // chain selected no scaling work and no pre-RIFE downscale; rife (if
        // enabled above) still interpolates between the passthrough frames
        return 0;
    }

    // A single native step reads source-sized RGB from buf[0] and writes its result to buf[1].
    const bool single_native = c->steps.size() == 1 && c->steps[0].kind == Step::NATIVE &&
                               !c->has_pre_resize && !c->rife.enabled && c->temporal.st.empty();
    const size_t first_bytes = single_native ? (size_t)3 * w * h * 2 : max_bytes;
    if (!ensure_buffers(c, first_bytes, max_bytes))
        return AJI_ERR_CUDA;
    if (!c->temporal.st.empty() && !setup_temporal(c))
        return AJI_ERR_CUDA;

    // In hoist mode the filter downscales source -> work via aji_resize and
    // feeds work-res frames to the upscale chain, so the chain's input geometry
    // is the work resolution (aji_infer validates in->w/h against c->in_w/in_h).
    c->in_w = c->has_pre_resize ? c->work_w : w;
    c->in_h = c->has_pre_resize ? c->work_h : h;
    c->out_w = cw;
    c->out_h = ch;
    c->active = true;
    if (out_w) *out_w = cw;
    if (out_h) *out_h = ch;
    return 1;
}

static int run_chain(aji_ctx *c, const aji_frame *in, const aji_frame *out,
                     cudaStream_t stream);

static bool ensure_stage(void **p, size_t *cur, size_t need)
{
    if (*p && *cur >= need)
        return true;
    cudaFree(*p);
    *p = nullptr;
    *cur = 0;
    if (cudaMalloc(p, need) != cudaSuccess)
        return false;
    *cur = need;
    return true;
}

static bool copy_plane(void *dst, size_t dpitch, const void *src,
                       size_t spitch, size_t row_bytes, size_t rows,
                       cudaStream_t s)
{
    return cudaMemcpy2DAsync(dst, dpitch, src, spitch, row_bytes, rows,
                             cudaMemcpyDeviceToDevice, s) == cudaSuccess;
}

// Identify every caller-plane conversion by its actual CUfunction, then verify the captured
// pointer and pitch for each plane. TensorRT may insert its own kernels, events or child graphs.
static bool find_frame_nodes(aji_ctx *c, const aji_frame &in, const aji_frame &out)
{
    auto &graph = c->frame_graph;
    const auto kernels = ajigraph::conversion_kernels(in.format, out.format, c->post_plan);
    std::vector<cudaFunction_t> functions(kernels.size());
    std::vector<bool> found(kernels.size());
    for (size_t i = 0; i < kernels.size(); ++i)
        if (cudaGetFuncBySymbol(&functions[i], kernels[i].symbol) != cudaSuccess) return false;

    size_t count = 0;
    if (cudaGraphGetNodes(graph.source, nullptr, &count) != cudaSuccess || !count) return false;
    std::vector<cudaGraphNode_t> nodes(count);
    if (cudaGraphGetNodes(graph.source, nodes.data(), &count) != cudaSuccess) return false;
    for (auto node : nodes) {
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(node, &type) != cudaSuccess) return false;
        if (type != cudaGraphNodeTypeKernel) continue;
        CUDA_KERNEL_NODE_PARAMS driver{};
        if (cuGraphKernelNodeGetParams(node, &driver) != CUDA_SUCCESS) return false;
        CUfunction func = driver.func;
        if (!func && driver.kern && cuKernelGetFunction(&func, driver.kern) != CUDA_SUCCESS)
            return false;
        const auto it = std::find(functions.begin(), functions.end(), func);
        if (it == functions.end()) continue;  // model or internal resize/filter kernel
        const size_t i = it - functions.begin();
        const auto &kernel = kernels[i];
        if (!kernel.expected || found[i] || !driver.kernelParams || driver.extra ||
            !kernel.matches(driver.kernelParams, kernel.output ? out : in))
            return false;
        graph.nodes.emplace_back();
        auto &binding = graph.nodes.back();
        binding.node = node;
        binding.params = driver;  // as captured: func or kern, launch geometry, shared memory
        binding.kernel = kernel;
        // Copy every argument's value now, while the captured node's own storage is known to
        // hold them, so the update never reads parameter storage it doesn't own.
        if (!kernel.own(driver.kernelParams, binding.values)) return false;
        found[i] = true;
    }
    for (size_t i = 0; i < kernels.size(); ++i)
        if (found[i] != kernels[i].expected) return false;
    return true;
}

static bool infer_via_frame_graph(aji_ctx *c, const aji_frame *in, const aji_frame *out,
                                  cudaStream_t stream, int *ret)
{
    auto &graph = c->frame_graph;
    auto disable = [&]() {
        graph.clear();
        cudaGetLastError();
        c->update_ok = false;
        c->verbose("updatable frame graph unavailable; using staged fallback");
    };
    if (graph.exec) {
        for (auto &node : graph.nodes) {
            ajigraph::KernelArgs args{};
            node.kernel.point(node.values, args.data());
            node.kernel.bind(args.data(), node.kernel.output ? *out : *in);
            auto params = node.params;
            params.kernelParams = args.data();
            if (cuGraphExecKernelNodeSetParams((CUgraphExec)graph.exec, node.node, &params) != CUDA_SUCCESS) {
                disable();  // discard even a partially updated exec; nothing launched for this frame
                return false;
            }
        }
        if (cudaGraphLaunch(graph.exec, stream) != cudaSuccess) {
            disable();
            c->set_error("CUDA frame graph launch failed");
            *ret = AJI_ERR_CUDA;
        } else {
            *ret = AJI_OK;
        }
        return true;
    }

    // Eager warmup produces this frame and allocates all shape-dependent plans and model scratch.
    *ret = run_chain(c, in, out, stream);
    if (*ret != AJI_OK) return true;
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        c->set_error("CUDA frame graph warmup failed");
        *ret = AJI_ERR_CUDA;
        return true;
    }
    bool ok = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
    if (ok) {
        const int body = run_chain(c, in, out, stream);
        const auto ended = cudaStreamEndCapture(stream, &graph.source);  // always end a begun capture
        ok = body == AJI_OK && ended == cudaSuccess && graph.source;
    }
    if (ok && find_frame_nodes(c, *in, *out) &&
        cudaGraphInstantiate(&graph.exec, graph.source, 0) == cudaSuccess) {
        c->verbose("captured updatable frame graph (%zu conversion nodes)", graph.nodes.size());
    } else {
        disable();
        c->errbuf[0] = '\0';  // the optional capture failed after the warmup produced valid output
    }
    return true;
}

// Run the chain via a captured CUDA graph. Returns true if the frame was
// handled (*ret holds the status); false means fall back to the plain path.
static bool infer_via_staged_graph(aji_ctx *c, const aji_frame *in,
                            const aji_frame *out, cudaStream_t stream,
                            int *ret)
{
    const bool out444 = aji_format_is_444(out->format);
    const bool in444 = aji_format_is_444(in->format);
    const int bpp = (in->format == AJI_FMT_P010 || in444) ? 2 : 1;
    // output bytes/sample is the OUTPUT format's (NV12 is the only 8-bit one);
    // input bpp must not leak in here, or NV12->P010 staging is half-sized.
    const int obpp = out->format == AJI_FMT_NV12 ? 1 : 2;
    const size_t in_row = (size_t)in->width * bpp;
    const size_t out_row = (size_t)out->width * obpp;
    const size_t in_y = in_row * in->height;
    const size_t out_y = out_row * out->height;

    if (!ensure_stage(&c->stage_in, &c->stage_in_bytes,
                      in444 ? in_y * 3 : in_y * 3 / 2) ||
        !ensure_stage(&c->stage_out, &c->stage_out_bytes,
                      out444 ? out_y * 3 : out_y * 3 / 2)) {
        c->staged_ok = false;
        return false;
    }

    // staging descriptors: same colorimetry tags, packed strides
    aji_frame sin = *in, sout = *out;
    sin.plane[0] = c->stage_in;
    sin.plane[1] = (char *)c->stage_in + in_y;
    sin.stride[0] = sin.stride[1] = (ptrdiff_t)in_row;
    if (in444) {
        sin.plane[2] = (char *)c->stage_in + 2 * in_y;
        sin.stride[2] = (ptrdiff_t)in_row;
    }
    sout.plane[0] = c->stage_out;
    sout.plane[1] = (char *)c->stage_out + out_y;
    sout.stride[0] = sout.stride[1] = (ptrdiff_t)out_row;
    if (out444) {
        sout.plane[2] = (char *)c->stage_out + 2 * out_y;
        sout.stride[2] = (ptrdiff_t)out_row;
    }

    // 4:2:0 chroma is half-height (one interleaved CbCr plane); 4:4:4 is three
    // full-height planes.
    if (!copy_plane(sin.plane[0], in_row, in->plane[0], in->stride[0],
                    in_row, in->height, stream) ||
        !copy_plane(sin.plane[1], in_row, in->plane[1], in->stride[1],
                    in_row, in444 ? in->height : in->height / 2, stream) ||
        (in444 &&
         !copy_plane(sin.plane[2], in_row, in->plane[2], in->stride[2],
                     in_row, in->height, stream))) {
        c->staged_ok = false;
        return false;
    }

    if (!c->staged_exec) {
        // Warmup run on the staging buffers: performs all lazy allocations
        // (plans, TRT internals) so the capture below is allocation-free,
        // and already computes this frame's output.
        *ret = run_chain(c, &sin, &sout, stream);
        if (*ret != AJI_OK)
            return true;
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            c->set_error("staged CUDA graph warmup failed");
            *ret = AJI_ERR_CUDA;
            return true;
        }

        cudaGraph_t graph = nullptr;
        bool ok = cudaStreamBeginCapture(stream,
                      cudaStreamCaptureModeThreadLocal) == cudaSuccess;
        if (ok) {
            ok = run_chain(c, &sin, &sout, stream) == AJI_OK;
            // EndCapture must run even on failure to unstick the stream.
            cudaError_t ce = cudaStreamEndCapture(stream, &graph);
            ok = ok && ce == cudaSuccess && graph;
        }
        if (ok)
            ok = cudaGraphInstantiate(&c->staged_exec, graph, 0) == cudaSuccess;
        if (graph)
            cudaGraphDestroy(graph);
        if (ok) {
            c->verbose("chain captured as staged CUDA graph");
        } else {
            if (c->staged_exec) cudaGraphExecDestroy(c->staged_exec);
            c->staged_exec = nullptr;
            cudaGetLastError();  // clear sticky capture errors
            c->errbuf[0] = '\0';
            c->staged_ok = false;
            c->verbose("CUDA graph capture unavailable; per-call launches");
            // the warmup output on staging is still valid - fall through
        }
    } else {
        if (cudaGraphLaunch(c->staged_exec, stream) != cudaSuccess) {
            cudaGraphExecDestroy(c->staged_exec);
            c->staged_exec = nullptr;
            cudaGetLastError();
            c->staged_ok = false;
            return false;  // plain path recomputes from the real frame
        }
    }

    if (!copy_plane(out->plane[0], out->stride[0], sout.plane[0], out_row,
                    out_row, out->height, stream) ||
        !copy_plane(out->plane[1], out->stride[1], sout.plane[1], out_row,
                    out_row, out444 ? out->height : out->height / 2,
                    stream) ||
        (out444 &&
         !copy_plane(out->plane[2], out->stride[2], sout.plane[2], out_row,
                     out_row, out->height, stream))) {
        c->set_error("staging copy-out failed");
        *ret = AJI_ERR_CUDA;
        return true;
    }
    *ret = AJI_OK;
    return true;
}

// Packed RGB: capture the chain against the frames' own pointers and replay
// it while they repeat. Returns true if the frame was handled (*ret holds the
// status); false means run the plain path.
static bool infer_via_packed_graph(aji_ctx *c, const aji_frame *in,
                                   const aji_frame *out, cudaStream_t stream,
                                   int *ret)
{
    void *key[6] = {in->plane[0], (void *)in->stride[0], out->plane[0],
                    (void *)out->stride[0], (void *)(intptr_t)in->format,
                    (void *)(intptr_t)out->format};
    if (c->packed_exec && memcmp(key, c->packed_key, sizeof(key)) == 0) {
        if (cudaGraphLaunch(c->packed_exec, stream) == cudaSuccess) {
            *ret = AJI_OK;
            return true;
        }
        cudaGetLastError();
        c->packed_graph_ok = false;
        return false;
    }
    if (c->packed_exec) {
        // New pointers: the old graph may still be running on the stream.
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            c->set_error("could not drain the packed frame graph");
            *ret = AJI_ERR_CUDA;
            return true;
        }
        cudaGraphExecDestroy(c->packed_exec);
        c->packed_exec = nullptr;
        if (++c->packed_recaptures > 3) {
            c->packed_graph_ok = false;
            c->verbose("packed frames change buffers every call; per-call launches");
            return false;
        }
    }
    // Warmup: lazy allocations happen here, so the capture is allocation-free.
    *ret = run_chain(c, in, out, stream);
    if (*ret != AJI_OK)
        return true;
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        c->set_error("packed CUDA graph warmup failed");
        *ret = AJI_ERR_CUDA;
        return true;
    }
    cudaGraph_t graph = nullptr;
    bool ok = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
    if (ok) {
        ok = run_chain(c, in, out, stream) == AJI_OK;
        const cudaError_t ce = cudaStreamEndCapture(stream, &graph);
        ok = ok && ce == cudaSuccess && graph;
    }
    if (ok)
        ok = cudaGraphInstantiate(&c->packed_exec, graph, 0) == cudaSuccess;
    if (graph)
        cudaGraphDestroy(graph);
    if (ok) {
        memcpy(c->packed_key, key, sizeof(key));
        c->verbose("packed RGB chain captured as a CUDA graph");
    } else {
        if (c->packed_exec) cudaGraphExecDestroy(c->packed_exec);
        c->packed_exec = nullptr;
        cudaGetLastError();
        c->errbuf[0] = '\0';
        c->packed_graph_ok = false;
        c->verbose("CUDA graph capture unavailable for packed frames; per-call launches");
    }
    return true;  // the warmup already wrote this frame's output
}

extern "C" AJI_EXPORT int aji_infer(aji_ctx *c, const aji_frame *in,
                                    const aji_frame *out, void *cu_stream)
{
    if (!c || !in || !out)
        return AJI_ERR;
    if (!c->active) {
        c->set_error("aji_infer without an active configuration");
        return AJI_ERR;
    }
    if (c->temporal.enabled) {
        c->set_error("the active chain has a temporal model: use "
                     "aji_ingest + aji_infer_seq");
        return AJI_ERR;
    }
    const bool packed = aji_format_is_packed_rgb(in->format);
    if (packed != aji_format_is_packed_rgb(out->format)) {
        c->set_error("packed RGB frames (bgra8/rgba8) need packed RGB on both "
                     "sides (input %d, output %d)", in->format, out->format);
        return AJI_ERR_FORMAT;
    }
    if (packed) {
        for (const aji_frame *f : {in, out}) {
            if (((uintptr_t)f->plane[0] & 3) || (f->stride[0] & 3) ||
                f->stride[0] < (ptrdiff_t)f->width * 4) {
                c->set_error("packed RGB planes need 4-byte alignment and a stride of "
                             "at least 4 * width (plane %p, stride %td, width %d)",
                             f->plane[0], f->stride[0], f->width);
                return AJI_ERR_FORMAT;
            }
        }
    }
    if (!packed && in->format != AJI_FMT_NV12 && in->format != AJI_FMT_P010 &&
        !aji_format_is_444(in->format)) {
        c->set_error("unsupported input format %d", in->format);
        return AJI_ERR_FORMAT;
    }
    // Output is independent of input: any 4:2:0 (NV12/P010) or 4:4:4
    // (planar 4:4:4). The post-kernel quantizes to the output format's depth,
    // so NV12->P010 (8-bit source, 10-bit output) and P010->NV12 are on-GPU.
    if (!packed && out->format != AJI_FMT_NV12 && out->format != AJI_FMT_P010 &&
        !aji_format_is_444(out->format)) {
        c->set_error("unsupported output format %d (nv12/p010/planar 444)",
                     out->format);
        return AJI_ERR_FORMAT;
    }
    const int ew = packed ? c->user_in_w : c->in_w, eh = packed ? c->user_in_h : c->in_h;
    const int eow = packed ? c->user_out_w : c->out_w, eoh = packed ? c->user_out_h : c->out_h;
    if (in->width != ew || in->height != eh || out->width != eow || out->height != eoh) {
        c->set_error("frame dims %dx%d->%dx%d do not match configured %dx%d->%dx%d",
                     in->width, in->height, out->width, out->height, ew, eh, eow, eoh);
        return AJI_ERR_SHAPE;
    }

    CtxGuard guard(c->cu_ctx);
    if (!guard.ok) {
        c->set_error("cuCtxPushCurrent failed");
        return AJI_ERR_CUDA;
    }
    cudaStream_t stream = (cudaStream_t)cu_stream;

    if (packed) {
        if (c->graphs_enabled) {
            // Same rule as below: a change of frame key drains and drops every
            // captured graph, so switching between packed and YUV frames (or
            // BGRA and RGBA) never replays a graph built for the other.
            const auto key = ajigraph::frame_key(*in, *out);
            if (c->graph_key != key) {
                if (c->graph_key != ajigraph::FrameKey{} && cudaDeviceSynchronize() != cudaSuccess) {
                    c->set_error("could not drain previous frame graph");
                    return AJI_ERR_CUDA;
                }
                reset_chain_graphs(c);
                c->graph_key = key;
            }
        }
        int ret;
        // RIFE chains: no caller-plane replay until validated (as below).
        if (c->graphs_enabled && c->packed_graph_ok && !c->rife.enabled && stream &&
            stream != cudaStreamLegacy && stream != cudaStreamPerThread &&
            infer_via_packed_graph(c, in, out, stream, &ret))
            return ret;
        return run_chain(c, in, out, stream);
    }

    if (c->graphs_enabled) {
        const auto key = ajigraph::frame_key(*in, *out);
        if (c->graph_key != key) {
            // Also invalidate on an eager/default-stream call: it may replace the pre/post plan.
            if (c->graph_key != ajigraph::FrameKey{} && cudaDeviceSynchronize() != cudaSuccess) {
                c->set_error("could not drain previous frame graph");
                return AJI_ERR_CUDA;
            }
            reset_chain_graphs(c);
            c->graph_key = key;
        }
        if (stream && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
            int ret;
            // RIFE-enabled chains keep staging until caller-plane replay is validated with interpolation.
            if (c->update_ok && !c->rife.enabled && infer_via_frame_graph(c, in, out, stream, &ret))
                return ret;
            if (c->staged_ok && infer_via_staged_graph(c, in, out, stream, &ret))
                return ret;
        }
    }
    return run_chain(c, in, out, stream);
}

// ---- D3D11 textures (aji.h: aji_d3d11_register / aji_infer_d3d11).
struct aji_d3d11_image {
#ifdef _WIN32
    cudaGraphicsResource_t res = nullptr;
#endif
    int width = 0, height = 0, format = 0, access = 0;
};

#ifdef _WIN32
static bool ensure_linear(aji_ctx *c, void **buf, size_t *have, size_t n)
{
    if (*buf && *have >= n)
        return true;
    cudaFree(*buf);
    *buf = nullptr;
    *have = 0;
    if (cudaMalloc(buf, n) != cudaSuccess) {
        *buf = nullptr;
        c->set_error("cudaMalloc(%zu) failed for a D3D11 frame copy", n);
        return false;
    }
    *have = n;
    return true;
}
#endif

extern "C" AJI_EXPORT int aji_d3d11_caps(aji_ctx *c)
{
#ifdef _WIN32
    return c ? AJI_D3D11_IMAGES : 0;  // CUDA registers unshared textures
#else
    (void)c;
    return 0;
#endif
}

extern "C" AJI_EXPORT aji_d3d11_image *aji_d3d11_register(aji_ctx *c, void *texture,
                                                          int access)
{
    if (!c)
        return nullptr;
#ifdef _WIN32
    if (!texture || (access != AJI_D3D11_READ && access != AJI_D3D11_WRITE)) {
        c->set_error("aji_d3d11_register: need a texture and AJI_D3D11_READ or _WRITE");
        return nullptr;
    }
    auto *tex = (ID3D11Texture2D *)texture;
    D3D11_TEXTURE2D_DESC d{};
    tex->GetDesc(&d);
    int format = 0;
    if (d.Format == DXGI_FORMAT_B8G8R8A8_UNORM) format = AJI_FMT_BGRA8;
    else if (d.Format == DXGI_FORMAT_R8G8B8A8_UNORM) format = AJI_FMT_RGBA8;
    if (!format || d.MipLevels != 1 || d.ArraySize != 1 || d.SampleDesc.Count != 1) {
        c->set_error("aji_d3d11_register: texture must be B8G8R8A8_UNORM or "
                     "R8G8B8A8_UNORM, one mip, one slice, no MSAA (format %d, "
                     "mips %u, slices %u, samples %u)", (int)d.Format, d.MipLevels,
                     d.ArraySize, d.SampleDesc.Count);
        return nullptr;
    }
    CtxGuard guard(c->cu_ctx);
    if (!guard.ok) {
        c->set_error("cuCtxPushCurrent failed");
        return nullptr;
    }
    auto img = std::make_unique<aji_d3d11_image>();
    cudaError_t e = cudaGraphicsD3D11RegisterResource(&img->res, tex,
                                                      cudaGraphicsRegisterFlagsNone);
    if (e == cudaSuccess)
        e = cudaGraphicsResourceSetMapFlags(img->res, access == AJI_D3D11_READ
                                            ? cudaGraphicsMapFlagsReadOnly
                                            : cudaGraphicsMapFlagsWriteDiscard);
    if (e != cudaSuccess) {
        if (img->res) cudaGraphicsUnregisterResource(img->res);
        cudaGetLastError();
        c->set_error("cudaGraphicsD3D11RegisterResource failed: %s (is the D3D11 "
                     "device on this GPU?)", cudaGetErrorString(e));
        return nullptr;
    }
    img->width = (int)d.Width;
    img->height = (int)d.Height;
    img->format = format;
    img->access = access;
    return img.release();
#else
    (void)texture; (void)access;
    c->set_error("aji_d3d11_register: Windows only");
    return nullptr;
#endif
}

extern "C" AJI_EXPORT void aji_d3d11_unregister(aji_ctx *c, aji_d3d11_image *img)
{
    if (!c || !img)
        return;
#ifdef _WIN32
    CtxGuard guard(c->cu_ctx);
    if (img->res)
        cudaGraphicsUnregisterResource(img->res);
#endif
    delete img;
}

extern "C" AJI_EXPORT int aji_infer_d3d11(aji_ctx *c, aji_d3d11_image *in,
                                          aji_d3d11_image *out, void *cu_stream)
{
    if (!c || !in || !out || in == out)
        return AJI_ERR;
#ifdef _WIN32
    if (in->access != AJI_D3D11_READ || out->access != AJI_D3D11_WRITE) {
        c->set_error("aji_infer_d3d11: input must be registered for reading, "
                     "output for writing");
        return AJI_ERR;
    }
    CtxGuard guard(c->cu_ctx);
    if (!guard.ok) {
        c->set_error("cuCtxPushCurrent failed");
        return AJI_ERR_CUDA;
    }
    if (!c->active || in->width != c->user_in_w || in->height != c->user_in_h ||
        out->width != c->user_out_w || out->height != c->user_out_h) {
        // checked before the linear buffers can be reallocated under a
        // graph that may still be running
        c->set_error("aji_infer_d3d11: images %dx%d->%dx%d do not match the configured "
                     "%dx%d->%dx%d", in->width, in->height, out->width, out->height,
                     c->user_in_w, c->user_in_h, c->user_out_w, c->user_out_h);
        return AJI_ERR_SHAPE;
    }
    cudaStream_t stream = (cudaStream_t)cu_stream;
    const size_t in_pitch = (size_t)in->width * 4, out_pitch = (size_t)out->width * 4;
    if (!ensure_linear(c, &c->d3d_in, &c->d3d_in_bytes, in_pitch * in->height) ||
        !ensure_linear(c, &c->d3d_out, &c->d3d_out_bytes, out_pitch * out->height))
        return AJI_ERR_CUDA;

    cudaGraphicsResource_t res[2] = {in->res, out->res};
    cudaError_t e = cudaGraphicsMapResources(2, res, stream);
    if (e != cudaSuccess) {
        cudaGetLastError();
        c->set_error("cudaGraphicsMapResources failed: %s", cudaGetErrorString(e));
        return AJI_ERR_CUDA;
    }
    cudaArray_t ain = nullptr, aout = nullptr;
    e = cudaGraphicsSubResourceGetMappedArray(&ain, in->res, 0, 0);
    if (e == cudaSuccess)
        e = cudaGraphicsSubResourceGetMappedArray(&aout, out->res, 0, 0);
    if (e == cudaSuccess)
        e = cudaMemcpy2DFromArrayAsync(c->d3d_in, in_pitch, ain, 0, 0, in_pitch,
                                       in->height, cudaMemcpyDeviceToDevice, stream);
    int ret = AJI_OK;
    if (e != cudaSuccess) {
        c->set_error("reading the D3D11 input failed: %s", cudaGetErrorString(e));
        ret = AJI_ERR_CUDA;
    } else {
        aji_frame fi{}, fo{};
        fi.width = in->width; fi.height = in->height; fi.format = in->format;
        fi.plane[0] = c->d3d_in; fi.stride[0] = (ptrdiff_t)in_pitch;
        fo.width = out->width; fo.height = out->height; fo.format = out->format;
        fo.plane[0] = c->d3d_out; fo.stride[0] = (ptrdiff_t)out_pitch;
        ret = aji_infer(c, &fi, &fo, stream);
        if (ret == AJI_OK) {
            e = cudaMemcpy2DToArrayAsync(aout, 0, 0, c->d3d_out, out_pitch, out_pitch,
                                         out->height, cudaMemcpyDeviceToDevice, stream);
            if (e != cudaSuccess) {
                c->set_error("writing the D3D11 output failed: %s", cudaGetErrorString(e));
                ret = AJI_ERR_CUDA;
            }
        }
    }
    e = cudaGraphicsUnmapResources(2, res, stream);
    if (e != cudaSuccess && ret == AJI_OK) {
        c->set_error("cudaGraphicsUnmapResources failed: %s", cudaGetErrorString(e));
        ret = AJI_ERR_CUDA;
    }
    cudaGetLastError();
    return ret;
#else
    (void)cu_stream;
    c->set_error("aji_infer_d3d11: Windows only");
    return AJI_ERR;
#endif
}

// Source frame -> fp16 NCHW RGB in dst (the chain's first buffer).
static int run_pre(aji_ctx *c, const aji_frame *in, void *dst,
                   cudaStream_t stream)
{
    if (aji_format_is_packed_rgb(in->format)) {
        int perr = aji_run_pre_packed8(in->format, in->width, in->height,
                                       in->plane[0], in->stride[0], c->in_w, c->in_h,
                                       dst, stream);
        if (perr) {
            c->set_error("packed pre-kernel failed: %s",
                         cudaGetErrorString((cudaError_t)perr));
            return AJI_ERR_CUDA;
        }
        return AJI_OK;
    }
    const aji_csp csp = make_csp(in);

    // 4:4:4 input is already full-resolution: pure matrix convert, no chroma
    // upsample and no plan (aji_pre_plan_create hardcodes w>>1/h>>1 chroma and
    // would silently corrupt 444). Mirrors the RIFE f444 branch.
    const bool in444 = aji_format_is_444(in->format);
    if (!in444) {
        const int pkey[4] = {in->format, in->width, in->height, in->siting};
        if (!c->pre_plan || memcmp(pkey, c->pre_key, sizeof(pkey)) != 0) {
            aji_plan_destroy(c->pre_plan);
            c->pre_plan = aji_pre_plan_create(in->format, in->width, in->height,
                                              in->siting, AJI_FILTER_SPLINE36);
            if (!c->pre_plan) {
                c->set_error("pre plan allocation failed");
                return AJI_ERR_CUDA;
            }
            memcpy(c->pre_key, pkey, sizeof(pkey));
        }
    }

    int err = in444
        ? aji_run_pre444(in->width, in->height, in->plane[0], in->stride[0],
                         in->plane[1], in->stride[1], in->plane[2],
                         in->stride[2], &csp, dst, stream)
        : aji_run_pre(c->pre_plan, in->plane[0], in->stride[0],
                      in->plane[1], in->stride[1], &csp, dst, stream);
    if (err) {
        c->set_error("pre-kernel failed: %s", cudaGetErrorString((cudaError_t)err));
        return AJI_ERR_CUDA;
    }
    return AJI_OK;
}

#ifdef AJI_NO_TRT
// No engines in aji_cuda: configure never makes a MODEL step or an engine
// temporal stage or RIFE, so these are never reached.
static int enqueue_model(aji_ctx *c, ModelEngine &, void *, void *, cudaStream_t)
{
    c->set_error("no " AJI_TRT_PRODUCT " in this backend (aji_cuda)");
    return AJI_ERR_ENGINE;
}

static int enqueue_raw(aji_ctx *c, ModelEngine &, void *, void *, cudaStream_t,
                       const char *)
{
    c->set_error("no " AJI_TRT_PRODUCT " in this backend (aji_cuda)");
    return AJI_ERR_ENGINE;
}
#else
// Run one engine on fp16 tensors bound as they are (the temporal models and
// RIFE, whose engines are fp16 typed). `what` prefixes the error ("rife ").
static int enqueue_raw(aji_ctx *c, ModelEngine &me, void *in, void *out,
                       cudaStream_t stream, const char *what)
{
    if (!me.exec->setTensorAddress(me.in_name, in) ||
        !me.exec->setTensorAddress(me.out_name, out)) {
        c->set_error("%ssetTensorAddress failed", what);
        return AJI_ERR_ENGINE;
    }
    if (!me.exec->enqueueV3(stream)) {
        c->set_error("%senqueueV3 failed", what);
        return AJI_ERR_ENGINE;
    }
    return AJI_OK;
}

static size_t tensor_elems(const nvinfer1::Dims &d)
{
    size_t n = 1;
    for (int i = 0; i < d.nbDims; i++)
        n *= (size_t)(d.d[i] > 0 ? d.d[i] : 0);
    return n;
}

// Grow an fp32 staging buffer to hold n elements.
static bool ensure_f32(aji_ctx *c, CudaPtr *buf, size_t *have, size_t n)
{
    if (*buf && *have >= n)
        return true;
    void *p = nullptr;
    if (cudaMalloc(&p, n * sizeof(float)) != cudaSuccess) {
        c->set_error("cudaMalloc(%zu) failed for fp32 model I/O",
                     n * sizeof(float));
        return false;
    }
    buf->reset(p);
    *have = n;
    return true;
}

// Run one model from the fp16 tensor `in` into the fp16 tensor `out`. Models
// with fp32 inputs/outputs are bound to fp32 staging buffers and cast around
// the enqueue; binding the fp16 tensors to them directly is what turned their
// output into noise.
static int enqueue_model(aji_ctx *c, ModelEngine &me, void *in, void *out,
                         cudaStream_t stream)
{
    void *bind_in = in, *bind_out = out;
    size_t n_in = 0, n_out = 0;
    if (me.in_fp32) {
        n_in = tensor_elems(me.exec->getTensorShape(me.in_name));
        if (!ensure_f32(c, &me.in32, &me.in32_elems, n_in))
            return AJI_ERR_CUDA;
        int err = aji_f16_to_f32(in, me.in32.get(), n_in, stream);
        if (err) {
            c->set_error("fp32 input cast failed: %s",
                         cudaGetErrorString((cudaError_t)err));
            return AJI_ERR_CUDA;
        }
        bind_in = me.in32.get();
    }
    if (me.out_fp32) {
        n_out = tensor_elems(me.exec->getTensorShape(me.out_name));
        if (!ensure_f32(c, &me.out32, &me.out32_elems, n_out))
            return AJI_ERR_CUDA;
        bind_out = me.out32.get();
    }
    if (!me.exec->setTensorAddress(me.in_name, bind_in) ||
        !me.exec->setTensorAddress(me.out_name, bind_out)) {
        c->set_error("setTensorAddress failed");
        return AJI_ERR_ENGINE;
    }
    if (!me.exec->enqueueV3(stream)) {
        c->set_error("enqueueV3 failed");
        return AJI_ERR_ENGINE;
    }
    if (me.out_fp32) {
        int err = aji_f32_to_f16(me.out32.get(), out, n_out, stream);
        if (err) {
            c->set_error("fp32 output cast failed: %s",
                         cudaGetErrorString((cudaError_t)err));
            return AJI_ERR_CUDA;
        }
    }
    return AJI_OK;
}
#endif  // AJI_NO_TRT

// Run steps [first, last) over the ping-pong buffers, starting in buf[*cur];
// *cur/*cw/*ch track the current buffer and dims.
static int run_steps(aji_ctx *c, size_t first, size_t last, int *cur,
                     int *cw, int *ch, cudaStream_t stream)
{
    for (size_t i = first; i < last; i++) {
        const Step &st = c->steps[i];
        if (st.kind == Step::RESIZE) {
            int err = aji_run_resize(st.plan, c->buf[*cur], c->buf[*cur ^ 1],
                                     stream);
            if (err) {
                c->set_error("resize kernel failed: %s",
                             cudaGetErrorString((cudaError_t)err));
                return AJI_ERR_CUDA;
            }
        } else if (st.kind == Step::NATIVE) {
            cudaError_t err = c->natives[st.engine_idx]->run(
                c->buf[*cur], c->buf[*cur ^ 1], stream);
            if (err != cudaSuccess) {
                c->set_error("native kernels failed: %s", cudaGetErrorString(err));
                return AJI_ERR_CUDA;
            }
        } else {
            int err = enqueue_model(c, c->engines[st.engine_idx],
                                    c->buf[*cur], c->buf[*cur ^ 1], stream);
            if (err != AJI_OK)
                return err;
        }
        *cur ^= 1;
        *cw = st.out_w;
        *ch = st.out_h;
    }
    return AJI_OK;
}

// fp16 NCHW RGB (cw x ch) in src -> the output frame, in the source's
// matrix/range.
static int run_post(aji_ctx *c, int matrix, int range, const void *src,
                    int cw, int ch, const aji_frame *out, cudaStream_t stream)
{
    if (aji_format_is_packed_rgb(out->format)) {
        int perr = aji_run_post_packed8(out->format, cw, ch, src, out->width,
                                        out->height, out->plane[0], out->stride[0], stream);
        if (perr) {
            c->set_error("packed post-kernel failed: %s",
                         cudaGetErrorString((cudaError_t)perr));
            return AJI_ERR_CUDA;
        }
        return AJI_OK;
    }
    if (aji_format_is_444(out->format)) {
        // full-resolution chroma: pure matrix + output-depth quantize, no
        // resampling and no plan (this exceeds the reference pipeline,
        // which always subsampled back to 4:2:0)
        const aji_csp ocsp = aji_make_csp(out->format, matrix, range);
        int err4 = aji_run_post444(out->format, cw, ch, src, &ocsp,
                                   out->plane[0], out->stride[0],
                                   out->plane[1], out->stride[1],
                                   out->plane[2], out->stride[2], stream);
        if (err4) {
            c->set_error("post444 kernel failed: %s",
                         cudaGetErrorString((cudaError_t)err4));
            return AJI_ERR_CUDA;
        }
        return AJI_OK;
    }

    // The reference pipeline's final resize.Spline36(format=YUV420...) call
    // always subsamples with LEFT placement: VS/zimg only propagates chroma
    // location between subsampled formats, and RGB sources have none, so the
    // frame prop is ignored and no chromaloc argument is passed. Match it
    // regardless of the frame's tagged siting.
    const int qkey[4] = {out->format, cw, ch, AJI_SITING_LEFT};
    if (!c->post_plan || memcmp(qkey, c->post_key, sizeof(qkey)) != 0) {
        aji_plan_destroy(c->post_plan);
        c->post_plan = aji_post_plan_create(out->format, cw, ch,
                                            AJI_SITING_LEFT,
                                            AJI_FILTER_SPLINE36);
        if (!c->post_plan) {
            c->set_error("post plan allocation failed");
            return AJI_ERR_CUDA;
        }
        memcpy(c->post_key, qkey, sizeof(qkey));
    }

    // Quantize to the OUTPUT format's depth/range (NV12 8-bit vs P010 10-bit),
    // not the input's. Same matrix/range as the input (the model preserves
    // them).
    const aji_csp ocsp = aji_make_csp(out->format, matrix, range);
    int err = aji_run_post(c->post_plan, src, &ocsp,
                           out->plane[0], out->stride[0], out->plane[1],
                           out->stride[1], stream);
    if (err) {
        c->set_error("post-kernel failed: %s", cudaGetErrorString((cudaError_t)err));
        return AJI_ERR_CUDA;
    }
    return AJI_OK;
}

// The chain body: pre -> (model/resize steps) -> post, launched on `stream`
// against whatever plane pointers the frame descriptors carry (real frames
// on the plain path, stable staging buffers on the graph path). Everything
// in here must be capture-safe once warm: allocations only happen on plan
// key changes, which a warmup run performs before any capture.
static int run_chain(aji_ctx *c, const aji_frame *in, const aji_frame *out,
                     cudaStream_t stream)
{
    int cur = 0;
    int err = run_pre(c, in, c->buf[cur], stream);
    if (err != AJI_OK)
        return err;

    // packed frames may be padded to the configured (even) size
    int cw = aji_format_is_packed_rgb(in->format) ? c->in_w : in->width;
    int ch = aji_format_is_packed_rgb(in->format) ? c->in_h : in->height;

    if (!c->conf_mode) {
        err = enqueue_model(c, c->direct, c->buf[cur], c->buf[cur ^ 1], stream);
        if (err != AJI_OK)
            return err;
        cur ^= 1;
        cw = c->out_w; ch = c->out_h;
    } else {
        err = run_steps(c, 0, c->steps.size(), &cur, &cw, &ch, stream);
        if (err != AJI_OK)
            return err;
    }
    return run_post(c, in->matrix, in->range, c->buf[cur], cw, ch, out,
                    stream);
}

// Frame format/dims checks for the temporal calls (aji_infer's rules).
static int check_frame(aji_ctx *c, const aji_frame *f, bool input)
{
    if (f->format != AJI_FMT_NV12 && f->format != AJI_FMT_P010 &&
        !aji_format_is_444(f->format)) {
        c->set_error("unsupported %s format %d (nv12/p010/planar 444)",
                     input ? "input" : "output", f->format);
        return AJI_ERR_FORMAT;
    }
    const int w = input ? c->in_w : c->out_w;
    const int h = input ? c->in_h : c->out_h;
    if (f->width != w || f->height != h) {
        c->set_error("%s dims %dx%d do not match configured %dx%d",
                     input ? "input" : "output", f->width, f->height, w, h);
        return AJI_ERR_SHAPE;
    }
    return AJI_OK;
}

extern "C" AJI_EXPORT int aji_temporal_radius(aji_ctx *c)
{
    return (c && c->active && c->temporal.enabled) ? c->temporal.r : 0;
}

extern "C" AJI_EXPORT void aji_temporal_reset(aji_ctx *c)
{
    if (c && c->temporal.enabled)
        for (auto &T : c->temporal.st) {
            std::fill(T.seq.begin(), T.seq.end(), -1);
            T.rec_last = -1;
        }
}

static int temporal_slot(aji_ctx *c, size_t lv, int64_t seq)
{
    auto &T = c->temporal.st[lv];
    if (seq < 0)
        return -1;
    const int slot = (int)(seq % T.nslots);
    return T.seq[slot] == seq ? slot : -1;
}

static void *temporal_frame(aji_ctx *c, size_t lv, int slot)
{
    auto &T = c->temporal.st[lv];
    return (char *)T.ring + (size_t)slot * 3 * T.w * T.h * 2;
}

// Store the frame in src (the stage's ring frame dims) as `seq` in stage
// lv's ring and record its scene-change metric against seq-1, if held.
static int temporal_store(aji_ctx *c, size_t lv, const void *src,
                          int64_t seq, int matrix, int range,
                          cudaStream_t stream)
{
    auto &T = c->temporal.st[lv];
    const int slot = (int)(seq % T.nslots);
    void *dst = temporal_frame(c, lv, slot);
    if (cudaMemcpyAsync(dst, src, (size_t)3 * T.w * T.h * 2,
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        c->set_error("temporal ingest copy failed");
        return AJI_ERR_CUDA;
    }
    // scene-change metric against the previous frame, if held
    cudaMemsetAsync(&T.diff[slot], 0, sizeof(float), stream);
    const int prev = temporal_slot(c, lv, seq - 1);
    if (prev >= 0) {
        int err = aji_rgb_diff(temporal_frame(c, lv, prev), dst, T.w, T.h,
                               &T.diff[slot], stream);
        if (err) {
            c->set_error("temporal diff kernel failed: %s",
                         cudaGetErrorString((cudaError_t)err));
            return AJI_ERR_CUDA;
        }
    }
    T.seq[slot] = seq;
    T.gen[slot] = c->temporal.gen_next++;
    T.matrix[slot] = matrix;
    T.range[slot] = range;
    return AJI_OK;
}

extern "C" AJI_EXPORT int aji_ingest(aji_ctx *c, const aji_frame *in,
                                     uint64_t seq, void *cu_stream)
{
    if (!c || !in)
        return AJI_ERR;
    auto &TT = c->temporal;
    if (!c->active || !TT.enabled) {
        c->set_error("aji_ingest without an active temporal configuration");
        return AJI_ERR;
    }
    if (seq > (uint64_t)INT64_MAX)
        return AJI_ERR;
    int err = check_frame(c, in, true);
    if (err != AJI_OK)
        return err;
    if (temporal_slot(c, 0, (int64_t)seq) >= 0)
        return AJI_OK;  // already held

    CtxGuard guard(c->cu_ctx);
    if (!guard.ok) {
        c->set_error("cuCtxPushCurrent failed");
        return AJI_ERR_CUDA;
    }
    cudaStream_t stream = (cudaStream_t)cu_stream;

    // the steps before the first temporal model, once per source frame
    int cur = 0, cw = in->width, ch = in->height;
    err = run_pre(c, in, c->buf[cur], stream);
    if (err == AJI_OK)
        err = run_steps(c, 0, TT.st[0].step_idx, &cur, &cw, &ch, stream);
    if (err != AJI_OK)
        return err;
    TT.ingests++;
    return temporal_store(c, 0, c->buf[cur], (int64_t)seq, in->matrix,
                          in->range, stream);
}

// Run stage lv's model on the window around `center` (which its ring
// holds) and crop the output into buf[0]. Window frames that are not held
// (stream start, after a reset, end of stream) or lie across a scene cut
// from the center are replaced by the nearest frame on the center's side;
// a cut pointer exists only between two consecutive held frames.
static int run_temporal_stage(aji_ctx *c, size_t lv, int64_t center,
                              int cslot, cudaStream_t stream)
{
    auto &T = c->temporal.st[lv];
    if (T.native && T.native->rec_lookahead() >= 0) {
        // A recurrent model steps from the last frame it stepped: frames the caller skipped (held frames whose
        // output it reused) leave its memory as it was, as traiNNer's skip mask does. A step back, a gap in the
        // ring or a reset starts a new scene; the same frame again is served from its output.
        if (center != T.rec_last) {
            ajinative::RecStep st;
            st.cur = temporal_frame(c, lv, cslot);
            st.cur_gen = T.gen[cslot];
            const int k = std::min(T.native->rec_lookahead(), ajinative::kRecMaxAhead);
            for (int i = 1; i <= k; i++) {
                const int s = temporal_slot(c, lv, center + i);
                if (s < 0)
                    break;
                st.fut[i - 1] = temporal_frame(c, lv, s);
                st.fut_gen[i - 1] = T.gen[s];
                st.cut_fut[i - 1] = &T.diff[s];
                st.nfut = i;
            }
            bool cont = T.rec_last >= 0 && center > T.rec_last &&
                        center - T.rec_last <= ajinative::kRecMaxCuts;
            for (int64_t j = T.rec_last + 1; cont && j <= center; j++) {
                const int s = temporal_slot(c, lv, j);
                if (s < 0)
                    cont = false;
                else
                    st.cut_cur[st.ncut++] = &T.diff[s];
            }
            if (!cont)
                st.ncut = 0;
            st.cont = cont;
            st.thr = T.threshold * (float)T.w * T.h;  // the metrics are sums over the frame
            st.vw = T.w;
            st.vh = T.h;
            const cudaError_t e = T.native->run_rec(st, T.out_tensor, stream);
            if (e != cudaSuccess) {
                T.rec_last = -1;
                c->set_error("native kernels failed: %s", cudaGetErrorString(e));
                return AJI_ERR_CUDA;
            }
            T.rec_last = center;
            T.runs++;
        }
    } else {
    aji_gather_args args = {};
    int slots[AJI_TEMPORAL_MAX];
    bool held[AJI_TEMPORAL_MAX];
    slots[T.r] = cslot;
    held[T.r] = true;
    for (int dir = -1; dir <= 1; dir += 2) {
        bool clamped = false;
        for (int k = 1; k <= T.r; k++) {
            const int j = T.r + dir * k;
            const int s = clamped ? -1 : temporal_slot(c, lv, center + dir * k);
            clamped = s < 0;
            slots[j] = clamped ? slots[j - dir] : s;
            held[j] = !clamped;
        }
    }
    for (int j = 0; j < T.t; j++) {
        args.src[j] = temporal_frame(c, lv, slots[j]);
        if (j + 1 < T.t && held[j] && held[j + 1])
            args.cut[j] = &T.diff[slots[j + 1]];
    }
    const Step &st = c->steps[T.step_idx];
    if (T.sel) {
        // Per-frame work kept across windows: each window frame not in the
        // model's cache is padded (into in_tensor's first frame) and encoded
        // into an entry no frame of this window holds; the device then picks
        // each position's entry under the gather's scene-cut rule.
        aji_select_args sa = {};
        for (int j = 0; j < T.t; j++) {
            const uint64_t g = T.gen[slots[j]];
            int e = -1;
            for (int k = 0; k < (int)T.cgen.size() && e < 0; k++)
                if (T.cgen[k] == g)
                    e = k;
            if (e < 0) {
                uint64_t oldest = UINT64_MAX;
                for (int k = 0; k < (int)T.cgen.size(); k++) {
                    bool used = false;
                    for (int i = 0; i < T.t; i++)
                        used = used || T.cgen[k] == T.gen[slots[i]];
                    if (!used && T.cgen[k] < oldest) {
                        oldest = T.cgen[k];
                        e = k;
                    }
                }
                aji_gather_args one = {};
                one.src[0] = args.src[j];
                int err = aji_temporal_gather(&one, 1, 0.0f, T.w, T.h, T.pw,
                                              T.ph, T.in_tensor, stream);
                if (err) {
                    c->set_error("temporal gather kernel failed: %s",
                                 cudaGetErrorString((cudaError_t)err));
                    return AJI_ERR_CUDA;
                }
                const cudaError_t ce = T.native->encode(e, T.in_tensor, stream);
                if (ce != cudaSuccess) {
                    c->set_error("native kernels failed: %s", cudaGetErrorString(ce));
                    return AJI_ERR_CUDA;
                }
                T.cgen[e] = g;
                c->temporal.encodes++;
            }
            sa.ent[j] = e;
            sa.cut[j] = args.cut[j];
        }
        int err = aji_temporal_select(&sa, T.t, T.threshold, T.w, T.h, T.sel,
                                      stream);
        if (err) {
            c->set_error("temporal select kernel failed: %s",
                         cudaGetErrorString((cudaError_t)err));
            return AJI_ERR_CUDA;
        }
        const cudaError_t e = T.native->run_cached(T.sel, T.out_tensor, stream);
        if (e != cudaSuccess) {
            c->set_error("native kernels failed: %s", cudaGetErrorString(e));
            return AJI_ERR_CUDA;
        }
    } else {
    int err = aji_temporal_gather(&args, T.t, T.threshold, T.w, T.h, T.pw,
                                  T.ph, T.in_tensor, stream);
    if (err) {
        c->set_error("temporal gather kernel failed: %s",
                     cudaGetErrorString((cudaError_t)err));
        return AJI_ERR_CUDA;
    }

    if (T.native) {
        const cudaError_t e = T.native->run(T.in_tensor, T.out_tensor, stream);
        if (e != cudaSuccess) {
            c->set_error("native kernels failed: %s", cudaGetErrorString(e));
            return AJI_ERR_CUDA;
        }
    } else {
        const int e = enqueue_raw(c, c->engines[st.engine_idx], T.in_tensor,
                                  T.out_tensor, stream, "");
        if (e != AJI_OK)
            return e;
    }
    }
    T.runs++;
    }

    // crop the padded model output into the chain buffer
    const size_t splane = (size_t)T.pow * T.poh * 2;
    const size_t dplane = (size_t)T.ow * T.oh * 2;
    for (int pl = 0; pl < 3; pl++) {
        if (cudaMemcpy2DAsync((char *)c->buf[0] + pl * dplane,
                              (size_t)T.ow * 2,
                              (char *)T.out_tensor + pl * splane,
                              (size_t)T.pow * 2, (size_t)T.ow * 2, T.oh,
                              cudaMemcpyDeviceToDevice, stream) !=
            cudaSuccess) {
            c->set_error("temporal crop copy failed");
            return AJI_ERR_CUDA;
        }
    }
    return AJI_OK;
}

// Make stage lv's ring hold frame p if it can: run stage lv-1 on its window
// around p (making those frames held first, oldest first) and the steps
// between the two stages. A frame is computed once and then served from the
// ring. Not possible when the source frame was never ingested (before the
// stream start, past its end, a gap, or after a reset): the frame stays
// absent and windows clamp around it.
static int temporal_ensure(aji_ctx *c, size_t lv, int64_t p,
                           cudaStream_t stream)
{
    if (p < 0 || temporal_slot(c, lv, p) >= 0 || lv == 0)
        return AJI_OK;
    const auto &S = c->temporal.st[lv - 1];
    for (int64_t q = p - S.r; q <= p + S.r; q++) {
        int err = temporal_ensure(c, lv - 1, q, stream);
        if (err != AJI_OK)
            return err;
    }
    const int cslot = temporal_slot(c, lv - 1, p);
    if (cslot < 0)
        return AJI_OK;
    int err = run_temporal_stage(c, lv - 1, p, cslot, stream);
    if (err != AJI_OK)
        return err;
    int cur = 0, cw = S.ow, ch = S.oh;
    err = run_steps(c, S.step_idx + 1, c->temporal.st[lv].step_idx, &cur,
                    &cw, &ch, stream);
    if (err != AJI_OK)
        return err;
    return temporal_store(c, lv, c->buf[cur], p, S.matrix[cslot],
                          S.range[cslot], stream);
}

extern "C" AJI_EXPORT int aji_infer_seq(aji_ctx *c, uint64_t seq,
                                        const aji_frame *out, void *cu_stream)
{
    if (!c || !out)
        return AJI_ERR;
    auto &TT = c->temporal;
    if (!c->active || !TT.enabled) {
        c->set_error("aji_infer_seq without an active temporal configuration");
        return AJI_ERR;
    }
    int err = check_frame(c, out, false);
    if (err != AJI_OK)
        return err;
    const int64_t center = (int64_t)seq;
    if (seq > (uint64_t)INT64_MAX || temporal_slot(c, 0, center) < 0) {
        c->set_error("aji_infer_seq: frame %llu was not ingested",
                     (unsigned long long)seq);
        return AJI_ERR;
    }

    CtxGuard guard(c->cu_ctx);
    if (!guard.ok) {
        c->set_error("cuCtxPushCurrent failed");
        return AJI_ERR_CUDA;
    }
    cudaStream_t stream = (cudaStream_t)cu_stream;

    // stacked temporal models: bring the last stage's window up to date
    const size_t last = TT.st.size() - 1;
    const auto &T = TT.st[last];
    for (int64_t q = center - T.r; last > 0 && q <= center + T.r; q++) {
        err = temporal_ensure(c, last, q, stream);
        if (err != AJI_OK)
            return err;
    }
    const int cslot = temporal_slot(c, last, center);
    if (cslot < 0) {
        c->set_error("aji_infer_seq: frame %llu is not available",
                     (unsigned long long)seq);
        return AJI_ERR;
    }

    err = run_temporal_stage(c, last, center, cslot, stream);
    if (err != AJI_OK)
        return err;
    int cur = 0;
    int cw = T.ow, ch = T.oh;
    err = run_steps(c, T.step_idx + 1, c->steps.size(), &cur, &cw, &ch,
                    stream);
    if (err != AJI_OK)
        return err;
    return run_post(c, T.matrix[cslot], T.range[cslot], c->buf[cur], cw, ch,
                    out, stream);
}

extern "C" AJI_EXPORT int aji_pre_resize(aji_ctx *c, int *work_w, int *work_h)
{
    if (!c || !c->has_pre_resize)
        return 0;
    if (work_w)
        *work_w = c->work_w;
    if (work_h)
        *work_h = c->work_h;
    return 1;
}

namespace {

// in -> out (same format) through fp16 RGB: the pre kernel into b0, the
// Spline36 resize plan rplan into b1, the post kernel out, as the chain's own
// resize steps do. *pre_plan / *post_plan (keyed by pre_key / post_key) are
// rebuilt when the frame's format, size or siting changes. Context pushed;
// `what` names the step in errors.
int resize_through_rgb(aji_ctx *c, const aji_frame *in, const aji_frame *out,
                       cudaStream_t stream, aji_plan *rplan, void *b0, void *b1,
                       aji_plan **pre_plan, int pre_key[4], aji_plan **post_plan,
                       int post_key[4], const char *what)
{
    const aji_csp csp = make_csp(in);
    const bool in444 = aji_format_is_444(in->format);
    if (!in444) {
        const int pkey[4] = {in->format, in->width, in->height, in->siting};
        if (!*pre_plan || memcmp(pkey, pre_key, sizeof(pkey)) != 0) {
            aji_plan_destroy(*pre_plan);
            *pre_plan = aji_pre_plan_create(in->format, in->width,
                                            in->height, in->siting,
                                            AJI_FILTER_SPLINE36);
            if (!*pre_plan) {
                c->set_error("%s pre plan allocation failed", what);
                return AJI_ERR_CUDA;
            }
            memcpy(pre_key, pkey, sizeof(pkey));
        }
    }

    int err = in444
        ? aji_run_pre444(in->width, in->height, in->plane[0], in->stride[0],
                         in->plane[1], in->stride[1], in->plane[2],
                         in->stride[2], &csp, b0, stream)
        : aji_run_pre(*pre_plan, in->plane[0], in->stride[0],
                      in->plane[1], in->stride[1], &csp, b0, stream);
    if (err) {
        c->set_error("%s pre-kernel failed: %s", what,
                     cudaGetErrorString((cudaError_t)err));
        return AJI_ERR_CUDA;
    }

    err = aji_run_resize(rplan, b0, b1, stream);
    if (err) {
        c->set_error("%s kernel failed: %s", what,
                     cudaGetErrorString((cudaError_t)err));
        return AJI_ERR_CUDA;
    }

    if (aji_format_is_444(out->format)) {
        const aji_csp ocsp = aji_make_csp(out->format, in->matrix,
                                          in->range);
        int err4 = aji_run_post444(out->format, out->width, out->height, b1, &ocsp,
                                   out->plane[0], out->stride[0],
                                   out->plane[1], out->stride[1],
                                   out->plane[2], out->stride[2], stream);
        if (err4) {
            c->set_error("%s post444 kernel failed: %s", what,
                         cudaGetErrorString((cudaError_t)err4));
            return AJI_ERR_CUDA;
        }
        return AJI_OK;
    }

    const int qkey[4] = {out->format, out->width, out->height, AJI_SITING_LEFT};
    if (!*post_plan || memcmp(qkey, post_key, sizeof(qkey)) != 0) {
        aji_plan_destroy(*post_plan);
        *post_plan = aji_post_plan_create(out->format, out->width,
                                          out->height, AJI_SITING_LEFT,
                                          AJI_FILTER_SPLINE36);
        if (!*post_plan) {
            c->set_error("%s post plan allocation failed", what);
            return AJI_ERR_CUDA;
        }
        memcpy(post_key, qkey, sizeof(qkey));
    }

    const aji_csp ocsp = aji_make_csp(out->format, in->matrix, in->range);
    err = aji_run_post(*post_plan, b1, &ocsp,
                       out->plane[0], out->stride[0], out->plane[1],
                       out->stride[1], stream);
    if (err) {
        c->set_error("%s post-kernel failed: %s", what,
                     cudaGetErrorString((cudaError_t)err));
        return AJI_ERR_CUDA;
    }
    return AJI_OK;
}

} // namespace

// Downscale one source-resolution frame to the work resolution (the rife-first
// pre-RIFE step), reusing the pre -> resize -> post kernels over c->buf with
// aji_resize's OWN pre/post plans so it doesn't thrash run_chain's per-frame
// keys. A trimmed run_chain: no model steps, a single fixed resize.
extern "C" AJI_EXPORT int aji_resize(aji_ctx *c, const aji_frame *in,
                                     const aji_frame *out, void *cu_stream)
{
    if (!c || !in || !out)
        return AJI_ERR;
    if (!c->has_pre_resize || !c->pre_resize_plan) {
        c->set_error("aji_resize without a configured pre-RIFE downscale");
        return AJI_ERR;
    }
    if (in->format != AJI_FMT_NV12 && in->format != AJI_FMT_P010 &&
        !aji_format_is_444(in->format)) {
        c->set_error("unsupported input format %d", in->format);
        return AJI_ERR_FORMAT;
    }
    if (out->format != in->format) {
        c->set_error("aji_resize requires matching in/out formats");
        return AJI_ERR_FORMAT;
    }
    if (in->width != c->pre_src_w || in->height != c->pre_src_h ||
        out->width != c->work_w || out->height != c->work_h) {
        c->set_error("aji_resize dims %dx%d->%dx%d do not match configured "
                     "%dx%d->%dx%d", in->width, in->height, out->width,
                     out->height, c->pre_src_w, c->pre_src_h, c->work_w,
                     c->work_h);
        return AJI_ERR_SHAPE;
    }

    CtxGuard guard(c->cu_ctx);
    if (!guard.ok) {
        c->set_error("cuCtxPushCurrent failed");
        return AJI_ERR_CUDA;
    }
    return resize_through_rgb(c, in, out, (cudaStream_t)cu_stream,
                              c->pre_resize_plan, c->buf[0], c->buf[1],
                              &c->pr_pre_plan, c->pr_pre_key, &c->pr_post_plan,
                              c->pr_post_key, "pre-resize");
}

extern "C" AJI_EXPORT int aji_resize_frame(aji_ctx *c, const aji_frame *in,
                                           const aji_frame *out, void *cu_stream)
{
    if (!c || !in || !out)
        return AJI_ERR;
    if (in->format != AJI_FMT_NV12 && in->format != AJI_FMT_P010 &&
        !aji_format_is_444(in->format)) {
        c->set_error("unsupported input format %d", in->format);
        return AJI_ERR_FORMAT;
    }
    if (out->format != in->format) {
        c->set_error("aji_resize_frame requires matching in/out formats");
        return AJI_ERR_FORMAT;
    }
    if (in->width < 1 || in->height < 1 || out->width < 1 || out->height < 1) {
        c->set_error("aji_resize_frame dims %dx%d->%dx%d", in->width,
                     in->height, out->width, out->height);
        return AJI_ERR_SHAPE;
    }

    CtxGuard guard(c->cu_ctx);
    if (!guard.ok) {
        c->set_error("cuCtxPushCurrent failed");
        return AJI_ERR_CUDA;
    }
    const int rkey[4] = {in->width, in->height, out->width, out->height};
    if (!c->fr_resize_plan || memcmp(rkey, c->fr_resize_key, sizeof(rkey)) != 0) {
        aji_plan_destroy(c->fr_resize_plan);
        c->fr_resize_plan = aji_resize_plan_create(in->width, in->height,
                                                   out->width, out->height);
        if (!c->fr_resize_plan) {
            c->set_error("final resize plan allocation failed");
            return AJI_ERR_CUDA;
        }
        memcpy(c->fr_resize_key, rkey, sizeof(rkey));
    }
    // fp16 NCHW RGB at each end
    const size_t need[2] = {(size_t)3 * in->width * in->height * 2,
                            (size_t)3 * out->width * out->height * 2};
    for (int i = 0; i < 2; i++) {
        if (c->fr_buf[i] && c->fr_buf_bytes[i] >= need[i])
            continue;
        cudaFree(c->fr_buf[i]);
        c->fr_buf[i] = nullptr;
        c->fr_buf_bytes[i] = 0;
        if (cudaMalloc(&c->fr_buf[i], need[i]) != cudaSuccess) {
            cudaGetLastError();
            c->set_error("cudaMalloc(%zu) failed for the final resize", need[i]);
            return AJI_ERR_CUDA;
        }
        c->fr_buf_bytes[i] = need[i];
    }
    return resize_through_rgb(c, in, out, (cudaStream_t)cu_stream,
                              c->fr_resize_plan, c->fr_buf[0], c->fr_buf[1],
                              &c->fr_pre_plan, c->fr_pre_key, &c->fr_post_plan,
                              c->fr_post_key, "final resize");
}

// Held-frame reuse (aji_encode): tile and region differences of two frames,
// read back on the caller's stream (its own, apart from the chain's), so
// this synchronizes like aji_infer_rife's scene check. Its accumulators are
// its own, so it never touches chain state.
extern "C" AJI_EXPORT int aji_frame_diff(aji_ctx *c, const aji_frame *a,
                                         const aji_frame *b,
                                         aji_frame_diff_result *out,
                                         void *cu_stream)
{
    if (!c || !a || !b || !out)
        return AJI_ERR;
    if (a->format != AJI_FMT_NV12 && a->format != AJI_FMT_P010 &&
        !aji_format_is_444(a->format)) {
        c->set_error("aji_frame_diff: unsupported format %d", a->format);
        return AJI_ERR_FORMAT;
    }
    if (b->format != a->format) {
        c->set_error("aji_frame_diff requires matching formats");
        return AJI_ERR_FORMAT;
    }
    if (a->width < 1 || a->height < 1 || b->width != a->width ||
        b->height != a->height) {
        c->set_error("aji_frame_diff dims %dx%d vs %dx%d", a->width,
                     a->height, b->width, b->height);
        return AJI_ERR_SHAPE;
    }

    CtxGuard guard(c->cu_ctx);
    if (!guard.ok) {
        c->set_error("cuCtxPushCurrent failed");
        return AJI_ERR_CUDA;
    }
    if (!c->fd_acc) {
        if (cudaMalloc(&c->fd_acc, AJI_FRAME_DIFF_ACC_BYTES) != cudaSuccess ||
            cudaMallocHost(&c->fd_host, AJI_FRAME_DIFF_ACC_BYTES) != cudaSuccess) {
            cudaGetLastError();
            cudaFree(c->fd_acc);
            c->fd_acc = nullptr;
            c->set_error("aji_frame_diff: allocation failed");
            return AJI_ERR_CUDA;
        }
    }
    cudaStream_t stream = (cudaStream_t)cu_stream;
    int err = aji_frame_diff_launch(a, b, c->fd_acc, stream);
    if (err) {
        c->set_error("aji_frame_diff kernels failed: %s",
                     err < 0 ? "bad frames"
                             : cudaGetErrorString((cudaError_t)err));
        return AJI_ERR_CUDA;
    }
    if (cudaMemcpyAsync(c->fd_host, c->fd_acc, AJI_FRAME_DIFF_ACC_BYTES,
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        cudaGetLastError();
        c->set_error("aji_frame_diff readback failed");
        return AJI_ERR_CUDA;
    }
    aji_frame_diff_finish(a, c->fd_host, out);
    return AJI_OK;
}

extern "C" AJI_EXPORT uint64_t aji_flush(aji_ctx *c, void *cu_stream)
{
    if (!c)
        return 0;
    CtxGuard guard(c->cu_ctx);
    if (!guard.ok) {
        c->set_error("cuCtxPushCurrent failed");
        return 0;
    }
    cudaEvent_t &ev = c->tick_ev[c->tick_next % aji_ctx::TICK_RING];
    if (!ev && cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)
                   != cudaSuccess) {
        c->set_error("ticket event creation failed");
        return 0;
    }
    if (c->tick_next > aji_ctx::TICK_RING) {
        // slot reuse: retire the ring-old ticket this event tracked
        if (cudaEventSynchronize(ev) != cudaSuccess) {
            c->set_error("ticket event sync failed");
            return 0;
        }
        c->tick_completed = std::max(c->tick_completed,
                                     c->tick_next - aji_ctx::TICK_RING);
    }
    if (cudaEventRecord(ev, (cudaStream_t)cu_stream) != cudaSuccess) {
        c->set_error("ticket event record failed");
        return 0;
    }
    return c->tick_next++;
}

extern "C" AJI_EXPORT int aji_done(aji_ctx *c, uint64_t ticket)
{
    if (!c)
        return AJI_ERR;
    if (ticket <= c->tick_completed)
        return 1;
    if (ticket >= c->tick_next)
        return AJI_ERR;
    CtxGuard guard(c->cu_ctx);
    if (!guard.ok)
        return AJI_ERR_CUDA;
    cudaError_t e = cudaEventQuery(c->tick_ev[ticket % aji_ctx::TICK_RING]);
    if (e == cudaSuccess) {
        c->tick_completed = std::max(c->tick_completed, ticket);
        return 1;
    }
    if (e == cudaErrorNotReady)
        return 0;
    c->set_error("ticket query failed: %s", cudaGetErrorString(e));
    return AJI_ERR_CUDA;
}

extern "C" AJI_EXPORT int aji_wait(aji_ctx *c, uint64_t ticket)
{
    if (!c)
        return AJI_ERR;
    if (ticket <= c->tick_completed)
        return AJI_OK;
    if (ticket >= c->tick_next)
        return AJI_ERR;
    CtxGuard guard(c->cu_ctx);
    if (!guard.ok)
        return AJI_ERR_CUDA;
    if (cudaEventSynchronize(c->tick_ev[ticket % aji_ctx::TICK_RING])
            != cudaSuccess) {
        c->set_error("ticket wait failed");
        return AJI_ERR_CUDA;
    }
    c->tick_completed = std::max(c->tick_completed, ticket);
    return AJI_OK;
}

extern "C" AJI_EXPORT const char *aji_current_log(aji_ctx *c)
{
    return c ? c->current_log.c_str() : "";
}

extern "C" AJI_EXPORT int aji_scale_factor(aji_ctx *c)
{
    return c ? c->scale : 0;
}

extern "C" AJI_EXPORT int aji_poll(aji_ctx *c)
{
#ifdef AJI_NO_TRT
    (void)c;
    return 0;  // no background builds
#else
    if (!c || !c->build.done_flag.exchange(0))
        return 0;
    if (c->build.thread.joinable())
        c->build.thread.join();
#ifdef AJI_TRTRTX
    if (c->build_warm_only) {
        // ok or not: the caller-thread load comes next either way and
        // reports a real problem (the warm log has the worker's view)
        c->warmed.insert(c->build.epath);
        if (!c->build.ok.load())
            c->verbose("background engine warm-up failed: %s (see .warm.log)",
                       c->build.epath.c_str());
        return 1;
    }
#endif
    if (!c->build.ok.load()) {
        c->failed_builds.insert(c->build.epath);
        c->verbose("background engine build failed: %s (see .build.log)",
                   c->build.epath.c_str());
    }
#ifdef AJI_TRTRTX
    else
        c->built_engines.insert(c->build.epath);
#endif
    return 1;  // reconfigure either way; failures latch to passthrough
#endif
}

extern "C" AJI_EXPORT int aji_rife_factor(aji_ctx *c, int *num, int *den)
{
    if (!c || !c->rife.enabled)
        return 0;
    if (num)
        *num = c->rife.num;
    if (den)
        *den = c->rife.den;
    return 1;
}

extern "C" AJI_EXPORT int aji_rife_before_upscale(aji_ctx *c)
{
    return (c && c->rife.enabled && c->rife.before_upscale) ? 1 : 0;
}

extern "C" AJI_EXPORT int aji_rife_enhanced_scene(aji_ctx *c)
{
    return c && c->rife.enabled && c->rife.scene_detect_enhanced;
}

extern "C" AJI_EXPORT int aji_infer_rife(aji_ctx *c, const aji_frame *a,
                                         const aji_frame *b, double t,
                                         const aji_frame *out, void *cu_stream)
{
    return aji_infer_rife_with_scene(c, a, b, t, out, cu_stream, -1);
}

extern "C" AJI_EXPORT int aji_rife_scene_supported(aji_ctx *c)
{
    return c != nullptr;
}

static int rife_infer(aji_ctx *c, const aji_frame *a, int64_t a_id, const aji_frame *b, int64_t b_id, double t,
                      const aji_frame *out, void *cu_stream, int scene);

extern "C" AJI_EXPORT int aji_infer_rife_with_scene(aji_ctx *c, const aji_frame *a,
                                         const aji_frame *b, double t,
                                         const aji_frame *out, void *cu_stream,
                                         int scene)
{
    return rife_infer(c, a, -1, b, -1, t, out, cu_stream, scene);
}

extern "C" AJI_EXPORT int aji_rife_ids_supported(aji_ctx *c)
{
    return c != nullptr;
}

extern "C" AJI_EXPORT int aji_infer_rife_ids(aji_ctx *c, const aji_frame *a, int64_t a_id,
                                             const aji_frame *b, int64_t b_id, double t,
                                             const aji_frame *out, void *cu_stream, int scene)
{
    // AJI_RIFE_IDS=0: ignore the ids (A/B checks; every frame converted and encoded as without them)
    static const bool use = [] {
        const char *v = getenv("AJI_RIFE_IDS");
        return !v || atoi(v) != 0;
    }();
    return use ? rife_infer(c, a, a_id, b, b_id, t, out, cu_stream, scene) : rife_infer(c, a, -1, b, -1, t, out, cu_stream, scene);
}

static int rife_infer(aji_ctx *c, const aji_frame *a, int64_t a_id, const aji_frame *b, int64_t b_id, double t,
                      const aji_frame *out, void *cu_stream, int scene)
{
    if (!c || !a || !b || !out || scene < -1 || scene > 1)
        return AJI_ERR;
    auto &R = c->rife;
    if (!R.enabled) {
        c->set_error("aji_infer_rife without an active RIFE configuration");
        return AJI_ERR;
    }
    if (a->format != b->format || a->format != out->format ||
        (a->format != AJI_FMT_NV12 && a->format != AJI_FMT_P010 &&
         !aji_format_is_444(a->format))) {
        c->set_error("rife frame formats must match (nv12/p010/planar 444)");
        return AJI_ERR_FORMAT;
    }
    if (a->width != R.w || a->height != R.h || b->width != R.w ||
        b->height != R.h || out->width != R.w || out->height != R.h) {
        c->set_error("rife frame dims do not match configured %dx%d",
                     R.w, R.h);
        return AJI_ERR_SHAPE;
    }

    if (scene == 1)
        return AJI_SCENE;

    CtxGuard guard(c->cu_ctx);
    if (!guard.ok) {
        c->set_error("cuCtxPushCurrent failed");
        return AJI_ERR_CUDA;
    }
    cudaStream_t stream = (cudaStream_t)cu_stream;
    const int fmt = a->format;
    const bool f444 = aji_format_is_444(fmt);
    const int bpp = fmt == AJI_FMT_NV12 ? 1 : 2;
    const size_t prow = (size_t)R.pw * bpp;
    const size_t py = prow * R.ph;
    const size_t plane = (size_t)R.pw * R.ph;          // fp16 elements

    // format-dependent staging + plans, built on first use
    if (R.format != fmt) {
        aji_plan_destroy(R.pre);
        aji_plan_destroy(R.post);
        R.pre = R.post = nullptr;
        if (!f444) {
            R.pre = aji_pre_plan_create(fmt, R.pw, R.ph, AJI_SITING_LEFT,
                                        AJI_FILTER_BILINEAR);
            R.post = aji_post_plan_create(fmt, R.pw, R.ph, AJI_SITING_LEFT,
                                          AJI_FILTER_BILINEAR);
        }
        cudaFree(R.pad_a);
        cudaFree(R.pad_b);
        cudaFree(R.pad_o);
        R.pad_a = R.pad_b = R.pad_o = nullptr;
        // 4:2:0: Y plane + interleaved CbCr; 4:4:4 16-bit: three planes
        // (no resampling plans needed - conversions are planless)
        const size_t pad_bytes = f444 ? 3 * py : py + py / 2;
        if ((!f444 && (!R.pre || !R.post)) ||
            cudaMalloc(&R.pad_a, pad_bytes) != cudaSuccess ||
            cudaMalloc(&R.pad_b, pad_bytes) != cudaSuccess ||
            cudaMalloc(&R.pad_o, pad_bytes) != cudaSuccess) {
            c->set_error("rife staging allocation failed");
            R.format = 0;
            return AJI_ERR_CUDA;
        }
        // pad borders are studio black like std.AddBorders; interiors get
        // overwritten per frame, so fill whole planes once
        const unsigned yblack = fmt == AJI_FMT_NV12 ? 16 : 16 * 256;
        const unsigned cblack = fmt == AJI_FMT_NV12 ? 128 : 128 * 256;
        for (void *p : {R.pad_a, R.pad_b}) {
            aji_fill_plane(fmt, p, prow, R.pw, R.ph, yblack, stream);
            if (f444) {
                aji_fill_plane(fmt, (char *)p + py, prow, R.pw, R.ph,
                               cblack, stream);
                aji_fill_plane(fmt, (char *)p + 2 * py, prow, R.pw, R.ph,
                               cblack, stream);
            } else {
                aji_fill_plane(fmt, (char *)p + py, prow, R.pw, R.ph / 2,
                               cblack, stream);
            }
        }
        R.format = fmt;
    }

    int err = 0;
    if (scene < 0) {
        // scene detection on the unpadded luma (misc.SCDetect's metric)
        cudaMemsetAsync(R.scd, 0, sizeof(float), stream);
        err = aji_scd_diff(fmt, a->plane[0], a->stride[0], b->plane[0],
                               b->stride[0], R.w, R.h, R.scd, stream);
        if (err) {
            c->set_error("scd kernel failed: %s",
                         cudaGetErrorString((cudaError_t)err));
            return AJI_ERR_CUDA;
        }
        float sum = 0.0f;
        cudaMemcpyAsync(&sum, R.scd, sizeof(float), cudaMemcpyDeviceToHost,
                        stream);
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            c->set_error("scd sync failed");
            return AJI_ERR_CUDA;
        }
        // The reference runs SCDetect on the padded clip; the constant borders
        // contribute zero difference, so its mean divides by the padded area.
        if (sum / ((double)R.pw * R.ph) > R.scd_threshold)
            return AJI_SCENE;
    }

    // frames the input tensor already holds (by the caller's ids): the same pair again (a higher factor's
    // next t), or this pair's a is the last pair's b (its planes and features move over); nothing is kept
    // across a failure below
    const bool keep = a_id >= 0 && b_id >= 0 && a_id != b_id && R.id_fmt == fmt && R.id_range == a->range;
    const bool same = keep && R.id_a == a_id && R.id_b == b_id;
    const bool shift = keep && !same && R.id_b == a_id;
    const bool fresh[2] = {!same && !shift, !same};
    R.id_a = R.id_b = -1;

    // stage the new frames into the padded buffers (interior only)
    const size_t doff_y = (size_t)R.pad_t * prow + (size_t)R.pad_l * bpp;
    const size_t doff_uv = py + (size_t)(R.pad_t / 2) * prow +
                           (size_t)R.pad_l * bpp;
    const size_t doff_p = (size_t)R.pad_t * prow + (size_t)R.pad_l * bpp;
    const aji_frame *src[2] = {a, b};
    void *pad[2] = {R.pad_a, R.pad_b};
    for (int i = 0; i < 2; i++) {
        if (!fresh[i])
            continue;
        bool ok;
        if (f444) {
            ok = true;
            for (int pl = 0; pl < 3 && ok; pl++)
                ok = copy_plane((char *)pad[i] + pl * py + doff_p, prow,
                                src[i]->plane[pl], src[i]->stride[pl],
                                (size_t)R.w * bpp, R.h, stream);
        } else {
            ok = copy_plane((char *)pad[i] + doff_y, prow, src[i]->plane[0],
                            src[i]->stride[0], (size_t)R.w * bpp, R.h,
                            stream) &&
                 copy_plane((char *)pad[i] + doff_uv, prow,
                            src[i]->plane[1], src[i]->stride[1],
                            (size_t)R.w * bpp, R.h / 2, stream);
        }
        if (!ok) {
            c->set_error("rife staging copy failed");
            return AJI_ERR_CUDA;
        }
    }

    // padded YUV -> RGB into input channels 0-2 (frame a) and 3-5 (b);
    // 4:2:0 upsamples chroma bilinearly like rife_cuda.py, 4:4:4 needs
    // no resampling at all. Matrix hardcoded BT.709 like the reference.
    const aji_csp csp = aji_make_csp(fmt, AJI_MATRIX_BT709, a->range);
    char *tin = (char *)R.in_tensor;
    if (shift) {
        // b's planes (3-5) and features become a's, before b's own overwrite them
        if (cudaMemcpyAsync(tin, tin + plane * 2 * 3, plane * 2 * 3, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            (R.native && R.native->move_frame(stream) != cudaSuccess)) {
            c->set_error("rife frame move failed");
            return AJI_ERR_CUDA;
        }
    }
    for (int i = 0; i < 2; i++) {
        if (!fresh[i])
            continue;
        if (f444) {
            err = aji_run_pre444(R.pw, R.ph,
                                 pad[i], prow,
                                 (char *)pad[i] + py, prow,
                                 (char *)pad[i] + 2 * py, prow,
                                 &csp, tin + plane * 2 * (i * 3), stream);
        } else {
            err = aji_run_pre(R.pre, pad[i], prow, (char *)pad[i] + py,
                              prow, &csp, tin + plane * 2 * (i * 3),
                              stream);
        }
        if (err) {
            c->set_error("rife pre kernel failed: %s",
                         cudaGetErrorString((cudaError_t)err));
            return AJI_ERR_CUDA;
        }
    }
    // channel 6: the timestep plane
    err = aji_fill_f16(tin + plane * 2 * 6, plane, (float)t, stream);
    if (err) {
        c->set_error("timestep fill failed");
        return AJI_ERR_CUDA;
    }

    if (R.native) {
        const cudaError_t ne = R.native->run(R.in_tensor, (float)t, R.out_tensor, stream, fresh[0], fresh[1]);
        if (ne != cudaSuccess) {
            c->set_error("native rife failed: %s", cudaGetErrorString(ne));
            return AJI_ERR_CUDA;
        }
    } else {
        const int ee = enqueue_raw(c, R.engine, R.in_tensor, R.out_tensor, stream, "rife ");
        if (ee != AJI_OK)
            return ee;
    }

    // RGB -> padded YUV, then crop the window out
    if (f444) {
        err = aji_run_post444(fmt, R.pw, R.ph, R.out_tensor, &csp,
                              R.pad_o, prow,
                              (char *)R.pad_o + py, prow,
                              (char *)R.pad_o + 2 * py, prow, stream);
    } else {
        err = aji_run_post(R.post, R.out_tensor, &csp, R.pad_o, prow,
                           (char *)R.pad_o + py, prow, stream);
    }
    if (err) {
        c->set_error("rife post kernel failed: %s",
                     cudaGetErrorString((cudaError_t)err));
        return AJI_ERR_CUDA;
    }
    bool ok;
    if (f444) {
        ok = true;
        for (int pl = 0; pl < 3 && ok; pl++)
            ok = copy_plane(out->plane[pl], out->stride[pl],
                            (char *)R.pad_o + pl * py + doff_p, prow,
                            (size_t)R.w * bpp, R.h, stream);
    } else {
        ok = copy_plane(out->plane[0], out->stride[0],
                        (char *)R.pad_o + doff_y, prow, (size_t)R.w * bpp,
                        R.h, stream) &&
             copy_plane(out->plane[1], out->stride[1],
                        (char *)R.pad_o + doff_uv, prow,
                        (size_t)R.w * bpp, R.h / 2, stream);
    }
    if (!ok) {
        c->set_error("rife crop copy failed");
        return AJI_ERR_CUDA;
    }
    R.id_a = a_id;
    R.id_b = b_id;
    R.id_fmt = fmt;
    R.id_range = a->range;
    return AJI_OK;
}

extern "C" AJI_EXPORT const char *aji_last_error(aji_ctx *c)
{
    return c ? c->errbuf : "no context";
}

extern "C" AJI_EXPORT void aji_destroy(aji_ctx **pc)
{
    if (!pc || !*pc)
        return;
    aji_ctx *c = *pc;
    // Stop any in-flight engine build (player quit shouldn't wait minutes
    // for trtexec); the worker's failure path removes the partial engine.
#ifndef AJI_NO_TRT
    c->build.stop();
#endif
    {
        CtxGuard guard(c->cu_ctx);
        cudaDeviceSynchronize();    // in-flight ticketed work
        reset_chain_graphs(c);
        for (cudaEvent_t &ev : c->tick_ev) {
            if (ev)
                cudaEventDestroy(ev);
        }
        for (auto &b : c->buf)
            cudaFree(b);
        for (Step &st : c->steps)
            aji_plan_destroy(st.plan);
        c->steps.clear();
        aji_plan_destroy(c->pre_plan);
        aji_plan_destroy(c->post_plan);
        aji_plan_destroy(c->pre_resize_plan);
        aji_plan_destroy(c->pr_pre_plan);
        aji_plan_destroy(c->pr_post_plan);
        aji_plan_destroy(c->fr_pre_plan);
        aji_plan_destroy(c->fr_resize_plan);
        aji_plan_destroy(c->fr_post_plan);
        for (auto &b : c->fr_buf)
            cudaFree(b);
        cudaFree(c->fd_acc);
        cudaFreeHost(c->fd_host);
        cudaFree(c->d3d_in);
        cudaFree(c->d3d_out);
        rife_teardown(c);
        temporal_teardown(c);
        c->engines.clear();
        c->natives.clear();
        release_engine(c->direct);
#ifdef AJI_TRTRTX
        c->direct.rt.save();  // needs the context
#endif
#ifndef AJI_NO_TRT
        c->runtime.reset();
#endif
    }
    if (c->owns_primary)
        cuDevicePrimaryCtxRelease(c->cu_dev);
    delete c;
    *pc = nullptr;
}

extern "C" AJI_EXPORT int aji_stream_policy_version(void)
{
#if defined(AJI_TRTRTX) || defined(AJI_NO_TRT)
    // The addon cached-only contract is qualified for classic TensorRT.
    // TensorRT-RTX warm-up/build/fallback requires separate qualification,
    // and aji_cuda has no engines to check.
    return 0;
#else
    return 1;
#endif
}

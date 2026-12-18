/*
 * aji_dml.cpp — DirectML backend for the aji shim (Windows only).
 *
 * Mirrors aji_trt.cpp's conf-mode semantics (chain selection, resize
 * steps, stats text) with ONNX Runtime's DirectML EP replacing TensorRT
 * and D3D12 compute shaders (dml_shaders.h, ports of kernels.cu)
 * replacing the CUDA kernels. There is no engine cache: sessions
 * compile in well under a second at configure time.
 *
 * Frames arrive as shared D3D11 textures (aji_frame.plane[0] =
 * ID3D11Texture2D*, plane[1] = subresource index). Everything runs on
 * one D3D12 DIRECT queue created on the same adapter as the caller's
 * D3D11 device: input-plane copies + pre kernels, then ORT's submitted
 * work (the session shares our queue via the _DML1 EP append), then
 * post kernels + output-plane copies. Cross-API ordering uses one
 * shared fence: D3D11 signals after the caller's copy into the input
 * texture, our queue waits; v1 completes synchronously (CPU wait at the
 * end of infer), which also keeps command-allocator reuse trivial.
 *
 * Session recipe per the DML EP requirements and vs-mlrt's vsort:
 * ORT_SEQUENTIAL + DisableMemPattern, DirectML.dll loaded from our own
 * directory *before* onnxruntime.dll, first inference run twice.
 */

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d11_4.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <DirectML.h>

#include <onnxruntime_c_api.h>
#include <dml_provider_factory.h>

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <memory>
#include <string>
#include <vector>

#include "aji.h"
#include "aji_conf.h"
#include "dml_shaders.h"
#include "frame_diff.h"
#include "onnx_shape.h"
#include "resample.h"
#include "core/fileio.h"
#include "core/ort_dml.h"

#ifdef AJI_VULKAN
/* aji_vk (backend=Vulkan) is this file built with AJI_VULKAN: the same D3D12
 * frame pipeline (plane copies, pre/post, resizes, the ticket API), with each
 * model step that lowers to the native kernels (native/lower.h) run by the
 * Vulkan executor (vk/executor.h) on the same adapter instead of ONNX
 * Runtime. The chain buffers are shared D3D12 buffers imported into Vulkan;
 * the queues hand off through a shared D3D12 fence imported as a Vulkan
 * timeline semaphore. Models that don't lower run on DirectML, per model. */
#include "native/lower.h"
#include "native/onnx_graph.h"
#include "vk/device.h"
#include "vk/imgnet.h"
#include "vk/rife.h"
#include "vk/tfix.h"
#include "vk/video.h"
#endif

using Microsoft::WRL::ComPtr;

/* ---------------- module loading (DirectML before onnxruntime) -------- */

namespace {

using ajicore::g_dml_api;
using ajicore::g_dml_create_device;
using ajicore::g_ort;
using ajicore::load_ort;

std::wstring widen(const std::string &s) { return ajicore::widen_utf8(s); }

/* ---------------- D3D12 plumbing ---------------- */

constexpr uint32_t align256(uint32_t v) { return (v + 255u) & ~255u; }

// Root constants: must match cbuffer CB in dml_shaders.h (16 DWORDs).
struct KernArgs {
    int32_t di[4];
    int32_t dj[4];
    float kr, kb, yoff, yscale;
    float coff, cscale, qdiv, qmax;
};

enum Kern {
    K_UV_H = 0, K_V_F32, K_PRE_COMBINE, K_POST_MATRIX,
    K_H_F32, K_UV_V_STORE, K_RS_H, K_RS_V,
    K_FILL, K_WINDOW, K_RIFE_CONSTS, K_SCD_PARTIAL, K_SCD_FINAL,
    K_PRE_RGB10, K_POST_RGB10, K_RGB_DIFF_PARTIAL, K_TEMPORAL_GATHER,
    K_FRAME_DIFF, K_POST_MH, K_PRE_PACKED8, K_POST_PACKED8,
};
const char *const KERN_ENTRY[] = {
    "cs_uv_h", "cs_v_f32", "cs_pre_combine", "cs_post_matrix",
    "cs_h_f32", "cs_uv_v_store", "cs_rs_h", "cs_rs_v",
    "cs_fill", "cs_window", "cs_rife_consts", "cs_scd_partial",
    "cs_scd_final", "cs_pre_rgb10", "cs_post_rgb10", "cs_rgb_diff_partial",
    "cs_temporal_gather", "cs_frame_diff", "cs_post_mh", "cs_pre_packed8",
    "cs_post_packed8",
};

// cs_post_mh's tile: POST_CO outputs per group row, their source span and taps in
// groupshared (dml_shaders.h has the same numbers)
constexpr int POST_CO = 64, POST_SPAN = 192, POST_TAPS = 16;

struct DmlPass {
    int taps = 0, src = 0, dst = 0;
    int span_co = 0;   // widest source span of POST_CO consecutive outputs
    // default heap, read as root SRVs; filled from starts_up/wt_up by
    // the first recording after build_pass (aji_ctx::table_uploads)
    ComPtr<ID3D12Resource> starts, wt;
    ComPtr<ID3D12Resource> starts_up, wt_up;   // upload heap, GENERIC_READ
};

// post's horizontal chroma pass fits cs_post_mh's tile
bool post_fused(const DmlPass &ph)
{
    return ph.taps <= POST_TAPS && ph.span_co <= POST_SPAN;
}

struct DmlPlan {
    enum Kind { PRE, POST, RESIZE } kind = PRE;
    int format = 0;
    int w = 0, h = 0;       // pre/post luma dims; resize: src dims
    int dw = 0, dh = 0;     // resize: dst dims
    DmlPass ph, pv;
    ComPtr<ID3D12Resource> tmp0, tmp1;   // f32 intermediates
};

struct DmlModel {
    OrtSession *session = nullptr;
    std::string in_name, out_name;
    bool fp16 = true;
    int in_w = 0, in_h = 0, out_w = 0, out_h = 0;
    OrtIoBinding *binding = nullptr;
    OrtValue *in_val = nullptr, *out_val = nullptr;
#ifdef AJI_VULKAN
    std::shared_ptr<ajivk::ImgNet> vk;    // the native kernels run this model (no session)
    std::shared_ptr<ajivk::TemporalNet> vkt;  // a temporal model on them (TemporalFix)
    std::string vk_onnx;                  // to reopen it on DirectML
    size_t log_step = 0;                  // its step in c->log_steps
#endif
};

struct Step {
    enum Kind { RESIZE, MODEL, TEMPORAL } kind;
    int out_w, out_h;
    int model_idx = -1;                  // MODEL, TEMPORAL
    std::unique_ptr<DmlPlan> plan;       // RESIZE
    int in_buf = 0;                      // chain buffer ping-pong index
    bool elem16_in = true, elem16_out = true;
};

} // namespace

struct aji_ctx {
    // logging / errors
    aji_log_fn log_fn = nullptr;
    void *log_opaque = nullptr;
    char errbuf[512] = {0};

    // conf mode state (mirrors aji_trt)
    std::string conf_path, model_dir, rife_model_dir;
    AjiConf conf;
    int slot = 1;
    bool active = false;
    int in_w = 0, in_h = 0, out_w = 0, out_h = 0;
    std::string current_log;
    std::vector<std::string> log_info;
    std::vector<AjiLogStep> log_steps;
    std::string gpu_name;   // the adapter's name, for the "GPU:" line of the log

    // D3D11 side (caller's device)
    ComPtr<ID3D11Device> dev11;
    ComPtr<ID3D11DeviceContext> ctx11;
    ComPtr<ID3D11DeviceContext4> ctx11_4;
    ComPtr<ID3D11Fence> fence11;

    // D3D12 side
    ComPtr<ID3D12Device> dev;
    ComPtr<ID3D12CommandQueue> queue;
    // Command allocators/lists are pooled: every recording segment gets
    // its own pair, because an allocator must not be reset while its
    // prior work is still executing. Frames are pipelined (no CPU wait
    // per infer), so entries retire by fence: a recorded entry sits in
    // cl_busy tagged with the done_fence value that covers it (UINT64_MAX
    // until the frame's end-of-frame signal) and returns to cl_free once
    // that value completes.
    struct ClEntry {
        ComPtr<ID3D12CommandAllocator> alloc;
        ComPtr<ID3D12GraphicsCommandList> cl;
    };
    ComPtr<ID3D12CommandAllocator> alloc;       // current segment's pair
    ComPtr<ID3D12GraphicsCommandList> cl;
    std::vector<ClEntry> cl_free;
    std::vector<std::pair<ClEntry, uint64_t>> cl_busy;
    struct TableUpload {
        ComPtr<ID3D12Resource> dst, src;
        uint64_t bytes;
    };
    std::vector<TableUpload> table_uploads;   // Recorder::flush_tables
    ComPtr<ID3D12Fence> fence;
    HANDLE fence_event = NULL;
    uint64_t fence_val = 0;
    // End-of-frame markers (aji_flush/done/wait tickets + cl retirement)
    // live on a queue-private fence, deliberately separate from `fence`:
    // that one is also signaled from the D3D11 side (input handoffs), and
    // a fence's completed value is its maximum, so a later D3D11 signal
    // would falsely complete an earlier end-of-frame marker.
    ComPtr<ID3D12Fence> done_fence;
    uint64_t done_val = 0;
    ComPtr<ID3D12RootSignature> rootsig;
    std::map<uint32_t, ComPtr<ID3D12PipelineState>> psos;
    ComPtr<IDMLDevice> dml_dev;

    // ORT
    OrtEnv *env = nullptr;
    OrtMemoryInfo *mi_dml = nullptr;

    // chain
    std::vector<DmlModel> models;
    std::vector<Step> steps;
    ComPtr<ID3D12Resource> buf[2];
    void *buf_alloc[2] = {nullptr, nullptr};  // OrtDmlApi GPU allocations
    size_t buf_bytes = 0;
    bool first_elem16 = true;   // element type cs_pre_combine writes
    bool last_elem16 = true;    // element type cs_post_matrix reads
#ifdef AJI_VULKAN
    // Vulkan on the same adapter; null when it can't run (everything then runs
    // on DirectML). vk_buf: buf[] imported, while a chain has a Vulkan model.
    std::unique_ptr<ajivk::Device> vk;
    std::string vk_why;           // why vk is null
    // a Vulkan-frames context (aji_create_vk): every export forwards to it
    std::unique_ptr<ajivk::VkVideo> vkv;
    ComPtr<ID3D12Fence> vk_fence; // shared: D3D12 -> Vulkan -> D3D12 handoffs
    VkSemaphore vk_sem = VK_NULL_HANDLE;
    uint64_t vk_val = 0;
    ajivk::Buffer vk_buf[2];
#endif

    // lazy per-frame-format state
    std::unique_ptr<DmlPlan> pre_plan, post_plan;
    int pre_key[4] = {0}, post_key[4] = {0};
    ComPtr<ID3D12Resource> in_y, in_uv, out_y, out_uv;  // plane staging
    uint32_t in_pitch = 0, out_pitch = 0;
    int in_stage_key[3] = {0};   // in format, in dims valid for in_y / in_uv
    int out_stage_key[3] = {0};  // out format, out dims valid for out_y / out_uv
    // the caller's frame size for packed RGB frames (aji_configure_any pads odd
    // sizes to the even in_w x in_h and crops back to user_out_*)
    int user_in_w = 0, user_in_h = 0, user_out_w = 0, user_out_h = 0;
    // aji_infer_d3d11's output hand-off: signaled on our queue, waited on the
    // caller's D3D11 context (a fence of its own: see done_fence)
    ComPtr<ID3D12Fence> out_fence;
    ComPtr<ID3D11Fence> out_fence11;
    uint64_t out_val = 0;
    std::set<struct aji_d3d11_image *> images;

    // Pre-RIFE downscale (rife-first only; see aji_trt for the design): the
    // filter downscales source -> work via aji_resize before RIFE. aji_resize
    // keeps its OWN pre/post plans + plane staging so it doesn't disturb
    // run_chain's per-frame state.
    bool has_pre_resize = false;
    int pre_src_w = 0, pre_src_h = 0;                    // aji_resize input dims
    int work_w = 0, work_h = 0;                          // aji_resize output dims
    std::unique_ptr<DmlPlan> pre_resize_plan;            // source -> work
    std::unique_ptr<DmlPlan> pr_pre_plan, pr_post_plan;
    int pr_pre_key[4] = {0}, pr_post_key[4] = {0};
    ComPtr<ID3D12Resource> pr_in_y, pr_in_uv, pr_out_y, pr_out_uv;
    uint32_t pr_in_pitch = 0, pr_out_pitch = 0;
    int pr_stage_key[3] = {0};

    // shared-texture cache (cleared on configure)
    std::map<void *, ComPtr<ID3D12Resource>> shared;

    // RIFE: interpolation between already-upscaled frames, mirroring
    // aji_trt (centered mod-64 pad, bilinear 709 conversions, vsmlrt v1
    // 11-channel fp32 input). Format-dependent staging builds lazily on
    // the first aji_infer_rife.
    struct {
        bool enabled = false;
        bool before_upscale = false; // interpolate at source res, before the
                                     // upscale models (else: after, the default)
        int num = 1, den = 1;
        double scd_threshold = 0.150;
        bool scene_detect_enhanced = false;
        DmlModel model;
        int w = 0, h = 0;            // unpadded; chain output dims, or the
                                     // source dims when before_upscale
        int pw = 0, ph = 0;          // padded to mod-64
        int pad_l = 0, pad_t = 0;    // centered, rounded down to even
        int format = 0;              // staging/plans built for this format
        std::unique_ptr<DmlPlan> pre, post;   // bilinear, 709
        // tight-pitch (pw*bpp) padded YUV planes
        ComPtr<ID3D12Resource> pad_y[3], pad_uv[3];   // a, b, out
        // 256-pitch texture staging at w x h
        ComPtr<ID3D12Resource> st_y[3], st_uv[3];
        uint32_t st_pitch = 0;
        ComPtr<ID3D12Resource> in_tensor, out_tensor; // 11 / 3 planes
        void *in_alloc = nullptr, *out_alloc = nullptr;
        ComPtr<ID3D12Resource> scd_part, scd_sum, scd_read;
        int scd_groups = 0;
#ifdef AJI_VULKAN
        std::unique_ptr<ajivk::Rife> vk;  // RIFE on Vulkan (no session): in/out tensors shared
        ajivk::Buffer vk_in, vk_out;      // in_tensor / out_tensor imported
#endif
    } rife;

    // Temporal (multi-frame) model steps, one stage per temporal model,
    // mirroring aji_trt: each stage keeps a ring of frames at its step's
    // input resolution. Stage 0's ring is filled by aji_ingest (which runs
    // the steps before it once per source frame), stage i+1's by running
    // stage i (and the steps between the two) once per frame, on demand.
    // aji_infer_seq gathers the last stage's 2r+1 window into the padded
    // model input, runs the model, crops, and runs the rest.
    struct TemporalStage {
        int t = 1, r = 0;
        size_t step_idx = 0;         // index of the TEMPORAL step in steps[]
        int w = 0, h = 0;            // ring frame dims (step input)
        int pw = 0, ph = 0;          // model input dims, padded
        int ow = 0, oh = 0;          // step output dims, cropped
        int pow = 0, poh = 0;        // model output dims
        bool fp16 = true;            // ring/tensor element type (the model's)
        float threshold = 0.0f;
        int nslots = 0;
        ComPtr<ID3D12Resource> ring;     // nslots * 3*w*h elements
        ComPtr<ID3D12Resource> diff;     // per slot: diff sum vs seq-1
        ComPtr<ID3D12Resource> part;     // diff reduction partials
        int part_groups = 0;
        ComPtr<ID3D12Resource> in_tensor, out_tensor;
        void *in_alloc = nullptr, *out_alloc = nullptr;
#ifdef AJI_VULKAN
        ajivk::Buffer vk_in, vk_out;     // the tensors imported, for a Vulkan model
        ajivk::Buffer vk_diff;           // diff imported (its frame cache's scene cuts)
        // a Vulkan model's frame cache (TemporalNet: TemporalFix's encoder): the gen of the
        // frame in each entry (0 = none); gen: per ring slot, which store put the frame there
        bool vk_cache = false;
        std::vector<uint64_t> gen, cgen;
#endif
        std::vector<int64_t> seq;    // per slot, -1 = empty
        std::vector<int> format, matrix, range;
        uint64_t runs = 0;           // model runs (AJI_TEMPORAL_STATS)
    };
    struct {
        bool enabled = false;
        int r = 0;                   // total radius: the sum over stages
        uint64_t ingests = 0;        // AJI_TEMPORAL_STATS
        uint64_t encodes = 0;        // AJI_TEMPORAL_STATS: frames a Vulkan cache encoded
        uint64_t gen_next = 1;       // the next ring store's gen
        std::vector<TemporalStage> st;
    } temporal;

    // aji_frame_diff (held-frame reuse in aji_encode): a COMPUTE queue of
    // its own, so a comparison never waits behind inference queued on
    // `queue`, with its own recording, fence and staging. Synchronous, so
    // one allocator/list pair is enough.
    struct {
        ComPtr<ID3D12CommandQueue> queue;
        ComPtr<ID3D12CommandAllocator> alloc;
        ComPtr<ID3D12GraphicsCommandList> cl;
        ComPtr<ID3D12Fence> fence;
        HANDLE event = NULL;
        uint64_t val = 0;
        // a comparison timed out with its list still queued: its allocator
        // and staging stay in use until the fence reaches val
        bool stuck = false;
        ComPtr<ID3D12Resource> y[2], uv[2];  // planes of a and b, pitched
        uint32_t pitch = 0;
        int key[3] = {0};                    // format, w, h of the staging
        ComPtr<ID3D12Resource> inv;          // scale / n, n = 0..64 (upload)
        ComPtr<ID3D12Resource> acc, read;    // 33 dwords (see cs_frame_diff)
        // Opened frames, each with a reference to its D3D11 texture: while
        // an entry holds it, the texture can't be freed and its address
        // can't come back as another texture's (which a cache keyed by
        // address alone would then misread).
        struct Opened {
            ComPtr<IUnknown> tex11;
            ComPtr<ID3D12Resource> res;
        };
        std::map<void *, Opened> opened;
    } fd;

    void set_error(const char *fmt, ...) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(errbuf, sizeof(errbuf), fmt, ap);
        va_end(ap);
        if (log_fn)
            log_fn(log_opaque, 1, errbuf);
    }
    void verbose(const char *fmt, ...) {
        char buf[512];
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(buf, sizeof(buf), fmt, ap);
        va_end(ap);
        if (log_fn)
            log_fn(log_opaque, 3, buf);
    }
    bool ort_ck(OrtStatus *st, const char *what) {
        if (!st)
            return true;
        set_error("%s: %s", what, g_ort->GetErrorMessage(st));
        g_ort->ReleaseStatus(st);
        return false;
    }
};

namespace {

/* ---------------- small helpers ---------------- */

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

// Compose the FIRST model's "resize before upscale" target from (w,h): factor
// then explicit height, exactly as the configure model loop applies them.
// Returns true + fills (ow,oh) when an explicit resize is set and changes the
// size. Only an explicit resize is hoisted ahead of RIFE.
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

std::string fmt_num(double v)
{
    if (v >= 1e300)
        return "inf";
    char buf[32];
    snprintf(buf, sizeof(buf), "%g", v);
    return buf;
}

void finalize_log(aji_ctx *c)
{
    std::string out;
    for (auto &l : c->log_info)
        out += l + "\n";
    out += "\n";
    c->current_log = out + aji_format_steps(c->log_steps);
}

ComPtr<ID3D12Resource> make_buffer(ID3D12Device *dev, uint64_t bytes,
                                   bool upload,
                                   D3D12_HEAP_FLAGS heap = D3D12_HEAP_FLAG_NONE)
{
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = upload ? D3D12_HEAP_TYPE_UPLOAD : D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = bytes ? bytes : 4;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = upload ? D3D12_RESOURCE_FLAG_NONE
                      : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ComPtr<ID3D12Resource> res;
    if (FAILED(dev->CreateCommittedResource(
            &hp, heap, &rd,
            upload ? D3D12_RESOURCE_STATE_GENERIC_READ
                   : D3D12_RESOURCE_STATE_COMMON,
            NULL, IID_PPV_ARGS(&res))))
        return nullptr;
    return res;
}

bool build_pass(aji_ctx *c, DmlPass *p, int src, int dst, double shift,
                int filter)
{
    aji_resample::weights w = aji_resample::compute(src, dst, shift, filter);
    p->taps = w.taps;
    p->src = src;
    p->dst = dst;
    for (int g = 0; g < dst; g += POST_CO) {
        const int last = std::min(g + POST_CO, dst) - 1;
        p->span_co = std::max(p->span_co, w.start[last] + w.taps - w.start[g]);
    }
    const uint64_t sbytes = (uint64_t)dst * 4, wbytes = w.wt.size() * 4;
    p->starts_up = make_buffer(c->dev.Get(), sbytes, true);
    p->wt_up = make_buffer(c->dev.Get(), wbytes, true);
    p->starts = make_buffer(c->dev.Get(), sbytes, false);
    p->wt = make_buffer(c->dev.Get(), wbytes, false);
    if (!p->starts_up || !p->wt_up || !p->starts || !p->wt)
        return false;
    void *m = nullptr;
    D3D12_RANGE none = {0, 0};
    if (FAILED(p->starts_up->Map(0, &none, &m)))
        return false;
    memcpy(m, w.start.data(), (size_t)sbytes);
    p->starts_up->Unmap(0, NULL);
    if (FAILED(p->wt_up->Map(0, &none, &m)))
        return false;
    memcpy(m, w.wt.data(), (size_t)wbytes);
    p->wt_up->Unmap(0, NULL);
    // every thread reads these tables: from system memory they cost the
    // resample passes more than their data (0.12 ms of a 4K post on a 5090)
    c->table_uploads.push_back({p->starts, p->starts_up, sbytes});
    c->table_uploads.push_back({p->wt, p->wt_up, wbytes});
    return true;
}

std::unique_ptr<DmlPlan> pre_plan_create(aji_ctx *c, int format, int w, int h,
                                         int siting, int filter)
{
    auto p = std::make_unique<DmlPlan>();
    p->kind = DmlPlan::PRE;
    p->format = format;
    p->w = w;
    p->h = h;
    if (format == AJI_FMT_RGB10A2 || aji_format_is_packed_rgb(format))
        return p;   // RGB input is a pure unpack: no resample plan/scratch
    const int cw = w >> 1, ch = h >> 1;
    double sx, sy;
    aji_resample::chroma_shifts(siting, true, &sx, &sy);
    p->tmp0 = make_buffer(c->dev.Get(), (uint64_t)2 * w * ch * 4, false);
    p->tmp1 = make_buffer(c->dev.Get(), (uint64_t)2 * w * h * 4, false);
    if (!build_pass(c, &p->ph, cw, w, sx, filter) ||
        !build_pass(c, &p->pv, ch, h, sy, filter) || !p->tmp0 || !p->tmp1)
        return nullptr;
    return p;
}

std::unique_ptr<DmlPlan> post_plan_create(aji_ctx *c, int format, int w, int h,
                                          int siting, int filter)
{
    auto p = std::make_unique<DmlPlan>();
    p->kind = DmlPlan::POST;
    p->format = format;
    p->w = w;
    p->h = h;
    if (format == AJI_FMT_RGB10A2 || aji_format_is_packed_rgb(format))
        return p;   // RGB output is a pure pack: no resample plan/scratch
    const int cw = w >> 1, ch = h >> 1;
    double sx, sy;
    aji_resample::chroma_shifts(siting, false, &sx, &sy);
    if (!build_pass(c, &p->ph, w, cw, sx, filter) ||
        !build_pass(c, &p->pv, h, ch, sy, filter))
        return nullptr;
    // full-res chroma scratch only for the unfused matrix + horizontal pass
    if (!post_fused(p->ph))
        p->tmp0 = make_buffer(c->dev.Get(), (uint64_t)2 * w * h * 4, false);
    p->tmp1 = make_buffer(c->dev.Get(), (uint64_t)2 * cw * h * 4, false);
    if ((!post_fused(p->ph) && !p->tmp0) || !p->tmp1)
        return nullptr;
    return p;
}

std::unique_ptr<DmlPlan> resize_plan_create(aji_ctx *c, int sw, int sh,
                                            int dw, int dh)
{
    auto p = std::make_unique<DmlPlan>();
    p->kind = DmlPlan::RESIZE;
    p->w = sw;
    p->h = sh;
    p->dw = dw;
    p->dh = dh;
    p->tmp0 = make_buffer(c->dev.Get(), (uint64_t)3 * dw * sh * 4, false);
    if (!build_pass(c, &p->ph, sw, dw, 0.0, AJI_FILTER_SPLINE36) ||
        !build_pass(c, &p->pv, sh, dh, 0.0, AJI_FILTER_SPLINE36) || !p->tmp0)
        return nullptr;
    return p;
}

/* PSO variant key: kern | t16<<8 | io16<<9 */
ID3D12PipelineState *get_pso(aji_ctx *c, Kern k, bool t16, bool io16)
{
    const uint32_t key = (uint32_t)k | (t16 ? 0x100u : 0) | (io16 ? 0x200u : 0);
    auto it = c->psos.find(key);
    if (it != c->psos.end())
        return it->second.Get();

    char t16s[2] = {char('0' + t16), 0}, io16s[2] = {char('0' + io16), 0};
    // dword-granular stores: u8 packs 4 luma / 2 chroma px, u16 2 / 1
    const char *tpx = "1";
    if (k == K_POST_MATRIX || k == K_POST_MH)
        tpx = t16 ? "2" : "4";
    else if (k == K_UV_V_STORE)
        tpx = t16 ? "1" : "2";
    const D3D_SHADER_MACRO defs[] = {
        {"T16", t16s}, {"IO16", io16s}, {"TPX", tpx}, {NULL, NULL}};

    ComPtr<ID3DBlob> blob, errs;
    HRESULT hr = D3DCompile(DML_HLSL, sizeof(DML_HLSL) - 1, "aji_dml",
                            defs, NULL, KERN_ENTRY[k], "cs_5_0",
                            D3DCOMPILE_OPTIMIZATION_LEVEL3 |
                                D3DCOMPILE_IEEE_STRICTNESS,
                            0, &blob, &errs);
    if (FAILED(hr)) {
        c->set_error("HLSL compile %s failed: %s", KERN_ENTRY[k],
                     errs ? (const char *)errs->GetBufferPointer() : "?");
        return nullptr;
    }
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
    pd.pRootSignature = c->rootsig.Get();
    pd.CS = {blob->GetBufferPointer(), blob->GetBufferSize()};
    ComPtr<ID3D12PipelineState> pso;
    if (FAILED(c->dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)))) {
        c->set_error("compute PSO %s creation failed", KERN_ENTRY[k]);
        return nullptr;
    }
    c->psos[key] = pso;
    return c->psos[key].Get();
}

bool make_rootsig(aji_ctx *c)
{
    D3D12_ROOT_PARAMETER prm[6] = {};
    prm[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    prm[0].Constants = {0, 0, 16};      // b0, space0, 16 DWORDs
    for (int i = 0; i < 2; i++) {       // t0 starts, t1 weights
        prm[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        prm[1 + i].Descriptor = {(UINT)i, 0};
    }
    for (int i = 0; i < 3; i++) {       // u0..u2 data
        prm[3 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        prm[3 + i].Descriptor = {(UINT)i, 0};
    }
    D3D12_ROOT_SIGNATURE_DESC rs = {};
    rs.NumParameters = 6;
    rs.pParameters = prm;
    ComPtr<ID3DBlob> blob, errs;
    if (FAILED(D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1,
                                           &blob, &errs))) {
        c->set_error("root signature serialize failed: %s",
                     errs ? (const char *)errs->GetBufferPointer() : "?");
        return false;
    }
    if (FAILED(c->dev->CreateRootSignature(0, blob->GetBufferPointer(),
                                           blob->GetBufferSize(),
                                           IID_PPV_ARGS(&c->rootsig)))) {
        c->set_error("root signature creation failed");
        return false;
    }
    return true;
}

/* ---------------- command recording ---------------- */

// Record one kernel on cl: gx x gy threads (32 x 8 per group), gz deep.
bool dispatch_on(aji_ctx *c, ID3D12GraphicsCommandList *cl, Kern k, bool t16,
                 bool io16, const KernArgs &args, ID3D12Resource *s0,
                 ID3D12Resource *s1, ID3D12Resource *u0, ID3D12Resource *u1,
                 ID3D12Resource *u2, int gx, int gy, int gz)
{
    ID3D12PipelineState *pso = get_pso(c, k, t16, io16);
    if (!pso)
        return false;
    cl->SetPipelineState(pso);
    cl->SetComputeRoot32BitConstants(0, 16, &args, 0);
    if (s0) cl->SetComputeRootShaderResourceView(1, s0->GetGPUVirtualAddress());
    if (s1) cl->SetComputeRootShaderResourceView(2, s1->GetGPUVirtualAddress());
    if (u0) cl->SetComputeRootUnorderedAccessView(3, u0->GetGPUVirtualAddress());
    if (u1) cl->SetComputeRootUnorderedAccessView(4, u1->GetGPUVirtualAddress());
    if (u2) cl->SetComputeRootUnorderedAccessView(5, u2->GetGPUVirtualAddress());
    cl->Dispatch((gx + 31) / 32, (gy + 7) / 8, gz);
    return true;
}

struct Recorder {
    aji_ctx *c;
    bool open = false;

    bool begin() {
        if (open)
            return true;
        // retire recordings whose covering end-of-frame marker completed
        const uint64_t done = c->done_fence->GetCompletedValue();
        for (size_t i = 0; i < c->cl_busy.size();) {
            if (c->cl_busy[i].second <= done) {
                c->cl_free.push_back(std::move(c->cl_busy[i].first));
                c->cl_busy.erase(c->cl_busy.begin() + i);
            } else {
                i++;
            }
        }
        if (c->cl_free.empty()) {
            // pool grows to the live working set: segments/frame x
            // pipelined frames
            aji_ctx::ClEntry e;
            if (FAILED(c->dev->CreateCommandAllocator(
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    IID_PPV_ARGS(&e.alloc))) ||
                FAILED(c->dev->CreateCommandList(
                    0, D3D12_COMMAND_LIST_TYPE_DIRECT, e.alloc.Get(), NULL,
                    IID_PPV_ARGS(&e.cl))) ||
                FAILED(e.cl->Close())) {
                c->set_error("command allocator/list creation failed");
                return false;
            }
            c->cl_free.push_back(std::move(e));
        }
        c->alloc = c->cl_free.back().alloc;
        c->cl = c->cl_free.back().cl;
        c->cl_busy.emplace_back(std::move(c->cl_free.back()), UINT64_MAX);
        c->cl_free.pop_back();
        if (FAILED(c->alloc->Reset()) ||
            FAILED(c->cl->Reset(c->alloc.Get(), NULL))) {
            c->set_error("command list reset failed");
            return false;
        }
        c->cl->SetComputeRootSignature(c->rootsig.Get());
        open = true;
        return true;
    }
    bool exec() {
        if (!open)
            return true;
        if (FAILED(c->cl->Close())) {
            c->set_error("command list close failed");
            return false;
        }
        ID3D12CommandList *lists[] = {c->cl.Get()};
        c->queue->ExecuteCommandLists(1, lists);
        open = false;
        return true;
    }
    // resample tables built since the last recording: copy them to their
    // default-heap buffers (COMMON promotes to COPY_DEST), then make them
    // shader resources; at the end of the list they decay back to COMMON
    void flush_tables() {
        if (c->table_uploads.empty())
            return;
        std::vector<D3D12_RESOURCE_BARRIER> bs;
        for (auto &u : c->table_uploads) {
            c->cl->CopyBufferRegion(u.dst.Get(), 0, u.src.Get(), 0, u.bytes);
            D3D12_RESOURCE_BARRIER b = {};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = {u.dst.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
            bs.push_back(b);
        }
        c->cl->ResourceBarrier((UINT)bs.size(), bs.data());
        c->table_uploads.clear();
    }
    void uav_barrier() {
        D3D12_RESOURCE_BARRIER b = {};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        c->cl->ResourceBarrier(1, &b);
    }
    void transition(ID3D12Resource *r, D3D12_RESOURCE_STATES from,
                    D3D12_RESOURCE_STATES to, UINT sub) {
        D3D12_RESOURCE_BARRIER b = {};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = {r, sub, from, to};
        c->cl->ResourceBarrier(1, &b);
    }
    bool dispatch(Kern k, bool t16, bool io16, const KernArgs &args,
                  ID3D12Resource *s0, ID3D12Resource *s1, ID3D12Resource *u0,
                  ID3D12Resource *u1, ID3D12Resource *u2,
                  int gx, int gy, int gz) {
        flush_tables();
        return dispatch_on(c, c->cl.Get(), k, t16, io16, args, s0, s1, u0,
                           u1, u2, gx, gy, gz);
    }
};

// Queue an end-of-frame marker on the done fence; its value is the ticket
// aji_flush/done/wait operate on, and it retires every command recording
// made since the previous marker.
uint64_t signal_done(aji_ctx *c)
{
    if (!c->queue || !c->done_fence)
        return 0;
    c->done_val++;
    c->queue->Signal(c->done_fence.Get(), c->done_val);
    for (auto &b : c->cl_busy) {
        if (b.second == UINT64_MAX)
            b.second = c->done_val;
    }
    return c->done_val;
}

bool wait_done_val(aji_ctx *c, uint64_t v, DWORD timeout_ms)
{
    if (!c->done_fence || c->done_fence->GetCompletedValue() >= v)
        return true;
    c->done_fence->SetEventOnCompletion(v, c->fence_event);
    return WaitForSingleObject(c->fence_event, timeout_ms) == WAIT_OBJECT_0;
}

// CPU-wait the queue idle (teardown, warmups whose temp resources die).
bool drain_queue(aji_ctx *c, DWORD timeout_ms)
{
    return wait_done_val(c, signal_done(c), timeout_ms);
}

// Tags this frame's recordings (and unblocks aji_flush tickets) on every
// exit from a pipelined entry point, error paths included.
struct DoneGuard {
    aji_ctx *c;
    ~DoneGuard() { signal_done(c); }
};

KernArgs csp_args(const aji_csp &csp, float qdiv, float qmax)
{
    KernArgs a = {};
    a.kr = csp.kr;
    a.kb = csp.kb;
    a.yoff = csp.yoff;
    a.yscale = csp.yscale;
    a.coff = csp.coff;
    a.cscale = csp.cscale;
    a.qdiv = qdiv;
    a.qmax = qmax;
    return a;
}

// pre: y/uv plane buffers -> tensor in dst at dst_off elements
// (cs_uv_h, cs_v_f32, cs_pre_combine)
bool record_pre(aji_ctx *c, Recorder &r, DmlPlan *p, const aji_csp &csp,
                ID3D12Resource *y_buf, ID3D12Resource *uv_buf, uint32_t pitch,
                ID3D12Resource *dst, int dst_off, bool io16)
{
    const bool t16 = p->format == AJI_FMT_P010;
    const int w = p->w, h = p->h, ch = h >> 1;
    KernArgs a = csp_args(csp, 0, 0);

    a.di[0] = p->ph.src; a.di[1] = p->ph.dst; a.di[2] = p->ph.taps;
    a.di[3] = ch; a.dj[0] = (int)pitch;
    if (!r.dispatch(K_UV_H, t16, io16, a, p->ph.starts.Get(), p->ph.wt.Get(),
                    uv_buf, p->tmp0.Get(), NULL, w, ch, 1))
        return false;
    r.uav_barrier();

    a.di[0] = w; a.di[1] = ch; a.di[2] = p->pv.taps; a.di[3] = h;
    if (!r.dispatch(K_V_F32, t16, io16, a, p->pv.starts.Get(), p->pv.wt.Get(),
                    p->tmp0.Get(), p->tmp1.Get(), NULL, w, h, 2))
        return false;
    r.uav_barrier();

    a.di[0] = w; a.di[1] = h; a.dj[0] = (int)pitch; a.dj[1] = dst_off;
    if (!r.dispatch(K_PRE_COMBINE, t16, io16, a, NULL, NULL, y_buf,
                    p->tmp1.Get(), dst, w / 2, h, 1))
        return false;
    r.uav_barrier();
    return true;
}

// pre for packed 10-bit RGB input (x2bgr10): a single unpack pass straight to
// the tensor — no YUV matrix and no chroma resample (the source is already
// full-res RGB). rgb_buf = the packed R10G10B10A2 plane.
bool record_pre_rgb10(aji_ctx *c, Recorder &r, DmlPlan *p, ID3D12Resource *rgb_buf,
                      uint32_t pitch, ID3D12Resource *dst, int dst_off, bool io16)
{
    const int w = p->w, h = p->h;
    KernArgs a = {};
    a.di[0] = w; a.di[1] = h; a.dj[0] = (int)pitch; a.dj[1] = dst_off;
    if (!r.dispatch(K_PRE_RGB10, false, io16, a, NULL, NULL, rgb_buf, NULL,
                    dst, w / 2, h, 1))
        return false;
    r.uav_barrier();
    return true;
}

// pre for packed 8-bit RGBA/BGRA: frame w x h into the dw x dh tensor
// (edge-padded when the frame is odd-sized).
bool record_pre_packed8(aji_ctx *c, Recorder &r, int format, int w, int h, int dw, int dh,
                        ID3D12Resource *buf, uint32_t pitch, ID3D12Resource *dst,
                        int dst_off, bool io16)
{
    KernArgs a = {};
    a.di[0] = w; a.di[1] = h; a.di[2] = dw; a.di[3] = dh;
    a.dj[0] = (int)pitch; a.dj[1] = dst_off; a.dj[2] = format == AJI_FMT_BGRA8;
    if (!r.dispatch(K_PRE_PACKED8, false, io16, a, NULL, NULL, buf, NULL, dst, dw / 2,
                    dh, 1))
        return false;
    r.uav_barrier();
    return true;
}

// post for packed 8-bit RGBA/BGRA: the top-left w x h of the sw x sh tensor.
bool record_post_packed8(aji_ctx *c, Recorder &r, int format, int sw, int sh, int w, int h,
                         ID3D12Resource *src, ID3D12Resource *buf, uint32_t pitch, bool io16)
{
    KernArgs a = {};
    a.di[0] = sw; a.di[1] = sh; a.di[2] = w; a.di[3] = h;
    a.dj[0] = (int)pitch; a.dj[1] = format == AJI_FMT_BGRA8;
    if (!r.dispatch(K_POST_PACKED8, false, io16, a, NULL, NULL, src, buf, NULL, w, h, 1))
        return false;
    r.uav_barrier();
    return true;
}

// post for packed 10-bit RGB output: a single pack pass from the tensor — the
// inverse of record_pre_rgb10. rgb_buf = the packed R10G10B10A2 plane.
bool record_post_rgb10(aji_ctx *c, Recorder &r, DmlPlan *p, ID3D12Resource *src,
                       ID3D12Resource *rgb_buf, uint32_t pitch, bool io16)
{
    const int w = p->w, h = p->h;
    KernArgs a = {};
    a.di[0] = w; a.di[1] = h; a.dj[0] = (int)pitch;
    if (!r.dispatch(K_POST_RGB10, false, io16, a, NULL, NULL, src, rgb_buf,
                    NULL, w, h, 1))
        return false;
    r.uav_barrier();
    return true;
}

// post: tensor src -> y/uv plane buffers
bool record_post(aji_ctx *c, Recorder &r, DmlPlan *p, const aji_csp &csp,
                 ID3D12Resource *src, ID3D12Resource *y_buf,
                 ID3D12Resource *uv_buf, uint32_t pitch, bool io16)
{
    const bool t16 = p->format == AJI_FMT_P010;
    const int w = p->w, h = p->h, cw = w >> 1, ch = h >> 1;
    const float qdiv = t16 ? 64.0f : 1.0f;
    const float qmax = t16 ? 1023.0f : 255.0f;
    KernArgs a = csp_args(csp, qdiv, qmax);
    const int tpx_y = t16 ? 2 : 4, tpx_uv = t16 ? 1 : 2;

    if (post_fused(p->ph)) {
        // matrix + horizontal chroma pass fused (one group row per
        // POST_CO chroma outputs)
        a.di[0] = w; a.di[1] = h; a.di[2] = p->ph.taps; a.di[3] = cw;
        a.dj[0] = (int)pitch;
        if (!r.dispatch(K_POST_MH, t16, io16, a, p->ph.starts.Get(),
                        p->ph.wt.Get(), src, y_buf, p->tmp1.Get(),
                        32 * ((cw + POST_CO - 1) / POST_CO), h, 1))
            return false;
        r.uav_barrier();
    } else {
        a.di[0] = w; a.di[1] = h; a.dj[0] = (int)pitch;
        if (!r.dispatch(K_POST_MATRIX, t16, io16, a, NULL, NULL, src,
                        y_buf, p->tmp0.Get(), (w + tpx_y - 1) / tpx_y, h, 1))
            return false;
        r.uav_barrier();

        a.di[0] = w; a.di[1] = cw; a.di[2] = p->ph.taps; a.di[3] = h;
        if (!r.dispatch(K_H_F32, t16, io16, a, p->ph.starts.Get(),
                        p->ph.wt.Get(), p->tmp0.Get(), p->tmp1.Get(), NULL,
                        cw, h, 2))
            return false;
        r.uav_barrier();
    }

    a.di[0] = cw; a.di[1] = h; a.di[2] = p->pv.taps; a.di[3] = ch;
    a.dj[0] = (int)pitch;
    if (!r.dispatch(K_UV_V_STORE, t16, io16, a, p->pv.starts.Get(),
                    p->pv.wt.Get(), p->tmp1.Get(), uv_buf, NULL,
                    (cw + tpx_uv - 1) / tpx_uv, ch, 1))
        return false;
    r.uav_barrier();
    return true;
}

// dword-fill a range of a buffer
bool record_fill(aji_ctx *c, Recorder &r, ID3D12Resource *dst,
                 uint32_t start_dword, uint32_t dwords, uint32_t value)
{
    KernArgs a = {};
    a.di[0] = (int)dwords;
    a.dj[0] = (int)start_dword;
    a.dj[1] = (int)value;
    if (!r.dispatch(K_FILL, false, false, a, NULL, NULL, dst, NULL, NULL,
                    32 * ((dwords + 255) / 256) /* gx*32 = groups*256 thr */,
                    1, 1))
        return false;
    return true;
}

// copy a w_bytes x rows window between pitched buffers
bool record_window(aji_ctx *c, Recorder &r, ID3D12Resource *src,
                   uint32_t src_off, uint32_t src_pitch, ID3D12Resource *dst,
                   uint32_t dst_off, uint32_t dst_pitch, uint32_t w_bytes,
                   uint32_t rows)
{
    KernArgs a = {};
    a.di[0] = (int)w_bytes;
    a.di[1] = (int)rows;
    a.di[2] = (int)(((dst_off & 3u) + w_bytes + 3u) / 4u);
    a.dj[0] = (int)src_off;
    a.dj[1] = (int)src_pitch;
    a.dj[2] = (int)dst_off;
    a.dj[3] = (int)dst_pitch;
    return r.dispatch(K_WINDOW, false, false, a, NULL, NULL, src, dst, NULL,
                      a.di[2], rows, 1);
}

bool record_resize(aji_ctx *c, Recorder &r, DmlPlan *p, ID3D12Resource *src,
                   ID3D12Resource *dst, bool in16, bool out16)
{
    KernArgs a = {};
    a.di[0] = p->ph.src; a.di[1] = p->ph.dst; a.di[2] = p->ph.taps;
    a.di[3] = p->h;
    if (!r.dispatch(K_RS_H, false, in16, a, p->ph.starts.Get(), p->ph.wt.Get(),
                    src, p->tmp0.Get(), NULL, p->dw, p->h, 3))
        return false;
    r.uav_barrier();
    a.di[0] = p->dw; a.di[1] = p->h; a.di[2] = p->pv.taps; a.di[3] = p->dh;
    if (!r.dispatch(K_RS_V, false, out16, a, p->pv.starts.Get(),
                    p->pv.wt.Get(), p->tmp0.Get(), dst, NULL, p->dw / 2,
                    p->dh, 3))
        return false;
    r.uav_barrier();
    return true;
}

/* ---------------- shared textures + plane copies ---------------- */

void diagnose_device(aji_ctx *c, const char *where);

// Open a shared D3D11 texture on our D3D12 device (uncached).
ComPtr<ID3D12Resource> open_shared_uncached(aji_ctx *c, void *tex11)
{
    ComPtr<IDXGIResource1> dxgi;
    if (FAILED(((IUnknown *)tex11)
                   ->QueryInterface(IID_PPV_ARGS(&dxgi)))) {
        c->set_error("frame texture is not a DXGI resource");
        return nullptr;
    }
    HANDLE h = NULL;
    if (FAILED(dxgi->CreateSharedHandle(
            NULL, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE,
            NULL, &h))) {
        c->set_error("CreateSharedHandle failed (frame textures must be "
                     "created with SHARED | SHARED_NTHANDLE)");
        return nullptr;
    }
    ComPtr<ID3D12Resource> res;
    HRESULT hr = c->dev->OpenSharedHandle(h, IID_PPV_ARGS(&res));
    CloseHandle(h);
    if (FAILED(hr)) {
        c->set_error("D3D12 OpenSharedHandle failed (0x%08x)", (unsigned)hr);
        diagnose_device(c, "OpenSharedHandle");
        return nullptr;
    }
    return res;
}

ID3D12Resource *open_shared(aji_ctx *c, void *tex11)
{
    auto it = c->shared.find(tex11);
    if (it != c->shared.end())
        return it->second.Get();
    ComPtr<ID3D12Resource> res = open_shared_uncached(c, tex11);
    if (!res)
        return nullptr;
    c->shared[tex11] = res;
    return c->shared[tex11].Get();
}

DXGI_FORMAT plane_fmt(int format, int plane)
{
    // packed 10-bit RGB: one plane, 4 bytes/pixel
    if (format == AJI_FMT_RGB10A2)
        return DXGI_FORMAT_R10G10B10A2_UNORM;
    if (format == AJI_FMT_BGRA8)
        return DXGI_FORMAT_B8G8R8A8_UNORM;
    if (format == AJI_FMT_RGBA8)
        return DXGI_FORMAT_R8G8B8A8_UNORM;
    if (format == AJI_FMT_P010)
        return plane ? DXGI_FORMAT_R16G16_UNORM : DXGI_FORMAT_R16_UNORM;
    return plane ? DXGI_FORMAT_R8G8_UNORM : DXGI_FORMAT_R8_UNORM;
}

// Transition both planes of one array slice. Frames can be slices of a
// single pool array texture (a/b/out of aji_infer_rife in particular),
// so whole-resource barriers would double-transition shared resources.
void transition_planes(aji_ctx *c, ID3D12Resource *tex, UINT subres,
                       D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
{
    D3D12_RESOURCE_DESC td = tex->GetDesc();
    D3D12_RESOURCE_BARRIER bs[2] = {};
    for (int p = 0; p < 2; p++) {
        bs[p].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bs[p].Transition.pResource = tex;
        bs[p].Transition.Subresource = subres + (UINT)p * td.DepthOrArraySize;
        bs[p].Transition.StateBefore = from;
        bs[p].Transition.StateAfter = to;
    }
    c->cl->ResourceBarrier(2, bs);
}

// On any failure, distinguish a removed device (and say why) from a
// plain error; with the debug layer on (AJI_DML_DEBUG=1) also drain the
// info queue so validation messages reach the player log.
void diagnose_device(aji_ctx *c, const char *where)
{
    if (!c->dev)
        return;
    HRESULT rr = c->dev->GetDeviceRemovedReason();
    if (FAILED(rr)) {
        c->set_error("device removed (reason 0x%08x) detected at %s",
                     (unsigned)rr, where);
        ComPtr<ID3D12DeviceRemovedExtendedData> dred;
        if (SUCCEEDED(c->dev.As(&dred))) {
            D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT bc = {};
            if (SUCCEEDED(dred->GetAutoBreadcrumbsOutput(&bc))) {
                for (auto *n = bc.pHeadAutoBreadcrumbNode; n;
                     n = n->pNext) {
                    UINT done = n->pLastBreadcrumbValue
                                    ? *n->pLastBreadcrumbValue : 0;
                    if (done == n->BreadcrumbCount)
                        continue;   // this command list completed fine
                    c->verbose("dred: CL stopped at op %u/%u (last op %d)",
                               done, n->BreadcrumbCount,
                               done < n->BreadcrumbCount
                                   ? (int)n->pCommandHistory[done] : -1);
                }
            }
            D3D12_DRED_PAGE_FAULT_OUTPUT pf = {};
            if (SUCCEEDED(dred->GetPageFaultAllocationOutput(&pf)) &&
                pf.PageFaultVA)
                c->verbose("dred: page fault at VA 0x%llx",
                           (unsigned long long)pf.PageFaultVA);
        }
    }
    ComPtr<ID3D12InfoQueue> iq;
    if (SUCCEEDED(c->dev.As(&iq))) {
        UINT64 n = iq->GetNumStoredMessages();
        for (UINT64 i = 0; i < n; i++) {
            SIZE_T len = 0;
            iq->GetMessage(i, NULL, &len);
            if (!len)
                continue;
            std::vector<char> buf(len);
            D3D12_MESSAGE *m = (D3D12_MESSAGE *)buf.data();
            if (SUCCEEDED(iq->GetMessage(i, m, &len)) && m->pDescription)
                c->verbose("d3d12 debug: %s", m->pDescription);
        }
        iq->ClearStoredMessages();
    }
}

ComPtr<ID3D12Resource> make_readback(ID3D12Device *dev, uint64_t bytes)
{
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = bytes;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> res;
    if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                            D3D12_RESOURCE_STATE_COPY_DEST,
                                            NULL, IID_PPV_ARGS(&res))))
        return nullptr;
    return res;
}

// copy one plane of the frame's w x h top-left corner between a shared
// texture and a staging buffer (recorded on cl, by default the current
// recording's). The texture may be larger than the frame (decoder surfaces
// are padded, 1920x1088 for 1080p): reads take a box of the plane's size,
// never the whole subresource, which would run past the buffer's footprint.
void copy_plane(aji_ctx *c, bool to_buffer, ID3D12Resource *tex, UINT subres,
                int plane, int format, int w, int h, ID3D12Resource *buf,
                uint32_t pitch, ID3D12GraphicsCommandList *cl = nullptr)
{
    if (!cl)
        cl = c->cl.Get();
    D3D12_RESOURCE_DESC td = tex->GetDesc();
    D3D12_TEXTURE_COPY_LOCATION t = {};
    t.pResource = tex;
    t.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    t.SubresourceIndex = subres + (UINT)plane * td.DepthOrArraySize;

    const UINT pw = plane ? w / 2 : w, ph = plane ? h / 2 : h;
    D3D12_TEXTURE_COPY_LOCATION b = {};
    b.pResource = buf;
    b.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    b.PlacedFootprint.Footprint.Format = plane_fmt(format, plane);
    b.PlacedFootprint.Footprint.Width = pw;
    b.PlacedFootprint.Footprint.Height = ph;
    b.PlacedFootprint.Footprint.Depth = 1;
    b.PlacedFootprint.Footprint.RowPitch = pitch;

    if (to_buffer) {
        // in the plane's own texels (the CbCr plane of NV12/P010 is a
        // half-size R8G8/R16G16 subresource)
        const D3D12_BOX box = {0, 0, 0, pw, ph, 1};
        cl->CopyTextureRegion(&b, 0, 0, 0, &t, &box);
    } else {
        cl->CopyTextureRegion(&t, 0, 0, 0, &b, NULL);
    }
}

// whether a shared texture is at least w x h (copy_plane's read box must
// lie inside it; a larger texture is fine)
bool tex_covers(aji_ctx *c, ID3D12Resource *tex, int w, int h,
                const char *what)
{
    const D3D12_RESOURCE_DESC rd = tex->GetDesc();
    if (rd.Width >= (UINT64)w && rd.Height >= (UINT)h)
        return true;
    c->set_error("%s: a %llux%u texture cannot hold a %dx%d frame", what,
                 (unsigned long long)rd.Width, rd.Height, w, h);
    return false;
}

/* ---------------- ORT session handling ---------------- */

void model_release(DmlModel *m)
{
    if (m->in_val)
        g_ort->ReleaseValue(m->in_val);
    if (m->out_val)
        g_ort->ReleaseValue(m->out_val);
    if (m->binding)
        g_ort->ReleaseIoBinding(m->binding);
    if (m->session)
        g_ort->ReleaseSession(m->session);
    m->in_val = m->out_val = nullptr;
    m->binding = nullptr;
    m->session = nullptr;
#ifdef AJI_VULKAN
    m->vk.reset();
    m->vkt.reset();
#endif
}

void rife_teardown(aji_ctx *c);
void temporal_teardown(aji_ctx *c);

void chain_teardown(aji_ctx *c)
{
    // GPU must be idle before buffers/sessions go away (in-flight
    // pipelined frames included)
    drain_queue(c, 10000);
    // teardown waited the queue idle just above
    for (auto &b : c->cl_busy)
        c->cl_free.push_back(std::move(b.first));
    c->cl_busy.clear();
#ifdef AJI_VULKAN
    if (c->vk)
        ajivk::vkDeviceWaitIdle(c->vk->device());
#endif
    for (auto &m : c->models)
        model_release(&m);
    c->models.clear();
    c->steps.clear();
    for (int i = 0; i < 2; i++) {
#ifdef AJI_VULKAN
        if (c->vk)
            c->vk->destroy(c->vk_buf[i]);
#endif
        if (c->buf_alloc[i]) {
            g_dml_api->FreeGPUAllocation(c->buf_alloc[i]);
            c->buf_alloc[i] = nullptr;
        }
        c->buf[i].Reset();
    }
    c->buf_bytes = 0;
    c->pre_plan.reset();
    c->post_plan.reset();
    memset(c->pre_key, 0, sizeof(c->pre_key));
    memset(c->post_key, 0, sizeof(c->post_key));
    c->in_y.Reset();
    c->in_uv.Reset();
    c->out_y.Reset();
    c->out_uv.Reset();
    memset(c->in_stage_key, 0, sizeof(c->in_stage_key));
    memset(c->out_stage_key, 0, sizeof(c->out_stage_key));
    c->pre_resize_plan.reset();
    c->pr_pre_plan.reset();
    c->pr_post_plan.reset();
    memset(c->pr_pre_key, 0, sizeof(c->pr_pre_key));
    memset(c->pr_post_key, 0, sizeof(c->pr_post_key));
    c->pr_in_y.Reset();
    c->pr_in_uv.Reset();
    c->pr_out_y.Reset();
    c->pr_out_uv.Reset();
    memset(c->pr_stage_key, 0, sizeof(c->pr_stage_key));
    c->has_pre_resize = false;
    c->pre_src_w = c->pre_src_h = 0;
    c->work_w = c->work_h = 0;
    c->shared.clear();
    rife_teardown(c);
    temporal_teardown(c);
}

// Create an ORT tensor over `bytes` of a D3D12 buffer (DML allocation).
OrtValue *make_tensor(aji_ctx *c, void *dml_alloc, size_t bytes, int n, int ch,
                      int h, int w, bool fp16)
{
    int64_t dims[4] = {n, ch, h, w};
    OrtValue *v = nullptr;
    if (!c->ort_ck(g_ort->CreateTensorWithDataAsOrtValue(
                       c->mi_dml, dml_alloc, bytes, dims, 4,
                       fp16 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
                            : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                       &v),
                   "CreateTensorWithDataAsOrtValue"))
        return nullptr;
    return v;
}

// Create the session + discover the model's output dims for (in_w, in_h).
// Runs the model twice on a temporary input (the DML EP builds its
// reusable command list during the first executions — vsort's "replay").
bool model_open(aji_ctx *c, DmlModel *m, const std::string &onnx_path,
                int in_w, int in_h, int in_ch)
{
    OrtSessionOptions *so = nullptr;
    if (!c->ort_ck(g_ort->CreateSessionOptions(&so), "CreateSessionOptions"))
        return false;
    g_ort->SetSessionExecutionMode(so, ORT_SEQUENTIAL);
    g_ort->DisableMemPattern(so);
    g_ort->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL);

    // A session only ever runs at (1, in_ch, in_h, in_w), so pin the
    // input's symbolic dims to it. With free dims the DML EP cannot compile
    // the graph as a whole and dispatches it op by op: ~1.7x slower at 1080p.
    {
        std::vector<char> blob;
        AjiOnnxInput oin;
        if (ajicore::read_file_bytes(onnx_path, &blob) &&
            aji_onnx_input(blob.data(), blob.size(), &oin)) {
            for (const auto &pin : aji_onnx_pin_dims(
                     oin, {1, in_ch, in_h, in_w})) {
                if (!c->ort_ck(g_ort->AddFreeDimensionOverrideByName(
                                   so, pin.first.c_str(), pin.second),
                               "AddFreeDimensionOverrideByName")) {
                    g_ort->ReleaseSessionOptions(so);
                    return false;
                }
                c->verbose("%s: pinned dim %s=%lld", onnx_path.c_str(),
                           pin.first.c_str(), (long long)pin.second);
            }
        }
    }

    OrtStatus *st = g_dml_api->SessionOptionsAppendExecutionProvider_DML1(
        so, c->dml_dev.Get(), c->queue.Get());
    if (st) {
        c->set_error("DML EP append failed: %s", g_ort->GetErrorMessage(st));
        g_ort->ReleaseStatus(st);
        g_ort->ReleaseSessionOptions(so);
        return false;
    }

    std::wstring wpath = widen(onnx_path);
    st = g_ort->CreateSession(c->env, wpath.c_str(), so, &m->session);
    g_ort->ReleaseSessionOptions(so);
    if (st) {
        c->set_error("failed to load %s: %s", onnx_path.c_str(),
                     g_ort->GetErrorMessage(st));
        g_ort->ReleaseStatus(st);
        return false;
    }

    OrtAllocator *alloc = nullptr;
    g_ort->GetAllocatorWithDefaultOptions(&alloc);
    size_t n_in = 0, n_out = 0;
    g_ort->SessionGetInputCount(m->session, &n_in);
    g_ort->SessionGetOutputCount(m->session, &n_out);
    if (n_in != 1 || n_out != 1) {
        c->set_error("%s: expected 1 input/1 output, has %zu/%zu",
                     onnx_path.c_str(), n_in, n_out);
        return false;
    }
    char *name = nullptr;
    g_ort->SessionGetInputName(m->session, 0, alloc, &name);
    m->in_name = name;
    alloc->Free(alloc, name);
    g_ort->SessionGetOutputName(m->session, 0, alloc, &name);
    m->out_name = name;
    alloc->Free(alloc, name);

    OrtTypeInfo *ti = nullptr;
    const OrtTensorTypeAndShapeInfo *tti = nullptr;
    ONNXTensorElementDataType et = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    if (!c->ort_ck(g_ort->SessionGetInputTypeInfo(m->session, 0, &ti),
                   "GetInputTypeInfo"))
        return false;
    g_ort->CastTypeInfoToTensorInfo(ti, &tti);
    g_ort->GetTensorElementType(tti, &et);
    g_ort->ReleaseTypeInfo(ti);
    if (et != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 &&
        et != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        c->set_error("%s: unsupported input element type %d",
                     onnx_path.c_str(), (int)et);
        return false;
    }
    m->fp16 = et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    m->in_w = in_w;
    m->in_h = in_h;

    // discovery: bind a zeroed temp input, let ORT allocate the output
    const size_t elem = m->fp16 ? 2 : 4;
    const size_t in_bytes = (size_t)in_ch * in_w * in_h * elem;
    ComPtr<ID3D12Resource> tmp = make_buffer(c->dev.Get(), in_bytes, false);
    if (!tmp) {
        c->set_error("discovery buffer allocation failed");
        return false;
    }
    void *tmp_alloc = nullptr;
    if (!c->ort_ck(g_dml_api->CreateGPUAllocationFromD3DResource(tmp.Get(),
                                                                 &tmp_alloc),
                   "CreateGPUAllocationFromD3DResource"))
        return false;
    bool ok = false;
    OrtValue *in_val = nullptr;
    OrtValue **outs = nullptr;
    size_t n_outs = 0;
    do {
        in_val = make_tensor(c, tmp_alloc, in_bytes, 1, in_ch, in_h, in_w,
                             m->fp16);
        if (!in_val)
            break;
        if (!c->ort_ck(g_ort->CreateIoBinding(m->session, &m->binding),
                       "CreateIoBinding"))
            break;
        if (!c->ort_ck(g_ort->BindInput(m->binding, m->in_name.c_str(),
                                        in_val), "BindInput"))
            break;
        if (!c->ort_ck(g_ort->BindOutputToDevice(m->binding,
                                                 m->out_name.c_str(),
                                                 c->mi_dml),
                       "BindOutputToDevice"))
            break;
        // run twice (command-list warmup), then read the output shape
        if (!c->ort_ck(g_ort->RunWithBinding(m->session, NULL, m->binding),
                       "RunWithBinding (discovery)"))
            break;
        if (!c->ort_ck(g_ort->RunWithBinding(m->session, NULL, m->binding),
                       "RunWithBinding (warmup)"))
            break;
        if (!c->ort_ck(g_ort->GetBoundOutputValues(m->binding, alloc, &outs,
                                                   &n_outs),
                       "GetBoundOutputValues") || n_outs != 1)
            break;
        OrtTensorTypeAndShapeInfo *si = nullptr;
        if (!c->ort_ck(g_ort->GetTensorTypeAndShape(outs[0], &si),
                       "GetTensorTypeAndShape"))
            break;
        int64_t dims[4] = {0};
        size_t nd = 0;
        g_ort->GetDimensionsCount(si, &nd);
        if (nd == 4)
            g_ort->GetDimensions(si, dims, 4);
        g_ort->ReleaseTensorTypeAndShapeInfo(si);
        if (nd != 4 || dims[1] != 3 || dims[2] < 2 || dims[3] < 2) {
            c->set_error("%s: unexpected output shape", onnx_path.c_str());
            break;
        }
        m->out_w = (int)dims[3];
        m->out_h = (int)dims[2];
        ok = true;
    } while (0);

    if (outs) {
        for (size_t i = 0; i < n_outs; i++)
            g_ort->ReleaseValue(outs[i]);
        alloc->Free(alloc, outs);
    }
    if (in_val)
        g_ort->ReleaseValue(in_val);
    g_ort->ClearBoundInputs(m->binding);
    g_ort->ClearBoundOutputs(m->binding);
    g_dml_api->FreeGPUAllocation(tmp_alloc);
    // tmp buffer: the queue is idle here only after the runs complete;
    // RunWithBinding with device outputs returns after submission, so
    // wait before the temp buffer dies.
    drain_queue(c, 30000);
    return ok;
}

#ifdef AJI_VULKAN
// The model on the Vulkan native kernels at w x h (unless native=off): a conv
// net the lowering takes on the executor, else an image model (ESRGAN) on the
// whole frame when it fits in memory. *detail gets the line for under the
// model's step either way. False: open it on DirectML.
bool vk_model_open(aji_ctx *c, DmlModel *m, const std::string &onnx, int w, int h, std::string *detail)
{
    if (!c->conf.native)
        return false;
    std::string why;
    if (!c->vk) {
        why = c->vk_why;
    } else {
        std::vector<char> bytes;
        ajinative::OnnxGraph g;
        ajinative::Plan plan;
        if (!ajicore::read_file_bytes(onnx, &bytes)) {
            why = "the model file can't be read";
        } else if (ajinative::parse_onnx(bytes.data(), bytes.size(), &g, &why)) {
            std::unique_ptr<ajivk::ImgNet> ex;
            if (ajinative::lower(g, &plan, &why)) {
                ex = ajivk::ImgNet::lowered(*c->vk, plan, w, h, &why);
            } else {
                const std::string wl = why;
                ex = ajivk::ImgNet::frame(*c->vk, g, w, h, &why);
                if (!ex && why.rfind("not an ESRGAN", 0) == 0)
                    why = wl;  // neither: the lowering's reason
            }
            if (ex) {
                m->fp16 = true;
                m->in_w = w;
                m->in_h = h;
                m->out_w = ex->out_w();
                m->out_h = ex->out_h();
                m->vk = std::move(ex);
                m->vk_onnx = onnx;
                c->vk->save_caches();
                *detail = aji_native_detail(m->vk->describe());
                return true;
            }
        }
    }
    *detail = aji_fallback_detail("DirectML", why);
    return false;
}

// Vulkan work queued without a CPU wait: our queue signals the handoff fence,
// Vulkan waits for it, runs what rec records (on shared buffers) and signals;
// our queue waits for that before its next work.
bool vk_submit(aji_ctx *c, const char *what, const std::function<bool(VkCommandBuffer)> &rec)
{
    using namespace ajivk;
    const uint64_t ready = ++c->vk_val, done = ++c->vk_val;
    if (FAILED(c->queue->Signal(c->vk_fence.Get(), ready))) {
        c->set_error("handoff fence signal failed");
        return false;
    }
    int slot = 0;
    VkCommandBuffer cb = c->vk->frame_begin(&slot);
    if (!cb) {
        c->set_error("%s: an earlier Vulkan submit has not finished after 10 s", what);
        return false;
    }
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    const bool ok = rec(cb);
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    std::string why;
    if (!c->vk->frame_submit(slot, c->vk_sem, ready, done, &why) || !ok) {
        c->set_error("%s: %s", what, ok ? why.c_str() : "the frame size was refused");
        return false;
    }
    if (FAILED(c->queue->Wait(c->vk_fence.Get(), done))) {
        c->set_error("handoff fence wait failed");
        return false;
    }
    return true;
}

// One Vulkan model step: from chain buffer in_buf into the other one (bind_io
// at configure).
bool vk_run_model(aji_ctx *c, const DmlModel &m, int in_buf)
{
    (void)in_buf;
    return vk_submit(c, "Vulkan model step", [&](VkCommandBuffer cb) { return m.vk->record(cb, m.in_w, m.in_h); });
}

// RIFE on Vulkan at the padded size (unless native=off or the device can't
// run it); *detail as vk_model_open's. False: open it on DirectML.
bool vk_rife_open(aji_ctx *c, const std::string &onnx, int w, int h, std::string *detail)
{
    if (!c->conf.native)
        return false;
    std::string why;
    if (!c->vk) {
        why = c->vk_why;
    } else {
        std::vector<char> bytes;
        ajinative::OnnxGraph g;
        if (!ajicore::read_file_bytes(onnx, &bytes)) {
            why = "the model file can't be read";
        } else if (ajinative::parse_onnx(bytes.data(), bytes.size(), &g, &why)) {
            c->rife.vk = ajivk::Rife::create(*c->vk, g, w, h, &why);
            if (c->rife.vk) {
                c->vk->save_caches();
                *detail = aji_native_detail(c->rife.vk->describe());
                return true;
            }
        }
    }
    *detail = aji_fallback_detail("DirectML", why);
    return false;
}

// A temporal model (TemporalFix, TFDAT) on the Vulkan native kernels at w x h (the
// padded size), t frames; *detail as vk_model_open's. False: open it on DirectML.
bool vk_temporal_open(aji_ctx *c, DmlModel *m, const std::string &onnx, int w, int h, int t, std::string *detail)
{
    if (!c->conf.native)
        return false;
    std::string why;
    if (!c->vk) {
        why = c->vk_why;
    } else {
        std::vector<char> bytes;
        ajinative::OnnxGraph g;
        if (!ajicore::read_file_bytes(onnx, &bytes)) {
            why = "the model file can't be read";
        } else if (ajinative::parse_onnx(bytes.data(), bytes.size(), &g, &why)) {
            std::unique_ptr<ajivk::TemporalNet> n = ajivk::TemporalNet::create(*c->vk, g, w, h, &why);
            if (n && n->frames() != t) {
                why = "the graph's window is not the model input's";
                n.reset();
            }
            if (n) {
                m->fp16 = true;
                m->in_w = w;
                m->in_h = h;
                m->out_w = w * n->scale();
                m->out_h = h * n->scale();
                m->vkt = std::move(n);
                c->vk->save_caches();
                *detail = aji_native_detail(m->vkt->describe());
                return true;
            }
        }
    }
    *detail = aji_fallback_detail("DirectML", why);
    return false;
}

// A D3D12 buffer (made with D3D12_HEAP_FLAG_SHARED) imported into Vulkan.
bool vk_import(aji_ctx *c, ID3D12Resource *res, uint64_t bytes, ajivk::Buffer *out)
{
    HANDLE h = NULL;
    std::string why;
    const bool ok = SUCCEEDED(c->dev->CreateSharedHandle(res, NULL, GENERIC_ALL, NULL, &h)) &&
                    c->vk->import_d3d12_buffer(h, bytes, out, &why);
    if (h)
        CloseHandle(h);
    if (!ok)
        c->set_error("sharing a buffer with Vulkan failed: %s", why.empty() ? "CreateSharedHandle failed" : why.c_str());
    return ok;
}
#endif

// Bind a model's IO to the chain buffers (called once buffers exist).
bool model_bind(aji_ctx *c, DmlModel *m, int in_buf)
{
    const size_t elem = m->fp16 ? 2 : 4;
    m->in_val = make_tensor(c, c->buf_alloc[in_buf],
                            (size_t)3 * m->in_w * m->in_h * elem, 1, 3,
                            m->in_h, m->in_w, m->fp16);
    m->out_val = make_tensor(c, c->buf_alloc[in_buf ^ 1],
                             (size_t)3 * m->out_w * m->out_h * elem, 1, 3,
                             m->out_h, m->out_w, m->fp16);
    if (!m->in_val || !m->out_val)
        return false;
    if (!c->ort_ck(g_ort->BindInput(m->binding, m->in_name.c_str(),
                                    m->in_val), "BindInput") ||
        !c->ort_ck(g_ort->BindOutput(m->binding, m->out_name.c_str(),
                                     m->out_val), "BindOutput"))
        return false;
    return true;
}

bool push_resize_step(aji_ctx *c, int *cw, int *ch, int nw, int nh)
{
    Step st;
    st.kind = Step::RESIZE;
    st.out_w = nw;
    st.out_h = nh;
    st.plan = resize_plan_create(c, *cw, *ch, nw, nh);
    if (!st.plan) {
        c->set_error("resize plan %dx%d -> %dx%d allocation failed",
                     *cw, *ch, nw, nh);
        return false;
    }
    c->steps.push_back(std::move(st));
    *cw = nw;
    *ch = nh;
    return true;
}

/* ---------------- RIFE ---------------- */

void rife_teardown(aji_ctx *c)
{
    auto &R = c->rife;
#ifdef AJI_VULKAN
    // the device is idle (chain_teardown)
    R.vk.reset();
    if (c->vk) {
        c->vk->destroy(R.vk_in);
        c->vk->destroy(R.vk_out);
    }
#endif
    model_release(&R.model);
    if (R.in_alloc)
        g_dml_api->FreeGPUAllocation(R.in_alloc);
    if (R.out_alloc)
        g_dml_api->FreeGPUAllocation(R.out_alloc);
    R.in_alloc = R.out_alloc = nullptr;
    R = {};
}

// Configure-time RIFE setup: geometry, session, bindings, the constant
// input channels. Format-dependent staging builds lazily in
// aji_infer_rife. Mirrors aji_trt's setup_rife (and its stats text).
bool setup_rife(aji_ctx *c, const AjiChainConf *chain, int w, int h,
                double fps, bool before_upscale)
{
    auto &R = c->rife;
    R.w = w;
    R.h = h;
    R.pw = (w + 63) / 64 * 64;
    R.ph = (h + 63) / 64 * 64;
    // centered like animejanai_core's AddBorders split, but rounded down
    // to even so 4:2:0 chroma stays aligned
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
    const std::string onnx = c->rife_model_dir + "\\" + model + ".onnx";
    std::string detail;  // under the RIFE step: native kernels, or why not
#ifdef AJI_VULKAN
    const bool on_vk = vk_rife_open(c, onnx, R.pw, R.ph, &detail);
#else
    const bool on_vk = false;
#endif
    if (on_vk) {
        // the native kernels read and write fp16
        R.model.fp16 = true;
        R.model.in_w = R.model.out_w = R.pw;
        R.model.in_h = R.model.out_h = R.ph;
    } else if (!model_open(c, &R.model, onnx, R.pw, R.ph, 11)) {
        return false;
    }
    if (R.model.out_w != R.pw || R.model.out_h != R.ph) {
        c->set_error("%s: output %dx%d does not match padded input %dx%d",
                     onnx.c_str(), R.model.out_w, R.model.out_h, R.pw, R.ph);
        return false;
    }

    const size_t plane = (size_t)R.pw * R.ph;
    const size_t elem = R.model.fp16 ? 2 : 4;
    const D3D12_HEAP_FLAGS hf = on_vk ? D3D12_HEAP_FLAG_SHARED : D3D12_HEAP_FLAG_NONE;
    R.in_tensor = make_buffer(c->dev.Get(), plane * 11 * elem, false, hf);
    R.out_tensor = make_buffer(c->dev.Get(), plane * 3 * elem, false, hf);
    if (!R.in_tensor || !R.out_tensor) {
        c->set_error("rife tensor allocation failed");
        return false;
    }
#ifdef AJI_VULKAN
    if (on_vk) {
        if (!vk_import(c, R.in_tensor.Get(), plane * 11 * elem, &R.vk_in) ||
            !vk_import(c, R.out_tensor.Get(), plane * 3 * elem, &R.vk_out))
            return false;
        R.vk->bind_io(R.vk_in.buf, R.vk_out.buf);
    }
#endif
    if (!on_vk && (!c->ort_ck(g_dml_api->CreateGPUAllocationFromD3DResource(
                       R.in_tensor.Get(), &R.in_alloc), "rife in alloc") ||
        !c->ort_ck(g_dml_api->CreateGPUAllocationFromD3DResource(
                       R.out_tensor.Get(), &R.out_alloc), "rife out alloc")))
        return false;
    if (!on_vk) {
    R.model.in_val = make_tensor(c, R.in_alloc, plane * 11 * elem, 1, 11,
                                 R.ph, R.pw, R.model.fp16);
    R.model.out_val = make_tensor(c, R.out_alloc, plane * 3 * elem, 1, 3,
                                  R.ph, R.pw, R.model.fp16);
    if (!R.model.in_val || !R.model.out_val)
        return false;
    if (!c->ort_ck(g_ort->BindInput(R.model.binding,
                                    R.model.in_name.c_str(),
                                    R.model.in_val), "rife BindInput") ||
        !c->ort_ck(g_ort->BindOutput(R.model.binding,
                                     R.model.out_name.c_str(),
                                     R.model.out_val), "rife BindOutput"))
        return false;
    }

    // scene-detect reduction buffers (unpadded luma)
    const int gx = (w + 31) / 32, gy = (h + 7) / 8;
    R.scd_groups = gx * gy;
    R.scd_part = make_buffer(c->dev.Get(), (uint64_t)R.scd_groups * 4, false);
    R.scd_sum = make_buffer(c->dev.Get(), 4, false);
    R.scd_read = make_readback(c->dev.Get(), 4);
    if (!R.scd_part || !R.scd_sum || !R.scd_read) {
        c->set_error("rife scd buffer allocation failed");
        return false;
    }

    // constant channels 7..10 (mesh + multipliers), one-time fill
    {
        Recorder r{c};
        if (!r.begin())
            return false;
        KernArgs a = {};
        a.di[0] = R.pw;
        a.di[1] = R.ph;
        a.dj[0] = (int)(plane * 7);
        if (!r.dispatch(K_RIFE_CONSTS, false, R.model.fp16, a, NULL, NULL,
                        R.in_tensor.Get(), NULL, NULL,
                        R.model.fp16 ? R.pw / 2 : R.pw, R.ph, 1))
            return false;
        r.uav_barrier();
        if (!r.exec())
            return false;
    }
    // warm the rebound command list once (the discovery runs used the
    // temporary binding), then drain the queue so the consts/warmup work
    // is done before any later segment recycles the command allocators
    if (!on_vk && !c->ort_ck(g_ort->RunWithBinding(R.model.session, NULL,
                                                   R.model.binding), "rife warmup"))
        return false;
    drain_queue(c, 30000);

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

// Input shape of <model_dir>/<name>.onnx (false if unreadable).
bool read_onnx_input(aji_ctx *c, const std::string &name, AjiOnnxInput *in)
{
    const std::string path = c->model_dir + "\\" + name + ".onnx";
    FILE *f = _wfopen(widen(path).c_str(), L"rb");
    if (!f)
        return false;
    std::vector<char> blob;
    if (_fseeki64(f, 0, SEEK_END) == 0) {
        const long long n = _ftelli64(f);
        if (n > 0 && _fseeki64(f, 0, SEEK_SET) == 0) {
            blob.resize((size_t)n);
            if (fread(blob.data(), 1, blob.size(), f) != blob.size())
                blob.clear();
        }
    }
    fclose(f);
    return !blob.empty() && aji_onnx_input(blob.data(), blob.size(), in);
}

void temporal_teardown(aji_ctx *c)
{
    auto &TT = c->temporal;
    if (TT.enabled && getenv("AJI_TEMPORAL_STATS")) {
        fprintf(stderr, "aji temporal stats: %llu ingested, %llu cache encodes",
                (unsigned long long)TT.ingests, (unsigned long long)TT.encodes);
        for (size_t i = 0; i < TT.st.size(); i++)
            fprintf(stderr, "; stage %zu (%d frames): %llu runs", i,
                    TT.st[i].t, (unsigned long long)TT.st[i].runs);
        fprintf(stderr, "\n");
    }
    for (auto &T : TT.st) {
        if (T.in_alloc)
            g_dml_api->FreeGPUAllocation(T.in_alloc);
        if (T.out_alloc)
            g_dml_api->FreeGPUAllocation(T.out_alloc);
#ifdef AJI_VULKAN
        if (c->vk) {  // the device is idle (chain_teardown)
            c->vk->destroy(T.vk_in);
            c->vk->destroy(T.vk_out);
            c->vk->destroy(T.vk_diff);
        }
#endif
    }
    TT = {};
}

// Allocate the rings, cut metrics and model tensors for the configured
// temporal stages and bind each stage's model to them (its input/output are
// not chain buffers). Requires the step models at c->models[steps[step_idx]].
bool setup_temporal(aji_ctx *c)
{
    auto &TT = c->temporal;
    TT.r = 0;
    for (const auto &T : TT.st)
        TT.r += T.r;
    for (auto &T : TT.st) {
        DmlModel &m = c->models[c->steps[T.step_idx].model_idx];
        const size_t elem = T.fp16 ? 2 : 4;
        // Stage 0 keeps the last 2R+5 frames ingested (R: the total radius;
        // callers ingest up to R+4 ahead of the next output, see aji.h).
        // Later stages are filled in order, on demand, and only ever need
        // their own window held.
        T.nslots = &T == &TT.st[0] ? 2 * TT.r + 5 : T.t + 4;
        const size_t in_bytes = (size_t)3 * T.t * T.pw * T.ph * elem;
        const size_t out_bytes = (size_t)3 * T.pow * T.poh * elem;
        T.part_groups = ((T.w + 31) / 32) * ((T.h + 7) / 8);
        T.ring = make_buffer(c->dev.Get(),
                             (uint64_t)T.nslots * 3 * T.w * T.h * elem, false);
#ifdef AJI_VULKAN
        const bool on_vk = m.vkt != nullptr;
#else
        const bool on_vk = false;
#endif
        const D3D12_HEAP_FLAGS hf = on_vk ? D3D12_HEAP_FLAG_SHARED : D3D12_HEAP_FLAG_NONE;
        T.diff = make_buffer(c->dev.Get(), (uint64_t)T.nslots * 4, false, hf);
        T.part = make_buffer(c->dev.Get(), (uint64_t)T.part_groups * 4, false);
        T.in_tensor = make_buffer(c->dev.Get(), in_bytes, false, hf);
        T.out_tensor = make_buffer(c->dev.Get(), out_bytes, false, hf);
        if (!T.ring || !T.diff || !T.part || !T.in_tensor || !T.out_tensor) {
            c->set_error("temporal buffer allocation failed");
            return false;
        }
#ifdef AJI_VULKAN
        if (on_vk) {
            if (!vk_import(c, T.in_tensor.Get(), in_bytes, &T.vk_in) || !vk_import(c, T.out_tensor.Get(), out_bytes, &T.vk_out))
                return false;
            m.vkt->bind_io(T.vk_in.buf, T.vk_out.buf);
            // AJI_NATIVE_FRAME_CACHE=off: every window encodes all its frames (for comparisons)
            static const bool fcache = !getenv("AJI_NATIVE_FRAME_CACHE") || strcmp(getenv("AJI_NATIVE_FRAME_CACHE"), "off") != 0;
            if (fcache && m.vkt->cache_entries() >= T.t) {
                if (!vk_import(c, T.diff.Get(), (uint64_t)T.nslots * 4, &T.vk_diff))
                    return false;
                m.vkt->bind_diff(T.vk_diff.buf);
                T.vk_cache = true;
                T.gen.assign(T.nslots, 0);
                T.cgen.assign(m.vkt->cache_entries(), 0);
            }
        }
#endif
        if (!on_vk) {
        if (!c->ort_ck(g_dml_api->CreateGPUAllocationFromD3DResource(
                           T.in_tensor.Get(), &T.in_alloc),
                       "temporal in alloc") ||
            !c->ort_ck(g_dml_api->CreateGPUAllocationFromD3DResource(
                           T.out_tensor.Get(), &T.out_alloc),
                       "temporal out alloc"))
            return false;
        m.in_val = make_tensor(c, T.in_alloc, in_bytes, 1, 3 * T.t, T.ph,
                               T.pw, T.fp16);
        m.out_val = make_tensor(c, T.out_alloc, out_bytes, 1, 3, T.poh,
                                T.pow, T.fp16);
        if (!m.in_val || !m.out_val)
            return false;
        if (!c->ort_ck(g_ort->BindInput(m.binding, m.in_name.c_str(),
                                        m.in_val),
                       "temporal BindInput") ||
            !c->ort_ck(g_ort->BindOutput(m.binding, m.out_name.c_str(),
                                         m.out_val), "temporal BindOutput"))
            return false;
        // warm the rebound command list (discovery used a temporary binding)
        if (!c->ort_ck(g_ort->RunWithBinding(m.session, NULL, m.binding),
                       "temporal warmup"))
            return false;
        }
        // zero the cut metrics, then drain so later segments can recycle the
        // command allocators
        {
            Recorder r{c};
            if (!r.begin() || !record_fill(c, r, T.diff.Get(), 0,
                                           (uint32_t)T.nslots, 0) ||
                !r.exec())
                return false;
        }
        drain_queue(c, 30000);
        T.seq.assign(T.nslots, -1);
        T.format.assign(T.nslots, AJI_FMT_NV12);
        T.matrix.assign(T.nslots, AJI_MATRIX_BT709);
        T.range.assign(T.nslots, AJI_RANGE_LIMITED);
    }
    TT.enabled = true;
    return true;
}

} // namespace

/* ---------------- C ABI ---------------- */

extern "C" AJI_EXPORT aji_ctx *aji_create(const aji_create_params *params)
{
    if (!params || params->api_version != AJI_API_VERSION)
        return nullptr;

    auto c = std::make_unique<aji_ctx>();
    c->log_fn = params->log;
    c->log_opaque = params->log_opaque;

    std::string err;
    if (!load_ort(&err)) {
        c->set_error("%s", err.c_str());
        return nullptr;
    }
    if (!params->conf_path) {
        c->set_error("the DirectML backend has no direct (engine_path) mode");
        return nullptr;
    }
    if (!params->d3d11_device) {
        c->set_error("the DirectML backend needs the player's D3D11 device "
                     "(hwdec=d3d11va; CUDA frames go to the TensorRT "
                     "backend)");
        return nullptr;
    }

    c->conf_path = params->conf_path;
    c->model_dir = params->model_dir ? params->model_dir : "";
    c->rife_model_dir = params->rife_model_dir ? params->rife_model_dir : "";
    c->slot = params->slot ? params->slot : 1;
    if (!aji_conf_load(c->conf_path.c_str(), &c->conf, &err))
        c->verbose("conf load: %s", err.c_str());

    // D3D11 side
    c->dev11 = (ID3D11Device *)params->d3d11_device;
    c->dev11->GetImmediateContext(&c->ctx11);
    if (FAILED(c->ctx11.As(&c->ctx11_4))) {
        c->set_error("ID3D11DeviceContext4 unavailable (needs Windows 10 "
                     "1703+)");
        return nullptr;
    }

    if (getenv("AJI_DML_DEBUG")) {
        ComPtr<ID3D12Debug> dbg;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) {
            dbg->EnableDebugLayer();
            c->verbose("D3D12 debug layer enabled");
        } else {
            c->verbose("D3D12 debug layer unavailable (Graphics Tools "
                       "not installed?)");
        }
        ComPtr<ID3D12DeviceRemovedExtendedDataSettings> dred;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dred)))) {
            dred->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            dred->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            c->verbose("DRED breadcrumbs + page-fault tracking enabled");
        }
    }

    // D3D12 device on the same adapter
    ComPtr<IDXGIDevice> dxgi_dev;
    ComPtr<IDXGIAdapter> adapter;
    if (FAILED(c->dev11.As(&dxgi_dev)) ||
        FAILED(dxgi_dev->GetAdapter(&adapter))) {
        c->set_error("could not get the D3D11 device's adapter");
        return nullptr;
    }
    DXGI_ADAPTER_DESC ad = {};
    adapter->GetDesc(&ad);
    if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0,
                                 IID_PPV_ARGS(&c->dev)))) {
        c->set_error("D3D12CreateDevice failed on %ls (DirectML needs a "
                     "DX12 GPU)", ad.Description);
        return nullptr;
    }
    c->verbose("DirectML on %ls", ad.Description);
    char name[256];
    if (WideCharToMultiByte(CP_UTF8, 0, ad.Description, -1, name, sizeof(name),
                            nullptr, nullptr) > 0)
        c->gpu_name = name;

    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    qd.Flags = D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT;
    if (FAILED(c->dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&c->queue)))) {
        c->set_error("D3D12 queue creation failed");
        return nullptr;
    }
    if (FAILED(c->dev->CreateFence(0, D3D12_FENCE_FLAG_SHARED,
                                   IID_PPV_ARGS(&c->fence)))) {
        c->set_error("D3D12 fence creation failed");
        return nullptr;
    }
    if (FAILED(c->dev->CreateFence(0, D3D12_FENCE_FLAG_NONE,
                                   IID_PPV_ARGS(&c->done_fence)))) {
        c->set_error("D3D12 done-fence creation failed");
        return nullptr;
    }
    c->fence_event = CreateEventA(NULL, FALSE, FALSE, NULL);

    // share the fence into D3D11 for the input-ready handoff
    HANDLE fh = NULL;
    ComPtr<ID3D11Device5> dev11_5;
    if (FAILED(c->dev->CreateSharedHandle(c->fence.Get(), NULL, GENERIC_ALL,
                                          NULL, &fh)) ||
        FAILED(c->dev11.As(&dev11_5)) ||
        FAILED(dev11_5->OpenSharedFence(fh, IID_PPV_ARGS(&c->fence11)))) {
        if (fh)
            CloseHandle(fh);
        c->set_error("shared fence D3D11<->D3D12 setup failed");
        return nullptr;
    }
    CloseHandle(fh);
    // aji_infer_d3d11's output hand-off, the other direction
    fh = NULL;
    // (optional: without it there are no D3D11 images; aji_d3d11_caps says so)
    if (FAILED(c->dev->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&c->out_fence))) ||
        FAILED(c->dev->CreateSharedHandle(c->out_fence.Get(), NULL, GENERIC_ALL, NULL, &fh)) ||
        FAILED(dev11_5->OpenSharedFence(fh, IID_PPV_ARGS(&c->out_fence11)))) {
        c->out_fence.Reset();
        c->out_fence11.Reset();
        c->verbose("shared output fence D3D12->D3D11 setup failed: no D3D11 images");
    }
    if (fh)
        CloseHandle(fh);

#ifdef AJI_VULKAN
    // Vulkan on the adapter the player renders on, and the handoff fence. Any
    // failure leaves vk null: every model then runs on DirectML, and the log
    // says why.
    {
        std::string why;
        c->vk = ajivk::Device::create(-1, reinterpret_cast<const uint8_t *>(&ad.AdapterLuid), &why);
        HANDLE vh = NULL;
        if (c->vk && !c->vk->interop()) {
            why = "the Vulkan driver can't share memory with D3D12";
            c->vk.reset();
        }
        if (c->vk && (FAILED(c->dev->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&c->vk_fence))) ||
                      FAILED(c->dev->CreateSharedHandle(c->vk_fence.Get(), NULL, GENERIC_ALL, NULL, &vh)) ||
                      !c->vk->import_d3d12_fence(vh, &c->vk_sem, &why))) {
            if (why.empty())
                why = "the D3D12 handoff fence could not be shared";
            c->vk.reset();
        }
        if (vh)
            CloseHandle(vh);
        // a driver can list the extensions and still refuse D3D12 buffers: try one
        // now, so configure never fails on it later
        if (c->vk) {
            ComPtr<ID3D12Resource> probe = make_buffer(c->dev.Get(), 65536, false, D3D12_HEAP_FLAG_SHARED);
            HANDLE ph = NULL;
            ajivk::Buffer pb;
            const bool ok = probe && SUCCEEDED(c->dev->CreateSharedHandle(probe.Get(), NULL, GENERIC_ALL, NULL, &ph)) &&
                            c->vk->import_d3d12_buffer(ph, 65536, &pb, &why);
            if (ph)
                CloseHandle(ph);
            c->vk->destroy(pb);
            if (!ok) {
                if (why.empty())
                    why = "a shared D3D12 buffer could not be made";
                ajivk::vkDestroySemaphore(c->vk->device(), c->vk_sem, nullptr);
                c->vk_sem = VK_NULL_HANDLE;
                c->vk.reset();
            }
        }
        if (c->vk) {
            c->vk->set_cache_dir(c->model_dir);
            c->verbose("Vulkan on %s (%s kernels)", c->vk->info().name.c_str(),
                       ajivk::family_name(c->vk->family()));
        } else {
            c->vk_why = why;
            c->verbose("Vulkan unavailable (%s); models run on DirectML", why.c_str());
        }
    }
#endif

    if (FAILED(g_dml_create_device(c->dev.Get(), DML_CREATE_DEVICE_FLAG_NONE,
                                   IID_PPV_ARGS(&c->dml_dev)))) {
        c->set_error("DMLCreateDevice failed");
        return nullptr;
    }
    if (!make_rootsig(c.get()))
        return nullptr;

    if (!c->ort_ck(g_ort->CreateEnv(getenv("AJI_ORT_VERBOSE")
                                        ? ORT_LOGGING_LEVEL_VERBOSE
                                        : ORT_LOGGING_LEVEL_WARNING,
                                    "aji_dml", &c->env), "CreateEnv"))
        return nullptr;
    if (!c->ort_ck(g_ort->CreateMemoryInfo("DML", OrtDeviceAllocator, 0,
                                           OrtMemTypeDefault, &c->mi_dml),
                   "CreateMemoryInfo"))
        return nullptr;

    return c.release();
}

extern "C" AJI_EXPORT int aji_set_slot(aji_ctx *c, int slot)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->set_slot(slot);
#endif
    if (!c)
        return AJI_ERR;
    c->slot = slot;
    return AJI_OK;
}

static int configure_even(aji_ctx *c, int w, int h, double fps, int *out_w, int *out_h);

// aji_configure: even sizes only, as always (YUV callers rely on the refusal).
extern "C" AJI_EXPORT int aji_configure(aji_ctx *c, int w, int h, double fps,
                                        int *out_w, int *out_h)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->configure(w, h, fps, out_w, out_h);
#endif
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

// aji_configure_any: odd sizes too, for packed RGB frames (the CUDA backends'
// rules): configure the even size one larger, pad the frame's last
// column/row in and crop the output back.
extern "C" AJI_EXPORT int aji_configure_any(aji_ctx *c, int w, int h, double fps,
                                            int *out_w, int *out_h)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->configure(w, h, fps, out_w, out_h);
#endif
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
    if (pw != w || ph != h) {
        bool resizes = c->has_pre_resize;
        for (const Step &st : c->steps)
            resizes = resizes || st.kind == Step::RESIZE;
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

    // re-read the conf each configure so edits apply without restart
    std::string err;
    aji_conf_load(c->conf_path.c_str(), &c->conf, &err);

    chain_teardown(c);
    c->log_info.clear();
    c->log_steps.clear();
    c->active = false;
    c->in_w = w;
    c->in_h = h;
    c->out_w = w;
    c->out_h = h;

    auto sit = c->conf.slots.find(c->slot);
    std::string profile = sit != c->conf.slots.end()
                              ? sit->second.profile_name : "(missing slot)";
    if (c->slot == 0)
        profile = "Off";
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

    int cw = w, ch = h;

    // Temporal models: frame counts per model step (conf override, else the
    // onnx input shape). Each one becomes a temporal stage.
    std::vector<int> model_frames(chain->models.size(), 1);
    int n_temporal = 0, total_r = 0;
    for (size_t mi = 0; mi < chain->models.size(); mi++) {
        const auto &m = chain->models[mi];
        if (m.name.empty())
            continue;
        AjiOnnxInput oin;
        const bool have = read_onnx_input(c, m.name, &oin);
        int t = have ? aji_onnx_temporal_frames(oin) : 1;
        if (m.frames > 0)
            t = m.frames;
        model_frames[mi] = t;
        if (t <= 1)
            continue;
        if (t % 2 == 0 || t > AJI_TEMPORAL_MAX) {
            c->set_error("%s: temporal models need an odd frame count up to "
                         "%d (got %d)", m.name.c_str(), AJI_TEMPORAL_MAX, t);
            finalize_log(c);
            return AJI_ERR_CONF;
        }
        if (have && oin.dims.size() == 5) {
            c->set_error("%s: the DirectML backend needs a 4-D [1, T*3, H, W] "
                         "temporal model input (export with wrap_5d_to_4d)",
                         m.name.c_str());
            finalize_log(c);
            return AJI_ERR_CONF;
        }
        n_temporal++;
        total_r += (t - 1) / 2;
    }
    // the gather shader packs ring slot indices in 5 bits; stage 0's ring
    // holds 2R+5 frames
    if (2 * total_r + 5 > 32) {
        c->set_error("chain %d: the temporal models' combined window (%d "
                     "frames) is too large for the DirectML backend (at most "
                     "27)", chain->index, 2 * total_r + 1);
        finalize_log(c);
        return AJI_ERR_CONF;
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
            c->pre_resize_plan = resize_plan_create(c, w, h, ww, wh);
            if (!c->pre_resize_plan) {
                c->set_error("pre-rife resize plan %dx%d -> %dx%d allocation "
                             "failed", w, h, ww, wh);
                return AJI_ERR;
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
    bool any_model = false;

    for (size_t mi = 0; mi < chain->models.size(); mi++) {
        const auto &m = chain->models[mi];
        // model[0]'s explicit "resize before upscale" is hoisted ahead of RIFE
        // (rife-first) and applied by the filter via aji_resize; suppress it
        // here so it isn't re-applied as an upscale step.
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
                    return AJI_ERR;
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
                return AJI_ERR;
            snprintf(buf, sizeof(buf),
                     "Applied Resize Height Before Upscale: %gpx;    "
                     "New Video Resolution: %dx%d",
                     m.resize_height_before_upscale, cw, ch);
            c->log_steps.push_back(buf);
        }
        // No automatic >1080p downscale on DirectML: the EP runs dynamic-shape
        // ONNX directly, so there's no max build shape to clamp to. Large
        // sources run natively (VRAM permitting); use an explicit resize in the
        // profile for a perf cap.

        if (m.name.empty())
            continue;

        // Temporal models open at the input padded to mod 32: the exported
        // graphs only accept their alignment (TFDAT: 8-32 by scale), and the
        // output is cropped back.
        const int t = model_frames[mi];
        const int bw = t > 1 ? (cw + 31) / 32 * 32 : cw;
        const int bh = t > 1 ? (ch + 31) / 32 * 32 : ch;
        DmlModel dm;
        const std::string onnx = c->model_dir + "\\" + m.name + ".onnx";
        std::string detail;  // under the model's step: native kernels, or why not
#ifdef AJI_VULKAN
        const bool on_vk = t == 1 ? vk_model_open(c, &dm, onnx, cw, ch, &detail)
                                  : vk_temporal_open(c, &dm, onnx, bw, bh, t, &detail);
#else
        const bool on_vk = false;
#endif
        if (!on_vk && !model_open(c, &dm, onnx, bw, bh, 3 * t)) {
            model_release(&dm);
            finalize_log(c);
            return AJI_ERR_ENGINE;
        }
        Step st;
        st.model_idx = (int)c->models.size();
        if (t > 1) {
            c->temporal.st.emplace_back();
            auto &T = c->temporal.st.back();
            const int sx = dm.out_w / bw, sy = dm.out_h / bh;
            if (sx < 1 || sy < 1 || dm.out_w != sx * bw ||
                dm.out_h != sy * bh) {
                c->set_error("%s: output %dx%d is not an integer scale of the "
                             "input %dx%d", m.name.c_str(), dm.out_w,
                             dm.out_h, bw, bh);
                model_release(&dm);
                finalize_log(c);
                return AJI_ERR_ENGINE;
            }
            T.t = t;
            T.r = (t - 1) / 2;
            T.w = cw; T.h = ch;
            T.pw = bw; T.ph = bh;
            T.pow = dm.out_w; T.poh = dm.out_h;
            T.ow = cw * sx; T.oh = ch * sy;
            T.fp16 = dm.fp16;
            T.threshold = (float)m.temporal_scene_threshold;
            T.step_idx = c->steps.size();
            st.kind = Step::TEMPORAL;
            cw = T.ow;
            ch = T.oh;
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
            st.kind = Step::MODEL;
            cw = dm.out_w;
            ch = dm.out_h;
            snprintf(buf, sizeof(buf),
                     "Applied Model: %s;    New Video Resolution: %dx%d",
                     m.name.c_str(), cw, ch);
        }
#ifdef AJI_VULKAN
        dm.log_step = c->log_steps.size();
#endif
        c->models.push_back(std::move(dm));
        st.out_w = cw;
        st.out_h = ch;
        c->steps.push_back(std::move(st));
        any_model = true;
        c->log_steps.push_back(AjiLogStep(buf, detail));
    }

#ifdef AJI_VULKAN
    // The Vulkan executor computes in fp16. A chain whose other models run in
    // fp32 on DirectML can't mix element types in its chain buffers, so its
    // Vulkan models run on DirectML too (as plain aji_dml runs that chain).
    {
        bool any32 = false;
        for (const DmlModel &m : c->models)
            any32 = any32 || (!m.vk && !m.vkt && !m.fp16);
        for (DmlModel &m : c->models) {
            if (!any32 || !m.vk)
                continue;
            const std::string onnx = m.vk_onnx;
            const int mw = m.in_w, mh = m.in_h;
            const size_t step = m.log_step;
            model_release(&m);
            m = DmlModel{};
            m.log_step = step;
            c->log_steps[step].detail = aji_fallback_detail(
                "DirectML", "another model in the chain runs in fp32 on DirectML");
            if (!model_open(c, &m, onnx, mw, mh, 3)) {
                finalize_log(c);
                return AJI_ERR_ENGINE;
            }
        }
    }
#endif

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
        return 0;
    }

    // assign chain-buffer ping-pong + element types, then allocate
    size_t max_bytes = 0;
    {
        int cur = 0;
        bool elem16 = c->models.empty() ? true : c->models[0].fp16;
        c->first_elem16 = elem16;
        int sw = w, sh = h;
        size_t in_elem = c->models.empty() ? 2 : (c->models[0].fp16 ? 2 : 4);
        max_bytes = (size_t)3 * sw * sh * in_elem;
        for (size_t i = 0; i < c->steps.size(); i++) {
            Step &st = c->steps[i];
            st.in_buf = cur;
            st.elem16_in = elem16;
            if (st.kind != Step::RESIZE) {
                DmlModel &m = c->models[st.model_idx];
                if (m.fp16 != elem16) {
                    c->set_error("mixed fp16/fp32 models in one chain are "
                                 "not supported by the DirectML backend");
                    return AJI_ERR_CONF;
                }
                st.elem16_out = m.fp16;
            } else {
                // a resize feeding a model adopts that model's IO type
                bool next16 = elem16;
                for (size_t j = i + 1; j < c->steps.size(); j++) {
                    if (c->steps[j].kind != Step::RESIZE) {
                        next16 = c->models[c->steps[j].model_idx].fp16;
                        break;
                    }
                }
                st.elem16_out = next16;
            }
            elem16 = st.elem16_out;
            cur ^= 1;
            sw = st.out_w;
            sh = st.out_h;
            max_bytes = (size_t)3 * sw * sh * (elem16 ? 2 : 4) > max_bytes
                            ? (size_t)3 * sw * sh * (elem16 ? 2 : 4)
                            : max_bytes;
        }
        c->last_elem16 = elem16;
        if (!c->models.empty() && c->first_elem16 != c->models[0].fp16) {
            c->set_error("internal: pre-kernel element type mismatch");
            return AJI_ERR;
        }
    }

#ifdef AJI_VULKAN
    // a Vulkan model reads and writes the chain buffers: share them
    bool any_vk = false;
    for (const DmlModel &m : c->models)
        any_vk = any_vk || m.vk != nullptr;
#else
    const bool any_vk = false;
#endif
    for (int i = 0; i < 2; i++) {
        c->buf[i] = make_buffer(c->dev.Get(), max_bytes, false,
                                any_vk ? D3D12_HEAP_FLAG_SHARED : D3D12_HEAP_FLAG_NONE);
        if (!c->buf[i]) {
            c->set_error("chain buffer allocation (%zu bytes) failed",
                         max_bytes);
            return AJI_ERR;
        }
#ifdef AJI_VULKAN
        if (any_vk) {
            HANDLE h = NULL;
            std::string why;
            const bool ok = SUCCEEDED(c->dev->CreateSharedHandle(c->buf[i].Get(), NULL, GENERIC_ALL, NULL, &h)) &&
                            c->vk->import_d3d12_buffer(h, max_bytes, &c->vk_buf[i], &why);
            if (h)
                CloseHandle(h);
            if (!ok) {
                c->set_error("sharing the chain buffers with Vulkan failed: %s",
                             why.empty() ? "CreateSharedHandle failed" : why.c_str());
                return AJI_ERR;
            }
        }
#endif
        if (!c->ort_ck(g_dml_api->CreateGPUAllocationFromD3DResource(
                           c->buf[i].Get(), &c->buf_alloc[i]),
                       "CreateGPUAllocationFromD3DResource"))
            return AJI_ERR;
    }
    c->buf_bytes = max_bytes;

    for (Step &st : c->steps) {
        if (st.kind != Step::MODEL)
            continue;
#ifdef AJI_VULKAN
        if (c->models[st.model_idx].vk) {
            // reads and writes the shared chain buffers directly
            c->models[st.model_idx].vk->bind_io(c->vk_buf[st.in_buf].buf, c->vk_buf[st.in_buf ^ 1].buf);
            continue;
        }
#endif
        if (!model_bind(c, &c->models[st.model_idx], st.in_buf))
            return AJI_ERR_ENGINE;
    }
    if (!c->temporal.st.empty() && !setup_temporal(c))
        return AJI_ERR_ENGINE;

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

// Frame format checks shared by aji_infer and the temporal calls. RGB10 (a
// hwuploaded 4:4:4 source) round-trips as full-res RGB; 4:2:0 stays 4:2:0.
static int check_in_frame(aji_ctx *c, const aji_frame *in)
{
    // packed 8-bit RGB: aji_infer only (the temporal calls take YUV/RGB10)
    if (in->format != AJI_FMT_NV12 && in->format != AJI_FMT_P010 &&
        in->format != AJI_FMT_RGB10A2) {
        c->set_error("unsupported input format %d", in->format);
        return AJI_ERR_FORMAT;
    }
    if (in->width != c->in_w || in->height != c->in_h) {
        c->set_error("input dims %dx%d do not match configured %dx%d",
                     in->width, in->height, c->in_w, c->in_h);
        return AJI_ERR_SHAPE;
    }
    return AJI_OK;
}

static int check_out_frame(aji_ctx *c, const aji_frame *out, int in_format)
{
    // allow NV12 <-> P010 conversion on the GPU (e.g. 8-bit D3D11VA decode into
    // 10-bit P010 AMF encode without a CPU readback or swscale pass)
    const bool yuv_pair =
        (in_format == AJI_FMT_NV12 || in_format == AJI_FMT_P010) &&
        (out->format == AJI_FMT_NV12 || out->format == AJI_FMT_P010);
    if (out->format != in_format && !yuv_pair) {
        c->set_error("output format must match input");
        return AJI_ERR_FORMAT;
    }
    if (out->width != c->out_w || out->height != c->out_h) {
        c->set_error("output dims %dx%d do not match configured %dx%d",
                     out->width, out->height, c->out_w, c->out_h);
        return AJI_ERR_SHAPE;
    }
    return AJI_OK;
}

// aji_infer's checks for packed 8-bit RGB frames: both sides packed (the byte
// orders may differ), sizes against the caller's (odd sizes are padded inside).
static int check_packed_frames(aji_ctx *c, const aji_frame *in, const aji_frame *out)
{
    if (aji_format_is_packed_rgb(in->format) != aji_format_is_packed_rgb(out->format)) {
        c->set_error("packed RGB frames (bgra8/rgba8) need packed RGB on both "
                     "sides (input %d, output %d)", in->format, out->format);
        return AJI_ERR_FORMAT;
    }
    if (in->width != c->user_in_w || in->height != c->user_in_h ||
        out->width != c->user_out_w || out->height != c->user_out_h) {
        c->set_error("frame dims %dx%d->%dx%d do not match configured %dx%d->%dx%d",
                     in->width, in->height, out->width, out->height, c->user_in_w,
                     c->user_in_h, c->user_out_w, c->user_out_h);
        return AJI_ERR_SHAPE;
    }
    return AJI_OK;
}

// Source frame -> RGB tensor in buf[0]: plane staging + pre/post plans
// (built lazily per format/dims), the D3D11 -> D3D12 input handoff, the
// texture copies and the pre kernels. Submits.
static int run_pre(aji_ctx *c, const aji_frame *in)
{
    // RGB10 round-trips as a single 4-byte packed plane (no chroma, no
    // matrix); NV12 luma is 1 byte, P010 2.
    const bool packed = aji_format_is_packed_rgb(in->format);
    const bool in_rgb = in->format == AJI_FMT_RGB10A2 || packed;  // one 4-byte plane
    const int bpp = in_rgb ? 4 : (in->format == AJI_FMT_P010 ? 2 : 1);
    const aji_csp csp = packed ? aji_csp{}
                               : aji_resample::make_csp(in->format, in->matrix, in->range);

    // (re)build input staging + pre plan on format/dim changes
    const int iskey[3] = {in->format, in->width, in->height};
    if (memcmp(iskey, c->in_stage_key, sizeof(iskey)) != 0) {
        if (c->in_stage_key[0])  // frames still queued may use the old buffers
            drain_queue(c, 10000);
        c->in_pitch = align256((uint32_t)(in->width * bpp));
        c->in_y = make_buffer(c->dev.Get(),
                              (uint64_t)c->in_pitch * in->height, false);
        // RGB input is a single packed plane; no chroma plane buffer.
        c->in_uv = in_rgb ? nullptr
                          : make_buffer(c->dev.Get(),
                                        (uint64_t)c->in_pitch * (in->height / 2),
                                        false);
        if (!c->in_y || (!in_rgb && !c->in_uv)) {
            c->set_error("input plane staging allocation failed");
            return AJI_ERR;
        }
        memcpy(c->in_stage_key, iskey, sizeof(iskey));
    }
    const int pkey[4] = {in->format, in->width, in->height, in->siting};
    if (!c->pre_plan || memcmp(pkey, c->pre_key, sizeof(pkey)) != 0) {
        c->pre_plan = pre_plan_create(c, in->format, in->width, in->height,
                                      in->siting, AJI_FILTER_SPLINE36);
        if (!c->pre_plan) {
            c->set_error("pre plan allocation failed");
            return AJI_ERR;
        }
        memcpy(c->pre_key, pkey, sizeof(pkey));
    }

    ID3D12Resource *in_tex = open_shared(c, in->plane[0]);
    if (!in_tex)
        return AJI_ERR;
    if (!tex_covers(c, in_tex, in->width, in->height, "input frame"))
        return AJI_ERR_SHAPE;
    if (packed && in_tex->GetDesc().Format != plane_fmt(in->format, 0)) {
        c->set_error("input texture format %d does not match frame format %d",
                     (int)in_tex->GetDesc().Format, in->format);
        return AJI_ERR_FORMAT;
    }
    const UINT in_sub = (UINT)(intptr_t)in->plane[1];

    // input-ready handoff: D3D11's queued work (the caller's copy into
    // the input texture) must land before our queue reads it
    c->fence_val++;
    c->ctx11_4->Signal(c->fence11.Get(), c->fence_val);
    c->ctx11->Flush();
    c->queue->Wait(c->fence.Get(), c->fence_val);

    Recorder r{c};
    if (!r.begin())
        return AJI_ERR;
    if (in_rgb) {
        // Single packed R10G10B10A2 plane (one subresource) -> one buffer.
        D3D12_RESOURCE_BARRIER b = {};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = in_tex;
        b.Transition.Subresource = in_sub;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        c->cl->ResourceBarrier(1, &b);
        copy_plane(c, true, in_tex, in_sub, 0, in->format, in->width,
                   in->height, c->in_y.Get(), c->in_pitch);
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
        c->cl->ResourceBarrier(1, &b);
        D3D12_RESOURCE_BARRIER ub = {};
        ub.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        ub.Transition.pResource = c->in_y.Get();
        ub.Transition.Subresource = 0;
        ub.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        ub.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        c->cl->ResourceBarrier(1, &ub);
        if (packed ? !record_pre_packed8(c, r, in->format, in->width, in->height, c->in_w,
                                         c->in_h, c->in_y.Get(), c->in_pitch,
                                         c->buf[0].Get(), 0, c->first_elem16)
                   : !record_pre_rgb10(c, r, c->pre_plan.get(), c->in_y.Get(),
                                       c->in_pitch, c->buf[0].Get(), 0,
                                       c->first_elem16))
            return AJI_ERR;
    } else {
        transition_planes(c, in_tex, in_sub, D3D12_RESOURCE_STATE_COMMON,
                          D3D12_RESOURCE_STATE_COPY_SOURCE);
        copy_plane(c, true, in_tex, in_sub, 0, in->format, in->width,
                   in->height, c->in_y.Get(), c->in_pitch);
        copy_plane(c, true, in_tex, in_sub, 1, in->format, in->width,
                   in->height, c->in_uv.Get(), c->in_pitch);
        transition_planes(c, in_tex, in_sub, D3D12_RESOURCE_STATE_COPY_SOURCE,
                          D3D12_RESOURCE_STATE_COMMON);
        {
            D3D12_RESOURCE_BARRIER bs[2] = {};
            for (int i = 0; i < 2; i++) {
                bs[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                bs[i].Transition.Subresource = 0;
                bs[i].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
                bs[i].Transition.StateAfter =
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            }
            bs[0].Transition.pResource = c->in_y.Get();
            bs[1].Transition.pResource = c->in_uv.Get();
            c->cl->ResourceBarrier(2, bs);
        }
        if (!record_pre(c, r, c->pre_plan.get(), csp, c->in_y.Get(),
                        c->in_uv.Get(), c->in_pitch, c->buf[0].Get(), 0,
                        c->first_elem16))
            return AJI_ERR;
    }
    if (!r.exec())
        return AJI_ERR;
    return AJI_OK;
}

// Run steps [first, last) over the ping-pong buffers; *cur tracks the
// buffer holding the current tensor.
static int run_steps(aji_ctx *c, size_t first, size_t last, int *cur)
{
    Recorder r{c};
    for (size_t i = first; i < last; i++) {
        Step &st = c->steps[i];
        if (st.kind == Step::MODEL) {
            DmlModel &m = c->models[st.model_idx];
#ifdef AJI_VULKAN
            if (m.vk) {
                if (!vk_run_model(c, m, *cur))
                    return AJI_ERR_ENGINE;
                *cur ^= 1;
                continue;
            }
#endif
            if (!c->ort_ck(g_ort->RunWithBinding(m.session, NULL, m.binding),
                           "RunWithBinding"))
                return AJI_ERR_ENGINE;
        } else {
            if (!r.begin() ||
                !record_resize(c, r, st.plan.get(), c->buf[*cur].Get(),
                               c->buf[*cur ^ 1].Get(), st.elem16_in,
                               st.elem16_out) ||
                !r.exec())
                return AJI_ERR;
        }
        *cur ^= 1;
    }
    return AJI_OK;
}

// RGB tensor in buf[cur] -> the output texture, in the source's colorimetry
// (format/matrix/range). Submits.
static int run_post(aji_ctx *c, int format, int matrix, int range, int cur,
                    const aji_frame *out)
{
    const bool packed = aji_format_is_packed_rgb(format);
    const bool in_rgb = format == AJI_FMT_RGB10A2 || packed;
    const int out_bpp = in_rgb ? 4 : (format == AJI_FMT_P010 ? 2 : 1);
    const int out_fw = packed ? c->user_out_w : c->out_w;
    const int out_fh = packed ? c->user_out_h : c->out_h;
    const int oskey[3] = {format, out_fw, out_fh};
    if (memcmp(oskey, c->out_stage_key, sizeof(oskey)) != 0) {
        if (c->out_stage_key[0])
            drain_queue(c, 10000);
        c->out_pitch = align256((uint32_t)(out_fw * out_bpp));
        c->out_y = make_buffer(c->dev.Get(),
                               (uint64_t)c->out_pitch * out_fh, false);
        c->out_uv = in_rgb ? nullptr
                           : make_buffer(c->dev.Get(),
                                         (uint64_t)c->out_pitch * (c->out_h / 2),
                                         false);
        if (!c->out_y || (!in_rgb && !c->out_uv)) {
            c->set_error("output plane staging allocation failed");
            return AJI_ERR;
        }
        memcpy(c->out_stage_key, oskey, sizeof(oskey));
    }
    // the reference pipeline's final 4:2:0 subsample is always LEFT-sited
    const int qkey[4] = {format, c->out_w, c->out_h, AJI_SITING_LEFT};
    if (!c->post_plan || memcmp(qkey, c->post_key, sizeof(qkey)) != 0) {
        c->post_plan = post_plan_create(c, format, c->out_w, c->out_h,
                                        AJI_SITING_LEFT, AJI_FILTER_SPLINE36);
        if (!c->post_plan) {
            c->set_error("post plan allocation failed");
            return AJI_ERR;
        }
        memcpy(c->post_key, qkey, sizeof(qkey));
    }
    const aji_csp csp = packed ? aji_csp{} : aji_resample::make_csp(format, matrix, range);
    ID3D12Resource *out_tex = open_shared(c, out->plane[0]);
    if (!out_tex)
        return AJI_ERR;
    if (packed && !tex_covers(c, out_tex, out->width, out->height, "output frame"))
        return AJI_ERR_SHAPE;
    if (packed && out_tex->GetDesc().Format != plane_fmt(format, 0)) {
        c->set_error("output texture format %d does not match frame format %d",
                     (int)out_tex->GetDesc().Format, format);
        return AJI_ERR_FORMAT;
    }
    const UINT out_sub = (UINT)(intptr_t)out->plane[1];

    Recorder r{c};
    if (!r.begin())
        return AJI_ERR;
    if (packed) {
        if (!record_post_packed8(c, r, format, c->out_w, c->out_h, out->width, out->height,
                                 c->buf[cur].Get(), c->out_y.Get(), c->out_pitch,
                                 c->last_elem16))
            return AJI_ERR;
    } else if (in_rgb) {
        if (!record_post_rgb10(c, r, c->post_plan.get(), c->buf[cur].Get(),
                               c->out_y.Get(), c->out_pitch, c->last_elem16))
            return AJI_ERR;
    } else if (!record_post(c, r, c->post_plan.get(), csp, c->buf[cur].Get(),
                            c->out_y.Get(), c->out_uv.Get(), c->out_pitch,
                            c->last_elem16)) {
        return AJI_ERR;
    }
    if (in_rgb) {
        // Single packed R10G10B10A2 output plane (one subresource).
        D3D12_RESOURCE_BARRIER ub = {};
        ub.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        ub.Transition.pResource = c->out_y.Get();
        ub.Transition.Subresource = 0;
        ub.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        ub.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        c->cl->ResourceBarrier(1, &ub);
        D3D12_RESOURCE_BARRIER tb = {};
        tb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        tb.Transition.pResource = out_tex;
        tb.Transition.Subresource = out_sub;
        tb.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
        tb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
        c->cl->ResourceBarrier(1, &tb);
        copy_plane(c, false, out_tex, out_sub, 0, out->format, out->width,
                   out->height, c->out_y.Get(), c->out_pitch);
        tb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        tb.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
        c->cl->ResourceBarrier(1, &tb);
    } else {
        D3D12_RESOURCE_BARRIER bs[2] = {};
        for (int i = 0; i < 2; i++) {
            bs[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            bs[i].Transition.Subresource = 0;
            bs[i].Transition.StateBefore =
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            bs[i].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        }
        bs[0].Transition.pResource = c->out_y.Get();
        bs[1].Transition.pResource = c->out_uv.Get();
        c->cl->ResourceBarrier(2, bs);
        transition_planes(c, out_tex, out_sub, D3D12_RESOURCE_STATE_COMMON,
                          D3D12_RESOURCE_STATE_COPY_DEST);
        copy_plane(c, false, out_tex, out_sub, 0, out->format, out->width,
                   out->height, c->out_y.Get(), c->out_pitch);
        copy_plane(c, false, out_tex, out_sub, 1, out->format, out->width,
                   out->height, c->out_uv.Get(), c->out_pitch);
        transition_planes(c, out_tex, out_sub, D3D12_RESOURCE_STATE_COPY_DEST,
                          D3D12_RESOURCE_STATE_COMMON);
    }
    if (!r.exec())
        return AJI_ERR;
    return AJI_OK;
}

extern "C" AJI_EXPORT int aji_infer(aji_ctx *c, const aji_frame *in,
                                    const aji_frame *out, void *cu_stream)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->infer(in, out);
#endif
    (void)cu_stream;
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
    const bool packed = aji_format_is_packed_rgb(in->format) ||
                        aji_format_is_packed_rgb(out->format);
    int err = packed ? check_packed_frames(c, in, out) : check_in_frame(c, in);
    if (err == AJI_OK && !packed)
        err = check_out_frame(c, out, in->format);
    if (err != AJI_OK)
        return err;

    if (FAILED(c->dev->GetDeviceRemovedReason())) {
        diagnose_device(c, "aji_infer entry");
        return AJI_ERR;
    }
    // Pipelined: everything below only submits; the end-of-frame marker
    // (queued by the guard on every exit) is what callers gate on via
    // aji_flush/aji_done/aji_wait before consuming the output texture.
    DoneGuard done_guard{c};

    int cur = 0;
    err = run_pre(c, in);
    if (err == AJI_OK)
        err = run_steps(c, 0, c->steps.size(), &cur);
    if (err == AJI_OK)
        err = run_post(c, out->format, in->matrix, in->range, cur, out);
    // No CPU wait: the guard queues this frame's end-of-frame marker and
    // the caller synchronizes through the ticket API.
    return err;
}

/* ---------------- temporal (multi-frame) models ---------------- */

extern "C" AJI_EXPORT int aji_temporal_radius(aji_ctx *c)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->temporal_radius();
#endif
    return (c && c->active && c->temporal.enabled) ? c->temporal.r : 0;
}

extern "C" AJI_EXPORT void aji_temporal_reset(aji_ctx *c)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->temporal_reset();
#endif
    if (c && c->temporal.enabled)
        for (auto &T : c->temporal.st)
            std::fill(T.seq.begin(), T.seq.end(), -1);
}

static int temporal_slot(aji_ctx *c, size_t lv, int64_t seq)
{
    auto &T = c->temporal.st[lv];
    if (seq < 0)
        return -1;
    const int slot = (int)(seq % T.nslots);
    return T.seq[slot] == seq ? slot : -1;
}

// Store the frame in buf[cur] (the stage's ring frame dims) as `seq` in
// stage lv's ring and record its scene-change metric against seq-1, if held.
static int temporal_store(aji_ctx *c, size_t lv, int cur, int64_t seq,
                          int format, int matrix, int range)
{
    auto &T = c->temporal.st[lv];
    const int slot = (int)(seq % T.nslots);
    const uint32_t elem = T.fp16 ? 2u : 4u;
    const uint32_t row = (uint32_t)T.w * elem;
    const uint32_t frame_elems = 3u * (uint32_t)T.w * (uint32_t)T.h;
    Recorder r{c};
    if (!r.begin() ||
        !record_window(c, r, c->buf[cur].Get(), 0, row, T.ring.Get(),
                       (uint32_t)slot * frame_elems * elem, row, row,
                       3u * (uint32_t)T.h))
        return AJI_ERR;
    r.uav_barrier();
    // scene-change metric against the previous frame, if held
    const int prev = temporal_slot(c, lv, seq - 1);
    if (prev >= 0) {
        KernArgs a = {};
        a.di[0] = T.w;
        a.di[1] = T.h;
        a.di[2] = (T.w + 31) / 32;
        a.dj[0] = (int)((uint32_t)prev * frame_elems);
        a.dj[1] = (int)((uint32_t)slot * frame_elems);
        if (!r.dispatch(K_RGB_DIFF_PARTIAL, false, T.fp16, a, NULL, NULL,
                        T.ring.Get(), NULL, T.part.Get(), T.w, T.h, 1))
            return AJI_ERR;
        r.uav_barrier();
        KernArgs f = {};
        f.di[0] = T.part_groups;
        f.dj[0] = slot;
        if (!r.dispatch(K_SCD_FINAL, false, false, f, NULL, NULL,
                        T.part.Get(), T.diff.Get(), NULL, 32, 1, 1))
            return AJI_ERR;
    } else if (!record_fill(c, r, T.diff.Get(), (uint32_t)slot, 1, 0)) {
        return AJI_ERR;
    }
    r.uav_barrier();
    if (!r.exec())
        return AJI_ERR;

    T.seq[slot] = seq;
#ifdef AJI_VULKAN
    if (T.vk_cache)
        T.gen[slot] = c->temporal.gen_next++;
#endif
    T.format[slot] = format;
    T.matrix[slot] = matrix;
    T.range[slot] = range;
    return AJI_OK;
}

extern "C" AJI_EXPORT int aji_ingest(aji_ctx *c, const aji_frame *in,
                                     uint64_t seq, void *cu_stream)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->ingest(in, seq);
#endif
    (void)cu_stream;
    if (!c || !in)
        return AJI_ERR;
    auto &TT = c->temporal;
    if (!c->active || !TT.enabled) {
        c->set_error("aji_ingest without an active temporal configuration");
        return AJI_ERR;
    }
    if (seq > (uint64_t)INT64_MAX)
        return AJI_ERR;
    int err = check_in_frame(c, in);
    if (err != AJI_OK)
        return err;
    if (temporal_slot(c, 0, (int64_t)seq) >= 0)
        return AJI_OK;  // already held
    if (FAILED(c->dev->GetDeviceRemovedReason())) {
        diagnose_device(c, "aji_ingest entry");
        return AJI_ERR;
    }
    DoneGuard done_guard{c};

    // the steps before the first temporal model, once per source frame
    int cur = 0;
    err = run_pre(c, in);
    if (err == AJI_OK)
        err = run_steps(c, 0, TT.st[0].step_idx, &cur);
    if (err != AJI_OK)
        return err;
    TT.ingests++;
    return temporal_store(c, 0, cur, (int64_t)seq, in->format, in->matrix,
                          in->range);
}

// Run stage lv's model on the window around `center` (which its ring
// holds) and crop the output into the step's output chain buffer (*cur).
// Window frames that are not held take the nearest held one toward the
// center; a cut metric is valid only between two consecutive held frames
// (same rules as the TensorRT backend).
static int run_temporal_stage(aji_ctx *c, size_t lv, int64_t center,
                              int cslot, int *cur)
{
    auto &T = c->temporal.st[lv];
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
    KernArgs a = {};
    a.di[0] = T.w;
    a.di[1] = T.h;
    a.di[2] = T.pw;
    a.di[3] = T.ph;
    a.dj[0] = T.t;
    uint32_t packed[3] = {0, 0, 0};
    uint32_t cut_mask = 0;
    for (int j = 0; j < T.t; j++) {
        packed[j / 6] |= (uint32_t)slots[j] << ((j % 6) * 5);
        if (j + 1 < T.t && held[j] && held[j + 1])
            cut_mask |= 1u << j;
    }
    a.dj[1] = (int)packed[0];
    a.dj[2] = (int)packed[1];
    a.dj[3] = (int)packed[2];
    a.kr = T.threshold;
    a.kb = 1.0f / ((float)T.w * (float)T.h);
    memcpy(&a.qdiv, &cut_mask, sizeof(cut_mask));

    Recorder r{c};
#ifdef AJI_VULKAN
    {
        const Step &vst = c->steps[T.step_idx];
        DmlModel &vm = c->models[vst.model_idx];
        if (vm.vkt && T.vk_cache) {
            // Per-frame work kept across windows (as aji_trt): each window frame not in the
            // model's cache is gathered (padded) into the next free frame of in_tensor and
            // encoded into an entry no frame of this window holds; the Vulkan side then picks
            // each position's entry under the gather's scene-cut rule and runs the window.
            int ent[AJI_TEMPORAL_MAX], cut[AJI_TEMPORAL_MAX], miss_e[AJI_TEMPORAL_MAX];
            uint32_t mpack[3] = {0, 0, 0};
            int nm = 0;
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
                    T.cgen[e] = g;
                    mpack[nm / 6] |= (uint32_t)slots[j] << ((nm % 6) * 5);
                    miss_e[nm++] = e;
                    c->temporal.encodes++;
                }
                ent[j] = e;
                cut[j] = (cut_mask >> j) & 1u ? slots[j + 1] : -1;
            }
            if (nm) {
                KernArgs g1 = a;
                g1.dj[0] = nm;
                g1.dj[1] = (int)mpack[0];
                g1.dj[2] = (int)mpack[1];
                g1.dj[3] = (int)mpack[2];
                g1.kr = 0.0f;  // the misses in order, no scene-cut substitution
                uint32_t none = 0;
                memcpy(&g1.qdiv, &none, sizeof(none));
                if (!r.begin() ||
                    !r.dispatch(K_TEMPORAL_GATHER, false, T.fp16, g1, NULL, NULL,
                                T.ring.Get(), T.diff.Get(), T.in_tensor.Get(),
                                T.fp16 ? T.pw / 2 : T.pw, T.ph, nm))
                    return AJI_ERR;
                r.uav_barrier();
                if (!r.exec())
                    return AJI_ERR;
            }
            const float inv_area = 1.0f / ((float)T.w * (float)T.h);
            if (!vk_submit(c, "Vulkan temporal model", [&](VkCommandBuffer cb) {
                    for (int i = 0; i < nm; i++)
                        vm.vkt->record_encode(cb, miss_e[i], i);
                    vm.vkt->record_cached(cb, ent, cut, T.threshold, inv_area);
                    return true;
                }))
                return AJI_ERR_ENGINE;
            T.runs++;
            *cur = vst.in_buf ^ 1;
            const uint32_t elem = 2u;
            const uint32_t splane = (uint32_t)T.pow * (uint32_t)T.poh * elem;
            const uint32_t dplane = (uint32_t)T.ow * (uint32_t)T.oh * elem;
            if (!r.begin())
                return AJI_ERR;
            for (uint32_t pl = 0; pl < 3; pl++) {
                if (!record_window(c, r, T.out_tensor.Get(), pl * splane,
                                   (uint32_t)T.pow * elem, c->buf[*cur].Get(),
                                   pl * dplane, (uint32_t)T.ow * elem,
                                   (uint32_t)T.ow * elem, (uint32_t)T.oh))
                    return AJI_ERR;
            }
            r.uav_barrier();
            if (!r.exec())
                return AJI_ERR;
            return AJI_OK;
        }
    }
#endif
    if (!r.begin() ||
        !r.dispatch(K_TEMPORAL_GATHER, false, T.fp16, a, NULL, NULL,
                    T.ring.Get(), T.diff.Get(), T.in_tensor.Get(),
                    T.fp16 ? T.pw / 2 : T.pw, T.ph, T.t))
        return AJI_ERR;
    r.uav_barrier();
    if (!r.exec())
        return AJI_ERR;

    const Step &st = c->steps[T.step_idx];
    DmlModel &m = c->models[st.model_idx];
#ifdef AJI_VULKAN
    if (m.vkt) {
        if (!vk_submit(c, "Vulkan temporal model", [&](VkCommandBuffer cb) { m.vkt->record(cb); return true; }))
            return AJI_ERR_ENGINE;
    } else
#endif
    if (!c->ort_ck(g_ort->RunWithBinding(m.session, NULL, m.binding),
                   "RunWithBinding (temporal)"))
        return AJI_ERR_ENGINE;
    T.runs++;

    // crop the padded model output into the step's output chain buffer
    *cur = st.in_buf ^ 1;
    const uint32_t elem = T.fp16 ? 2u : 4u;
    const uint32_t splane = (uint32_t)T.pow * (uint32_t)T.poh * elem;
    const uint32_t dplane = (uint32_t)T.ow * (uint32_t)T.oh * elem;
    if (!r.begin())
        return AJI_ERR;
    for (uint32_t pl = 0; pl < 3; pl++) {
        if (!record_window(c, r, T.out_tensor.Get(), pl * splane,
                           (uint32_t)T.pow * elem, c->buf[*cur].Get(),
                           pl * dplane, (uint32_t)T.ow * elem,
                           (uint32_t)T.ow * elem, (uint32_t)T.oh))
            return AJI_ERR;
    }
    r.uav_barrier();
    if (!r.exec())
        return AJI_ERR;
    return AJI_OK;
}

// Make stage lv's ring hold frame p if it can: run stage lv-1 on its window
// around p (making those frames held first, oldest first) and the steps
// between the two stages. A frame is computed once and then served from the
// ring. Not possible when the source frame was never ingested (before the
// stream start, past its end, a gap, or after a reset): the frame stays
// absent and windows clamp around it.
static int temporal_ensure(aji_ctx *c, size_t lv, int64_t p)
{
    if (p < 0 || temporal_slot(c, lv, p) >= 0 || lv == 0)
        return AJI_OK;
    const auto &S = c->temporal.st[lv - 1];
    for (int64_t q = p - S.r; q <= p + S.r; q++) {
        int err = temporal_ensure(c, lv - 1, q);
        if (err != AJI_OK)
            return err;
    }
    const int cslot = temporal_slot(c, lv - 1, p);
    if (cslot < 0)
        return AJI_OK;
    int cur = 0;
    int err = run_temporal_stage(c, lv - 1, p, cslot, &cur);
    if (err == AJI_OK)
        err = run_steps(c, S.step_idx + 1, c->temporal.st[lv].step_idx, &cur);
    if (err != AJI_OK)
        return err;
    return temporal_store(c, lv, cur, p, S.format[cslot], S.matrix[cslot],
                          S.range[cslot]);
}

extern "C" AJI_EXPORT int aji_infer_seq(aji_ctx *c, uint64_t seq,
                                        const aji_frame *out, void *cu_stream)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->infer_seq(seq, out);
#endif
    (void)cu_stream;
    if (!c || !out)
        return AJI_ERR;
    auto &TT = c->temporal;
    if (!c->active || !TT.enabled) {
        c->set_error("aji_infer_seq without an active temporal configuration");
        return AJI_ERR;
    }
    const int64_t center = (int64_t)seq;
    const int islot = seq > (uint64_t)INT64_MAX ? -1
                                                : temporal_slot(c, 0, center);
    if (islot < 0) {
        c->set_error("aji_infer_seq: frame %llu was not ingested",
                     (unsigned long long)seq);
        return AJI_ERR;
    }
    int err = check_out_frame(c, out, TT.st[0].format[islot]);
    if (err != AJI_OK)
        return err;
    if (FAILED(c->dev->GetDeviceRemovedReason())) {
        diagnose_device(c, "aji_infer_seq entry");
        return AJI_ERR;
    }
    DoneGuard done_guard{c};

    // stacked temporal models: bring the last stage's window up to date
    const size_t last = TT.st.size() - 1;
    const auto &T = TT.st[last];
    for (int64_t q = center - T.r; last > 0 && q <= center + T.r; q++) {
        err = temporal_ensure(c, last, q);
        if (err != AJI_OK)
            return err;
    }
    const int cslot = temporal_slot(c, last, center);
    if (cslot < 0) {
        c->set_error("aji_infer_seq: frame %llu is not available",
                     (unsigned long long)seq);
        return AJI_ERR;
    }

    int cur = 0;
    err = run_temporal_stage(c, last, center, cslot, &cur);
    if (err == AJI_OK)
        err = run_steps(c, T.step_idx + 1, c->steps.size(), &cur);
    if (err == AJI_OK)
        err = run_post(c, out->format, T.matrix[cslot], T.range[cslot],
                       cur, out);
    return err;
}

extern "C" AJI_EXPORT int aji_pre_resize(aji_ctx *c, int *work_w, int *work_h)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->pre_resize(work_w, work_h);
#endif
    if (!c || !c->has_pre_resize)
        return 0;
    if (work_w)
        *work_w = c->work_w;
    if (work_h)
        *work_h = c->work_h;
    return 1;
}

// Downscale one source-resolution frame to the work resolution (the rife-first
// pre-RIFE step): pre -> single resize -> post over c->buf, with aji_resize's
// OWN plane staging + pre/post plans so it doesn't disturb run_chain's. A
// trimmed aji_infer (no model steps; fp16 intermediate throughout).
extern "C" AJI_EXPORT int aji_resize(aji_ctx *c, const aji_frame *in,
                                     const aji_frame *out, void *cu_stream)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->resize(in, out);
#endif
    (void)cu_stream;
    if (!c || !in || !out)
        return AJI_ERR;
    if (!c->has_pre_resize || !c->pre_resize_plan) {
        c->set_error("aji_resize without a configured pre-RIFE downscale");
        return AJI_ERR;
    }
    if (in->format != AJI_FMT_NV12 && in->format != AJI_FMT_P010 &&
        in->format != AJI_FMT_RGB10A2) {
        c->set_error("unsupported input format %d", in->format);
        return AJI_ERR_FORMAT;
    }
    if (out->format != in->format) {
        c->set_error("output format must match input");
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

    if (FAILED(c->dev->GetDeviceRemovedReason())) {
        diagnose_device(c, "aji_resize entry");
        return AJI_ERR;
    }
    DoneGuard done_guard{c};

    const bool in_rgb = in->format == AJI_FMT_RGB10A2;
    const int in_bpp = in_rgb ? 4 : (in->format == AJI_FMT_P010 ? 2 : 1);
    const int out_bpp = in_bpp;
    const aji_csp csp =
        aji_resample::make_csp(in->format, in->matrix, in->range);

    // staging keyed on (format, source dims); the work (output) dims are fixed
    // for the lifetime of a configure, so this rebuilds at most once per stream
    const int skey[3] = {in->format, in->width, in->height};
    if (memcmp(skey, c->pr_stage_key, sizeof(skey)) != 0) {
        c->pr_in_pitch = align256((uint32_t)(in->width * in_bpp));
        c->pr_out_pitch = align256((uint32_t)(out->width * out_bpp));
        c->pr_in_y = make_buffer(c->dev.Get(),
                                 (uint64_t)c->pr_in_pitch * in->height, false);
        c->pr_in_uv = in_rgb ? nullptr
                             : make_buffer(c->dev.Get(),
                                           (uint64_t)c->pr_in_pitch * (in->height / 2),
                                           false);
        c->pr_out_y = make_buffer(c->dev.Get(),
                                  (uint64_t)c->pr_out_pitch * out->height, false);
        c->pr_out_uv = in_rgb ? nullptr
                              : make_buffer(c->dev.Get(),
                                            (uint64_t)c->pr_out_pitch * (out->height / 2),
                                            false);
        if (!c->pr_in_y || !c->pr_out_y ||
            (!in_rgb && (!c->pr_in_uv || !c->pr_out_uv))) {
            c->set_error("pre-resize plane staging allocation failed");
            return AJI_ERR;
        }
        memcpy(c->pr_stage_key, skey, sizeof(skey));
    }
    const int pkey[4] = {in->format, in->width, in->height, in->siting};
    if (!c->pr_pre_plan || memcmp(pkey, c->pr_pre_key, sizeof(pkey)) != 0) {
        c->pr_pre_plan = pre_plan_create(c, in->format, in->width, in->height,
                                         in->siting, AJI_FILTER_SPLINE36);
        if (!c->pr_pre_plan) {
            c->set_error("pre-resize pre plan allocation failed");
            return AJI_ERR;
        }
        memcpy(c->pr_pre_key, pkey, sizeof(pkey));
    }
    const int qkey[4] = {out->format, c->work_w, c->work_h, AJI_SITING_LEFT};
    if (!c->pr_post_plan || memcmp(qkey, c->pr_post_key, sizeof(qkey)) != 0) {
        c->pr_post_plan = post_plan_create(c, out->format, c->work_w,
                                           c->work_h, AJI_SITING_LEFT,
                                           AJI_FILTER_SPLINE36);
        if (!c->pr_post_plan) {
            c->set_error("pre-resize post plan allocation failed");
            return AJI_ERR;
        }
        memcpy(c->pr_post_key, qkey, sizeof(qkey));
    }

    ID3D12Resource *in_tex = open_shared(c, in->plane[0]);
    ID3D12Resource *out_tex = open_shared(c, out->plane[0]);
    if (!in_tex || !out_tex)
        return AJI_ERR;
    if (!tex_covers(c, in_tex, in->width, in->height, "input frame"))
        return AJI_ERR_SHAPE;
    const UINT in_sub = (UINT)(intptr_t)in->plane[1];
    const UINT out_sub = (UINT)(intptr_t)out->plane[1];

    c->fence_val++;
    c->ctx11_4->Signal(c->fence11.Get(), c->fence_val);
    c->ctx11->Flush();
    c->queue->Wait(c->fence.Get(), c->fence_val);

    Recorder r{c};
    if (!r.begin())
        return AJI_ERR;
    if (in_rgb) {
        D3D12_RESOURCE_BARRIER b = {};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = in_tex;
        b.Transition.Subresource = in_sub;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        c->cl->ResourceBarrier(1, &b);
        copy_plane(c, true, in_tex, in_sub, 0, in->format, in->width,
                   in->height, c->pr_in_y.Get(), c->pr_in_pitch);
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
        c->cl->ResourceBarrier(1, &b);
        D3D12_RESOURCE_BARRIER ub = {};
        ub.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        ub.Transition.pResource = c->pr_in_y.Get();
        ub.Transition.Subresource = 0;
        ub.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        ub.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        c->cl->ResourceBarrier(1, &ub);
        if (!record_pre_rgb10(c, r, c->pr_pre_plan.get(), c->pr_in_y.Get(),
                              c->pr_in_pitch, c->buf[0].Get(), 0, true))
            return AJI_ERR;
    } else {
        transition_planes(c, in_tex, in_sub, D3D12_RESOURCE_STATE_COMMON,
                          D3D12_RESOURCE_STATE_COPY_SOURCE);
        copy_plane(c, true, in_tex, in_sub, 0, in->format, in->width,
                   in->height, c->pr_in_y.Get(), c->pr_in_pitch);
        copy_plane(c, true, in_tex, in_sub, 1, in->format, in->width,
                   in->height, c->pr_in_uv.Get(), c->pr_in_pitch);
        transition_planes(c, in_tex, in_sub, D3D12_RESOURCE_STATE_COPY_SOURCE,
                          D3D12_RESOURCE_STATE_COMMON);
        {
            D3D12_RESOURCE_BARRIER bs[2] = {};
            for (int i = 0; i < 2; i++) {
                bs[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                bs[i].Transition.Subresource = 0;
                bs[i].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
                bs[i].Transition.StateAfter =
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            }
            bs[0].Transition.pResource = c->pr_in_y.Get();
            bs[1].Transition.pResource = c->pr_in_uv.Get();
            c->cl->ResourceBarrier(2, bs);
        }
        if (!record_pre(c, r, c->pr_pre_plan.get(), csp, c->pr_in_y.Get(),
                        c->pr_in_uv.Get(), c->pr_in_pitch, c->buf[0].Get(), 0,
                        true))
            return AJI_ERR;
    }
    if (!r.exec())
        return AJI_ERR;

    if (!r.begin() ||
        !record_resize(c, r, c->pre_resize_plan.get(), c->buf[0].Get(),
                       c->buf[1].Get(), true, true) ||
        !r.exec())
        return AJI_ERR;

    if (!r.begin())
        return AJI_ERR;
    if (in_rgb) {
        if (!record_post_rgb10(c, r, c->pr_post_plan.get(), c->buf[1].Get(),
                               c->pr_out_y.Get(), c->pr_out_pitch, true))
            return AJI_ERR;
    } else if (!record_post(c, r, c->pr_post_plan.get(), csp, c->buf[1].Get(),
                            c->pr_out_y.Get(), c->pr_out_uv.Get(),
                            c->pr_out_pitch, true)) {
        return AJI_ERR;
    }
    if (in_rgb) {
        D3D12_RESOURCE_BARRIER ub = {};
        ub.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        ub.Transition.pResource = c->pr_out_y.Get();
        ub.Transition.Subresource = 0;
        ub.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        ub.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        c->cl->ResourceBarrier(1, &ub);
        D3D12_RESOURCE_BARRIER tb = {};
        tb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        tb.Transition.pResource = out_tex;
        tb.Transition.Subresource = out_sub;
        tb.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
        tb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
        c->cl->ResourceBarrier(1, &tb);
        copy_plane(c, false, out_tex, out_sub, 0, out->format, out->width,
                   out->height, c->pr_out_y.Get(), c->pr_out_pitch);
        tb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        tb.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
        c->cl->ResourceBarrier(1, &tb);
    } else {
        D3D12_RESOURCE_BARRIER bs[2] = {};
        for (int i = 0; i < 2; i++) {
            bs[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            bs[i].Transition.Subresource = 0;
            bs[i].Transition.StateBefore =
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            bs[i].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        }
        bs[0].Transition.pResource = c->pr_out_y.Get();
        bs[1].Transition.pResource = c->pr_out_uv.Get();
        c->cl->ResourceBarrier(2, bs);
        transition_planes(c, out_tex, out_sub, D3D12_RESOURCE_STATE_COMMON,
                          D3D12_RESOURCE_STATE_COPY_DEST);
        copy_plane(c, false, out_tex, out_sub, 0, out->format, out->width,
                   out->height, c->pr_out_y.Get(), c->pr_out_pitch);
        copy_plane(c, false, out_tex, out_sub, 1, out->format, out->width,
                   out->height, c->pr_out_uv.Get(), c->pr_out_pitch);
        transition_planes(c, out_tex, out_sub, D3D12_RESOURCE_STATE_COPY_DEST,
                          D3D12_RESOURCE_STATE_COMMON);
    }
    if (!r.exec())
        return AJI_ERR;
    return AJI_OK;
}

extern "C" AJI_EXPORT const char *aji_current_log(aji_ctx *c)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->current_log();
#endif
    return c ? c->current_log.c_str() : "";
}

extern "C" AJI_EXPORT int aji_scale_factor(aji_ctx *c)
{
    (void)c;
    return 0;   // conf mode only
}

extern "C" AJI_EXPORT int aji_rife_factor(aji_ctx *c, int *num, int *den)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->rife_factor(num, den);
#endif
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
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->rife_before_upscale();
#endif
    return (c && c->rife.enabled && c->rife.before_upscale) ? 1 : 0;
}

extern "C" AJI_EXPORT int aji_rife_enhanced_scene(aji_ctx *c)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->rife_enhanced_scene();
#endif
    return c && c->rife.enabled && c->rife.scene_detect_enhanced;
}

extern "C" AJI_EXPORT int aji_poll(aji_ctx *c)
{
    (void)c;
    return 0;   // no background builds on DirectML
}

extern "C" AJI_EXPORT uint64_t aji_flush(aji_ctx *c, void *cu_stream)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->flush();
#endif
    (void)cu_stream;
    if (!c || !c->done_fence)
        return 0;
    // every aji_infer exit already queued a marker; a fresh one also
    // covers any submissions made since (rife, warmups)
    return signal_done(c);
}

extern "C" AJI_EXPORT int aji_done(aji_ctx *c, uint64_t ticket)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->done(ticket);
#endif
    if (!c)
        return AJI_ERR;
    if (ticket == 0)
        return 1;
    if (!c->done_fence || ticket > c->done_val)
        return AJI_ERR;
    return c->done_fence->GetCompletedValue() >= ticket ? 1 : 0;
}

extern "C" AJI_EXPORT int aji_wait(aji_ctx *c, uint64_t ticket)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->wait(ticket);
#endif
    if (!c)
        return AJI_ERR;
    if (ticket == 0)
        return AJI_OK;
    if (!c->done_fence || ticket > c->done_val)
        return AJI_ERR;
    if (!wait_done_val(c, ticket, 10000)) {
        c->set_error("GPU timeout waiting for ticket %llu",
                     (unsigned long long)ticket);
        diagnose_device(c, "ticket wait");
        return AJI_ERR;
    }
    return AJI_OK;
}

extern "C" AJI_EXPORT int aji_infer_rife(aji_ctx *c, const aji_frame *a,
                                         const aji_frame *b, double t,
                                         const aji_frame *out, void *cu_stream)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->infer_rife(a, b, t, out, -1);
#endif
    return aji_infer_rife_with_scene(c, a, b, t, out, cu_stream, -1);
}

extern "C" AJI_EXPORT int aji_rife_scene_supported(aji_ctx *c)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return 1;
#endif
    return c != nullptr;
}

extern "C" AJI_EXPORT int aji_infer_rife_with_scene(aji_ctx *c, const aji_frame *a,
                                         const aji_frame *b, double t,
                                         const aji_frame *out, void *cu_stream,
                                         int scene)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->infer_rife(a, b, t, out, scene);
#endif
    (void)cu_stream;
    if (!c || !a || !b || !out || scene < -1 || scene > 1)
        return AJI_ERR;
    auto &R = c->rife;
    if (!R.enabled) {
        c->set_error("aji_infer_rife without an active RIFE configuration");
        return AJI_ERR;
    }
    if (a->format != b->format || a->format != out->format ||
        (a->format != AJI_FMT_NV12 && a->format != AJI_FMT_P010)) {
        c->set_error("rife frame formats must match (nv12/p010)");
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

    // Synchronous by contract (scene-change readback): recordings still
    // retire through the marker the guard queues on every exit.
    DoneGuard done_guard{c};

    const int fmt = a->format;
    const bool t16 = fmt == AJI_FMT_P010;
    const bool io16 = R.model.fp16;
    const int bpp = t16 ? 2 : 1;
    const uint32_t prow = (uint32_t)(R.pw * bpp);   // tight padded pitch
    const size_t plane = (size_t)R.pw * R.ph;

    // format-dependent staging + plans, built on first use; pad borders
    // get a one-time studio-black fill (interiors are overwritten)
    if (R.format != fmt) {
        R.pre = pre_plan_create(c, fmt, R.pw, R.ph, AJI_SITING_LEFT,
                                AJI_FILTER_BILINEAR);
        R.post = post_plan_create(c, fmt, R.pw, R.ph, AJI_SITING_LEFT,
                                  AJI_FILTER_BILINEAR);
        R.st_pitch = align256((uint32_t)(R.w * bpp));
        bool ok = R.pre && R.post;
        for (int i = 0; i < 3 && ok; i++) {
            R.pad_y[i] = make_buffer(c->dev.Get(),
                                     (uint64_t)prow * R.ph, false);
            R.pad_uv[i] = make_buffer(c->dev.Get(),
                                      (uint64_t)prow * (R.ph / 2), false);
            R.st_y[i] = make_buffer(c->dev.Get(),
                                    (uint64_t)R.st_pitch * R.h, false);
            R.st_uv[i] = make_buffer(c->dev.Get(),
                                     (uint64_t)R.st_pitch * (R.h / 2), false);
            ok = R.pad_y[i] && R.pad_uv[i] && R.st_y[i] && R.st_uv[i];
        }
        if (!ok) {
            c->set_error("rife staging allocation failed");
            R.format = 0;
            return AJI_ERR;
        }
        const uint32_t ypat = t16 ? 0x10001000u : 0x10101010u;
        const uint32_t cpat = t16 ? 0x80008000u : 0x80808080u;
        Recorder rf{c};
        if (!rf.begin())
            return AJI_ERR;
        for (int i = 0; i < 2; i++) {
            record_fill(c, rf, R.pad_y[i].Get(), 0, prow * R.ph / 4, ypat);
            record_fill(c, rf, R.pad_uv[i].Get(), 0, prow * (R.ph / 2) / 4,
                        cpat);
        }
        rf.uav_barrier();
        if (!rf.exec())
            return AJI_ERR;
        R.format = fmt;
    }

    ID3D12Resource *a_tex = open_shared(c, a->plane[0]);
    ID3D12Resource *b_tex = open_shared(c, b->plane[0]);
    ID3D12Resource *o_tex = open_shared(c, out->plane[0]);
    if (!a_tex || !b_tex || !o_tex)
        return AJI_ERR;
    if (!tex_covers(c, a_tex, R.w, R.h, "RIFE frame a") ||
        !tex_covers(c, b_tex, R.w, R.h, "RIFE frame b"))
        return AJI_ERR_SHAPE;
    const UINT a_sub = (UINT)(intptr_t)a->plane[1];
    const UINT b_sub = (UINT)(intptr_t)b->plane[1];
    const UINT o_sub = (UINT)(intptr_t)out->plane[1];

    // input-ready handoff (no-op when a/b were written by our own queue)
    c->fence_val++;
    c->ctx11_4->Signal(c->fence11.Get(), c->fence_val);
    c->ctx11->Flush();
    c->queue->Wait(c->fence.Get(), c->fence_val);

    // stage both frames + scene-detect on the unpadded luma
    Recorder r{c};
    if (!r.begin())
        return AJI_ERR;
    ID3D12Resource *tex[2] = {a_tex, b_tex};
    const UINT sub[2] = {a_sub, b_sub};
    for (int i = 0; i < 2; i++) {
        transition_planes(c, tex[i], sub[i], D3D12_RESOURCE_STATE_COMMON,
                          D3D12_RESOURCE_STATE_COPY_SOURCE);
        copy_plane(c, true, tex[i], sub[i], 0, fmt, R.w, R.h,
                   R.st_y[i].Get(), R.st_pitch);
        copy_plane(c, true, tex[i], sub[i], 1, fmt, R.w, R.h,
                   R.st_uv[i].Get(), R.st_pitch);
        transition_planes(c, tex[i], sub[i],
                          D3D12_RESOURCE_STATE_COPY_SOURCE,
                          D3D12_RESOURCE_STATE_COMMON);
    }
    {
        D3D12_RESOURCE_BARRIER bs[4] = {};
        ID3D12Resource *st[4] = {R.st_y[0].Get(), R.st_uv[0].Get(),
                                 R.st_y[1].Get(), R.st_uv[1].Get()};
        for (int i = 0; i < 4; i++) {
            bs[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            bs[i].Transition.pResource = st[i];
            bs[i].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
            bs[i].Transition.StateAfter =
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        }
        c->cl->ResourceBarrier(4, bs);
    }
    if (scene < 0) {
        {
            KernArgs sa = {};
            sa.di[0] = R.w;
            sa.di[1] = R.h;
            sa.di[2] = (R.w + 31) / 32;
            sa.dj[0] = (int)R.st_pitch;
            sa.dj[1] = (int)R.st_pitch;
            sa.kr = t16 ? 1.0f / 65472.0f : 1.0f / 255.0f;
            if (!r.dispatch(K_SCD_PARTIAL, t16, false, sa, NULL, NULL,
                            R.st_y[0].Get(), R.st_y[1].Get(), R.scd_part.Get(),
                            R.w, R.h, 1))
                return AJI_ERR;
            r.uav_barrier();
            KernArgs sf = {};
            sf.di[0] = R.scd_groups;
            if (!r.dispatch(K_SCD_FINAL, false, false, sf, NULL, NULL,
                            R.scd_part.Get(), R.scd_sum.Get(), NULL, 32, 1, 1))
                return AJI_ERR;
            r.transition(R.scd_sum.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                         D3D12_RESOURCE_STATE_COPY_SOURCE, 0);
            c->cl->CopyBufferRegion(R.scd_read.Get(), 0, R.scd_sum.Get(), 0, 4);
        }
        if (!r.exec())
            return AJI_ERR;
        if (!wait_done_val(c, signal_done(c), 10000)) {
            c->set_error("GPU timeout in rife scene detect");
            return AJI_ERR;
        }
        float sum = 0.0f;
        {
            void *m = nullptr;
            D3D12_RANGE rr = {0, 4};
            if (FAILED(R.scd_read->Map(0, &rr, &m)))
                return AJI_ERR;
            memcpy(&sum, m, 4);
            D3D12_RANGE none = {0, 0};
            R.scd_read->Unmap(0, &none);
        }
        // The reference runs SCDetect on the padded clip; the constant borders
        // contribute zero difference, so its mean divides by the padded area.
        if (sum / ((double)R.pw * R.ph) > R.scd_threshold)
            return AJI_SCENE;
    } else if (!r.exec()) {
        return AJI_ERR;
    }

    // embed the frames into the pad interiors, convert, run, convert back
    const uint32_t doff_y = (uint32_t)R.pad_t * prow +
                            (uint32_t)(R.pad_l * bpp);
    const uint32_t doff_uv = (uint32_t)(R.pad_t / 2) * prow +
                             (uint32_t)(R.pad_l * bpp);
    if (!r.begin())
        return AJI_ERR;
    for (int i = 0; i < 2; i++) {
        if (!record_window(c, r, R.st_y[i].Get(), 0, R.st_pitch,
                           R.pad_y[i].Get(), doff_y, prow,
                           (uint32_t)(R.w * bpp), R.h) ||
            !record_window(c, r, R.st_uv[i].Get(), 0, R.st_pitch,
                           R.pad_uv[i].Get(), doff_uv, prow,
                           (uint32_t)(R.w * bpp), R.h / 2))
            return AJI_ERR;
    }
    r.uav_barrier();
    // padded YUV -> RGB into channels 0-2 (a) and 3-5 (b), bilinear
    // chroma, hardcoded BT.709 like rife_cuda.py
    const aji_csp csp =
        aji_resample::make_csp(fmt, AJI_MATRIX_BT709, a->range);
    for (int i = 0; i < 2; i++) {
        if (!record_pre(c, r, R.pre.get(), csp, R.pad_y[i].Get(),
                        R.pad_uv[i].Get(), prow, R.in_tensor.Get(),
                        (int)(plane * 3 * i), io16))
            return AJI_ERR;
    }
    // channel 6: the timestep plane
    {
        uint32_t value, dwords, start;
        if (io16) {
            uint32_t x;
            float ft = (float)t;
            memcpy(&x, &ft, 4);
            uint32_t sign = (x >> 16) & 0x8000;
            int32_t e = (int32_t)((x >> 23) & 0xff) - 127 + 15;
            uint32_t half = e <= 0 ? sign
                            : e >= 31 ? (sign | 0x7c00)
                            : (sign | (e << 10) | ((x & 0x7fffff) >> 13));
            value = half | (half << 16);
            start = (uint32_t)(plane * 6 / 2);
            dwords = (uint32_t)(plane / 2);
        } else {
            float ft = (float)t;
            memcpy(&value, &ft, 4);
            start = (uint32_t)(plane * 6);
            dwords = (uint32_t)plane;
        }
        if (!record_fill(c, r, R.in_tensor.Get(), start, dwords, value))
            return AJI_ERR;
        r.uav_barrier();
    }
    if (!r.exec())
        return AJI_ERR;

#ifdef AJI_VULKAN
    if (R.vk) {
        if (!vk_submit(c, "Vulkan RIFE", [&](VkCommandBuffer cb) { R.vk->record(cb); return true; }))
            return AJI_ERR_ENGINE;
    } else
#endif
    if (!c->ort_ck(g_ort->RunWithBinding(R.model.session, NULL,
                                         R.model.binding),
                   "rife RunWithBinding"))
        return AJI_ERR_ENGINE;

    // RGB -> padded YUV (bilinear, 709), crop the window out, hand back
    if (!r.begin())
        return AJI_ERR;
    if (!record_post(c, r, R.post.get(), csp, R.out_tensor.Get(),
                     R.pad_y[2].Get(), R.pad_uv[2].Get(), prow, io16))
        return AJI_ERR;
    if (!record_window(c, r, R.pad_y[2].Get(), doff_y, prow,
                       R.st_y[2].Get(), 0, R.st_pitch,
                       (uint32_t)(R.w * bpp), R.h) ||
        !record_window(c, r, R.pad_uv[2].Get(), doff_uv, prow,
                       R.st_uv[2].Get(), 0, R.st_pitch,
                       (uint32_t)(R.w * bpp), R.h / 2))
        return AJI_ERR;
    {
        D3D12_RESOURCE_BARRIER bs[2] = {};
        ID3D12Resource *st[2] = {R.st_y[2].Get(), R.st_uv[2].Get()};
        for (int i = 0; i < 2; i++) {
            bs[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            bs[i].Transition.pResource = st[i];
            bs[i].Transition.StateBefore =
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            bs[i].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        }
        c->cl->ResourceBarrier(2, bs);
    }
    transition_planes(c, o_tex, o_sub, D3D12_RESOURCE_STATE_COMMON,
                      D3D12_RESOURCE_STATE_COPY_DEST);
    copy_plane(c, false, o_tex, o_sub, 0, fmt, R.w, R.h, R.st_y[2].Get(),
               R.st_pitch);
    copy_plane(c, false, o_tex, o_sub, 1, fmt, R.w, R.h, R.st_uv[2].Get(),
               R.st_pitch);
    transition_planes(c, o_tex, o_sub, D3D12_RESOURCE_STATE_COPY_DEST,
                      D3D12_RESOURCE_STATE_COMMON);
    if (!r.exec())
        return AJI_ERR;

    // synchronous exception: the interpolated output is complete on return
    if (!wait_done_val(c, signal_done(c), 10000)) {
        c->set_error("GPU timeout in rife inference");
        diagnose_device(c, "rife fence wait");
        return AJI_ERR;
    }
    return AJI_OK;
}

/* ---------------- frame difference (aji_frame_diff) ---------------- */

// Held-frame reuse (aji_encode): kernels.cu's tile and region differences
// of two frames (cs_frame_diff, the same arithmetic: see frame_diff.h), read
// back to the host, so this is synchronous like aji_infer_rife.
//
// Ordering: a and b are D3D11 textures the caller wrote (uploads, copies)
// on its immediate context. Without a mark, as for aji_infer, a signal of
// the shared fence on that context after a Flush covers every write queued
// before this call, and the comparison waits for it on the GPU. With a mark
// (aji_d3d11_mark, taken by the caller after both frames were written) it
// waits for that value only, so not for later work on the context (NVENC's
// encodes of D3D11 frames). The comparison runs on a COMPUTE queue of its
// own (high priority), not on `queue`: it waits for nothing queued for
// inference there.
// The textures are read through implicit promotion from COMMON to
// COPY_SOURCE (decaying back at the end of the submission) rather than
// explicit transitions, so this queue never changes a frame's state under
// the inference queue. Uses its own staging and accumulator, apart from
// the chain's: any time after aji_create, configured or not.
static int frame_diff(aji_ctx *c, const aji_frame *a, const aji_frame *b,
                      aji_frame_diff_result *out, uint64_t mark)
{
    if (!c || !a || !b || !out)
        return AJI_ERR;
    if (mark > c->fence_val) {
        c->set_error("aji_frame_diff_marked: mark %llu was not issued by "
                     "this context", (unsigned long long)mark);
        return AJI_ERR;
    }
    const int fmt = a->format;
    if (fmt != AJI_FMT_NV12 && fmt != AJI_FMT_P010 && fmt != AJI_FMT_RGB10A2) {
        c->set_error("aji_frame_diff: unsupported format %d", fmt);
        return AJI_ERR_FORMAT;
    }
    if (b->format != fmt) {
        c->set_error("aji_frame_diff requires matching formats");
        return AJI_ERR_FORMAT;
    }
    const bool rgb = fmt == AJI_FMT_RGB10A2;
    if (a->width < 1 || a->height < 1 || b->width != a->width ||
        b->height != a->height || (!rgb && ((a->width | a->height) & 1))) {
        c->set_error("aji_frame_diff dims %dx%d vs %dx%d", a->width,
                     a->height, b->width, b->height);
        return AJI_ERR_SHAPE;
    }
    if (FAILED(c->dev->GetDeviceRemovedReason())) {
        diagnose_device(c, "aji_frame_diff entry");
        return AJI_ERR;
    }
    auto &F = c->fd;
    if (F.stuck) {
        if (F.fence->GetCompletedValue() < F.val) {
            c->set_error("aji_frame_diff: an earlier comparison never "
                         "finished on the GPU");
            return AJI_ERR;
        }
        F.stuck = false;
    }
    const int w = a->width, h = a->height;
    const int bpp = rgb ? 4 : (fmt == AJI_FMT_P010 ? 2 : 1);

    if (!F.queue) {
        D3D12_COMMAND_QUEUE_DESC qd = {};
        qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
        qd.Flags = D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT;
        if (FAILED(c->dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&F.queue))) ||
            FAILED(c->dev->CreateCommandAllocator(
                D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&F.alloc))) ||
            FAILED(c->dev->CreateCommandList(
                0, D3D12_COMMAND_LIST_TYPE_COMPUTE, F.alloc.Get(), NULL,
                IID_PPV_ARGS(&F.cl))) ||
            FAILED(F.cl->Close()) ||
            FAILED(c->dev->CreateFence(0, D3D12_FENCE_FLAG_NONE,
                                       IID_PPV_ARGS(&F.fence))) ||
            !(F.event = CreateEventA(NULL, FALSE, FALSE, NULL)) ||
            !(F.acc = make_buffer(c->dev.Get(), 33 * 4, false)) ||
            !(F.read = make_readback(c->dev.Get(), 33 * 4))) {
            F.queue.Reset();
            c->set_error("aji_frame_diff: D3D12 setup failed");
            return AJI_ERR;
        }
    }
    const int key[3] = {fmt, w, h};
    if (memcmp(key, F.key, sizeof(key)) != 0) {
        F.key[0] = 0;
        F.pitch = align256((uint32_t)(w * bpp));
        // slack past each plane: root UAVs have no bounds checks, and
        // drivers widen cs_frame_diff's dword loads of a tile row past the
        // plane's end (without it: a page fault right past the last row on
        // the UHD 770, a hang on the RTX 5090, wherever nothing else was
        // mapped after the buffer). At least a whole 8-row tile of rows,
        // so a load widened to the full tile past the last row stays inside.
        const uint64_t slack =
            std::max<uint64_t>(4096, (uint64_t)F.pitch * 8);
        for (int i = 0; i < 2; i++) {
            F.y[i] = make_buffer(c->dev.Get(), (uint64_t)F.pitch * h + slack,
                                 false);
            F.uv[i] = rgb ? nullptr
                          : make_buffer(c->dev.Get(),
                                        (uint64_t)F.pitch * (h / 2) + slack,
                                        false);
            if (!F.y[i] || (!rgb && !F.uv[i])) {
                c->set_error("aji_frame_diff: staging allocation failed");
                return AJI_ERR;
            }
        }
        // weights[n] = scale / n for a tile of n pixels (cs_frame_diff)
        float inv[65] = {0.0f};
        const float scale = aji_frame_diff_scale(fmt);
        for (int n = 1; n <= 64; n++)
            inv[n] = aji_frame_diff_tile_inv(scale, n);
        F.inv = make_buffer(c->dev.Get(), sizeof(inv), true);
        void *m = nullptr;
        D3D12_RANGE none = {0, 0};
        if (!F.inv || FAILED(F.inv->Map(0, &none, &m))) {
            c->set_error("aji_frame_diff: allocation failed");
            return AJI_ERR;
        }
        memcpy(m, inv, sizeof(inv));
        F.inv->Unmap(0, NULL);
        memcpy(F.key, key, sizeof(key));
    }

    // aji_encode compares a few dozen pool textures; anything beyond that
    // starts over (dropping references, never misreading)
    if (F.opened.size() > 256)
        F.opened.clear();
    ID3D12Resource *tex[2];
    for (int i = 0; i < 2; i++) {
        void *t11 = (i ? b : a)->plane[0];
        auto it = F.opened.find(t11);
        if (it == F.opened.end()) {
            decltype(F.opened)::mapped_type o;
            o.tex11 = (IUnknown *)t11;
            if (!(o.res = open_shared_uncached(c, t11)))
                return AJI_ERR;
            it = F.opened.emplace(t11, std::move(o)).first;
        }
        tex[i] = it->second.res.Get();
        const D3D12_RESOURCE_DESC rd = tex[i]->GetDesc();
        const DXGI_FORMAT want = rgb ? DXGI_FORMAT_R10G10B10A2_UNORM
                               : fmt == AJI_FMT_P010 ? DXGI_FORMAT_P010
                                                     : DXGI_FORMAT_NV12;
        if (rd.Format != want || rd.Width < (UINT64)w || rd.Height < (UINT)h) {
            c->set_error("aji_frame_diff: frame %c is a %llux%u texture of "
                         "DXGI format %d, not %dx%d of %d", 'a' + i,
                         (unsigned long long)rd.Width, rd.Height,
                         (int)rd.Format, w, h, (int)want);
            return AJI_ERR_FORMAT;
        }
    }
    const UINT sub[2] = {(UINT)(intptr_t)a->plane[1],
                         (UINT)(intptr_t)b->plane[1]};

    // the frames are ready once the D3D11 work before the mark is done (no
    // mark: the work before this call)
    if (!mark) {
        c->fence_val++;
        c->ctx11_4->Signal(c->fence11.Get(), c->fence_val);
        c->ctx11->Flush();
        mark = c->fence_val;
    }
    F.queue->Wait(c->fence.Get(), mark);

    ID3D12GraphicsCommandList *cl = F.cl.Get();
    if (FAILED(F.alloc->Reset()) || FAILED(cl->Reset(F.alloc.Get(), NULL))) {
        c->set_error("aji_frame_diff: command list reset failed");
        return AJI_ERR;
    }
    cl->SetComputeRootSignature(c->rootsig.Get());
    const int np = rgb ? 1 : 2;
    ID3D12Resource *st[2][2] = {{F.y[0].Get(), F.uv[0].Get()},
                                {F.y[1].Get(), F.uv[1].Get()}};
    D3D12_RESOURCE_BARRIER bs[4] = {};
    UINT nb = 0;
    for (int i = 0; i < 2; i++) {
        for (int p = 0; p < np; p++) {
            copy_plane(c, true, tex[i], sub[i], p, fmt, w, h, st[i][p],
                       F.pitch, cl);
            bs[nb].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            bs[nb].Transition = {st[i][p], 0, D3D12_RESOURCE_STATE_COPY_DEST,
                                 D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
            nb++;
        }
    }
    cl->ResourceBarrier(nb, bs);
    KernArgs z = {};
    z.di[0] = 33;
    if (!dispatch_on(c, cl, K_FILL, false, false, z, NULL, NULL, F.acc.Get(),
                     NULL, NULL, 32, 1, 1)) {
        cl->Close();
        return AJI_ERR;
    }
    {
        D3D12_RESOURCE_BARRIER ub = {};
        ub.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        cl->ResourceBarrier(1, &ub);
    }
    for (int p = 0; p < np; p++) {
        // 4:2:0's second plane is CbCr interleaved at half size
        const int pw = p ? (w + 1) / 2 : w, ph = p ? (h + 1) / 2 : h;
        KernArgs k = {};
        k.di[0] = pw;
        k.di[1] = ph;
        k.di[2] = rgb ? 3 : (p ? 2 : 1);
        k.di[3] = p == 0;
        k.dj[0] = (int)F.pitch;
        k.dj[1] = (int)F.pitch;
        k.dj[2] = rgb ? 2 : (fmt == AJI_FMT_P010 ? 1 : 0);
        if (!dispatch_on(c, cl, K_FRAME_DIFF, false, false, k, NULL,
                         F.inv.Get(), st[0][p], st[1][p], F.acc.Get(),
                         (pw + 7) / 8, (ph + 7) / 8, 1)) {
            cl->Close();
            return AJI_ERR;
        }
    }
    {
        D3D12_RESOURCE_BARRIER tb = {};
        tb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        tb.Transition = {F.acc.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                         D3D12_RESOURCE_STATE_COPY_SOURCE};
        cl->ResourceBarrier(1, &tb);
    }
    cl->CopyBufferRegion(F.read.Get(), 0, F.acc.Get(), 0, 33 * 4);
    if (FAILED(cl->Close())) {
        c->set_error("aji_frame_diff: command list close failed");
        diagnose_device(c, "aji_frame_diff close");
        return AJI_ERR;
    }
    ID3D12CommandList *lists[] = {cl};
    F.queue->ExecuteCommandLists(1, lists);
    F.val++;
    F.queue->Signal(F.fence.Get(), F.val);
    if (F.fence->GetCompletedValue() < F.val) {
        F.fence->SetEventOnCompletion(F.val, F.event);
        // checked again on waking: a comparison that timed out and then
        // finished may have left the (auto-reset) event set
        const ULONGLONG until = GetTickCount64() + 10000;
        while (F.fence->GetCompletedValue() < F.val) {
            const ULONGLONG now = GetTickCount64();
            if (now >= until ||
                WaitForSingleObject(F.event, (DWORD)(until - now)) !=
                    WAIT_OBJECT_0) {
                // the list is still queued: no later call may reset its
                // allocator or touch its buffers before the fence passes it
                F.stuck = true;
                c->set_error("GPU timeout in aji_frame_diff");
                diagnose_device(c, "aji_frame_diff fence wait");
                return AJI_ERR;
            }
        }
    }
    if (FAILED(c->dev->GetDeviceRemovedReason())) {
        diagnose_device(c, "aji_frame_diff");
        return AJI_ERR;
    }

    uint32_t acc[33];
    {
        void *m = nullptr;
        D3D12_RANGE rr = {0, sizeof(acc)};
        if (FAILED(F.read->Map(0, &rr, &m))) {
            c->set_error("aji_frame_diff readback failed");
            return AJI_ERR;
        }
        memcpy(acc, m, sizeof(acc));
        D3D12_RANGE none = {0, 0};
        F.read->Unmap(0, &none);
    }
    memcpy(&out->max_tile, &acc[0], sizeof(float));
    long long sum[16];
    for (int i = 0; i < 16; i++)
        sum[i] = (long long)(int32_t)acc[17 + i] * 65536 + (long long)acc[1 + i];
    aji_frame_diff_regions(w, h, fmt, rgb ? 3 : 1, sum, out->region_mean);
    return AJI_OK;
}

// aji_copy_frame: Vulkan frames only
extern "C" AJI_EXPORT int aji_copy_frame(aji_ctx *c, const aji_frame *in, const aji_frame *out)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->copy_frame(in, out);
#endif
    if (c) c->set_error("aji_copy_frame: Vulkan frames only");
    return AJI_ERR;
}

extern "C" AJI_EXPORT int aji_frame_diff(aji_ctx *c, const aji_frame *a,
                                         const aji_frame *b,
                                         aji_frame_diff_result *out,
                                         void *cu_stream)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->frame_diff(a, b, out);
#endif
    (void)cu_stream;
    return frame_diff(c, a, b, out, 0);
}

extern "C" AJI_EXPORT int aji_frame_diff_marked(aji_ctx *c, const aji_frame *a,
                                                const aji_frame *b,
                                                aji_frame_diff_result *out,
                                                void *cu_stream, uint64_t mark)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->frame_diff(a, b, out);
#endif
    (void)cu_stream;
    return frame_diff(c, a, b, out, mark);
}

// A signal of the shared fence on the caller's D3D11 context, flushed so
// it reaches the GPU now; aji_frame_diff_marked waits for it.
extern "C" AJI_EXPORT uint64_t aji_d3d11_mark(aji_ctx *c)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return 0;
#endif
    if (!c || !c->ctx11_4)
        return 0;
    c->fence_val++;
    c->ctx11_4->Signal(c->fence11.Get(), c->fence_val);
    c->ctx11->Flush();
    return c->fence_val;
}

extern "C" AJI_EXPORT const char *aji_last_error(aji_ctx *c)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return c->vkv->last_error();
#endif
    return c ? c->errbuf : "no context";
}

/* ---------------- D3D11 images (aji.h) ---------------- */

struct aji_d3d11_image {
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D12Resource> res;
    int width = 0, height = 0, format = 0, access = 0;
};

extern "C" AJI_EXPORT int aji_d3d11_caps(aji_ctx *c)
{
#ifdef AJI_VULKAN
    if (c && c->vkv) return 0;  // a Vulkan-frames context takes VkImages
#endif
    return c && c->out_fence11 ? (AJI_D3D11_IMAGES | AJI_D3D11_SHARED) : 0;
}

extern "C" AJI_EXPORT aji_d3d11_image *aji_d3d11_register(aji_ctx *c, void *texture, int access)
{
    if (!c)
        return nullptr;
#ifdef AJI_VULKAN
    if (c->vkv) {
        c->set_error("aji_d3d11_register: a Vulkan-frames context takes VkImages");
        return nullptr;
    }
#endif
    if (!texture || (access != AJI_D3D11_READ && access != AJI_D3D11_WRITE)) {
        c->set_error("aji_d3d11_register: need a texture and AJI_D3D11_READ or _WRITE");
        return nullptr;
    }
    if (!c->out_fence11) {
        c->set_error("aji_d3d11_register: no D3D11 images on this context (the shared output "
                     "fence could not be created)");
        return nullptr;
    }
    auto *tex = (ID3D11Texture2D *)texture;
    D3D11_TEXTURE2D_DESC d{};
    tex->GetDesc(&d);
    int format = 0;
    if (d.Format == DXGI_FORMAT_B8G8R8A8_UNORM) format = AJI_FMT_BGRA8;
    else if (d.Format == DXGI_FORMAT_R8G8B8A8_UNORM) format = AJI_FMT_RGBA8;
    if (!format || d.MipLevels != 1 || d.ArraySize != 1 || d.SampleDesc.Count != 1) {
        c->set_error("aji_d3d11_register: texture must be B8G8R8A8_UNORM or R8G8B8A8_UNORM, "
                     "one mip, one slice, no MSAA (format %d, mips %u, slices %u, samples %u)",
                     (int)d.Format, d.MipLevels, d.ArraySize, d.SampleDesc.Count);
        return nullptr;
    }
    if (!(d.MiscFlags & D3D11_RESOURCE_MISC_SHARED_NTHANDLE)) {
        c->set_error("aji_d3d11_register: on DirectML/Vulkan textures must be created with "
                     "D3D11_RESOURCE_MISC_SHARED | SHARED_NTHANDLE (see aji_d3d11_caps)");
        return nullptr;
    }
    ComPtr<ID3D11Device> tdev;
    tex->GetDevice(&tdev);
    if (tdev.Get() != c->dev11.Get()) {
        c->set_error("aji_d3d11_register: the texture is not on the D3D11 device given to "
                     "aji_create");
        return nullptr;
    }
    auto img = std::make_unique<aji_d3d11_image>();
    img->res = open_shared_uncached(c, texture);
    if (!img->res)
        return nullptr;
    img->tex = tex;
    img->width = (int)d.Width;
    img->height = (int)d.Height;
    img->format = format;
    img->access = access;
    c->images.insert(img.get());
    return img.release();
}

extern "C" AJI_EXPORT void aji_d3d11_unregister(aji_ctx *c, aji_d3d11_image *img)
{
    if (!c || !img || !c->images.erase(img))
        return;
    aji_wait(c, aji_flush(c, nullptr));  // no queued frame may still use it
    c->shared.erase((void *)img->tex.Get());
    delete img;
}

extern "C" AJI_EXPORT int aji_infer_d3d11(aji_ctx *c, aji_d3d11_image *in, aji_d3d11_image *out,
                                          void *cu_stream)
{
    (void)cu_stream;
    if (!c || !in || !out || in == out || !c->images.count(in) || !c->images.count(out))
        return AJI_ERR;
    if (in->access != AJI_D3D11_READ || out->access != AJI_D3D11_WRITE) {
        c->set_error("aji_infer_d3d11: input must be registered for reading, output for writing");
        return AJI_ERR;
    }
    if (!c->active) {
        c->set_error("aji_infer_d3d11 without an active configuration");
        return AJI_ERR;
    }
    if (in->width != c->user_in_w || in->height != c->user_in_h ||
        out->width != c->user_out_w || out->height != c->user_out_h) {
        c->set_error("aji_infer_d3d11: images %dx%d->%dx%d do not match the configured "
                     "%dx%d->%dx%d", in->width, in->height, out->width, out->height,
                     c->user_in_w, c->user_in_h, c->user_out_w, c->user_out_h);
        return AJI_ERR_SHAPE;
    }
    // configure clears the per-pointer cache; the images keep their handles
    c->shared[(void *)in->tex.Get()] = in->res;
    c->shared[(void *)out->tex.Get()] = out->res;
    aji_frame fi{}, fo{};
    fi.width = in->width;
    fi.height = in->height;
    fi.format = in->format;
    fi.plane[0] = in->tex.Get();
    fo.width = out->width;
    fo.height = out->height;
    fo.format = out->format;
    fo.plane[0] = out->tex.Get();
    const int r = aji_infer(c, &fi, &fo, nullptr);
    if (r != AJI_OK)
        return r;
    // D3D11 work the caller issues after this call sees the output: the
    // caller's context waits (on the GPU) for our queue to finish the frame
    static const bool cpu_wait = [] {
        const char *e = getenv("AJI_D3D11_OUT_WAIT");
        return e && !strcmp(e, "cpu");
    }();
    // a removed device may never signal the shared fence: don't leave the
    // caller's context waiting on it
    if (cpu_wait || FAILED(c->dev->GetDeviceRemovedReason()))
        return aji_wait(c, aji_flush(c, nullptr));
    c->out_val++;
    if (FAILED(c->queue->Signal(c->out_fence.Get(), c->out_val)) ||
        FAILED(c->ctx11_4->Wait(c->out_fence11.Get(), c->out_val))) {
        c->set_error("aji_infer_d3d11: output hand-off failed");
        return AJI_ERR;
    }
    return AJI_OK;
}

extern "C" AJI_EXPORT void aji_destroy(aji_ctx **pc)
{
    if (!pc || !*pc)
        return;
    aji_ctx *c = *pc;
#ifdef AJI_VULKAN
    if (c->vkv) {
        c->vkv.reset();
        delete c;
        *pc = nullptr;
        return;
    }
#endif
    for (aji_d3d11_image *img : c->images)
        delete img;
    c->images.clear();
    chain_teardown(c);
#ifdef AJI_VULKAN
    if (c->vk && c->vk_sem)
        ajivk::vkDestroySemaphore(c->vk->device(), c->vk_sem, nullptr);
    c->vk.reset();
#endif
    if (c->mi_dml)
        g_ort->ReleaseMemoryInfo(c->mi_dml);
    if (c->env)
        g_ort->ReleaseEnv(c->env);
    if (c->fence_event)
        CloseHandle(c->fence_event);
    if (c->fd.event)
        CloseHandle(c->fd.event);
    delete c;
    *pc = nullptr;
}

// A context on the caller's Vulkan device, frames as VkImages (aji.h): vk/video.h.
extern "C" AJI_EXPORT aji_ctx *aji_create_vk(const aji_create_params *params, const aji_vk_device *device)
{
#ifdef AJI_VULKAN
    if (!params || params->api_version != AJI_API_VERSION)
        return nullptr;
    std::string why;
    std::unique_ptr<ajivk::VkVideo> v = ajivk::VkVideo::create(params, device, &why);
    if (!v) {
        if (params->log)
            params->log(params->log_opaque, 0, ("Vulkan frames: " + why).c_str());
        return nullptr;
    }
    auto c = std::make_unique<aji_ctx>();
    c->log_fn = params->log;
    c->log_opaque = params->log_opaque;
    c->vkv = std::move(v);
    return c.release();
#else
    (void)params;
    (void)device;
    return nullptr;
#endif
}

extern "C" AJI_EXPORT int aji_stream_policy_version(void)
{
    return 1;
}

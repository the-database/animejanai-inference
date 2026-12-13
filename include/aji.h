/*
 * aji.h — AnimeJaNai inference shim, C ABI (version 9).
 *
 * Boundary between the mpv filter (mingw/gcc world) and the inference
 * backends (MSVC world on Windows). Only C types and opaque handles
 * cross this ABI; CUDA/D3D11 handles are passed as void*.
 *
 * aji.dll itself is a thin dispatcher: it reads the conf's [global]
 * backend key and forwards to the sibling backend library (aji_trt /
 * aji_dml). Frame handles are backend-specific:
 *  - TensorRT: aji_frame.plane[] = CUdeviceptr per plane; cu_stream =
 *    CUstream. d3d11_device is ignored.
 *  - DirectML: aji_frame.plane[0] = ID3D11Texture2D*, plane[1] =
 *    (intptr_t)subresource index; stride[] is ignored; cu_stream is
 *    NULL. d3d11_device is required, and frame textures must be
 *    created with the SHARED + SHARED_NTHANDLE misc flags.
 *  - Vulkan frames (a context from aji_create_vk): aji_frame.plane[0] =
 *    aji_vk_image* (below); plane[1..2], stride[] and cu_stream are
 *    ignored.
 *  - Host frames (a context from plain aji_create on Linux and Android:
 *    aji_vk on libaji's own Vulkan device, aji_qnn): plane[0] = Y and
 *    plane[1] = interleaved CbCr as CPU pointers, stride[0..1] in bytes
 *    (at least a row's bytes); NV12, or P010 as little-endian u16 with
 *    the 10 bits in the high bits. plane[2] and cu_stream are ignored.
 *    Exactly `width` samples per row are read or written, never the
 *    padding. Input planes are read before the call returns; output
 *    planes are written by the time a ticket taken after the call
 *    (aji_flush) completes, maybe from another thread, so keep them valid
 *    and unread until then. RIFE, temporal models, aji_resize and
 *    aji_copy_frame are Vulkan frames only.
 *
 * Two modes:
 *  - conf mode: create with conf_path/model_dir; aji_configure() selects
 *    the active chain for (w, h, fps) per animejanai.conf semantics,
 *    building missing TensorRT engines on first use (trtexec subprocess).
 *  - direct mode: create with engine_path; a single fixed 2x engine
 *    (spike/harness compatibility).
 */

#ifndef AJI_H
#define AJI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  define AJI_EXPORT __declspec(dllexport)
#else
#  define AJI_EXPORT __attribute__((visibility("default")))
#endif

#define AJI_API_VERSION 9

typedef struct aji_ctx aji_ctx;

enum aji_format {
    AJI_FMT_NV12 = 1,   /* 8-bit 4:2:0, interleaved CbCr */
    AJI_FMT_P010 = 2,   /* 10-bit-in-16 (MSB) 4:2:0, interleaved CbCr */
    AJI_FMT_YUV444P16 = 3, /* 16-bit 4:4:4 planar: carries the model's
                              full-resolution chroma. Valid for input and
                              output on CUDA and TensorRT. */
    AJI_FMT_RGB10A2 = 4,   /* packed 10-bit RGB (DXGI R10G10B10A2 / mpv
                              x2bgr10: R in the low 10 bits). D3D11 textures
                              only. Input and output both use packed RGB,
                              preserving full chroma resolution. */
    AJI_FMT_YUV444P10MSB = 5, /* 10-bit-in-16 (MSB) planar 4:4:4, CUDA */
    AJI_FMT_YUV444P12MSB = 6, /* 12-bit-in-16 (MSB) planar 4:4:4, CUDA */
    AJI_FMT_BGRA8 = 7,     /* packed 8-bit B, G, R, A (DXGI B8G8R8A8_UNORM, a
                              captured window). One plane: plane[0], stride[0].
                              Full-range gamma-encoded RGB, fed to the model
                              unchanged; matrix, range and siting are ignored.
                              Alpha is ignored on input and written as 255.
                              aji_infer only; input and output must both be
                              packed (either order). Odd sizes through
                              aji_configure_any. Easiest through the D3D11
                              image calls below, on every Windows backend.
                              CUDA: plane[0] is a CUdeviceptr, plane[0] and
                              stride[0] 4-byte aligned; keep the same buffers
                              from call to call (the chain is replayed as a
                              CUDA graph captured against them; after a few
                              changes of buffer it launches per call).
                              DirectML/Vulkan: plane[0] is the shared
                              ID3D11Texture2D, as for the other formats.
                              Additive, no API_VERSION bump. */
    AJI_FMT_RGBA8 = 8,     /* as AJI_FMT_BGRA8, in R, G, B, A order (DXGI
                              R8G8B8A8_UNORM) */
};

static inline int aji_format_is_packed_rgb(int format)
{
    return format == AJI_FMT_BGRA8 || format == AJI_FMT_RGBA8;
}

static inline int aji_format_is_444(int format)
{
    return format == AJI_FMT_YUV444P16 ||
           format == AJI_FMT_YUV444P10MSB ||
           format == AJI_FMT_YUV444P12MSB;
}

enum aji_matrix {
    AJI_MATRIX_BT601  = 1,
    AJI_MATRIX_BT709  = 2,
    AJI_MATRIX_BT2020 = 3,  /* non-constant luminance */
};

enum aji_range {
    AJI_RANGE_LIMITED = 1,
    AJI_RANGE_FULL    = 2,
};

enum aji_siting {           /* chroma sample position for 4:2:0 */
    AJI_SITING_LEFT    = 1, /* MPEG-2/4/H.264 default */
    AJI_SITING_CENTER  = 2, /* MPEG-1/JPEG */
    AJI_SITING_TOPLEFT = 3, /* common for UHD/HEVC 2020 */
};

enum aji_status {
    AJI_OK          = 0,
    AJI_SCENE       = 1,    /* aji_infer_rife: scene change, no interpolation */
    AJI_ERR         = -1,
    AJI_ERR_SHAPE   = -2,
    AJI_ERR_FORMAT  = -3,
    AJI_ERR_CUDA    = -4,
    AJI_ERR_ENGINE  = -5,
    AJI_ERR_CONF    = -6,
};

typedef void (*aji_log_fn)(void *opaque, int level, const char *msg);

typedef struct aji_create_params {
    uint32_t api_version;     /* AJI_API_VERSION */
    void *cuda_context;       /* CUcontext; NULL = retain primary ctx, dev 0 */

    /* conf mode */
    const char *conf_path;    /* animejanai.conf; NULL = direct mode */
    const char *model_dir;    /* dir with .onnx models + engine cache */
    const char *trtexec;      /* trtexec binary for on-first-play builds */
    const char *trtexec_env;  /* optional env prefix, e.g. "LD_LIBRARY_PATH=..." */
    int slot;                 /* initial slot (1-9, 1001-1003, 1010-1011) */
    const char *rife_model_dir; /* dir with rife_v*.onnx + engine cache;
                                   NULL disables RIFE even if a chain asks */
    int async_build;          /* 0: blocking builds; 1: background builds with
                                 passthrough until aji_poll requests a
                                 reconfigure; 2: cached-only, no builds,
                                 cache writes/deletes or backend fallback.
                                 Query aji_stream_policy_version_for_config
                                 on the dispatcher, or the fixed
                                 aji_stream_policy_version on a backend,
                                 before requesting 2. */
    void *d3d11_device;       /* ID3D11Device* of the caller (the device
                                 the frame textures live on). Required by
                                 the DirectML backend; ignored by
                                 TensorRT. */

    /* direct mode */
    const char *engine_path;
    int max_width, max_height;

    aji_log_fn log;
    void *log_opaque;
} aji_create_params;

typedef struct aji_frame {
    int width, height;        /* luma dimensions */
    int format;               /* enum aji_format */
    int matrix;               /* enum aji_matrix */
    int range;                /* enum aji_range */
    int siting;               /* enum aji_siting */
    void *plane[3];           /* CUdeviceptr: Y, CbCr (4:2:0) or Y, Cb, Cr
                                 (4:4:4). DirectML: plane[0] is the
                                 ID3D11Texture2D*, plane[1] the subresource
                                 index. Host frames: CPU pointers to Y and
                                 CbCr. */
    ptrdiff_t stride[3];      /* bytes */
} aji_frame;

/* Additive policy capability. async_build=2 checks cached engines without
 * starting a builder or deleting incompatible engines. Query before use. */
AJI_EXPORT int aji_stream_policy_version(void);
/* Dispatcher query for the selected configuration (NULL = direct TensorRT).
 * Reports policy support, not runtime/engine availability. No GPU work or
 * backend fallback is performed. The dispatcher's no-argument probe is 0. */
AJI_EXPORT int aji_stream_policy_version_for_config(const char *conf_path);
AJI_EXPORT aji_ctx *aji_create(const aji_create_params *params);

/* Select the slot used by the next aji_configure() (conf mode). */
AJI_EXPORT int aji_set_slot(aji_ctx *c, int slot);

/* Configure for a stream. Conf mode: select the first chain matching
 * (w*h, fps), build/load its engines, allocate buffers; returns 1 and the
 * output dims if a chain is active, 0 if no chain matched (caller handles
 * passthrough). Direct mode: returns 1 with out = scale * in.
 * Engine builds run synchronously (minutes on first play, as today). */
AJI_EXPORT int aji_configure(aji_ctx *c, int w, int h, double fps,
                             int *out_w, int *out_h);

/* aji_configure that also accepts odd sizes, for packed RGB frames
 * (AJI_FMT_BGRA8/RGBA8, aji_infer_d3d11): an odd width or height is padded by
 * repeating the last column/row and cropped from the output; out_w/out_h are
 * the cropped size. YUV frames of an odd size are refused at aji_infer, and odd
 * sizes are refused (AJI_ERR_SHAPE) with a chain that has a resize step.
 * aji_configure itself still refuses odd sizes. Every Windows backend; the
 * dispatcher falls back to aji_configure for a backend without it. Additive,
 * no API_VERSION bump. */
AJI_EXPORT int aji_configure_any(aji_ctx *c, int w, int h, double fps,
                                 int *out_w, int *out_h);

/* Upscale one frame through the configured plan. Enqueues asynchronously
 * (TensorRT: on cu_stream; DirectML: on the shim's D3D12 queue) and may
 * return before the GPU finishes — the output is complete only once a
 * ticket taken after this call completes (see aji_flush). Successive
 * calls are ordered on the same stream/queue, so queuing the next frame
 * before the previous one completes is safe. Frame dims must match the
 * last aji_configure().
 *
 * On DirectML, NV12, P010 and RGB10A2 each require a matching output
 * format. BGRA8 and RGBA8 may use either packed 8-bit order on output.
 * On CUDA and TensorRT, either 4:2:0 input (NV12 or P010) may be written as
 * NV12, P010 or YUV444P16. The backend matrixes and quantizes to the output format. */
AJI_EXPORT int aji_infer(aji_ctx *c, const aji_frame *in,
                         const aji_frame *out, void *cu_stream);

/* Completion tickets (pipelining). aji_flush() places a marker after all
 * work submitted so far and returns its ticket: monotonic, nonzero; 0 is
 * "nothing pending" and always counts as complete. Tickets complete in
 * submission order. cu_stream must be the stream the work was enqueued
 * on (TensorRT; ignored by DirectML). */
AJI_EXPORT uint64_t aji_flush(aji_ctx *c, void *cu_stream);

/* Poll a ticket: 1 complete, 0 pending, <0 error. */
AJI_EXPORT int aji_done(aji_ctx *c, uint64_t ticket);

/* Block until a ticket completes: AJI_OK, or an error on device
 * loss/timeout. */
AJI_EXPORT int aji_wait(aji_ctx *c, uint64_t ticket);

/* Human-readable description of the active configuration, formatted like
 * currentanimejanai.log (info lines, blank line, numbered steps). Valid
 * after aji_configure() until the next configure/destroy. */
AJI_EXPORT const char *aji_current_log(aji_ctx *c);

/* Direct mode: spatial scale of the loaded engine. Conf mode: 0. */
AJI_EXPORT int aji_scale_factor(aji_ctx *c);

/* RIFE interpolation factor of the active chain. Returns 1 and fills
 * num/den if RIFE is active after the last aji_configure(), else 0. */
AJI_EXPORT int aji_rife_factor(aji_ctx *c, int *num, int *den);

/* Dispatcher query, no context: the RIFE factor (as configured, unreduced)
 * of the chain aji_configure(w, h, fps) would activate for these create
 * params (conf_path, model_dir, slot, rife_model_dir), read from the conf
 * alone - no GPU work, no engine builds. Returns 1 and fills num/den if that
 * chain runs RIFE, 0 if it doesn't (or direct mode, or an unreadable conf).
 * Lets an offline caller reject a factor it can't schedule before
 * aji_configure() spends minutes building engines; aji_rife_factor() stays
 * the authority afterwards. Exported by the dispatcher only; additive, no
 * API_VERSION bump. */
AJI_EXPORT int aji_rife_factor_for_config(const aji_create_params *params,
                                          int w, int h, double fps,
                                          int *num, int *den);

/* RIFE ordering of the active chain. Returns 1 if RIFE is active AND runs
 * before the upscale models (interpolating source-resolution frames, which
 * the upscale models then process), else 0 (RIFE inactive, or the default
 * order where it interpolates the already-upscaled frames). When this returns
 * 1, aji_infer_rife() takes source-resolution frame pairs and the caller
 * upscales each interpolated frame with aji_infer(); when 0, the caller
 * upscales first and aji_infer_rife() takes the upscaled pairs. Added without
 * an API_VERSION bump: purely additive, callers built against an older header
 * simply never query it and get the default order. */
AJI_EXPORT int aji_rife_before_upscale(aji_ctx *c);

/* Configure-time query: 1 only when the active RIFE chain opted into
 * chain_N_rife_scene_detect_enhanced=yes (default: no). The caller owns the
 * optional detector and supplies decisions through aji_infer_rife_with_scene.
 * No detector work is performed by this query or by the inference backend.
 * Additive export; callers should resolve it optionally for older libraries. */
AJI_EXPORT int aji_rife_enhanced_scene(aji_ctx *c);

/* Pre-RIFE downscale (rife-first only). When aji_rife_before_upscale() returns
 * 1 and the active chain's first model carries a "resize before upscale", this
 * returns 1 and fills (work_w, work_h): the resolution the caller must
 * downscale source frames to (via aji_resize) BEFORE interpolating + upscaling,
 * so RIFE runs on the smaller frame. The configured RIFE dims and the upscale
 * chain's input dims are then (work_w, work_h), not the source dims. Returns 0
 * when no pre-RIFE downscale is configured (the caller feeds source-resolution
 * frames as before). Valid after aji_configure(). */
AJI_EXPORT int aji_pre_resize(aji_ctx *c, int *work_w, int *work_h);

/* Downscale one source-resolution frame to the work resolution reported by
 * aji_pre_resize() (Spline36, the same resampler as the in-chain resize). `in`
 * dims = configure's source dims; `out` dims = (work_w, work_h); same format in
 * and out. Enqueues like aji_infer (TensorRT: cu_stream; DirectML: the shim's
 * queue). Only meaningful when aji_pre_resize() returned 1. */
AJI_EXPORT int aji_resize(aji_ctx *c, const aji_frame *in,
                          const aji_frame *out, void *cu_stream);

/* Resize one frame between any sizes with the chain's resampler: to fp16
 * RGB, Spline36, back to the frame's format (4:2:0 output subsampled with
 * left siting, like the chain's output). `in` and `out` have the same
 * format (NV12, P010 or YUV444P16), any dims; `out` takes `in`'s matrix and
 * range. For a caller's final resize of aji_infer output or of passthrough
 * frames (aji_encode's --final-resize-*), on the GPU and in the reference
 * pipeline's resize.Spline36. Plans and buffers are kept per size, apart
 * from the chain's. Enqueues on cu_stream like aji_infer. TensorRT backends
 * only: DirectML (and libaji before this call) returns AJI_ERR. Additive, no
 * API_VERSION bump. */
AJI_EXPORT int aji_resize_frame(aji_ctx *c, const aji_frame *in,
                                const aji_frame *out, void *cu_stream);

/* How different two frames are, for a caller deciding whether a frame is
 * the same picture as an earlier one (aji_encode --reuse-held-frames).
 * All values are in 8-bit units: 16-bit containers (P010, the 4:4:4
 * formats) are divided by 256. */
typedef struct aji_frame_diff_result {
    /* The largest mean |b - a| of any 8x8 tile, over all planes: luma, and
     * each chroma component in 8x8 tiles at its own resolution. */
    float max_tile;
    /* The signed mean (b - a) of luma in each region of a 4x4 grid over
     * the frame, row-major (regions follow 8x8 tile edges: about a
     * quarter of the width and height each). A fade moves these together
     * while every tile stays small. */
    float region_mean[16];
} aji_frame_diff_result;

/* Compare frames a and b (same format and dims; any format aji_infer takes
 * as input: on CUDA NV12, P010, YUV444P16, YUV444P10MSB, YUV444P12MSB; on
 * DirectML NV12, P010 and RGB10A2, whose R, G and B count as three
 * components of one plane, divided by 4, regions their mean) and write
 * *out. Both backends give the same values for the same frames. The
 * documented synchronous exception, like aji_infer_rife: the result is a
 * CPU readback, so this returns with *out written. Uses its own scratch,
 * apart from the chain's.
 *  - TensorRT: synchronizes cu_stream. Give it a stream of its own to keep
 *    it from waiting for queued inference (both frames must be complete on
 *    that stream, as for aji_infer).
 *  - DirectML: cu_stream is ignored. Like aji_infer, it reads the frames
 *    after all work queued on the caller's D3D11 immediate context before
 *    the call (a shared-fence signal), on a queue of its own, so it never
 *    waits for queued inference.
 * libaji before this call returns AJI_ERR. Additive, no API_VERSION
 * bump. */
AJI_EXPORT int aji_frame_diff(aji_ctx *c, const aji_frame *a,
                              const aji_frame *b, aji_frame_diff_result *out,
                              void *cu_stream);

/* DirectML: put a mark on the caller's D3D11 immediate context and return
 * it. Signals libaji's shared fence there with the next value (one counter
 * per context, so marks only grow) and flushes the context; the mark has
 * passed once all work queued on the context before this call is done.
 * Take one right after the last write to a frame you will compare (its
 * upload, a copy into it), and pass it to aji_frame_diff_marked. Returns 0
 * on the TensorRT backends and with an aji_dml.dll older than this call.
 * Additive, no API_VERSION bump. */
AJI_EXPORT uint64_t aji_d3d11_mark(aji_ctx *c);

/* aji_frame_diff, but on DirectML it waits only for `mark` to pass, not
 * for everything queued on the D3D11 context before the call. `mark` is
 * the later of the two frames' marks (aji_d3d11_mark after each frame's
 * last write); neither frame may be written again until this returns.
 * That matters where the context carries other long work: NVENC encodes
 * D3D11 frames on it, and a plain aji_frame_diff waits for every encode
 * queued so far (15-18 ms at 4K p7 on an RTX 5090, against 1.5-2.7 ms
 * for marks taken a few frames earlier). mark 0 behaves exactly like
 * aji_frame_diff; a mark this context never issued is AJI_ERR. On the
 * TensorRT backends (and an aji_dml.dll older than this call) the mark is
 * ignored and this is aji_frame_diff, cu_stream included. Additive, no
 * API_VERSION bump. */
AJI_EXPORT int aji_frame_diff_marked(aji_ctx *c, const aji_frame *a,
                                     const aji_frame *b,
                                     aji_frame_diff_result *out,
                                     void *cu_stream, uint64_t mark);

/* ---- D3D11 textures, every Windows backend (additive; no API_VERSION bump).
 * Exported by the dispatcher and aji_trt / aji_trtrtx / aji_dml / aji_vk;
 * resolve optionally. One contract for all of them:
 *
 * Register a caller texture once, then run aji_infer_d3d11 per frame. The
 * texture: an ID3D11Texture2D on the device passed as d3d11_device to
 * aji_create (pass it on every backend; on CUDA it must be on the CUDA
 * device's adapter), one mip, one array slice, no MSAA, format
 * DXGI_FORMAT_B8G8R8A8_UNORM or R8G8B8A8_UNORM (AJI_FMT_BGRA8 / RGBA8), with
 * the sharing flags aji_d3d11_caps asks for. access is AJI_D3D11_READ (an
 * input) or AJI_D3D11_WRITE (an output, previous contents discarded).
 *
 *  - Ordering: D3D11 commands issued on the immediate context before
 *    aji_infer_d3d11 are read by it; commands issued after it returns see the
 *    output. No Flush and no aji_wait is needed for that. (CUDA maps and
 *    unmaps the textures on cu_stream; DirectML/Vulkan flush the immediate
 *    context, signal a fence on it, and queue a GPU wait on it for the
 *    output, so everything queued on that context after the call, from any
 *    thread, waits for the upscale. AJI_D3D11_OUT_WAIT=cpu makes them wait
 *    on the CPU instead, for bisecting a driver.)
 *  - Threading: aji_infer_d3d11 may use the device's immediate context
 *    (DirectML/Vulkan do): call it on the thread that owns the context, or
 *    turn on ID3D11Multithread protection. Register, unregister and configure
 *    don't touch it.
 *  - cu_stream: the CUDA stream on the CUDA backends; ignored elsewhere (NULL).
 *  - aji_flush/aji_wait mean what they do for aji_infer. A caller needs them
 *    only before unregistering, reconfiguring or destroying, or for timing.
 *  - Unregister before releasing the texture (unregister waits for queued
 *    work on DirectML/Vulkan; on CUDA, aji_wait on a ticket taken after the
 *    last aji_infer_d3d11 first).
 *  - Register again after every aji_configure: the dispatcher may move a
 *    context from TensorRT-RTX to TensorRT there; it then releases the old
 *    backend's images, and aji_infer_d3d11 on them returns AJI_ERR.
 *  - aji_destroy releases images still registered; don't use them after it.
 *  - The first call after aji_configure is slow (CUDA: the graph capture;
 *    DirectML/Vulkan: shader compiles). */
typedef struct aji_d3d11_image aji_d3d11_image;
enum { AJI_D3D11_READ = 1, AJI_D3D11_WRITE = 2 };

/* aji_d3d11_caps bits. AJI_D3D11_IMAGES: the image calls work on this
 * context. AJI_D3D11_SHARED: textures MUST be created with
 * D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE
 * (DirectML/Vulkan open them on their D3D12 device); without it they must
 * NOT be shared (CUDA registers plain textures). Query after aji_create. */
enum { AJI_D3D11_IMAGES = 1, AJI_D3D11_SHARED = 2 };
AJI_EXPORT int aji_d3d11_caps(aji_ctx *c);

AJI_EXPORT aji_d3d11_image *aji_d3d11_register(aji_ctx *c, void *texture,
                                               int access);
AJI_EXPORT void aji_d3d11_unregister(aji_ctx *c, aji_d3d11_image *img);

/* aji_infer from one registered texture into another: sizes must match the
 * last aji_configure()/aji_configure_any()'s input and output (the caller's
 * sizes). Enqueues like aji_infer; tickets work the same. */
AJI_EXPORT int aji_infer_d3d11(aji_ctx *c, aji_d3d11_image *in,
                               aji_d3d11_image *out, void *cu_stream);

/* ---- Held-frame reuse: the decision engine (additive; no API_VERSION bump).
 * Exported by the dispatcher (aji.dll / libaji.so) only; resolve optionally.
 * Rule V2. D = aji_frame_diff's max_tile, fade = max |region_mean|, a = anchor
 * (the last upscaled frame), T/F = thresholds. Frame N reuses a's output iff
 *   D(a,N) <= T and fade(a,N) <= F, fewer than max_run reused in a row,
 *   N, N+1, N+2 undamaged and N+1, N+2 exist, and for X in {N+1, N+2} neither
 *     D(a,X) > T and D(N,X) <= T                    (the change starts at N)
 *     D(a,X) > 1.5 * max(D(a,N), D(N,X), 0.5)       (D from the anchor grows)
 * The engine owns the rule state, the comparisons (aji_frame_diff_marked),
 * the counters and the trace. The caller owns all frames, the look-ahead
 * queue and the anchor copy. One handle is one decision point: a chain that
 * decides at several stages uses one per stage. Same thread as c's other
 * calls. */
#define AJI_HELD_RULE_VERSION      2
#define AJI_HELD_THRESHOLD_DEFAULT 2.5f
#define AJI_HELD_FADE_DEFAULT      0.15f
#define AJI_HELD_MAX_RUN_DEFAULT   24

typedef struct aji_held aji_held;

typedef struct aji_held_params {
    uint32_t struct_size;   /* sizeof(aji_held_params) */
    float threshold;        /* T, 8-bit levels (>= 0) */
    float fade_threshold;   /* F (>= 0) */
    int   max_run;          /* reused frames in a row (>= 0) */
} aji_held_params;

#define AJI_HELD_FRAME_DAMAGED (1u << 0)  /* never reused, never compared;
                                            not for aji_held_set_anchor */

typedef struct aji_held_frame {
    aji_frame frame;        /* as for aji_frame_diff; padded surfaces are fine */
    uint64_t  mark;         /* DirectML: aji_d3d11_mark after its last write; 0 = none */
    uint64_t  id;           /* caller's, unique per source frame (a sequence number) */
    uint32_t  flags;        /* AJI_HELD_FRAME_*; other bits must be 0 */
    uint32_t  reserved[3];  /* must be 0 */
} aji_held_frame;

enum aji_held_action { AJI_HELD_UPSCALE = 0, AJI_HELD_REUSE = 1 };

typedef struct aji_held_decision {
    int      action;     /* enum aji_held_action */
    int      run;        /* REUSE: frames reused in a row, this one included */
    uint64_t anchor_id;  /* REUSE: id of the frame given to aji_held_set_anchor */
    int      error;      /* AJI_OK, or the aji_status of a failed comparison:
                            action is UPSCALE, and the engine stays off (every
                            frame UPSCALE, error set) until aji_held_reset;
                            aji_last_error(c) has the text */
    int      reserved[3];
} aji_held_decision;

typedef struct aji_held_stats {
    uint32_t struct_size;   /* sizeof(aji_held_stats) */
    int64_t  seen, reused;          /* decisions; reused / seen = reuse share */
    int64_t  comparisons, compare_ns;
} aji_held_stats;

/* Dispatcher query, no context: whether a player should reuse held frames,
 * from conf_path's [global] reuse_held_frames (yes by default; no/off/false/0
 * turns it off). 1 for NULL, a missing file or an unreadable conf. Players
 * read it when they (re)configure; aji_encode has its own switch
 * (--no-reuse-held-frames) and ignores the key. Additive export (0.30.0):
 * resolve it optionally. */
AJI_EXPORT int aji_reuse_held_frames_for_config(const char *conf_path);
/* The rule version this library implements (AJI_HELD_RULE_VERSION). */
AJI_EXPORT int aji_held_version(void);
/* NULL on bad params, or when c's backend has no aji_frame_diff. Destroy
 * before aji_destroy(c). */
AJI_EXPORT aji_held *aji_held_create(aji_ctx *c, const aji_held_params *p);
/* CSV trace of every comparison (frame,pair,D,16 region means) and decision
 * (frame,reuse|upscale); frame = 0-based count of decisions. path is UTF-8.
 * AJI_ERR if the file can't be opened (the trace before stays). NULL
 * closes. */
AJI_EXPORT int aji_held_set_trace(aji_held *h, const char *path);
/* Decide frame p. n, n2 = the two source frames after it (NULL: not there /
 * caller forces an upscale). Synchronous, up to 5 comparisons. TensorRT: on
 * cu_stream, where p, n, n2 and the anchor must be complete. DirectML: waits
 * for the frames' marks. Descriptors read during the call only. Returns AJI_OK
 * with *out written (also when out->error is set); AJI_ERR, with nothing
 * decided, only for bad args (a NULL, unknown flags, reserved not 0).
 * A change in width, height, format or relevant color tags invalidates
 * the anchor (UPSCALE, no comparison, no error). YUV compares matrix and
 * range, plus chroma siting for 4:2:0. Packed 8-bit RGB ignores all three.
 * UPSCALE drops the anchor. Upscale p and, unless damaged,
 * give a copy to aji_held_set_anchor. REUSE: emit the anchor's output for p. */
AJI_EXPORT int aji_held_decide(aji_held *h, const aji_held_frame *p,
                               const aji_held_frame *n, const aji_held_frame *n2,
                               void *cu_stream, aji_held_decision *out);
/* The frame just upscaled, as a copy (not a decoder surface) the caller
 * keeps valid and unwritten until the engine drops it: the next UPSCALE,
 * set_anchor, reset or destroy. Descriptor is copied. copy->id = source
 * frame's id; copy->mark = the copy's mark. Starts a new run. AJI_ERR for a
 * damaged frame (or bad flags / reserved, as for aji_held_decide). */
AJI_EXPORT int aji_held_set_anchor(aji_held *h, const aji_held_frame *copy);
/* A seek, a discontinuity, or a change of device or context (frames the
 * anchor's descriptor no longer points at): forget anchor, look-ahead cache
 * and run; clear a comparison error. Counters and trace stay. */
AJI_EXPORT void aji_held_reset(aji_held *h);
/* Fills out up to out->struct_size. */
AJI_EXPORT void aji_held_get_stats(aji_held *h, aji_held_stats *out);
AJI_EXPORT void aji_held_destroy(aji_held **h);

/* Async builds: returns 1 (once) when a background engine build finished;
 * the caller should re-run aji_configure, which now finds the engine in
 * the cache (or logs the failure and stays passthrough). Cheap to call
 * per frame. */
AJI_EXPORT int aji_poll(aji_ctx *c);

/* Interpolate between two frames at time point t in (0,1). In the default
 * order the inputs are already-upscaled frames (dims = configure's output
 * dims); when aji_rife_before_upscale() returns 1 they are source-resolution
 * frames (dims = configure's input dims) and the caller upscales the result.
 * Either way the dims must match what the active chain configured. Returns
 * AJI_OK with *out
 * written, or AJI_SCENE if the pair straddles a scene change (out is
 * untouched; emit a duplicate of `a` instead, like the reference
 * pipeline). The documented synchronous exception to the ticket model:
 * the scene-change decision is a CPU readback, so this synchronizes
 * internally and the output is complete on return. */
AJI_EXPORT int aji_infer_rife(aji_ctx *c, const aji_frame *a,
                              const aji_frame *b, double t,
                              const aji_frame *out, void *cu_stream);

/* Optional additive ABI for an isolated scene detector. No existing entry
 * point or structure changes. Query support on the configured dispatcher:
 * older backend libraries can still be used for ordinary interpolation.
 * scene: -1 = built-in detector, 0 = continuous pair, 1 = cut (AJI_SCENE).
 * The caller owns pair identity, timeouts and fallback. A continuous decision
 * explicitly replaces the built-in decision, rather than adding another veto.
 * All normal frame validation, GPU completion and output ownership still apply. */
AJI_EXPORT int aji_rife_scene_supported(aji_ctx *c);
AJI_EXPORT int aji_infer_rife_with_scene(aji_ctx *c, const aji_frame *a,
                              const aji_frame *b, double t,
                              const aji_frame *out, void *cu_stream, int scene);

/* aji_infer_rife_with_scene with the frames' identities: a_id, b_id are the
 * caller's numbers for the source frames (an index or pts; -1: unknown).
 * Equal ids promise equal frame contents within this context until the next
 * aji_configure, which lets the backend keep a frame's work for the next
 * call: in a 2x stream each pair's b is the next pair's a, and a higher
 * factor calls the same pair for several t. Never pass the id of a frame
 * whose contents changed (after a seek, reuse ids only for the same frames).
 * Additive: aji_rife_ids_supported() reports a backend that uses the ids;
 * where it returns 0 this call still works (as aji_infer_rife_with_scene). */
AJI_EXPORT int aji_rife_ids_supported(aji_ctx *c);
AJI_EXPORT int aji_infer_rife_ids(aji_ctx *c, const aji_frame *a, int64_t a_id,
                              const aji_frame *b, int64_t b_id, double t,
                              const aji_frame *out, void *cu_stream, int scene);

/* Temporal (multi-frame) models. A chain model whose input takes T = 2r+1
 * frames (oldest first, the frame to upscale in the middle) is a temporal
 * step: it needs the neighboring source frames, so a chain containing one
 * is driven through aji_ingest + aji_infer_seq instead of aji_infer. A
 * chain may hold several (e.g. a temporal upscale followed by a temporal
 * cleanup): each one's window is made of the previous one's outputs.
 *
 * Returns r after aji_configure(), summed over the chain's temporal steps:
 * 0 when the active chain has none (use aji_infer as before). Both
 * backends; DirectML needs a 4-D [1, T*3, H, W] model input. */
AJI_EXPORT int aji_temporal_radius(aji_ctx *c);

/* Add one source frame to the frame history under a caller-assigned
 * sequence number: consecutive source frames take consecutive numbers (a
 * gap is a missing frame). Ingesting a number already held is a no-op, so
 * callers may ingest ahead freely. The history keeps the last 2r+5 numbers
 * ingested: ingest at most r+4 frames past the next aji_infer_seq center.
 * Input rules are aji_infer's. Enqueues on cu_stream like aji_infer. */
AJI_EXPORT int aji_ingest(aji_ctx *c, const aji_frame *in, uint64_t seq,
                          void *cu_stream);

/* Upscale frame `seq` (which must be ingested) from the window
 * seq-r .. seq+r. Window frames that are not held (stream start, after a
 * reset, end of stream) or lie across a scene cut from the center are
 * replaced by the nearest frame on the center's side. Enqueue/ticket
 * semantics and output rules are aji_infer's. */
AJI_EXPORT int aji_infer_seq(aji_ctx *c, uint64_t seq, const aji_frame *out,
                             void *cu_stream);

/* Forget the frame history (seek / discontinuity). */
AJI_EXPORT void aji_temporal_reset(aji_ctx *c);

AJI_EXPORT const char *aji_last_error(aji_ctx *c);

AJI_EXPORT void aji_destroy(aji_ctx **c);

/* ---- Vulkan frames (additive: no AJI_API_VERSION bump) ----
 *
 * A context on the caller's Vulkan device (mpv with gpu-api=vulkan and
 * hwdec=vulkan: libplacebo's device, FFmpeg's AVVulkanDeviceContext), taking
 * the frames as VkImages on it: the Vulkan native kernels end to end, no copy
 * through another API. Linux has no other Vulkan path; on Windows it is the
 * zero-copy alternative to the D3D11 frames above. Served by aji_vk whatever
 * the conf's backend key says (models without Vulkan kernels can't run on
 * this path: their chain is passed through, with the reason in the log).
 * The handles are void* / uint64_t so this header needs no Vulkan header.
 */
typedef struct aji_vk_device {
    uint32_t struct_size;            /* sizeof(aji_vk_device) */
    void *get_instance_proc_addr;    /* PFN_vkGetInstanceProcAddr the device came from */
    void *instance;                  /* VkInstance */
    void *physical_device;           /* VkPhysicalDevice */
    void *device;                    /* VkDevice */
    void *queue;                     /* VkQueue libaji submits to: compute-capable */
    uint32_t queue_family, queue_index;
    /* the queue's lock, when other threads submit to it too (FFmpeg's
       AVVulkanDeviceContext.lock_queue): held around each submit; NULL: none */
    void (*lock_queue)(void *opaque, uint32_t queue_family, uint32_t queue_index);
    void (*unlock_queue)(void *opaque, uint32_t queue_family, uint32_t queue_index);
    void *lock_opaque;
    /* what the device was created with: libaji picks its kernels from these
       (cooperative matrices need VK_KHR_cooperative_matrix and the feature) */
    const char *const *enabled_extensions;
    uint32_t num_enabled_extensions;
    const void *enabled_features;    /* the VkPhysicalDeviceFeatures2 chain */
} aji_vk_device;

/* One frame on the caller's device: aji_frame.plane[0] of a Vulkan-frames
 * context. A 4:2:0 frame is one multi-planar image (NV12:
 * VK_FORMAT_G8_B8R8_2PLANE_420_UNORM, P010: G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
 * or G16_B16R16_2PLANE_420_UNORM), created with TRANSFER_SRC (input) or
 * TRANSFER_DST (output) usage, CONCURRENT or EXCLUSIVE sharing (FFmpeg's
 * Vulkan frames are CONCURRENT when it uses more than one queue family).
 * Synchronisation is FFmpeg's AVVkFrame rule: libaji's work waits for
 * semaphore to reach value, signals value + 1 and writes value + 1 here, with
 * the layout, access and queue family it leaves the image in; the caller
 * copies them back into its AVVkFrame.
 * Queue family ownership: queue_family is VK_QUEUE_FAMILY_IGNORED for a
 * CONCURRENT image (or an EXCLUSIVE one used only on aji_vk_device's
 * queue_family); libaji then transfers nothing and leaves it IGNORED. An
 * EXCLUSIVE image owned by another family carries that family here and must
 * have been released by the caller to aji_vk_device's queue_family; libaji
 * acquires it when it reads the image (an output's contents are replaced, so
 * none is needed) and writes back its own family as the owner. */
typedef struct aji_vk_image {
    void *image;                     /* VkImage */
    int32_t layout;                  /* VkImageLayout: in, then as left */
    uint32_t queue_family;           /* owner (VK_QUEUE_FAMILY_IGNORED: none); as left */
    uint64_t access;                 /* VkAccessFlags2 of the last access; as left */
    void *semaphore;                 /* VkSemaphore, timeline */
    uint64_t value;                  /* ready at value; then value + 1 */
} aji_vk_image;

/* Like aji_create (conf mode), on the caller's Vulkan device: params'
 * d3d11_device and cuda_context are ignored. The device must outlive the
 * context. NULL when it can't (aji_vk missing, no kernel family on the device
 * as created: the log says why). */
AJI_EXPORT aji_ctx *aji_create_vk(const aji_create_params *params, const aji_vk_device *device);

/* An exact copy of frame `in` into `out` (same format and dims, every plane),
 * for a caller keeping a frame past its decoder's pool: a held-frame anchor,
 * RIFE's frames without an upscale. Vulkan frames only (a context from
 * aji_create_vk; the images' semaphores as for aji_infer), enqueued like
 * aji_infer (aji_flush's ticket covers it). Other backends, and libaji before
 * this call, return AJI_ERR. Additive, no API_VERSION bump. */
AJI_EXPORT int aji_copy_frame(aji_ctx *c, const aji_frame *in, const aji_frame *out);

#ifdef __cplusplus
}
#endif

#endif /* AJI_H */

/*
 * aji_image.h — still-image super-resolution, C ABI (version 1).
 *
 * The image front-end of libaji, separate from the video ABI in aji.h:
 * no conf slots, chains, fps or YUV. Pixels travel in host memory as
 * 8-bit gray or RGB; tiling, overlap blending and dtype conversion
 * happen inside. Policy (when to upscale, which model, grayscale
 * detection, pre/post resizes) belongs to the caller.
 *
 * Exported by aji.dll / libaji.so, which forwards to the backend chosen
 * at aji_img_create (aji_trt / aji_trtrtx / aji_dml / aji_vk, loaded from
 * its own directory), and by the backend libraries themselves.
 *
 * Models are ONNX files with one NCHW input and one NCHW output
 * (C = 1 or 3), an integer scale, and a dynamic or fixed spatial shape.
 * Each loaded model runs on fixed-size tiles: TensorRT builds one static
 * engine per (model, tile, GPU, TensorRT version), cached on disk;
 * DirectML compiles the tile shape when the model loads.
 *
 * Threading: a context may be used from any thread. TensorRT and
 * TensorRT-RTX run one aji_img_upscale at a time per context, whatever the
 * model: a context's models share one block of GPU working memory, sized to
 * the largest of them, so each model loaded costs little more than its
 * weights. To run in parallel, use one context per thread. DirectML
 * serializes calls per model; different models may run concurrently.
 * (libaji 0.25 and older also ran different models of one TensorRT context
 * concurrently, each with its own working memory.)
 */

#ifndef AJI_IMAGE_H
#define AJI_IMAGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  define AJI_IMG_EXPORT __declspec(dllexport)
#else
#  define AJI_IMG_EXPORT __attribute__((visibility("default")))
#endif

#define AJI_IMAGE_API_VERSION 1

typedef struct aji_img_ctx aji_img_ctx;
typedef struct aji_img_model aji_img_model;

enum aji_img_backend {
    AJI_IMG_TENSORRT = 1,   /* NVIDIA: the native CUDA kernels first, a
                               TensorRT engine for the models they can't
                               run (aji_trt). Without TensorRT (aji_trt
                               can't be loaded), libaji 0.35.1+ serves it
                               with aji_cuda (as AJI_IMG_CUDA) and logs so;
                               models the native kernels can't run then
                               fail to load. */
    AJI_IMG_DIRECTML = 2,   /* Windows only */
    AJI_IMG_TENSORRT_RTX = 3, /* TensorRT for RTX (aji_trtrtx): engines
                                 build in-process in seconds; trtexec and
                                 trtexec_env are ignored. aji.dll builds
                                 from before this value reject it as an
                                 unknown backend. */
    AJI_IMG_VULKAN = 4,     /* libaji's native kernels on Vulkan (aji_vk;
                               in development, built with AJI_VULKAN): every
                               model must lower to them, there is no engine
                               fallback (aji_img_load refuses the rest with
                               the reason). Windows, Linux, Android. aji.dll
                               builds from before this value reject it. */
    AJI_IMG_METAL = 5,      /* native kernels on Metal (aji_metal, macOS and
                               iPadOS; built outside this repo). As Vulkan:
                               every model must lower, no engine fallback.
                               Older libaji builds reject it. */
    AJI_IMG_CUDA = 6,       /* libaji's native kernels on CUDA without
                               TensorRT (aji_cuda; NVIDIA, sm_80+): as
                               Vulkan, every model must run on them (3
                               channels, dynamic input size), no engine
                               fallback; trtexec and trtexec_env are
                               ignored. Older libaji builds reject it. */
    AJI_IMG_QNN = 7,        /* the Hexagon NPU of Snapdragon SoCs through
                               QNN (aji_qnn, Android; built outside this
                               repo). aji_vk serves it when aji_qnn is
                               missing. Older libaji builds reject it. */
};

enum aji_img_status {
    AJI_IMG_OK         = 0,
    AJI_IMG_ERR        = -1,
    AJI_IMG_ERR_ARGS   = -2,  /* bad buffer dims/channels/stride */
    AJI_IMG_NOT_READY  = -3,  /* model still building (or failed) */
    AJI_IMG_CANCELLED  = -4,  /* progress callback asked to stop */
    AJI_IMG_ERR_NO_MEM = -5,  /* device or host allocation failed */
};

enum aji_img_model_state {
    AJI_IMG_STATE_READY    = 0,
    AJI_IMG_STATE_BUILDING = 1,  /* TensorRT engine build queued/running */
    AJI_IMG_STATE_FAILED   = -1, /* see aji_img_last_error */
};

typedef void (*aji_img_log_fn)(void *opaque, int level, const char *msg);

/* Return nonzero to cancel; called between tiles. */
typedef int (*aji_img_progress_fn)(void *opaque, int tiles_done,
                                   int tiles_total);

typedef struct aji_img_device {
    uint64_t id;            /* stable across runs: the PCI domain/bus/
                               device, the same value on both backends
                               on single-PCI-segment (desktop) systems
                               (DirectML falls back to the adapter LUID
                               if Windows reports no address). Pass to
                               aji_img_create. */
    char name[128];
    uint64_t vram_bytes;
    int sm_major, sm_minor; /* CUDA compute capability; 0 for DirectML */
} aji_img_device;

/* Number of usable devices for `backend`, filling up to `max` entries
 * of `out` (which may be NULL). Negative if the backend or its runtime
 * cannot be loaded; AJI_IMG_TENSORRT counts as loaded when aji_cuda serves
 * it (no TensorRT; see AJI_IMG_TENSORRT above), so this is not a test for
 * TensorRT being installed. Each physical GPU is listed once (DirectML skips the
 * adapters Windows adds for virtual displays). DirectML lists the
 * high-performance GPU first (a hybrid laptop's discrete GPU), and that is
 * the device id 0 picks. */
AJI_IMG_EXPORT int aji_img_enum_devices(int backend, aji_img_device *out,
                                        int max);

typedef struct aji_img_create_params {
    uint32_t api_version;     /* AJI_IMAGE_API_VERSION */
    int backend;              /* enum aji_img_backend */
    uint64_t device_id;       /* aji_img_device.id; 0 = first device */
    const char *cache_dir;    /* TensorRT engine/timing cache; NULL = the
                                 model's own directory */
    const char *trtexec;      /* TensorRT: trtexec binary that builds
                                 missing engines; NULL = trtexec next to
                                 the backend library */
    const char *trtexec_env;  /* optional POSIX env prefix for trtexec */
    aji_img_log_fn log;
    void *log_opaque;
} aji_img_create_params;

/* NULL on failure, with the reason in err (if err_size > 0). */
AJI_IMG_EXPORT aji_img_ctx *aji_img_create(const aji_img_create_params *p,
                                           char *err, size_t err_size);

enum aji_img_load_flags {
    /* Build a missing TensorRT engine on a background thread instead of
     * inside aji_img_load: the model comes back BUILDING and becomes READY
     * later (poll aji_img_model_state). For interactive apps that must not
     * stall on a first-use build; the counterpart of the video ABI's
     * aji_create_params.async_build. No effect on DirectML. */
    AJI_IMG_LOAD_ASYNC_BUILD = 1,
    /* TensorRT / TensorRT-RTX, dynamic-shape models: build the engine for
     * any tile shape up to tile_w x tile_h, and split each image into the
     * fewest even tiles of at most that size (sides multiples of 16)
     * instead of fixed full-size tiles pushed flush against the image's
     * edges, which often re-infer most of their area. Infers fewer pixels,
     * but a shape-range engine can run slower per pixel than a fixed-shape
     * one (on an RTX 5090: none on TensorRT, ~30% on TensorRT-RTX), so it
     * is opt-in. The engine is cached separately from the fixed-tile one.
     * Ignored by DirectML and by fixed-shape models. libaji builds before
     * this flag ignore it. */
    AJI_IMG_LOAD_EVEN_TILES = 2,
};

typedef struct aji_img_model_params {
    const char *onnx_path;
    int tile_w, tile_h;  /* input-pixel tile size (with EVEN_TILES, the
                            largest); 0 = 512. Ignored for fixed-shape
                            models (their shape is the tile) */
    int overlap;         /* minimum input-pixel overlap between
                            neighbouring tiles; 0 = 128. Tiles blend
                            across a 16-pixel band at the centre of each
                            overlap, so each output pixel comes from a
                            tile with at least half the overlap of context
                            around it. Below ~128, models that generate
                            texture (e.g. MangaJaNai's screentone) can
                            show seams. */
    int flags;           /* enum aji_img_load_flags */
} aji_img_model_params;

/* Returns a handle, or NULL with the reason in aji_img_last_error(ctx).
 * By default a TensorRT model whose engine is not cached is built here
 * (minutes, once per model/tile/GPU/TensorRT version), so the model is
 * READY on return. With AJI_IMG_LOAD_ASYNC_BUILD it comes back BUILDING
 * instead; background builds run one at a time per context. */
AJI_IMG_EXPORT aji_img_model *aji_img_load(aji_img_ctx *c,
                                           const aji_img_model_params *p);

/* Current state; also advances background builds (cheap to poll). */
AJI_IMG_EXPORT int aji_img_model_state(aji_img_model *m);

typedef struct aji_img_model_info {
    int scale;                /* output = scale * input, both axes */
    int in_channels;          /* the model's own input channels (1 or 3) */
    int out_channels;
    int tile_w, tile_h;       /* effective tile (input pixels) */
    int overlap;
} aji_img_model_info;

/* Valid once the model is READY. */
AJI_IMG_EXPORT int aji_img_model_info_get(aji_img_model *m,
                                          aji_img_model_info *info);

typedef struct aji_img_buffer {
    int width, height;
    int channels;             /* 1 = gray, 3 = RGB (8 bits each) */
    ptrdiff_t stride;         /* bytes per row, >= width * channels */
    uint8_t *data;
} aji_img_buffer;

/* Upscale `in` into `out`. out->width/height must be scale * in's, and
 * out->channels must equal in->channels. A gray input is replicated to
 * a 3-channel model's input on the way in, and channel 0 of the output
 * is kept. Images smaller than the tile are reflect-padded to it.
 * `progress` may be NULL; it must not call into libaji for the same
 * context. Blocks until done. */
AJI_IMG_EXPORT int aji_img_upscale(aji_img_model *m, const aji_img_buffer *in,
                                   const aji_img_buffer *out,
                                   aji_img_progress_fn progress, void *opaque);

AJI_IMG_EXPORT void aji_img_release(aji_img_model **m);

/* Last error on this context (thread-unsafe snapshot; for diagnostics). */
AJI_IMG_EXPORT const char *aji_img_last_error(aji_img_ctx *c);

/* Releases any models still loaded and stops a running engine build. */
AJI_IMG_EXPORT void aji_img_destroy(aji_img_ctx **c);

/* Frees what the process still holds on a device after every context on
 * it is destroyed: on the CUDA backends, the CUDA context that TensorRT's
 * CUDA runtime keeps until the process exits (a few hundred MB). For a
 * caller that pauses for a while and wants the GPU memory back (MangaJaNai
 * GUI's Pause); a new context afterwards works as before. It resets the
 * device for the whole process, so call it only when nothing else in the
 * process uses CUDA on that device. `device_id` is aji_img_device.id (0 =
 * first device). 0 on success, and on DirectML, which keeps nothing;
 * negative if a context on the device is still open, or it isn't found.
 * Added in libaji 0.24.0 without an API version change: probe for the
 * symbol. */
AJI_IMG_EXPORT int aji_img_release_device(int backend, uint64_t device_id);

/* GPU memory, for a caller that sizes tiles to fit. Byte counts. */
typedef struct aji_img_memory {
    uint64_t device_free;   /* what this process can still allocate on the
                               context's device now (CUDA: free memory;
                               DirectML: the OS's budget for this process
                               minus what it uses). On Windows neither
                               counts other processes' memory, which WDDM
                               pages out to make room, slowly: NVML's
                               free memory does */
    uint64_t device_total;
    /* Shared CUDA activation buffer sized for the largest loaded model
     * that uses it. DirectML reports zero. */
    uint64_t ctx_activations;
    /* GPU tiling scratch in bytes (zero on DirectML). For the CUDA tiler,
     * W x H is the input page, C is its channel count, s is the scale,
     * and OW = W*s, OH = H*s. Let nx and ny be the tile column and row
     * counts after overlap, and tw x th the actual input tile dimensions
     * selected for this page (which can shrink with EVEN_TILES).
     * One tile needs only img = W*H*C and rows = OW*OH*C bytes.
     * For multiple tiles, let cw = min(W,tw)*s and rh = min(H,th)*s.
     * The five buffer sizes in bytes are
     *   img  = W*H*C       (packed input page)
     *   band = 4*OW*rh*C   (FP32 blend band)
     *   rows = OW*rh*C     (packed output rows)
     *   wx   = 4*nx*cw     (horizontal FP32 weights)
     *   wy   = 4*ny*rh     (vertical FP32 weights)
     * The context retains the largest capacity each buffer has needed so
     * far. ctx_scratch reports their sum, including after smaller pages. */
    uint64_t ctx_scratch;
    /* With a READY model (else 0): */
    uint64_t model_weights;     /* its weights (an estimate on DirectML) */
    uint64_t model_activations; /* the activation memory its tile needs
                                   (with EVEN_TILES, its largest tile); on
                                   the CUDA backends held in the shared
                                   buffer above, not by the model, except
                                   for a model on native kernels */
    uint64_t model_buffers;     /* its tile input/output buffers */
    int activations_shared;     /* 1 if model_activations is in
                                   ctx_activations (CUDA), 0 if the model
                                   holds them itself (DirectML, and a model
                                   on native kernels, which allocates them
                                   for its tile size) */
} aji_img_memory;

/* Fills `out` for the context's device and, if `m` is not NULL, that
 * model; activations and buffers scale with the tile's area, so a caller
 * can predict another tile size's from one loaded model. AJI_IMG_OK, or
 * negative. Added in libaji 0.28.0 without an API version change: probe for
 * the symbol. */
AJI_IMG_EXPORT int aji_img_memory_get(aji_img_ctx *c, aji_img_model *m,
                                      aji_img_memory *out);

/* Whether aji_img_load with `p` would run the model on native kernels (no
 * TensorRT engine to build; CUDA backends from sm_80, src/native), and its
 * memory there, without loading it: builds the native model at p's tile,
 * fills `out` as aji_img_memory_get would with it loaded (model_activations
 * its own buffers for the tile, activations_shared 0), and frees it again;
 * device_free leaves it out. AJI_IMG_OK if it would; AJI_IMG_ERR if
 * aji_img_load would build an engine instead (aji_img_last_error says why)
 * or the backend has no native kernels (DirectML, with no message). Takes about as long as a
 * native load (seconds) and builds nothing. For a caller that sizes tiles
 * before a model's memory is known: a native model measured this way needs
 * no guess. Added in libaji 0.29.0 without an API version change: probe for
 * the symbol. */
AJI_IMG_EXPORT int aji_img_native_probe(aji_img_ctx *c, const aji_img_model_params *p,
                                        aji_img_memory *out);

#ifdef __cplusplus
}
#endif

#endif

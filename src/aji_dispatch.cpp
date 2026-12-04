/*
 * aji_dispatch.cpp — the aji.dll the mpv filter loads.
 *
 * Thin dispatcher honoring animejanai.conf's [global] backend key
 * (3.3.x semantics: case-insensitive; "directml" -> DML, "ncnn" -> DML
 * with a warning (NCNN is retired; DirectML serves its audience),
 * "tensorrt-rtx" (also "tensorrt_rtx", "trt-rtx", "trtrtx") -> TensorRT
 * for RTX, "vulkan" (also "vk") -> aji_vk, "metal" (also "mtl") -> aji_metal
 * (macOS; built outside this repo, no fallback when it's missing), "qnn"
 * (also "npu", "htp") -> aji_qnn (the Hexagon NPU on Android; built outside
 * this repo, aji_vk when it's missing, the device has no HTP or a model won't
 * run on it), anything
 * else incl. "cuda" (also "cuda-native"), absent or no conf -> aji_trt: the
 * CUDA native kernels first, TensorRT for the models they can't run;
 * "TensorRT" is the legacy name for that). Loads the sibling backend library
 * (aji_trt / aji_trtrtx / aji_cuda / aji_dml / aji_vk / aji_metal / aji_qnn) from its
 * own directory and forwards the whole C ABI. Keeps nvinfer/onnxruntime out
 * of the process until the chosen backend actually needs them. When aji_trt
 * can't be loaded (no TensorRT), a conf context loads aji_cuda instead: the
 * same frames from the native kernels, and no TensorRT for the rest.
 */

#include "aji.h"
#include "aji_conf.h"
#include "core/fileio.h"
#include "core/runtime_packs.h"

#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <memory>
#include <set>
#include <string>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  define NOMINMAX
#  include <windows.h>
typedef HMODULE aji_lib;
#else
#  include <dlfcn.h>
#  include <libgen.h>
typedef void *aji_lib;
#endif

struct aji_backend {
    aji_lib lib;
    aji_ctx *(*create)(const aji_create_params *);
    int (*set_slot)(aji_ctx *, int);
    int (*configure)(aji_ctx *, int, int, double, int *, int *);
    int (*configure_any)(aji_ctx *, int, int, double, int *, int *);  // optional
    int (*infer)(aji_ctx *, const aji_frame *, const aji_frame *, void *);
    uint64_t (*flush)(aji_ctx *, void *);
    int (*done)(aji_ctx *, uint64_t);
    int (*wait)(aji_ctx *, uint64_t);
    const char *(*current_log)(aji_ctx *);
    int (*scale_factor)(aji_ctx *);
    int (*rife_factor)(aji_ctx *, int *, int *);
    int (*rife_before_upscale)(aji_ctx *);
    int (*rife_enhanced_scene)(aji_ctx *);
    int (*pre_resize)(aji_ctx *, int *, int *);
    int (*resize)(aji_ctx *, const aji_frame *, const aji_frame *, void *);
    int (*resize_frame)(aji_ctx *, const aji_frame *, const aji_frame *, void *);
    int (*copy_frame)(aji_ctx *, const aji_frame *, const aji_frame *);
    int (*frame_diff)(aji_ctx *, const aji_frame *, const aji_frame *,
                      aji_frame_diff_result *, void *);
    int (*frame_diff_marked)(aji_ctx *, const aji_frame *, const aji_frame *,
                             aji_frame_diff_result *, void *, uint64_t);
    uint64_t (*d3d11_mark)(aji_ctx *);
    int (*d3d11_caps)(aji_ctx *);  // optional
    aji_d3d11_image *(*d3d11_register)(aji_ctx *, void *, int);
    void (*d3d11_unregister)(aji_ctx *, aji_d3d11_image *);
    int (*infer_d3d11)(aji_ctx *, aji_d3d11_image *, aji_d3d11_image *, void *);
    int (*poll)(aji_ctx *);
    int (*infer_rife)(aji_ctx *, const aji_frame *, const aji_frame *,
                      double, const aji_frame *, void *);
    int (*infer_rife_with_scene)(aji_ctx *, const aji_frame *, const aji_frame *,
                      double, const aji_frame *, void *, int);
    int (*infer_rife_ids)(aji_ctx *, const aji_frame *, int64_t, const aji_frame *, int64_t, double, const aji_frame *, void *, int);
    int (*temporal_radius)(aji_ctx *);
    int (*ingest)(aji_ctx *, const aji_frame *, uint64_t, void *);
    int (*infer_seq)(aji_ctx *, uint64_t, const aji_frame *, void *);
    void (*temporal_reset)(aji_ctx *);
    const char *(*last_error)(aji_ctx *);
    void (*destroy)(aji_ctx **);
};

/* aji_create_params with owned strings, to re-create a context on another
 * backend (the TensorRT-RTX -> TensorRT and QNN -> Vulkan fallbacks). */
struct saved_params {
    aji_create_params p;
    std::string conf_path, model_dir, trtexec, trtexec_env, rife_model_dir,
        engine_path;

    explicit saved_params(const aji_create_params &in) : p(in)
    {
        keep(&p.conf_path, &conf_path);
        keep(&p.model_dir, &model_dir);
        keep(&p.trtexec, &trtexec);
        keep(&p.trtexec_env, &trtexec_env);
        keep(&p.rife_model_dir, &rife_model_dir);
        keep(&p.engine_path, &engine_path);
    }
    saved_params(const saved_params &) = delete;

private:
    static void keep(const char **field, std::string *store)
    {
        if (*field) {
            *store = *field;
            *field = store->c_str();
        }
    }
};

/* A backend a context moves to when its own can't build or run an engine. */
struct fallback {
    const char *from, *to, *to_stem;
};
static const fallback kRtxToTrt = {"TensorRT-RTX", "TensorRT", "aji_trt"};
static const fallback kQnnToVk = {"QNN", "Vulkan", "aji_vk"};

/* The dispatcher's aji_ctx wraps the backend's. */
struct aji_ctx {
    aji_backend be;
    aji_ctx *inner;
    // A conf context that can move to another backend when an engine won't
    // build or run: TensorRT-RTX to TensorRT, QNN to Vulkan (once, then stay).
    // Null for every other context.
    const struct fallback *fb = nullptr;
    std::unique_ptr<saved_params> params;
    int slot = 1;
    // aji_d3d11_register's images, so a backend change can release them
    std::set<aji_d3d11_image *> images;
};

// The dispatcher's image handle: the backend's, or null once the backend that
// registered it is gone (the caller must register again).
struct aji_d3d11_image {
    aji_d3d11_image *inner;
};

static void drop_images(aji_ctx *c)
{
    for (aji_d3d11_image *img : c->images) {
        if (img->inner && c->be.d3d11_unregister)
            c->be.d3d11_unregister(c->inner, img->inner);
        img->inner = nullptr;
    }
}

static void logf_to(aji_log_fn log, void *opaque, int level,
                    const char *fmt, ...)
{
    if (!log)
        return;
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    log(opaque, level, buf);
}

using ajicore::own_dir;

static aji_lib lib_open(const std::string &path)
{
#ifdef _WIN32
    /* full path + search-own-dir flags so the backend's dependencies
     * (nvinfer_*, onnxruntime, DirectML) resolve from the same dir */
    /* wide: `path` is UTF-8, which the ANSI call would misread in a host
     * without a UTF-8 manifest (mpv.net) on a non-ASCII install path */
    return LoadLibraryExW(ajicore::widen_utf8(path).c_str(), NULL,
                          LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                          LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
#else
    return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

static void *lib_sym(aji_lib lib, const char *name)
{
#ifdef _WIN32
    return (void *)GetProcAddress(lib, name);
#else
    return dlsym(lib, name);
#endif
}

static void lib_close(aji_lib lib)
{
#ifdef _WIN32
    FreeLibrary(lib);
#else
    dlclose(lib);
#endif
}

static bool load_backend(const char *stem, aji_backend *be,
                         std::string *err, std::string *packs = nullptr)
{
    /* aji-runtime.json: the backend's TensorRT runtime comes from the
     * shared runtime packs; load it first, by full path */
    std::string loaded;
    if (!ajicore::preload_backend_deps(stem, err, &loaded))
        return false;
    if (packs)
        *packs = loaded;
#ifdef _WIN32
    std::string path = own_dir() + "\\" + stem + ".dll";
#elif defined(__APPLE__)
    std::string path = own_dir() + "/lib" + stem + ".dylib";
#else
    std::string path = own_dir() + "/lib" + stem + ".so";
#endif
    be->lib = lib_open(path);
    if (!be->lib) {
#ifdef _WIN32
        *err = path + " failed to load (error " +
               std::to_string(GetLastError()) + ")";
#else
        *err = std::string(dlerror());
#endif
        return false;
    }
#define SYM(field, name) \
    do { \
        *(void **)&be->field = lib_sym(be->lib, name); \
        if (!be->field) { \
            *err = path + ": missing symbol " name; \
            lib_close(be->lib); \
            be->lib = nullptr; \
            return false; \
        } \
    } while (0)
    SYM(create,       "aji_create");
    SYM(set_slot,     "aji_set_slot");
    SYM(configure,    "aji_configure");
    SYM(infer,        "aji_infer");
    SYM(flush,        "aji_flush");
    SYM(done,         "aji_done");
    SYM(wait,         "aji_wait");
    SYM(current_log,  "aji_current_log");
    SYM(scale_factor, "aji_scale_factor");
    SYM(rife_factor,  "aji_rife_factor");
    SYM(rife_before_upscale, "aji_rife_before_upscale");
    SYM(pre_resize,   "aji_pre_resize");
    SYM(resize,       "aji_resize");
    SYM(poll,         "aji_poll");
    SYM(infer_rife,   "aji_infer_rife");
    // Optional: do not make old backends unusable for existing callers.
    *(void **)&be->infer_rife_with_scene = lib_sym(be->lib, "aji_infer_rife_with_scene");
    *(void **)&be->infer_rife_ids = lib_sym(be->lib, "aji_infer_rife_ids");
    *(void **)&be->rife_enhanced_scene = lib_sym(be->lib, "aji_rife_enhanced_scene");
    // Optional too: aji_resize_frame is TensorRT-only (DirectML has none);
    // aji_frame_diff is in every backend since its DirectML port.
    *(void **)&be->resize_frame = lib_sym(be->lib, "aji_resize_frame");
    // aji_copy_frame: Vulkan frames only (aji_vk)
    *(void **)&be->copy_frame = lib_sym(be->lib, "aji_copy_frame");
    *(void **)&be->frame_diff = lib_sym(be->lib, "aji_frame_diff");
    // DirectML only; the forwarders below stand in for the rest
    *(void **)&be->frame_diff_marked = lib_sym(be->lib, "aji_frame_diff_marked");
    *(void **)&be->d3d11_mark = lib_sym(be->lib, "aji_d3d11_mark");
    // odd sizes for packed RGB frames (optional)
    *(void **)&be->configure_any = lib_sym(be->lib, "aji_configure_any");
    // D3D11 images: every Windows backend that has them (optional)
    *(void **)&be->d3d11_caps = lib_sym(be->lib, "aji_d3d11_caps");
    *(void **)&be->d3d11_register = lib_sym(be->lib, "aji_d3d11_register");
    *(void **)&be->d3d11_unregister = lib_sym(be->lib, "aji_d3d11_unregister");
    *(void **)&be->infer_d3d11 = lib_sym(be->lib, "aji_infer_d3d11");
    SYM(temporal_radius, "aji_temporal_radius");
    SYM(ingest,       "aji_ingest");
    SYM(infer_seq,    "aji_infer_seq");
    SYM(temporal_reset, "aji_temporal_reset");
    SYM(last_error,   "aji_last_error");
    SYM(destroy,      "aji_destroy");
#undef SYM
    return true;
}

/* TensorRT that can't be loaded (not installed, or no aji_trt): the CUDA
 * native kernels without it (aji_cuda), for conf contexts (direct mode runs
 * an engine). Not on a load that works and then fails to create: that is
 * CUDA itself as likely, which aji_cuda needs too. Not for an addon's
 * cached-only request, which must not switch backends. `err` is why the
 * TensorRT backend `stem` didn't load; true with *be loaded on aji_cuda. */
static bool load_cuda_instead(const aji_create_params *params, const char *backend,
                              const char *stem, const std::string &err,
                              aji_backend *be, std::string *packs)
{
    if (!params->conf_path || !params->conf_path[0] || params->async_build == 2)
        return false;
    std::string cuda_err;
    aji_backend cuda_be = {};
    if (!load_backend("aji_cuda", &cuda_be, &cuda_err, packs)) {
        logf_to(params->log, params->log_opaque, 3,
                "backend CUDA (aji_cuda): %s", cuda_err.c_str());
        return false;
    }
    logf_to(params->log, params->log_opaque, 2, "backend %s (%s): %s", backend, stem,
            err.c_str());
    logf_to(params->log, params->log_opaque, 1,
            "TensorRT isn't available; using the CUDA native kernels "
            "alone (aji_cuda). Models they can't run will fail.");
    *be = cuda_be;
    return true;
}

extern "C" AJI_EXPORT aji_ctx *aji_create(const aji_create_params *params)
{
    if (!params || params->api_version != AJI_API_VERSION)
        return nullptr;

    /* 3.3.x semantics: backend lives in [global] of animejanai.conf;
     * direct mode (no conf) is the TRT harness path */
    std::string backend = "TensorRT";
    if (params->conf_path) {
        AjiConf conf;
        std::string err;
        if (aji_conf_load(params->conf_path, &conf, &err))
            backend = conf.backend;
        else
            logf_to(params->log, params->log_opaque, 2,
                    "conf parse failed (%s), using TensorRT", err.c_str());
    }

    std::string lower;
    for (char ch : backend)
        lower.push_back((char)tolower((unsigned char)ch));

    // CUDA (also "cuda-native", and the legacy "TensorRT"): aji_trt, the
    // native kernels first and TensorRT for the rest; aji_cuda below when
    // TensorRT can't be loaded.
    const char *stem = "aji_trt";
    if (lower == "tensorrt-rtx" || lower == "tensorrt_rtx" ||
        lower == "trt-rtx" || lower == "trtrtx") {
        stem = "aji_trtrtx";
    } else if (lower == "directml") {
        stem = "aji_dml";
    } else if (lower == "vulkan" || lower == "vk") {
        stem = "aji_vk";
    } else if (lower == "metal" || lower == "mtl") {
        stem = "aji_metal";
    } else if (lower == "qnn" || lower == "npu" || lower == "htp") {
        stem = "aji_qnn";
    } else if (lower == "ncnn") {
        logf_to(params->log, params->log_opaque, 2,
                "backend=NCNN is retired; using DirectML instead");
        stem = "aji_dml";
    }

    const bool rtx = !strcmp(stem, "aji_trtrtx");
    aji_backend be = {};
    std::string err;
    aji_ctx *inner = nullptr;
    std::string packs;
    const bool vk = !strcmp(stem, "aji_vk");
    const bool qnn = !strcmp(stem, "aji_qnn");
    bool loaded = load_backend(stem, &be, &err, &packs);
    if (!loaded && !strcmp(stem, "aji_trt") &&
        load_cuda_instead(params, backend.c_str(), stem, err, &be, &packs)) {
        stem = "aji_cuda";
        backend = "CUDA";
        loaded = true;
    }
    if (!loaded) {
        logf_to(params->log, params->log_opaque, rtx || vk || qnn ? 2 : 0,
                "backend %s (%s): %s", backend.c_str(), stem, err.c_str());
    } else {
        if (!packs.empty())
            logf_to(params->log, params->log_opaque, 3,
                    "runtime packs (aji-runtime.json): %s", packs.c_str());
        logf_to(params->log, params->log_opaque, 3,
                "backend: %s (%s)", backend.c_str(), stem);
        if (params->async_build == 2) {
            auto version = (int (*)(void))lib_sym(be.lib, "aji_stream_policy_version");
            if (!version || version() != 1) {
                logf_to(params->log, params->log_opaque, 0, "AJN_STREAM_POLICY_UNAVAILABLE");
                lib_close(be.lib);
                return nullptr;
            }
        }
        inner = be.create(params);
        if (!inner) {
            lib_close(be.lib);
            be.lib = nullptr;
        }
    }
    // An addon streaming request must not build or switch inference backends.
    if (!inner && params->async_build == 2)
        return nullptr;
#ifdef _WIN32
    if (!inner && vk) {
        // aji_vk missing or failing to start (its error is logged above): keep
        // playing on DirectML. (Models without Vulkan kernels already fall back
        // inside aji_vk, one at a time.)
        logf_to(params->log, params->log_opaque, 1, "Vulkan failed to start; using DirectML instead");
        be = {};
        if (!load_backend("aji_dml", &be, &err)) {
            logf_to(params->log, params->log_opaque, 0, "backend DirectML (aji_dml): %s", err.c_str());
            return nullptr;
        }
        inner = be.create(params);
        if (!inner) {
            lib_close(be.lib);
            return nullptr;
        }
        return new aji_ctx{be, inner, nullptr, nullptr, params->slot};
    }
#endif
    if (!inner && qnn) {
        // aji_qnn missing, or no usable HTP on this device (its error is logged
        // above): run on the GPU with aji_vk.
        logf_to(params->log, params->log_opaque, 1, "QNN failed to start; using Vulkan instead");
        be = {};
        if (!load_backend("aji_vk", &be, &err)) {
            logf_to(params->log, params->log_opaque, 0, "backend Vulkan (aji_vk): %s", err.c_str());
            return nullptr;
        }
        inner = be.create(params);
        if (!inner) {
            lib_close(be.lib);
            return nullptr;
        }
        return new aji_ctx{be, inner, nullptr, nullptr, params->slot};
    }
    if (!inner && rtx) {
        // TensorRT-RTX missing or failing (its error is logged above):
        // keep playing on TensorRT
        logf_to(params->log, params->log_opaque, 1,
                "TensorRT-RTX failed to start; using TensorRT instead");
        be = {};
        if (!load_backend("aji_trt", &be, &err) &&
            !load_cuda_instead(params, "TensorRT", "aji_trt", err, &be, &packs)) {
            logf_to(params->log, params->log_opaque, 0,
                    "backend TensorRT (aji_trt): %s", err.c_str());
            return nullptr;
        }
        inner = be.create(params);
        if (!inner) {
            lib_close(be.lib);
            return nullptr;
        }
        return new aji_ctx{be, inner, nullptr, nullptr, params->slot};
    }
    if (!inner)
        return nullptr;
    aji_ctx *c = new aji_ctx{be, inner, nullptr, nullptr, params->slot};
    // conf mode only: a direct-mode engine is backend-specific anyway
    // not for a streaming addon request (async_build 2): it never switches backends
    if ((rtx || qnn) && params->conf_path && params->async_build != 2) {
        c->fb = rtx ? &kRtxToTrt : &kQnnToVk;
        c->params = std::make_unique<saved_params>(*params);
    }
    return c;
}

/* The context's backend could not build or run an engine (TensorRT-RTX, or a
 * model the HTP can't run on QNN): replace the context with one on the
 * fallback backend, created from the same parameters and slot. The caller then
 * repeats the call that failed. Once only - the fallback is sticky. */
static bool fall_back(aji_ctx *c, const char *what)
{
    const aji_create_params &p = c->params->p;
    const fallback &fb = *c->fb;
    const std::string why = c->be.last_error(c->inner);
    c->fb = nullptr;  // one attempt per context
    aji_backend be = {};
    std::string err;
    aji_ctx *inner = nullptr;
    if (load_backend(fb.to_stem, &be, &err)) {
        aji_create_params np = p;
        np.slot = c->slot;
        inner = be.create(&np);
        if (!inner) {
            lib_close(be.lib);
            err = "aji_create failed";
        }
    }
    if (!inner) {
        logf_to(p.log, p.log_opaque, 1,
                "%s failed (%s: %s) and %s is unavailable (%s); continuing on %s",
                fb.from, what, why.c_str(), fb.to, err.c_str(), fb.from);
        return false;
    }
    logf_to(p.log, p.log_opaque, 1, "%s failed (%s: %s); using %s instead",
            fb.from, what, why.c_str(), fb.to);
    drop_images(c);  // they belong to the backend going away
    c->be.destroy(&c->inner);
    lib_close(c->be.lib);
    c->be = be;
    c->inner = inner;
    c->params.reset();
    return true;
}

/* A context on the caller's Vulkan device (aji.h): always aji_vk, whatever the
 * conf's backend says, since only it takes Vulkan frames. No fallback: DirectML
 * and TensorRT can't take these frames. */
extern "C" AJI_EXPORT aji_ctx *aji_create_vk(const aji_create_params *params, const aji_vk_device *device)
{
    if (!params)
        return nullptr;
    aji_backend be = {};
    std::string err;
    if (!load_backend("aji_vk", &be, &err)) {
        logf_to(params->log, params->log_opaque, 0, "Vulkan frames (aji_vk): %s", err.c_str());
        return nullptr;
    }
    auto create_vk = (aji_ctx * (*)(const aji_create_params *, const aji_vk_device *)) lib_sym(be.lib, "aji_create_vk");
    if (!create_vk) {
        logf_to(params->log, params->log_opaque, 0, "Vulkan frames: this aji_vk has no aji_create_vk");
        lib_close(be.lib);
        return nullptr;
    }
    aji_ctx *inner = create_vk(params, device);
    if (!inner) {
        lib_close(be.lib);
        return nullptr;
    }
    logf_to(params->log, params->log_opaque, 3, "backend: Vulkan frames (aji_vk)");
    return new aji_ctx{be, inner, nullptr, nullptr, params->slot};
}

extern "C" AJI_EXPORT int aji_set_slot(aji_ctx *c, int slot)
{
    int r = c->be.set_slot(c->inner, slot);
    if (r == AJI_OK)
        c->slot = slot;
    return r;
}

extern "C" AJI_EXPORT int aji_configure(aji_ctx *c, int w, int h, double fps,
                                        int *out_w, int *out_h)
{
    int r = c->be.configure(c->inner, w, h, fps, out_w, out_h);
    // An engine that won't build or load (blocking, or after a background
    // build: aji_trtrtx reports that once as an error instead of
    // passthrough; aji_qnn for a model the HTP can't run). Repeat the call
    // either way: on the fallback backend, or - if it can't be loaded - on
    // the same backend again, which then degrades as it does on its own.
    if (r == AJI_ERR_ENGINE && c->fb) {
        fall_back(c, "engine");
        r = c->be.configure(c->inner, w, h, fps, out_w, out_h);
    }
    return r;
}

extern "C" AJI_EXPORT int aji_configure_any(aji_ctx *c, int w, int h, double fps,
                                            int *out_w, int *out_h)
{
    if (!c->be.configure_any)  // a backend without odd sizes: even sizes as usual
        return aji_configure(c, w, h, fps, out_w, out_h);
    int r = c->be.configure_any(c->inner, w, h, fps, out_w, out_h);
    if (r == AJI_ERR_ENGINE && c->fb) {  // as aji_configure
        fall_back(c, "engine");
        r = c->be.configure_any ? c->be.configure_any(c->inner, w, h, fps, out_w, out_h)
                                : c->be.configure(c->inner, w, h, fps, out_w, out_h);
    }
    return r;
}

extern "C" AJI_EXPORT int aji_infer(aji_ctx *c, const aji_frame *in,
                                    const aji_frame *out, void *cu_stream)
{
    return c->be.infer(c->inner, in, out, cu_stream);
}

extern "C" AJI_EXPORT uint64_t aji_flush(aji_ctx *c, void *cu_stream)
{
    return c->be.flush(c->inner, cu_stream);
}

extern "C" AJI_EXPORT int aji_done(aji_ctx *c, uint64_t ticket)
{
    return c->be.done(c->inner, ticket);
}

extern "C" AJI_EXPORT int aji_wait(aji_ctx *c, uint64_t ticket)
{
    return c->be.wait(c->inner, ticket);
}

extern "C" AJI_EXPORT const char *aji_current_log(aji_ctx *c)
{
    return c->be.current_log(c->inner);
}

extern "C" AJI_EXPORT int aji_scale_factor(aji_ctx *c)
{
    return c->be.scale_factor(c->inner);
}

extern "C" AJI_EXPORT int aji_rife_factor(aji_ctx *c, int *num, int *den)
{
    return c->be.rife_factor(c->inner, num, den);
}

extern "C" AJI_EXPORT int aji_reuse_held_frames_for_config(const char *conf_path)
{
    if (!conf_path || !conf_path[0])
        return 1;
    AjiConf conf;
    std::string err;
    if (!aji_conf_load(conf_path, &conf, &err))
        return 1;
    return conf.reuse_held_frames ? 1 : 0;
}

extern "C" AJI_EXPORT int aji_rife_factor_for_config(
    const aji_create_params *params, int w, int h, double fps, int *num,
    int *den)
{
    // Mirrors the backends' aji_configure: the same conf parse and chain
    // selection, and RIFE only with a rife model dir.
    if (!params || !params->conf_path || !params->conf_path[0])
        return 0;
    AjiConf conf;
    std::string err;
    if (!aji_conf_load(params->conf_path, &conf, &err))
        return 0;
    const int slot = params->slot >= 0 ? params->slot : 1;
    const std::string model_dir = params->model_dir ? params->model_dir : ".";
    const AjiChainConf *chain =
        aji_select_chain(conf, slot, model_dir, w, h, fps, nullptr);
    if (!chain || !chain->rife || !params->rife_model_dir ||
        !params->rife_model_dir[0])
        return 0;
    if (num)
        *num = chain->rife_factor_num;
    if (den)
        *den = chain->rife_factor_den;
    return 1;
}

extern "C" AJI_EXPORT int aji_rife_before_upscale(aji_ctx *c)
{
    return c->be.rife_before_upscale(c->inner);
}

extern "C" AJI_EXPORT int aji_rife_enhanced_scene(aji_ctx *c)
{
    return c && c->be.rife_enhanced_scene &&
           c->be.rife_enhanced_scene(c->inner);
}

extern "C" AJI_EXPORT int aji_pre_resize(aji_ctx *c, int *work_w, int *work_h)
{
    return c->be.pre_resize(c->inner, work_w, work_h);
}

extern "C" AJI_EXPORT int aji_resize(aji_ctx *c, const aji_frame *in,
                                     const aji_frame *out, void *cu_stream)
{
    return c->be.resize(c->inner, in, out, cu_stream);
}

extern "C" AJI_EXPORT int aji_resize_frame(aji_ctx *c, const aji_frame *in,
                                           const aji_frame *out, void *cu_stream)
{
    if (!c || !c->be.resize_frame)
        return AJI_ERR;
    return c->be.resize_frame(c->inner, in, out, cu_stream);
}

extern "C" AJI_EXPORT int aji_copy_frame(aji_ctx *c, const aji_frame *in, const aji_frame *out)
{
    if (!c || !c->be.copy_frame)
        return AJI_ERR;
    return c->be.copy_frame(c->inner, in, out);
}

extern "C" AJI_EXPORT int aji_frame_diff(aji_ctx *c, const aji_frame *a,
                                         const aji_frame *b,
                                         aji_frame_diff_result *out,
                                         void *cu_stream)
{
    if (!c || !c->be.frame_diff)
        return AJI_ERR;
    return c->be.frame_diff(c->inner, a, b, out, cu_stream);
}

extern "C" AJI_EXPORT uint64_t aji_d3d11_mark(aji_ctx *c)
{
    if (!c || !c->be.d3d11_mark)
        return 0;
    return c->be.d3d11_mark(c->inner);
}

extern "C" AJI_EXPORT int aji_d3d11_caps(aji_ctx *c)
{
    if (!c || !c->be.d3d11_register)
        return 0;
    // a backend from before the query: only CUDA had the image calls
    return c->be.d3d11_caps ? c->be.d3d11_caps(c->inner) : AJI_D3D11_IMAGES;
}

extern "C" AJI_EXPORT aji_d3d11_image *aji_d3d11_register(aji_ctx *c, void *texture,
                                                          int access)
{
    if (!c || !c->be.d3d11_register)
        return nullptr;
    aji_d3d11_image *inner = c->be.d3d11_register(c->inner, texture, access);
    if (!inner)
        return nullptr;
    auto *img = new aji_d3d11_image{inner};
    c->images.insert(img);
    return img;
}

extern "C" AJI_EXPORT void aji_d3d11_unregister(aji_ctx *c, aji_d3d11_image *img)
{
    if (!c || !img || !c->images.erase(img))
        return;
    if (img->inner && c->be.d3d11_unregister)
        c->be.d3d11_unregister(c->inner, img->inner);
    delete img;
}

extern "C" AJI_EXPORT int aji_infer_d3d11(aji_ctx *c, aji_d3d11_image *in,
                                          aji_d3d11_image *out, void *cu_stream)
{
    if (!c || !c->be.infer_d3d11 || !in || !out)
        return AJI_ERR;
    if (!in->inner || !out->inner)
        return AJI_ERR;  // registered on a backend this context has since left
    return c->be.infer_d3d11(c->inner, in->inner, out->inner, cu_stream);
}

// A backend without marks (TensorRT) needs none: the plain call, with its
// stream. Waiting for everything is always safe, so it also stands in for
// a DirectML backend older than marks.
extern "C" AJI_EXPORT int aji_frame_diff_marked(aji_ctx *c, const aji_frame *a,
                                                const aji_frame *b,
                                                aji_frame_diff_result *out,
                                                void *cu_stream, uint64_t mark)
{
    if (!c)
        return AJI_ERR;
    if (c->be.frame_diff_marked)
        return c->be.frame_diff_marked(c->inner, a, b, out, cu_stream, mark);
    if (!c->be.frame_diff)
        return AJI_ERR;
    return c->be.frame_diff(c->inner, a, b, out, cu_stream);
}

// For aji_held.cpp (not exported): whether c's backend can compare frames
bool aji_dispatch_has_frame_diff(aji_ctx *c)
{
    return c && (c->be.frame_diff || c->be.frame_diff_marked);
}

extern "C" AJI_EXPORT int aji_poll(aji_ctx *c)
{
    return c->be.poll(c->inner);
}

extern "C" AJI_EXPORT int aji_infer_rife(aji_ctx *c, const aji_frame *a,
                                         const aji_frame *b, double t,
                                         const aji_frame *out, void *cu_stream)
{
    return c->be.infer_rife(c->inner, a, b, t, out, cu_stream);
}

extern "C" AJI_EXPORT int aji_rife_scene_supported(aji_ctx *c)
{
    return c && c->be.infer_rife_with_scene;
}

extern "C" AJI_EXPORT int aji_infer_rife_with_scene(aji_ctx *c, const aji_frame *a,
                                         const aji_frame *b, double t,
                                         const aji_frame *out, void *cu_stream,
                                         int scene)
{
    if (!c || scene < -1 || scene > 1)
        return AJI_ERR;
    if (c->be.infer_rife_with_scene)
        return c->be.infer_rife_with_scene(c->inner, a, b, t, out, cu_stream, scene);
    // Default remains callable with an older backend. An explicit decision
    // cannot silently fall back to a different scene detector.
    return scene == -1 ? c->be.infer_rife(c->inner, a, b, t, out, cu_stream) : AJI_ERR;
}

extern "C" AJI_EXPORT int aji_rife_ids_supported(aji_ctx *c)
{
    return c && c->be.infer_rife_ids;
}

extern "C" AJI_EXPORT int aji_infer_rife_ids(aji_ctx *c, const aji_frame *a, int64_t a_id,
                                             const aji_frame *b, int64_t b_id, double t,
                                             const aji_frame *out, void *cu_stream, int scene)
{
    if (!c || scene < -1 || scene > 1)
        return AJI_ERR;
    if (c->be.infer_rife_ids)
        return c->be.infer_rife_ids(c->inner, a, a_id, b, b_id, t, out, cu_stream, scene);
    // an older backend, or one without the reuse: the ids are only a promise, so ignoring them is exact
    return aji_infer_rife_with_scene(c, a, b, t, out, cu_stream, scene);
}

extern "C" AJI_EXPORT int aji_temporal_radius(aji_ctx *c)
{
    return c->be.temporal_radius(c->inner);
}

extern "C" AJI_EXPORT int aji_ingest(aji_ctx *c, const aji_frame *in,
                                     uint64_t seq, void *cu_stream)
{
    return c->be.ingest(c->inner, in, seq, cu_stream);
}

extern "C" AJI_EXPORT int aji_infer_seq(aji_ctx *c, uint64_t seq,
                                        const aji_frame *out, void *cu_stream)
{
    return c->be.infer_seq(c->inner, seq, out, cu_stream);
}

extern "C" AJI_EXPORT void aji_temporal_reset(aji_ctx *c)
{
    c->be.temporal_reset(c->inner);
}

extern "C" AJI_EXPORT const char *aji_last_error(aji_ctx *c)
{
    return c ? c->be.last_error(c->inner) : "no context";
}

extern "C" AJI_EXPORT void aji_destroy(aji_ctx **c)
{
    if (!c || !*c)
        return;
    aji_ctx *ctx = *c;
    drop_images(ctx);
    for (aji_d3d11_image *img : ctx->images)
        delete img;
    ctx->images.clear();
    ctx->be.destroy(&ctx->inner);
    lib_close(ctx->be.lib);
    delete ctx;
    *c = nullptr;
}

extern "C" AJI_EXPORT int aji_stream_policy_version(void)
{
    // No backend has been selected. Callers of the dispatcher must use the
    // config-aware query; backend libraries retain the original fixed probe.
    return 0;
}

extern "C" AJI_EXPORT int aji_stream_policy_version_for_config(const char *path)
{
    std::string backend = "TensorRT";
    if (path) {
        AjiConf conf;
        std::string error;
        if (!aji_conf_load(path, &conf, &error)) return 0;
        backend = conf.backend;
    }
    for (char &ch : backend) ch = (char)tolower((unsigned char)ch);
    // TensorRT-RTX isn't qualified for the cached-only contract; CUDA is
    // aji_trt, as TensorRT
    return backend == "tensorrt-rtx" || backend == "tensorrt_rtx" ||
           backend == "trt-rtx" || backend == "trtrtx" ? 0 : 1;
}

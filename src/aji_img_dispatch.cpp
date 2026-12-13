/*
 * aji_img_dispatch.cpp — the image ABI (aji_image.h) in aji.dll.
 *
 * Forwards to the backend named in aji_img_create_params (aji_trt /
 * aji_trtrtx / aji_cuda / aji_dml / aji_vk / aji_metal / aji_qnn from our own directory), so a consumer loads one library and
 * never links TensorRT or ONNX Runtime. Backend libraries are loaded on
 * first use and stay loaded for the life of the process. AJI_IMG_TENSORRT
 * falls back to aji_cuda (the native CUDA kernels without TensorRT) when
 * aji_trt can't be loaded, as the video dispatcher does, and AJI_IMG_QNN to
 * aji_vk when aji_qnn can't be loaded.
 */

#include "aji_image.h"
#include "core/fileio.h"
#include "core/runtime_packs.h"

#include <cstdio>
#include <mutex>
#include <set>
#include <string>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  define NOMINMAX
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

namespace {

struct ImgBackend {
    bool tried = false;
    std::string err;
    void *lib = nullptr;
    int (*enum_devices)(int, aji_img_device *, int);
    aji_img_ctx *(*create)(const aji_img_create_params *, char *, size_t);
    aji_img_model *(*load)(aji_img_ctx *, const aji_img_model_params *);
    int (*state)(aji_img_model *);
    int (*info)(aji_img_model *, aji_img_model_info *);
    int (*upscale)(aji_img_model *, const aji_img_buffer *,
                   const aji_img_buffer *, aji_img_progress_fn, void *);
    void (*release)(aji_img_model **);
    const char *(*last_error)(aji_img_ctx *);
    void (*destroy)(aji_img_ctx **);
    // optional (libaji 0.24.0): NULL in an older backend
    int (*release_device)(int, uint64_t) = nullptr;
    // optional (libaji 0.28.0)
    int (*memory)(aji_img_ctx *, aji_img_model *, aji_img_memory *) = nullptr;
    // optional (libaji 0.29.0)
    int (*native_probe)(aji_img_ctx *, const aji_img_model_params *, aji_img_memory *) = nullptr;
};

std::mutex g_mu;
ImgBackend g_trt, g_trtrtx, g_dml, g_vk, g_metal, g_cuda, g_qnn;

void *sym(void *lib, const char *name)
{
#ifdef _WIN32
    return (void *)GetProcAddress((HMODULE)lib, name);
#else
    return dlsym(lib, name);
#endif
}

// Resolves the backend for `backend` once; NULL (with *err) if absent.
ImgBackend *backend_for(int backend, std::string *err)
{
    const char *stem = backend == AJI_IMG_TENSORRT     ? "aji_trt"
                     : backend == AJI_IMG_TENSORRT_RTX ? "aji_trtrtx"
                     : backend == AJI_IMG_DIRECTML     ? "aji_dml"
                     : backend == AJI_IMG_VULKAN       ? "aji_vk"
                     : backend == AJI_IMG_METAL        ? "aji_metal"
                     : backend == AJI_IMG_CUDA         ? "aji_cuda"
                     : backend == AJI_IMG_QNN          ? "aji_qnn"
                                                       : nullptr;
    if (!stem) {
        *err = "unknown backend " + std::to_string(backend);
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    ImgBackend &b = backend == AJI_IMG_TENSORRT       ? g_trt
                  : backend == AJI_IMG_TENSORRT_RTX ? g_trtrtx
                  : backend == AJI_IMG_VULKAN       ? g_vk
                  : backend == AJI_IMG_METAL        ? g_metal
                  : backend == AJI_IMG_CUDA         ? g_cuda
                  : backend == AJI_IMG_QNN          ? g_qnn
                                                    : g_dml;
    if (!b.tried) {
        b.tried = true;
        // aji-runtime.json: load the backend's runtime from the shared
        // runtime packs first, by full path
        if (!ajicore::preload_backend_deps(stem, &b.err, nullptr)) {
            *err = b.err;
            return nullptr;
        }
#ifdef _WIN32
        const std::string path = ajicore::own_dir() + "\\" + stem + ".dll";
        // search-own-dir flags so nvinfer/onnxruntime/DirectML resolve
        // from the backend's directory, not PATH
        b.lib = LoadLibraryExW(ajicore::widen_utf8(path).c_str(), NULL,
                               LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                   LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!b.lib)
            b.err = path + " failed to load (error " +
                    std::to_string(GetLastError()) + ")";
#elif defined(__APPLE__)
        const std::string path = ajicore::own_dir() + "/lib" + stem + ".dylib";
        b.lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!b.lib)
            b.err = dlerror();
#else
        const std::string path = ajicore::own_dir() + "/lib" + stem + ".so";
        b.lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!b.lib)
            b.err = dlerror();
#endif
        bool ok = b.lib != nullptr;
#define SYM(field, name) \
        if (ok && !(*(void **)&b.field = sym(b.lib, name))) { \
            b.err = path + ": missing symbol " name " (backend predates the image ABI?)"; \
            ok = false; \
        }
        SYM(enum_devices, "aji_img_enum_devices")
        SYM(create, "aji_img_create")
        SYM(load, "aji_img_load")
        SYM(state, "aji_img_model_state")
        SYM(info, "aji_img_model_info_get")
        SYM(upscale, "aji_img_upscale")
        SYM(release, "aji_img_release")
        SYM(last_error, "aji_img_last_error")
        SYM(destroy, "aji_img_destroy")
#undef SYM
        if (ok)
            *(void **)&b.release_device = sym(b.lib, "aji_img_release_device");
        if (ok)
            *(void **)&b.memory = sym(b.lib, "aji_img_memory_get");
        if (ok)
            *(void **)&b.native_probe = sym(b.lib, "aji_img_native_probe");
        if (!ok)
            b.lib = nullptr;  // leaked handle is harmless; never retried
    }
    if (!b.lib) {
        *err = b.err;
        return nullptr;
    }
    return &b;
}

// The backend that serves `backend`: AJI_IMG_TENSORRT is aji_trt, or aji_cuda
// when aji_trt can't be loaded (no TensorRT); AJI_IMG_QNN is aji_qnn, or aji_vk
// when aji_qnn can't be loaded. *served is the value to pass on (AJI_IMG_CUDA /
// AJI_IMG_VULKAN then) and *first_err why the first choice didn't load.
ImgBackend *serving(int backend, int *served, std::string *err, std::string *first_err = nullptr)
{
    *served = backend;
    ImgBackend *be = backend_for(backend, err);
    if (be || (backend != AJI_IMG_TENSORRT && backend != AJI_IMG_QNN))
        return be;
    const int alt = backend == AJI_IMG_QNN ? AJI_IMG_VULKAN : AJI_IMG_CUDA;
    std::string alt_err;
    ImgBackend *other = backend_for(alt, &alt_err);
    if (!other) {
        *err += std::string(alt == AJI_IMG_VULKAN ? "; aji_vk: " : "; aji_cuda: ") + alt_err;
        return nullptr;
    }
    if (first_err)
        *first_err = *err;
    *served = alt;
    return other;
}

} // namespace

/* Dispatcher handles wrap the backend's. */
struct aji_img_ctx {
    ImgBackend *be;
    aji_img_ctx *inner;
    std::mutex mu;
    std::set<aji_img_model *> models;
};

struct aji_img_model {
    aji_img_ctx *c;
    aji_img_model *inner;
};

extern "C" AJI_IMG_EXPORT int aji_img_enum_devices(int backend,
                                                   aji_img_device *out, int max)
{
    std::string err;
    int served;
    ImgBackend *be = serving(backend, &served, &err);
    return be ? be->enum_devices(served, out, max) : -1;
}

extern "C" AJI_IMG_EXPORT int aji_img_release_device(int backend, uint64_t device_id)
{
    std::string err;
    int served;
    ImgBackend *be = serving(backend, &served, &err);
    if (!be)
        return -1;
    return be->release_device ? be->release_device(served, device_id) : -1;
}

extern "C" AJI_IMG_EXPORT aji_img_ctx *aji_img_create(const aji_img_create_params *p,
                                                      char *err, size_t err_size)
{
    std::string e, first_err;
    int served = 0;
    ImgBackend *be = p ? serving(p->backend, &served, &e, &first_err) : nullptr;
    if (!be) {
        if (err && err_size)
            snprintf(err, err_size, "%s", p ? e.c_str() : "no params");
        return nullptr;
    }
    aji_img_create_params cp = *p;
    if (served != p->backend) {
        cp.backend = served;
        if (p->log && served == AJI_IMG_VULKAN) {
            p->log(p->log_opaque, 2, ("QNN (aji_qnn): " + first_err).c_str());
            p->log(p->log_opaque, 1, "QNN isn't available; using Vulkan (aji_vk) instead.");
        } else if (p->log) {
            p->log(p->log_opaque, 2, ("TensorRT (aji_trt): " + first_err).c_str());
            p->log(p->log_opaque, 1,
                   "TensorRT isn't available; using the CUDA native kernels alone "
                   "(aji_cuda). Models they can't run will fail.");
        }
    }
    aji_img_ctx *inner = be->create(&cp, err, err_size);
    if (!inner)
        return nullptr;
    return new aji_img_ctx{be, inner, {}, {}};
}

extern "C" AJI_IMG_EXPORT aji_img_model *aji_img_load(aji_img_ctx *c,
                                                      const aji_img_model_params *p)
{
    if (!c)
        return nullptr;
    aji_img_model *inner = c->be->load(c->inner, p);
    if (!inner)
        return nullptr;
    auto *m = new aji_img_model{c, inner};
    std::lock_guard<std::mutex> lock(c->mu);
    c->models.insert(m);
    return m;
}

extern "C" AJI_IMG_EXPORT int aji_img_model_state(aji_img_model *m)
{
    return m ? m->c->be->state(m->inner) : AJI_IMG_STATE_FAILED;
}

extern "C" AJI_IMG_EXPORT int aji_img_model_info_get(aji_img_model *m,
                                                     aji_img_model_info *info)
{
    return m ? m->c->be->info(m->inner, info) : AJI_IMG_ERR_ARGS;
}

extern "C" AJI_IMG_EXPORT int aji_img_upscale(aji_img_model *m,
                                              const aji_img_buffer *in,
                                              const aji_img_buffer *out,
                                              aji_img_progress_fn progress,
                                              void *opaque)
{
    return m ? m->c->be->upscale(m->inner, in, out, progress, opaque)
             : AJI_IMG_ERR_ARGS;
}

extern "C" AJI_IMG_EXPORT void aji_img_release(aji_img_model **pm)
{
    if (!pm || !*pm)
        return;
    aji_img_ctx *c = (*pm)->c;
    {
        std::lock_guard<std::mutex> lock(c->mu);
        c->models.erase(*pm);
    }
    c->be->release(&(*pm)->inner);
    delete *pm;
    *pm = nullptr;
}

extern "C" AJI_IMG_EXPORT const char *aji_img_last_error(aji_img_ctx *c)
{
    return c ? c->be->last_error(c->inner) : "no context";
}

extern "C" AJI_IMG_EXPORT void aji_img_destroy(aji_img_ctx **pc)
{
    if (!pc || !*pc)
        return;
    // The backend destroys its models. Only their dispatcher handles remain.
    (*pc)->be->destroy(&(*pc)->inner);
    for (auto *m : (*pc)->models)
        delete m;
    delete *pc;
    *pc = nullptr;
}

extern "C" AJI_IMG_EXPORT int aji_img_memory_get(aji_img_ctx *c, aji_img_model *m,
                                                 aji_img_memory *out)
{
    if (!c || (m && m->c != c))
        return AJI_IMG_ERR_ARGS;
    if (!c->be->memory)
        return AJI_IMG_ERR;
    return c->be->memory(c->inner, m ? m->inner : nullptr, out);
}

extern "C" AJI_IMG_EXPORT int aji_img_native_probe(aji_img_ctx *c, const aji_img_model_params *p,
                                                   aji_img_memory *out)
{
    if (!c || !out)
        return AJI_IMG_ERR_ARGS;
    if (!c->be->native_probe)  // DirectML, or a backend from before 0.29.0: no native kernels
        return AJI_IMG_ERR;
    return c->be->native_probe(c->inner, p, out);
}

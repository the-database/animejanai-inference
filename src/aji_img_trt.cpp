/*
 * aji_img_trt — TensorRT implementation of the image ABI (aji_image.h),
 * compiled into aji_trt alongside the video front-end.
 *
 * One static engine per (model, tile, GPU, TensorRT version), cached via
 * the core's engine naming; missing engines build with trtexec, inside
 * aji_img_load unless AJI_IMG_LOAD_ASYNC_BUILD. With
 * AJI_IMG_LOAD_EVEN_TILES the engine takes any tile shape from MIN_TILE up
 * to the tile, and each image is split into even tiles (core/tiling's
 * even_origins), its shape set on the context per image; the host path
 * (AJI_IMG_CPU_TILING) still runs fixed full-size tiles. Tiling runs on the GPU
 * (upscale_gpu + core/tiling_gpu): the image is uploaded once, and tiles
 * are cut out, run and blended on the model's stream in the engine's own
 * I/O dtype (fp32/fp16/bf16), so the GPU is not left waiting on the host.
 * The output is bit-identical to core/tiling's host path, which
 * AJI_IMG_CPU_TILING=1 selects instead (pinned staging, one tile at a time).
 * AJI_IMG_PROFILE=1 prints a timing line per image to stderr.
 *
 * Also built into aji_trtrtx (AJI_TRTRTX) as the AJI_IMG_TENSORRT_RTX
 * backend: engines then build in-process (core/trt_engine). And into
 * aji_cuda (AJI_NO_TRT) as AJI_IMG_CUDA: native kernels only, no engines;
 * aji_img_load refuses a model they can't run, with why.
 */

#include <algorithm>
#include "native/conv.h"
#include "native/imgnet.h"
#include "native/allocation_count.h"
#include "native/guard.h"
#include "native/onnx_graph.h"
#include <chrono>
#include <cstdarg>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#ifndef AJI_NO_TRT
#include <NvInfer.h>
#endif

#include "aji_image.h"
#include "onnx_shape.h"
#include "core/env_switch.h"
#include "core/fileio.h"
#include "core/half.h"
#include "core/half_array.h"
#include "core/tiling.h"
#include "core/tiling_gpu.h"
#ifdef AJI_NO_TRT
#include "core/cuda_util.h"
#else
#include "core/trt_engine.h"
#endif

namespace fs = std::filesystem;
using namespace ajicore;

#ifdef AJI_TEST_SINGLE_TILE_OUTPUT
extern bool aji_test_force_tile_blend;
extern unsigned aji_test_tile_graph_launches;
#endif

#ifdef AJI_NO_TRT
#define AJI_IMG_THIS_BACKEND AJI_IMG_CUDA
#define AJI_TRT_PRODUCT "TensorRT"
// aji_cuda: no engines (every model runs on the native kernels)
struct ModelEngine {};
struct TrtLogger {
    log_fn fn = nullptr;
    void *opaque = nullptr;
};
#elif defined(AJI_TRTRTX)
#define AJI_IMG_THIS_BACKEND AJI_IMG_TENSORRT_RTX
#else
#define AJI_IMG_THIS_BACKEND AJI_IMG_TENSORRT
#endif

namespace {

// Static tile engines: builder level 3 keeps first-use builds short; the
// shape flags are added per model when its ONNX input is dynamic.
const char *IMG_ENGINE_SETTINGS = "--builderOptimizationLevel=3 --skipInference";

uint64_t pci_id(const cudaDeviceProp &p)
{
    // nonzero by construction, so 0 can mean "first device"
    return (1ull << 63) | ((uint64_t)(uint32_t)p.pciDomainID << 32) |
           ((uint64_t)(uint32_t)p.pciBusID << 8) | (uint64_t)(p.pciDeviceID & 0xff);
}

size_t dtype_size(GpuDtype t)
{
    return t == GpuDtype::F32 ? 4 : 2;
}

#ifndef AJI_NO_TRT
// An engine I/O type as the tiling's; false unless fp32, fp16 or bf16.
bool from_trt(nvinfer1::DataType t, GpuDtype *out)
{
    switch (t) {
    case nvinfer1::DataType::kFLOAT: *out = GpuDtype::F32; return true;
    case nvinfer1::DataType::kHALF: *out = GpuDtype::F16; return true;
    case nvinfer1::DataType::kBF16: *out = GpuDtype::BF16; return true;
    default: return false;
    }
}
#endif

void pack(const float *src, void *dst, size_t n, GpuDtype t)
{
    if (t == GpuDtype::F32) {
        memcpy(dst, src, n * 4);
    } else if (t == GpuDtype::F16) {
        f32_to_f16_array(src, static_cast<uint16_t *>(dst), n);
    } else {
        uint16_t *d = (uint16_t *)dst;
        for (size_t i = 0; i < n; i++)
            d[i] = f32_to_bf16(src[i]);
    }
}

void unpack(const void *src, float *dst, size_t n, GpuDtype t)
{
    if (t == GpuDtype::F32) {
        memcpy(dst, src, n * 4);
    } else if (t == GpuDtype::F16) {
        f16_to_f32_array(static_cast<const uint16_t *>(src), dst, n);
    } else {
        const uint16_t *s = (const uint16_t *)src;
        for (size_t i = 0; i < n; i++)
            dst[i] = bf16_to_f32(s[i]);
    }
}

} // namespace

struct aji_img_model;

struct aji_img_ctx {
    TrtLogger logger;
    int device = 0;  // CUDA ordinal
    CUdevice cu_dev = 0;
    CUcontext cu_ctx = nullptr;
#ifndef AJI_NO_TRT
    std::unique_ptr<nvinfer1::IRuntime> runtime;
#endif
    std::string cache_dir, trtexec, trtexec_env;

    // Guards everything below. Engine builds run one at a time: `building`
    // is the model whose trtexec is running, the rest wait in build_queue.
    std::mutex mu;
#ifndef AJI_NO_TRT
    AsyncBuild build;
    aji_img_model *building = nullptr;
    std::deque<aji_img_model *> build_queue;
#endif
    std::set<aji_img_model *> models;
    std::set<std::string> cleaned_dirs;
    std::string err;

    // Inference on this context runs one call at a time, whatever the model:
    // the models share one activation buffer and the GPU tiling scratch.
    // TensorRT's default gives every execution context its own activation
    // memory (~340 MB for a 2x ESRGAN at 512x512 tiles, ~1.35 GB for a 4x
    // one), so each model loaded used to keep that until it was released.
    // Lock order: mu, then run_mu; never wait for mu while holding run_mu.
    // Every run waits for its stream before it lets go of run_mu, so nothing
    // is in flight on the GPU while it is held. Guarded by run_mu:
    std::mutex run_mu;
    void *act = nullptr;     // shared activation memory
    int64_t act_cap = 0;     // its size: the largest bound model's need
    uint64_t act_gen = 1;    // bumped when `act` moves
    std::set<aji_img_model *> bound;  // models with an execution context
    GpuTileScratch gpu;      // upscale_gpu's device buffers

    void set_error(const std::string &e) {
        err = e;
        if (logger.fn)
            logger.fn(logger.opaque, /*kERROR*/ 1, e.c_str());
    }
    void info(const std::string &msg) {
        if (logger.fn)
            logger.fn(logger.opaque, /*kINFO*/ 3, msg.c_str());
    }
};

struct aji_img_model : TileModel {
    aji_img_ctx *c = nullptr;
    std::string onnx_path, name, settings, engine_path, timing_cache;
    int state = AJI_IMG_STATE_BUILDING;
    int overlap = DEFAULT_OVERLAP;

    ModelEngine me;
    bool oom = false;       // the last finalize ran out of memory
    int64_t act_need = 0;   // the engine's activation memory (c->run_mu)
    int64_t weights = 0;    // the engine file's size, for aji_img_memory_get
    size_t buf_bytes = 0;   // d_in + d_out
    int64_t native_act = 0; // native kernels: the model's own buffers for its tile (not in the shared activations)
    uint64_t act_gen = 0;   // c->act_gen when me.exec was pointed at c->act
    GpuDtype in_dt = GpuDtype::F32;
    GpuDtype out_dt = GpuDtype::F32;
    cudaStream_t stream = nullptr;
    void *d_in = nullptr, *d_out = nullptr;  // device tensors
    void *h_in = nullptr, *h_out = nullptr;  // pinned staging
    size_t in_elems = 0, out_elems = 0;

    cudaEvent_t prof_ev[4] = {};  // AJI_IMG_PROFILE: h2d / infer / d2h edges
    bool even = false;  // AJI_IMG_LOAD_EVEN_TILES: engine for any tile shape
    int cur_w = 0, cur_h = 0;     // the input shape last set on the context
    std::vector<cudaEvent_t> tile_ev;  // AJI_IMG_PROFILE on the GPU path
    std::unique_ptr<ajinative::ImgNet> native;  // native kernels in place of the engine
    cudaGraphExec_t tile_graph = nullptr;
    int graph_w = 0, graph_h = 0;

    // The engine, for models not on the native kernels (aji_cuda has none:
    // these are never reached there).
#ifdef AJI_NO_TRT
    bool engine_enqueue(cudaStream_t) { return false; }
    bool engine_set_shape(int, int) { return false; }
    void engine_release() {}
#else
    bool engine_enqueue(cudaStream_t s) { return me.exec->enqueueV3(s); }
    bool engine_set_shape(int w, int h)
    {
        return me.exec->setInputShape(me.in_name, nvinfer1::Dims4{1, in_ch, h, w});
    }
    void engine_release()
    {
        me.exec.reset();
        me.engine.reset();
#ifdef AJI_TRTRTX
        me.rt.save();  // needs the context, which the callers hold
#endif
    }
#endif

    cudaError_t native_tile(int w, int h, bool replay)
    {
        auto issue = [&] {
            if (native->tail_rows()) return native->body(d_in, in_dt == GpuDtype::F32, w, h, stream);
            return native->run(d_in, in_dt == GpuDtype::F32, d_out,
                               out_dt == GpuDtype::F32, w, h, stream);
        };
        if (!replay) return issue();
        if (w != graph_w || h != graph_h) {
            if (tile_graph) cudaGraphExecDestroy(tile_graph);
            tile_graph = nullptr;
            graph_w = w;
            graph_h = h;
            // Tile I/O and native allocations belong to the model. Extraction, strip blending and
            // caller buffers stay outside capture. Cache one shape, including a failed capture.
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                cudaError_t issued;
                try { issued = issue(); }
                catch (const std::bad_alloc &) { issued = cudaErrorMemoryAllocation; }
                const auto ended = cudaStreamEndCapture(stream, &graph);
                if (issued == cudaSuccess && ended == cudaSuccess && graph) {
                    cudaGraphExec_t exec = nullptr;
                    if (cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess) tile_graph = exec;
                }
                if (graph) cudaGraphDestroy(graph);
            }
            if (!tile_graph) cudaGetLastError();  // run the ordinary path if capture is unavailable
        }
        if (!tile_graph) return issue();
        const auto launched = cudaGraphLaunch(tile_graph, stream);
#ifdef AJI_TEST_SINGLE_TILE_OUTPUT
        if (launched == cudaSuccess) ++aji_test_tile_graph_launches;
#endif
        return launched;
    }

    int run_tile(const float *in, float *out, std::string *err) override
    {
        using clk = std::chrono::steady_clock;
        const auto ms = [](clk::time_point a, clk::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        const bool P = prof.on;
        if (P && !prof_ev[0])
            for (auto &ev : prof_ev)
                cudaEventCreate(&ev);
        auto t0 = clk::now();
        pack(in, h_in, in_elems, in_dt);
        if (P) {
            const auto t1 = clk::now();
            prof.pack += ms(t0, t1);
            t0 = t1;
            cudaEventRecord(prof_ev[0], stream);
        }
        const size_t in_bytes = in_elems * dtype_size(in_dt);
        const size_t out_bytes = out_elems * dtype_size(out_dt);
        cudaError_t e = cudaMemcpyAsync(d_in, h_in, in_bytes,
                                        cudaMemcpyHostToDevice, stream);
        if (P)
            cudaEventRecord(prof_ev[1], stream);
        const int tr = native ? native->tail_rows() : 0;
        if (tr > 0) {
            if (e == cudaSuccess)
                e = native->body(d_in, in_dt == nvinfer1::DataType::kFLOAT, tile_w, tile_h, stream);
            const size_t es = dtype_size(out_dt);
            const size_t ow = (size_t)tile_w * scale, oh = (size_t)tile_h * scale, full_plane = ow * oh;
            double strip_unpack = 0.0;
            for (int r0 = 0; r0 < tile_h && e == cudaSuccess; r0 += tr) {
                const int r1 = std::min(tile_h, r0 + tr);
                const size_t rows = (size_t)(r1 - r0) * scale;
                const size_t strip_plane = rows * ow;
                if (P && r0 > 0)
                    cudaEventRecord(prof_ev[1], stream);
                e = native->tail(tile_w, tile_h, r0, r1, d_out, out_dt == nvinfer1::DataType::kFLOAT, stream);
                if (P)
                    cudaEventRecord(prof_ev[2], stream);
                if (e == cudaSuccess)
                    e = cudaMemcpyAsync(h_out, d_out, (size_t)3 * strip_plane * es, cudaMemcpyDeviceToHost, stream);
                if (P)
                    cudaEventRecord(prof_ev[3], stream);
                if (e == cudaSuccess)
                    e = cudaStreamSynchronize(stream);
                if (e == cudaSuccess) {
                    if (P) {
                        float a = 0, b = 0, c = 0;
                        if (r0 == 0) {
                            cudaEventElapsedTime(&a, prof_ev[0], prof_ev[1]);
                            prof.gpu_h2d += a;
                        }
                        cudaEventElapsedTime(&b, prof_ev[1], prof_ev[2]);
                        cudaEventElapsedTime(&c, prof_ev[2], prof_ev[3]);
                        prof.gpu_infer += b;
                        prof.gpu_d2h += c;
                    }
                    const auto tu0 = P ? clk::now() : clk::time_point{};
                    for (int c = 0; c < 3; c++)
                        unpack((const char *)h_out + (size_t)c * strip_plane * es,
                               out + (size_t)c * full_plane + (size_t)r0 * scale * ow, strip_plane, out_dt);
                    if (P)
                        strip_unpack += ms(tu0, clk::now());
                }
            }
            if (e != cudaSuccess) {
                *err = std::string("CUDA error running ") + name + ": " +
                       cudaGetErrorString(e);
                return AJI_IMG_ERR;
            }
            if (P) {
                prof.wait += ms(t0, clk::now()) - strip_unpack;
                prof.unpack += strip_unpack;
            }
            return AJI_IMG_OK;
        }
        if (e == cudaSuccess && native) {
            e = native->run(d_in, in_dt == GpuDtype::F32, d_out,
                            out_dt == GpuDtype::F32, tile_w, tile_h, stream);
        } else if (e == cudaSuccess && !engine_enqueue(stream)) {
            *err = AJI_TRT_PRODUCT " enqueue failed for " + name;
            return AJI_IMG_ERR;
        }
        if (P)
            cudaEventRecord(prof_ev[2], stream);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(h_out, d_out, out_bytes,
                                cudaMemcpyDeviceToHost, stream);
        if (P)
            cudaEventRecord(prof_ev[3], stream);
        if (e == cudaSuccess)
            e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) {
            *err = std::string("CUDA error running ") + name + ": " +
                   cudaGetErrorString(e);
            return AJI_IMG_ERR;
        }
        if (P) {
            const auto t1 = clk::now();
            prof.wait += ms(t0, t1);
            t0 = t1;
            float a = 0, b = 0, c = 0;
            cudaEventElapsedTime(&a, prof_ev[0], prof_ev[1]);
            cudaEventElapsedTime(&b, prof_ev[1], prof_ev[2]);
            cudaEventElapsedTime(&c, prof_ev[2], prof_ev[3]);
            prof.gpu_h2d += a;
            prof.gpu_infer += b;
            prof.gpu_d2h += c;
        }
        unpack(h_out, out, out_elems, out_dt);
        if (P)
            prof.unpack += ms(t0, clk::now());
        return AJI_IMG_OK;
    }

    void free_buffers()
    {
        for (auto &ev : prof_ev)
            if (ev) {
                cudaEventDestroy(ev);
                ev = nullptr;
            }
        for (cudaEvent_t ev : tile_ev)
            cudaEventDestroy(ev);
        tile_ev.clear();
        if (tile_graph) cudaGraphExecDestroy(tile_graph);
        tile_graph = nullptr;
        graph_w = graph_h = 0;
        cudaFree(d_in);
        cudaFree(d_out);
        cudaFreeHost(h_in);
        cudaFreeHost(h_out);
        if (stream)
            cudaStreamDestroy(stream);
        d_in = d_out = h_in = h_out = nullptr;
        stream = nullptr;
        engine_release();
        native.reset();
        act_gen = 0;
    }
};

namespace {

std::string mb(int64_t bytes)
{
    return std::to_string((bytes + (1 << 20) - 1) >> 20) + " MB";
}

// Make the shared activation buffer at least `need` bytes. c->run_mu held,
// context pushed. The old buffer goes first (nothing runs while run_mu is
// held), so growing never needs the old and the new size at once.
bool reserve_activations(aji_img_ctx *c, int64_t need, const std::string &who,
                         std::string *err)
{
    if (need <= c->act_cap && (c->act || need == 0))
        return true;
    cudaFree(c->act);
    c->act = nullptr;
    c->act_cap = 0;
    c->act_gen++;
    if (cudaMalloc(&c->act, (size_t)need) != cudaSuccess) {
        cudaGetLastError();  // not sticky; clear it
        c->act = nullptr;
        *err = "out of GPU memory: " + who + " needs " + mb(need) +
               " for its activations (" + gpu_memory_note() + ")";
        return false;
    }
    c->act_cap = need;
    return true;
}

// Point the model's execution context at the shared buffer, growing it to
// the model's need first. c->run_mu held, context pushed.
bool bind_activations(aji_img_model *m, std::string *err)
{
    aji_img_ctx *c = m->c;
    if (m->native)
        return true;
#ifdef AJI_NO_TRT
    (void)c;
    (void)err;
#else
    if (!reserve_activations(c, m->act_need, m->name, err))
        return false;
    if (m->act_gen != c->act_gen) {
        m->me.exec->setDeviceMemoryV2(c->act, c->act_cap);
        m->act_gen = c->act_gen;
    }
#endif
    return true;
}

// Shrink the shared buffer to what the bound models need (none: free it, and
// the tiling scratch). c->run_mu held, context pushed. If the smaller buffer
// can't be had, the next run allocates it.
void trim_activations(aji_img_ctx *c)
{
    int64_t need = 0;
    for (aji_img_model *m : c->bound)
        need = std::max(need, m->act_need);
    if (c->bound.empty())
        c->gpu.release();
    if (need >= c->act_cap)
        return;
    cudaFree(c->act);
    c->act = nullptr;
    c->act_cap = 0;
    c->act_gen++;
    if (need > 0) {
        std::string ignored;
        reserve_activations(c, need, "", &ignored);
    }
}

#ifdef AJI_NO_TRT
void pump(aji_img_ctx *) {}  // no engine builds
#else
void fail(aji_img_model *m, const std::string &e)
{
    m->state = AJI_IMG_STATE_FAILED;
    m->c->set_error(e);
}

bool finalize_locked(aji_img_model *m, std::string *err, bool *keep);

// Deserialize the model's engine and set up tile buffers. Context pushed,
// c->mu held; takes c->run_mu (the shared buffer may grow). On failure the
// model's engine and buffers are released again.
// *keep (optional): see load_engine - set when the engine file itself is
// fine, so a failure is not a stale cache entry.
bool finalize(aji_img_model *m, std::string *err, bool *keep = nullptr)
{
    aji_img_ctx *c = m->c;
    std::lock_guard<std::mutex> run(c->run_mu);
    const int oom_errors = c->logger.oom_errors.load();
    m->oom = false;
    if (finalize_locked(m, err, keep)) {
        c->bound.insert(m);
        c->info(m->name + ": " + mb(m->act_need) +
                " of activation memory (shared on this context: " + mb(c->act_cap) + ")");
        return true;
    }
    if (!m->oom && c->logger.oom_errors.load() != oom_errors) {
        // TensorRT couldn't allocate something itself (the weights, say):
        // the engine is fine
        m->oom = true;
        *err = "out of GPU memory loading " + m->name + " (" + gpu_memory_note() + ")";
    }
    m->free_buffers();
    trim_activations(c);
    return false;
}

bool finalize_locked(aji_img_model *m, std::string *err, bool *keep)
{
    aji_img_ctx *c = m->c;
    const BindMemory bind = [m](nvinfer1::IExecutionContext *, int64_t bytes,
                                std::string *e) {
        m->act_need = bytes;
        m->act_gen = 0;
        m->oom = !bind_activations(m, e);
        return !m->oom;
    };
    if (!load_engine(c->runtime.get(), m->engine_path, &m->me, m->tile_w,
                     m->tile_h, m->in_ch, 0, err, keep, &bind))
        return false;
    nvinfer1::Dims od = m->me.exec->getTensorShape(m->me.out_name);
    m->out_ch = (int)od.d[1];
    if (m->me.out_w % m->tile_w || m->me.out_h % m->tile_h ||
        m->me.out_w / m->tile_w != m->me.out_h / m->tile_h ||
        (m->out_ch != 1 && m->out_ch != 3)) {
        *err = m->name + ": output " + std::to_string(m->me.out_w) + "x" +
               std::to_string(m->me.out_h) + "x" + std::to_string(m->out_ch) +
               " is not an integer-scale 1/3-channel image of the " +
               std::to_string(m->tile_w) + "x" + std::to_string(m->tile_h) +
               " tile";
        return false;
    }
    m->scale = m->me.out_w / m->tile_w;
    m->cur_w = m->tile_w;  // load_engine set the full tile shape
    m->cur_h = m->tile_h;
    if (!from_trt(m->me.engine->getTensorDataType(m->me.in_name), &m->in_dt) ||
        !from_trt(m->me.engine->getTensorDataType(m->me.out_name), &m->out_dt)) {
        *err = m->name + ": engine I/O must be fp32, fp16 or bf16";
        return false;
    }
    m->in_elems = (size_t)m->in_ch * m->tile_w * m->tile_h;
    m->out_elems = (size_t)m->out_ch * m->me.out_w * m->me.out_h;
    const size_t ib = m->in_elems * dtype_size(m->in_dt);
    const size_t ob = m->out_elems * dtype_size(m->out_dt);
    m->weights = std::max(0LL, file_size(m->engine_path));
    m->buf_bytes = ib + ob;
    if (cudaStreamCreateWithFlags(&m->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc(&m->d_in, ib) != cudaSuccess ||
        cudaMalloc(&m->d_out, ob) != cudaSuccess ||
        cudaMallocHost(&m->h_in, ib) != cudaSuccess ||
        cudaMallocHost(&m->h_out, ob) != cudaSuccess) {
        cudaGetLastError();
        *err = "out of memory for " + m->name + "'s tile buffers (" +
               gpu_memory_note() + ")";
        m->oom = true;
        return false;
    }
    if (!m->me.exec->setTensorAddress(m->me.in_name, m->d_in) ||
        !m->me.exec->setTensorAddress(m->me.out_name, m->d_out)) {
        *err = m->name + ": setTensorAddress failed";
        return false;
    }
    return true;
}

// Load a freshly built (or cached) engine; on failure the model fails.
void become_ready(aji_img_model *m)
{
    std::string e;
    CtxGuard guard(m->c->cu_ctx);
    if (finalize(m, &e))
        m->state = AJI_IMG_STATE_READY;
    else
        fail(m, e);
}

// Advance background builds. Caller holds c->mu.
void pump(aji_img_ctx *c)
{
    if (c->building && c->build.done_flag.exchange(0)) {
        if (c->build.thread.joinable())
            c->build.thread.join();
        aji_img_model *m = c->building;
        c->building = nullptr;
        if (c->build.ok.load())
            become_ready(m);
        else
            fail(m, AJI_TRT_PRODUCT " engine build failed for " + m->name + " (see " +
                        m->engine_path + ".build.log)");
    }
    while (!c->building && !c->build_queue.empty()) {
        aji_img_model *m = c->build_queue.front();
        c->build_queue.pop_front();
        BuildSpec spec;
        std::string e;
        if (!make_build_spec_paths(c->trtexec, c->trtexec_env, m->onnx_path,
                                   m->timing_cache, m->name, m->settings,
                                   m->engine_path, c->device, &spec, &e)) {
            fail(m, e);
            continue;
        }
        c->info("building " AJI_TRT_PRODUCT " engine for " + m->name + " (" + spec.res +
                " tiles): " + spec.cmdline);
        c->building = m;
        c->build.start(spec);
    }
}
#endif  // AJI_NO_TRT

std::string stem_of(const std::string &path)
{
    return fs::u8path(path).stem().u8string();
}

void copy_err(const std::string &e, char *err, size_t n)
{
    if (err && n) {
        snprintf(err, n, "%s", e.c_str());
    }
}

} // namespace

extern "C" AJI_IMG_EXPORT int aji_img_enum_devices(int backend,
                                                   aji_img_device *out, int max)
{
    if (backend != AJI_IMG_THIS_BACKEND)
        return -1;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess)
        return -1;
    for (int i = 0; i < n && out && i < max; i++) {
        cudaDeviceProp p = {};
        if (cudaGetDeviceProperties(&p, i) != cudaSuccess)
            return -1;
        aji_img_device &d = out[i];
        memset(&d, 0, sizeof(d));
        d.id = pci_id(p);
        snprintf(d.name, sizeof(d.name), "%s", p.name);
        d.vram_bytes = p.totalGlobalMem;
        d.sm_major = p.major;
        d.sm_minor = p.minor;
    }
    return n;
}

// Open contexts per CUDA ordinal: aji_img_release_device resets a device only when none is open.
std::mutex g_open_mu;
std::map<int, int> g_open;

extern "C" AJI_IMG_EXPORT aji_img_ctx *aji_img_create(const aji_img_create_params *p,
                                                      char *err, size_t err_size)
{
    if (!p || p->api_version != AJI_IMAGE_API_VERSION ||
        p->backend != AJI_IMG_THIS_BACKEND) {
        copy_err("aji_img_create: bad params or API version mismatch", err, err_size);
        return nullptr;
    }
    int n = 0;
    if (cuInit(0) != CUDA_SUCCESS || cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
        copy_err("no CUDA device (NVIDIA driver missing?)", err, err_size);
        return nullptr;
    }
    int ordinal = -1;
    for (int i = 0; i < n; i++) {
        cudaDeviceProp prop = {};
        if (cudaGetDeviceProperties(&prop, i) == cudaSuccess &&
            (p->device_id == 0 || pci_id(prop) == p->device_id)) {
            ordinal = i;
            break;
        }
    }
    if (ordinal < 0) {
        copy_err("requested CUDA device not found", err, err_size);
        return nullptr;
    }

    auto c = std::make_unique<aji_img_ctx>();
    c->logger.fn = p->log;
    c->logger.opaque = p->log_opaque;
    c->device = ordinal;
    if (cuDeviceGet(&c->cu_dev, ordinal) != CUDA_SUCCESS ||
        cuDevicePrimaryCtxRetain(&c->cu_ctx, c->cu_dev) != CUDA_SUCCESS) {
        copy_err("cannot retain the CUDA primary context", err, err_size);
        return nullptr;
    }
#ifdef AJI_NO_TRT
    {
        // the native kernels are all there is: a GPU they don't support runs nothing
        std::string why;
        if (!ajinative::device_supported(ordinal, &why)) {
            cuDevicePrimaryCtxRelease(c->cu_dev);
            copy_err("the CUDA native kernels can't run on this GPU (" + why +
                         "), and this backend (aji_cuda) has no " AJI_TRT_PRODUCT,
                     err, err_size);
            return nullptr;
        }
    }
#else
    {
        CtxGuard guard(c->cu_ctx);
        c->runtime.reset(nvinfer1::createInferRuntime(c->logger));
    }
    if (!c->runtime) {
        cuDevicePrimaryCtxRelease(c->cu_dev);
        copy_err("createInferRuntime failed (" AJI_TRT_PRODUCT " runtime missing?)", err, err_size);
        return nullptr;
    }
#endif
    c->cache_dir = p->cache_dir ? p->cache_dir : "";
    c->trtexec_env = p->trtexec_env ? p->trtexec_env : "";
#ifdef _WIN32
    c->trtexec = p->trtexec ? p->trtexec : own_dir() + "\\trtexec.exe";
#else
    c->trtexec = p->trtexec ? p->trtexec : own_dir() + "/trtexec";
#endif
    {
        std::lock_guard<std::mutex> lock(g_open_mu);
        g_open[ordinal]++;
    }
    return c.release();
}

namespace {

// (aji_cuda ignores AJI_NATIVE=off: the native kernels are all it has)
bool native_enabled()
{
#ifdef AJI_NO_TRT
    return true;
#else
    return ajicore::env_switch(std::getenv("AJI_NATIVE")) != ajicore::EnvSwitch::Off;
#endif
}

// The model on native kernels (src/native/imgnet.h) for its tile size: fp16 tile buffers, no
// engine. Context pushed.
bool load_native(aji_img_model *m, const std::vector<char> &blob, std::string *why)
{
    aji_img_ctx *c = m->c;
    if (!ajinative::device_supported(c->device, why))
        return false;
    ajinative::OnnxGraph g;
    if (!ajinative::guarded(why, [&] { return ajinative::parse_onnx(blob.data(), blob.size(), &g, why); }))
        return false;
    if (cudaStreamCreateWithFlags(&m->stream, cudaStreamNonBlocking) != cudaSuccess) {
        *why = "cannot create a CUDA stream";
        return false;
    }
    if (!ajinative::guarded(why, [&] {
            // Models that split (ESRGAN) run the body over a tile and the upscale tail in strips of
            // default_tail_rows() input rows, so only a strip of the tail is in memory (ImgNet::tail_rows).
            m->native = ajinative::ImgNet::create(g, m->tile_w, m->tile_h, m->stream, why, ajinative::default_tail_rows());
            return m->native != nullptr;
        }))
        return false;
    if (!m->native->accepts(m->tile_w, m->tile_h)) {
        *why = "tile size not accepted";
        return false;
    }
    m->scale = m->native->scale();
    m->out_ch = 3;
    m->cur_w = m->tile_w;
    m->cur_h = m->tile_h;
    m->in_dt = m->out_dt = GpuDtype::F16;
    m->in_elems = (size_t)3 * m->tile_w * m->tile_h;
    m->out_elems = m->in_elems * m->scale * m->scale;
    if (const int tr = m->native->tail_rows(); tr > 0)  // the output of one tail strip
        m->out_elems = (size_t)3 * m->tile_w * m->scale * tr * m->scale;
    const size_t ib = m->in_elems * 2, ob = m->out_elems * 2;
    m->weights = (int64_t)m->native->weight_bytes();
    m->native_act = (int64_t)(m->native->device_bytes() - m->native->weight_bytes());
    m->buf_bytes = ib + ob;
    if (ajinative::model_malloc(&m->d_in, ib, ajinative::AllocationKind::TileIO) != cudaSuccess ||
        ajinative::model_malloc(&m->d_out, ob, ajinative::AllocationKind::TileIO) != cudaSuccess ||
        cudaMallocHost(&m->h_in, ib) != cudaSuccess || cudaMallocHost(&m->h_out, ob) != cudaSuccess) {
        cudaGetLastError();
        *why = "out of memory for the tile buffers";
        return false;
    }
    return true;
}

}  // namespace

namespace {

// The model's file, graph input and tile settings, as aji_img_load reads them, before any engine
// or native build. False with the context's error set.
bool begin_load(aji_img_ctx *c, const aji_img_model_params *p, aji_img_model *m, std::vector<char> *blob, AjiOnnxInput *oin)
{
    m->c = c;
    m->onnx_path = p->onnx_path;
    m->name = stem_of(m->onnx_path);
    m->overlap = p->overlap > 0 ? p->overlap : DEFAULT_OVERLAP;

    if (!read_file_bytes(m->onnx_path, blob)) {
        c->set_error("cannot read model: " + m->onnx_path);
        return false;
    }
    if (!aji_onnx_input(blob->data(), blob->size(), oin) || oin->dims.size() != 4) {
        c->set_error(m->name + ": expected one NCHW graph input");
        return false;
    }
    m->in_ch = oin->dims[1] > 0 ? (int)oin->dims[1] : 3;
    if (m->in_ch != 1 && m->in_ch != 3) {
        c->set_error(m->name + ": input must have 1 or 3 channels");
        return false;
    }
    m->settings = IMG_ENGINE_SETTINGS;
    if (oin->dims[2] > 0 && oin->dims[3] > 0) {
        m->tile_h = (int)oin->dims[2];  // fixed-shape model: its shape is the tile
        m->tile_w = (int)oin->dims[3];
    } else {
        m->tile_w = p->tile_w > 0 ? p->tile_w : DEFAULT_TILE;
        m->tile_h = p->tile_h > 0 ? p->tile_h : DEFAULT_TILE;
        const std::string shape = oin->name + ":1x" + std::to_string(m->in_ch) +
                                  "x" + std::to_string(m->tile_h) + "x" +
                                  std::to_string(m->tile_w);
        // AJI_IMG_LOAD_EVEN_TILES: one engine for any tile shape from
        // MIN_TILE up to the tile size, so each image is split into even
        // tiles instead of fixed ones pushed flush against its edges.
        m->even = (p->flags & AJI_IMG_LOAD_EVEN_TILES) != 0;
        const std::string min_shape =
            oin->name + ":1x" + std::to_string(m->in_ch) + "x" +
            std::to_string(std::min(m->tile_h, MIN_TILE)) + "x" +
            std::to_string(std::min(m->tile_w, MIN_TILE));
        m->settings += " --minShapes=" + (m->even ? min_shape : shape) +
                       " --optShapes=" + shape + " --maxShapes=" + shape;
    }
    m->overlap = std::min(m->overlap, std::min(m->tile_w, m->tile_h) / 2);

    return true;
}

// Whether aji_img_load tries native kernels for the model (AJI_NATIVE=off disables them; they
// take 3-channel models whose input size is dynamic).
bool native_candidate(const aji_img_model &m, const AjiOnnxInput &oin)
{
    return native_enabled() && m.in_ch == 3 && oin.dims[2] <= 0;
}

}  // namespace

extern "C" AJI_IMG_EXPORT aji_img_model *aji_img_load(aji_img_ctx *c,
                                                      const aji_img_model_params *p)
{
    if (!c)
        return nullptr;
    std::lock_guard<std::mutex> lock(c->mu);
    if (!p || !p->onnx_path) {
        c->set_error("aji_img_load: no model path");
        return nullptr;
    }
    auto m = std::make_unique<aji_img_model>();
    std::vector<char> blob;
    AjiOnnxInput oin;
    if (!begin_load(c, p, m.get(), &blob, &oin))
        return nullptr;

    // Native kernels first (AJI_NATIVE=off to disable): no engine to build.
    std::string why = m->in_ch != 3 ? "not 3-channel" : "fixed input size";
    if (native_candidate(*m, oin)) {
        CtxGuard guard(c->cu_ctx);
        why.clear();
        if (load_native(m.get(), blob, &why)) {
            c->info("native kernels: " + m->name + " (" + m->native->describe() + ")");
            m->state = AJI_IMG_STATE_READY;
            c->models.insert(m.get());
            return m.release();
        }
        m->free_buffers();
#ifndef AJI_NO_TRT
        c->info("native kernels not used for " + m->name + ": " + why + "; using " AJI_TRT_PRODUCT);
#endif
    }
#ifdef AJI_NO_TRT
    c->set_error(m->name + ": the native kernels can't run this model (" + why +
                 "), and this backend (aji_cuda) has no " AJI_TRT_PRODUCT);
    return nullptr;
#else
    (void)why;
    blob.clear();
    blob.shrink_to_fit();

    const std::string dir = c->cache_dir.empty()
                                ? fs::u8path(m->onnx_path).parent_path().u8string()
                                : c->cache_dir;
    std::error_code ec;
    fs::create_directories(fs::u8path(dir), ec);
    if (!c->cleaned_dirs.count(dir)) {
        std::vector<std::string> removed;
        clean_stale_engines(dir, c->device, &removed);
        for (const std::string &r : removed)
            c->info("removed stale engine " + r);
        c->cleaned_dirs.insert(dir);
    }
    m->engine_path = short_engine_path_for(dir, m->name, m->settings, c->device);
    m->timing_cache = (fs::u8path(dir) / fs::u8path(m->name + ".timing.cache")).u8string();

    // built from a different ONNX than the one at this path now (a
    // re-export, or a same-named model elsewhere sharing cache_dir)
    if (file_exists(m->engine_path) &&
        !engine_matches_onnx(m->engine_path, m->onnx_path)) {
        c->info(m->name + ": model changed since its engine was built, rebuilding");
        remove_engine_files(m->engine_path);
    }

    if (file_exists(m->engine_path)) {
        std::string e;
        CtxGuard guard(c->cu_ctx);
        bool keep = false;
        if (finalize(m.get(), &e, &keep)) {
            m->state = AJI_IMG_STATE_READY;
            c->models.insert(m.get());
            return m.release();
        }
#ifdef AJI_TRTRTX
        if (keep || m->oom) {
            // the engine deserialized; the context or warm-up failed (e.g.
            // out of memory): rebuilding would not help, report it
#else
        if (m->oom) {
            // the engine is fine; there is no GPU memory to run it
#endif
            m->free_buffers();
            c->set_error(e);
            return nullptr;
        }
        c->info("cached engine unusable, rebuilding: " + e);
        m->free_buffers();
        remove_file(m->engine_path);
    }

    if (!(p->flags & AJI_IMG_LOAD_ASYNC_BUILD)) {
        BuildSpec spec;
        std::string e;
        if (!make_build_spec_paths(c->trtexec, c->trtexec_env, m->onnx_path,
                                   m->timing_cache, m->name, m->settings,
                                   m->engine_path, c->device, &spec, &e)) {
            c->set_error(e);
            return nullptr;
        }
        c->info("building " AJI_TRT_PRODUCT " engine for " + m->name + ": " + spec.cmdline);
        std::atomic<intptr_t> child{0};
        if (!run_build_spec(spec, &child)) {
            c->set_error(AJI_TRT_PRODUCT " engine build failed for " + m->name + " (see " +
                         spec.log_path + ")");
            return nullptr;
        }
        become_ready(m.get());
        if (m->state != AJI_IMG_STATE_READY) {
            // release the engine (and save its JIT cache) under the context
            CtxGuard guard(c->cu_ctx);
            m->free_buffers();
            return nullptr;
        }
    } else {
        m->state = AJI_IMG_STATE_BUILDING;
        c->build_queue.push_back(m.get());
        pump(c);
    }
    c->models.insert(m.get());
    return m.release();
#endif
}

extern "C" AJI_IMG_EXPORT int aji_img_model_state(aji_img_model *m)
{
    if (!m)
        return AJI_IMG_STATE_FAILED;
    std::lock_guard<std::mutex> lock(m->c->mu);
    pump(m->c);
    return m->state;
}

extern "C" AJI_IMG_EXPORT int aji_img_model_info_get(aji_img_model *m,
                                                     aji_img_model_info *info)
{
    if (!m || !info || aji_img_model_state(m) != AJI_IMG_STATE_READY)
        return AJI_IMG_NOT_READY;
    info->scale = m->scale;
    info->in_channels = m->in_ch;
    info->out_channels = m->out_ch;
    info->tile_w = m->tile_w;
    info->tile_h = m->tile_h;
    info->overlap = m->overlap;
    return AJI_IMG_OK;
}

namespace {

const char *dtype_name(GpuDtype t)
{
    return t == GpuDtype::F32   ? "fp32"
           : t == GpuDtype::F16 ? "fp16"
                                : "bf16";
}

// Make a device buffer hold at least `need` bytes (grow only).
template <typename T> bool grow(T **p, size_t *cap, size_t need)
{
    if (need <= *cap)
        return true;
    cudaFree(*p);
    *p = nullptr;
    *cap = 0;
    if (cudaMalloc((void **)p, need) != cudaSuccess) {
        *p = nullptr;
        return false;
    }
    *cap = need;
    return true;
}

// upscale_tiled's cover / pad / blend with the image data on the GPU (see
// core/tiling_gpu.h): one upload, then extract and infer on the model's
// stream. Pack a single tile directly to bytes or blend multiple tiles
// and flush completed rows. Copy those bytes into `out`. Context pushed,
// c->run_mu held. Bit-identical to upscale_tiled.
int upscale_gpu(aji_img_model &m, const aji_img_buffer *in,
                const aji_img_buffer *out, aji_img_progress_fn progress,
                void *opaque, std::string *err)
{
    if (!in || !out || !in->data || !out->data) {
        *err = "null image buffer";
        return AJI_IMG_ERR_ARGS;
    }
    const int W = in->width, H = in->height, s = m.scale;
    const int Ci = in->channels, Co = out->channels;
    if (W < 1 || H < 1 || (Ci != 1 && Ci != 3) || Co != Ci) {
        *err = "image must be 1 or 3 channels, same on both sides";
        return AJI_IMG_ERR_ARGS;
    }
    if (out->width != W * s || out->height != H * s) {
        *err = "output must be " + std::to_string(W * s) + "x" +
               std::to_string(H * s) + " (scale " + std::to_string(s) + ")";
        return AJI_IMG_ERR_ARGS;
    }
    if (in->stride < (ptrdiff_t)W * Ci || out->stride < (ptrdiff_t)W * s * Co) {
        *err = "stride smaller than a row";
        return AJI_IMG_ERR_ARGS;
    }

    using clk = std::chrono::steady_clock;
    const bool prof = std::getenv("AJI_IMG_PROFILE") != nullptr;
    const auto t_start = clk::now();

    int Tw = m.tile_w, Th = m.tile_h;
    std::vector<int> ox, oy;
    if (m.even) {
        ox = even_origins(W, m.tile_w, m.overlap, &Tw);
        oy = even_origins(H, m.tile_h, m.overlap, &Th);
        if (!m.native && (Tw != m.cur_w || Th != m.cur_h)) {
            if (!m.engine_set_shape(Tw, Th)) {
                *err = m.name + ": setInputShape " + std::to_string(Tw) + "x" +
                       std::to_string(Th) + " failed";
                return AJI_IMG_ERR;
            }
            m.cur_w = Tw;
            m.cur_h = Th;
        }
    } else {
        ox = tile_origins(W, Tw, m.overlap);
        oy = tile_origins(H, Th, m.overlap);
    }
    const int spw = std::min(Tw, W), sph = std::min(Th, H);
    const int OW = W * s, OH = H * s;
    const int tow = Tw * s, toh = Th * s;
    const int cols = spw * s, band_rows = sph * s;
    const int total = (int)(ox.size() * oy.size());
    bool graph_tiles = total >= 3 && m.native && m.native->capture_tiles();
    bool single_tile = total == 1;
#ifdef AJI_TEST_SINGLE_TILE_OUTPUT
    if (aji_test_force_tile_blend) {
        single_tile = false;
        graph_tiles = false;  // reference also issues every native kernel directly
    }
#endif
    const GpuDtype in_t = m.in_dt, out_t = m.out_dt;
    cudaStream_t st = m.stream;
    GpuTileScratch &g = m.c->gpu;

    std::vector<float> wxf, wyf;
    try {
        if (!single_tile) {
            for (const auto &w : axis_weights(ox, W, Tw, s))
                wxf.insert(wxf.end(), w.begin(), w.end());
            for (const auto &w : axis_weights(oy, H, Th, s))
                wyf.insert(wyf.end(), w.begin(), w.end());
        }
    } catch (const std::bad_alloc &) {
        *err = "out of host memory for tiling buffers";
        return AJI_IMG_ERR_NO_MEM;
    }
    const size_t band_bytes = (size_t)Co * band_rows * OW * sizeof(float);
    if (!grow(&g.img, &g.img_cap, (size_t)W * H * Ci) ||
        (!single_tile && !grow(&g.band, &g.band_cap, band_bytes)) ||
        !grow(&g.rows, &g.rows_cap, (size_t)band_rows * OW * Co) ||
        !grow(&g.wx, &g.wx_cap, wxf.size() * sizeof(float)) ||
        !grow(&g.wy, &g.wy_cap, wyf.size() * sizeof(float))) {
        cudaGetLastError();
        *err = "out of GPU memory: " + m.name + " for a " + std::to_string(W) +
               "x" + std::to_string(H) + " image (" + gpu_memory_note() + ")";
        return AJI_IMG_ERR_NO_MEM;
    }
    if (prof)
        while (m.tile_ev.size() < (size_t)total * 2) {
            cudaEvent_t ev;
            cudaEventCreate(&ev);
            m.tile_ev.push_back(ev);
        }

    // Any failure past this point waits out what's queued, so the scratch
    // and the caller's buffers are not in use when it returns.
    const auto cuda_fail = [&](cudaError_t e, const char *what) {
        cudaStreamSynchronize(st);
        *err = std::string("CUDA error (") + what + ") running " + m.name +
               ": " + cudaGetErrorString(e);
        return AJI_IMG_ERR;
    };
    cudaError_t e = cudaMemcpy2DAsync(g.img, (size_t)W * Ci, in->data,
                                      in->stride, (size_t)W * Ci, H,
                                      cudaMemcpyHostToDevice, st);
    if (e == cudaSuccess && !single_tile)
        e = cudaMemcpyAsync(g.wx, wxf.data(), wxf.size() * sizeof(float),
                            cudaMemcpyHostToDevice, st);
    if (e == cudaSuccess && !single_tile)
        e = cudaMemcpyAsync(g.wy, wyf.data(), wyf.size() * sizeof(float),
                            cudaMemcpyHostToDevice, st);
    if (e == cudaSuccess && !single_tile)
        e = cudaMemsetAsync(g.band, 0, band_bytes, st);
    if (e != cudaSuccess)
        return cuda_fail(e, "upload");

    const float inv255 = 1.0f / 255.0f;
    int done = 0;
    int band_y0 = 0;  // first image row not yet flushed
    for (size_t j = 0; j < oy.size(); j++) {
        for (size_t i = 0; i < ox.size(); i++) {
            const auto store_output = [&](int tile_rows, int row0, int rows) {
                if (single_tile)
                    return gpu_tile_pack(m.d_out, out_t, m.out_ch, tow, tile_rows, cols, rows,
                                         Co, g.rows + (size_t)row0 * OW * Co, st);
                return gpu_tile_blend(m.d_out, out_t, m.out_ch, tow, tile_rows, g.wx + i * cols,
                                      g.wy + j * band_rows + row0, cols, rows, ox[i] * s,
                                      oy[j] * s + row0, g.band, Co, band_rows, OW, st);
            };
            e = gpu_tile_extract(g.img, W, H, Ci, ox[i], oy[j], Tw, Th,
                                 m.in_ch, inv255, m.d_in, in_t, st);
            if (e != cudaSuccess)
                return cuda_fail(e, "tile extract");
            if (prof)
                cudaEventRecord(m.tile_ev[2 * done], st);
            if (m.native && m.native->tail_rows() > 0) {
                // The tail returns planar strips. Crop the last strip to the visible image.
                const int tr = m.native->tail_rows();
                e = m.native_tile(Tw, Th, graph_tiles);
                for (int r0 = 0; r0 < Th && r0 * s < band_rows && e == cudaSuccess; r0 += tr) {
                    const int r1 = std::min(Th, r0 + tr);
                    e = m.native->tail(Tw, Th, r0, r1, m.d_out, out_t == GpuDtype::F32, st);
                    if (e == cudaSuccess)
                        e = store_output((r1 - r0) * s, r0 * s, std::min(r1 * s, band_rows) - r0 * s);
                }
                if (e != cudaSuccess)
                    return cuda_fail(e, "native kernels");
                if (prof)
                    cudaEventRecord(m.tile_ev[2 * done + 1], st);
                done++;
                if (progress && progress(opaque, done, total)) {
                    cudaStreamSynchronize(st);
                    *err = "cancelled";
                    return AJI_IMG_CANCELLED;
                }
                continue;
            }
            if (m.native) {
                e = m.native_tile(Tw, Th, graph_tiles);
                if (e != cudaSuccess)
                    return cuda_fail(e, "native kernels");
            } else if (!m.engine_enqueue(st)) {
                cudaStreamSynchronize(st);
                *err = AJI_TRT_PRODUCT " enqueue failed for " + m.name;
                return AJI_IMG_ERR;
            }
            if (prof)
                cudaEventRecord(m.tile_ev[2 * done + 1], st);
            e = store_output(toh, 0, band_rows);
            if (e != cudaSuccess)
                return cuda_fail(e, single_tile ? "tile pack" : "tile blend");
            done++;
            if (progress && progress(opaque, done, total)) {
                cudaStreamSynchronize(st);
                *err = "cancelled";
                return AJI_IMG_CANCELLED;
            }
        }
        // Rows above the next tile row's top are final.
        const int next_y0 = j + 1 < oy.size() ? oy[j + 1] * s : OH;
        const int n = next_y0 - band_y0;
        if (!single_tile)
            e = gpu_band_flush(g.band, Co, band_rows, OW, band_y0, n, g.rows, st);
        if (e == cudaSuccess)
            e = cudaMemcpy2DAsync(out->data + (ptrdiff_t)band_y0 * out->stride,
                                  out->stride, g.rows, (size_t)OW * Co,
                                  (size_t)OW * Co, n, cudaMemcpyDeviceToHost,
                                  st);
        if (e != cudaSuccess)
            return cuda_fail(e, single_tile ? "output copy" : "band flush");
        band_y0 = next_y0;
    }
    e = cudaStreamSynchronize(st);
    if (e != cudaSuccess)
        return cuda_fail(e, "finish");

    if (prof) {
        double infer = 0;
        for (int t = 0; t < done; t++) {
            float ms = 0;
            cudaEventElapsedTime(&ms, m.tile_ev[2 * t], m.tile_ev[2 * t + 1]);
            infer += ms;
        }
        const double total_ms =
            std::chrono::duration<double, std::milli>(clk::now() - t_start).count();
        std::fprintf(stderr,
                     "aji-profile %dx%d x%d tiles=%d tile=%dx%d total=%.1fms | "
                     "gpu tiling, image %dch, engine %dch %s -> %dch %s | "
                     "gpu: infer=%.1f (%.0f%% of total)\n",
                     W, H, s, done, Tw, Th, total_ms, Ci, m.in_ch,
                     dtype_name(m.in_dt), m.out_ch, dtype_name(m.out_dt),
                     infer, 100.0 * infer / total_ms);
    }
    return AJI_IMG_OK;
}

} // namespace

extern "C" AJI_IMG_EXPORT int aji_img_upscale(aji_img_model *m,
                                              const aji_img_buffer *in,
                                              const aji_img_buffer *out,
                                              aji_img_progress_fn progress,
                                              void *opaque)
{
    if (!m)
        return AJI_IMG_ERR_ARGS;
    if (aji_img_model_state(m) != AJI_IMG_STATE_READY)
        return AJI_IMG_NOT_READY;
    std::string e;
    int rc;
    {
        // one run at a time on the context; let go before taking mu below
        std::lock_guard<std::mutex> run(m->c->run_mu);
        CtxGuard guard(m->c->cu_ctx);
        if (!bind_activations(m, &e)) {
            rc = AJI_IMG_ERR_NO_MEM;
        } else if (std::getenv("AJI_IMG_CPU_TILING")) {
            // the host tiling path, for comparison; fixed full-size tiles
            if (!m->native && (m->cur_w != m->tile_w || m->cur_h != m->tile_h) &&
                m->engine_set_shape(m->tile_w, m->tile_h)) {
                m->cur_w = m->tile_w;
                m->cur_h = m->tile_h;
            }
            rc = upscale_tiled(*m, m->overlap, in, out, progress, opaque, &e);
        } else {
            rc = upscale_gpu(*m, in, out, progress, opaque, &e);
        }
    }
    if (rc != AJI_IMG_OK && rc != AJI_IMG_CANCELLED) {
        std::lock_guard<std::mutex> lock(m->c->mu);
        m->c->set_error(e);
    }
    return rc;
}

extern "C" AJI_IMG_EXPORT void aji_img_release(aji_img_model **pm)
{
    if (!pm || !*pm)
        return;
    aji_img_model *m = *pm;
    aji_img_ctx *c = m->c;
    {
        std::lock_guard<std::mutex> lock(c->mu);
#ifndef AJI_NO_TRT
        if (c->building == m) {
            c->build.stop();  // kills trtexec; the partial engine is removed
            c->build.done_flag = 0;
            c->building = nullptr;
        }
        c->build_queue.erase(std::remove(c->build_queue.begin(),
                                         c->build_queue.end(), m),
                             c->build_queue.end());
#endif
        c->models.erase(m);
        pump(c);
    }
    {
        std::lock_guard<std::mutex> run(c->run_mu);  // let a running upscale finish
        CtxGuard guard(c->cu_ctx);
        c->bound.erase(m);
        m->free_buffers();
        trim_activations(c);
    }
    delete m;
    *pm = nullptr;
}

extern "C" AJI_IMG_EXPORT const char *aji_img_last_error(aji_img_ctx *c)
{
    return c ? c->err.c_str() : "no context";
}

extern "C" AJI_IMG_EXPORT void aji_img_destroy(aji_img_ctx **pc)
{
    if (!pc || !*pc)
        return;
    aji_img_ctx *c = *pc;
    std::vector<aji_img_model *> left;
    {
        std::lock_guard<std::mutex> lock(c->mu);
#ifndef AJI_NO_TRT
        c->build.stop();
        c->building = nullptr;
        c->build_queue.clear();
#endif
        left.assign(c->models.begin(), c->models.end());
    }
    for (aji_img_model *m : left)
        aji_img_release(&m);
    {
        CtxGuard guard(c->cu_ctx);
        c->gpu.release();
        cudaFree(c->act);
        c->act = nullptr;
#ifndef AJI_NO_TRT
        c->runtime.reset();
#endif
    }
    cuDevicePrimaryCtxRelease(c->cu_dev);
    {
        std::lock_guard<std::mutex> lock(g_open_mu);
        g_open[c->device]--;
    }
    delete c;
    *pc = nullptr;
}

// Releasing the primary context isn't enough: the CUDA runtime that TensorRT uses keeps it (and
// what TensorRT loaded into it) until the process exits. cudaDeviceReset destroys it.
extern "C" AJI_IMG_EXPORT int aji_img_release_device(int, uint64_t device_id)
{
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1)
        return -1;
    int ordinal = -1;
    for (int i = 0; i < n; i++) {
        cudaDeviceProp prop = {};
        if (cudaGetDeviceProperties(&prop, i) == cudaSuccess &&
            (device_id == 0 || pci_id(prop) == device_id)) {
            ordinal = i;
            break;
        }
    }
    if (ordinal < 0)
        return -1;
    std::lock_guard<std::mutex> lock(g_open_mu);
    if (g_open[ordinal] > 0)
        return -2;  // a context on it is still open
    // No cudaSetDevice back to the thread's previous device afterwards: since CUDA 12 that call
    // creates the device's context, which would undo the reset.
    if (cudaSetDevice(ordinal) != cudaSuccess)
        return -1;
    return cudaDeviceReset() == cudaSuccess ? 0 : -1;
}

extern "C" AJI_IMG_EXPORT int aji_img_memory_get(aji_img_ctx *c, aji_img_model *m,
                                                 aji_img_memory *out)
{
    if (!c || !out || (m && m->c != c))
        return AJI_IMG_ERR_ARGS;
    *out = {};
    std::lock_guard<std::mutex> lock(c->mu);
    if (m)
        pump(c);
    CtxGuard guard(c->cu_ctx);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return AJI_IMG_ERR;
    }
    out->device_free = free_b;
    out->device_total = total_b;
    out->activations_shared = 1;
    std::lock_guard<std::mutex> run(c->run_mu);
    out->ctx_activations = (uint64_t)c->act_cap;
    const GpuTileScratch &g = c->gpu;
    out->ctx_scratch = g.img_cap + g.band_cap + g.rows_cap + g.wx_cap + g.wy_cap;
    if (m && m->state == AJI_IMG_STATE_READY) {
        out->model_weights = (uint64_t)m->weights;
        out->model_activations = (uint64_t)m->act_need;
        out->model_buffers = m->buf_bytes;
        if (m->native) {  // its buffers are its own, sized for its tile
            out->model_activations = (uint64_t)m->native_act;
            out->activations_shared = 0;
        }
    }
    return AJI_IMG_OK;
}

extern "C" AJI_IMG_EXPORT int aji_img_native_probe(aji_img_ctx *c, const aji_img_model_params *p,
                                                   aji_img_memory *out)
{
    if (!c || !out)
        return AJI_IMG_ERR_ARGS;
    *out = {};
    std::lock_guard<std::mutex> lock(c->mu);
    if (!p || !p->onnx_path) {
        c->set_error("aji_img_native_probe: no model path");
        return AJI_IMG_ERR_ARGS;
    }
    auto m = std::make_unique<aji_img_model>();
    std::vector<char> blob;
    AjiOnnxInput oin;
    if (!begin_load(c, p, m.get(), &blob, &oin))
        return AJI_IMG_ERR;
    if (!native_candidate(*m, oin)) {
        c->set_error(m->name + ": not for native kernels (" +
                     std::string(!native_enabled() ? "AJI_NATIVE is off" : m->in_ch != 3 ? "not 3-channel" : "fixed input size") + ")");
        return AJI_IMG_ERR;
    }
    CtxGuard guard(c->cu_ctx);
    std::string why;
    const bool ok = load_native(m.get(), blob, &why);
    if (ok) {
        out->model_weights = (uint64_t)m->weights;
        out->model_activations = (uint64_t)m->native_act;
        out->model_buffers = m->buf_bytes;
    }
    m->free_buffers();  // before measuring the device, so the probe's own model is not counted
    if (!ok) {
        c->set_error(m->name + ": native kernels not used: " + why);
        return AJI_IMG_ERR;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return AJI_IMG_ERR;
    }
    out->device_free = free_b;
    out->device_total = total_b;
    std::lock_guard<std::mutex> run(c->run_mu);
    out->ctx_activations = (uint64_t)c->act_cap;
    const GpuTileScratch &g = c->gpu;
    out->ctx_scratch = g.img_cap + g.band_cap + g.rows_cap + g.wx_cap + g.wy_cap;
    out->activations_shared = 0;
    return AJI_IMG_OK;
}

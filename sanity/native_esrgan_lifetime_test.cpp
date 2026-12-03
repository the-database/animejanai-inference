#include "aji_image.h"
#include "core/fileio.h"
#include "native/allocation_count.h"
#include "native/framenet.h"
#include "native/imgnet.h"
#include "native_lifetime_gpu.h"
#include "native/onnx_graph.h"
#include "native/pack.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>

using namespace ajinative;

using namespace ajinative::lifetime_test;

static void stock(LifetimePlan &plan)
{
    for (auto &b : plan.buffers)
        if (b.name && (!std::strcmp(b.name, "D1") || !std::strcmp(b.name, "D2"))) b.live = {{2,4}};
}

static std::vector<lifetime_test::Output> render(const OnnxGraph &graph, Shape built, const std::vector<Shape> &shapes,
                                  int tail_rows, bool reference)
{
    LifetimeCheck check;
    check.edit = reference ? stock : nullptr;
    check.poison = !reference;
    LifetimeCheck::active = &check;
    std::string why;
    auto net = ImgNet::create(graph, built.first, built.second, nullptr, &why, tail_rows);
    LifetimeCheck::active = nullptr;
    require(net && net->scale() == 2 && net->tail_rows() == tail_rows, why + " (ESRGAN 2x / tail)");
    std::vector<lifetime_test::Output> results;
    for (auto [w, h] : shapes) {
        const size_t area = size_t(w) * h, plane = 4 * area;
        lifetime_test::Output input(3 * area), result(3 * plane);
        uint32_t state = 167;
        for (auto &pixel : input) {
            state = 1664525u * state + 1013904223u;
            pixel = float_to_half_bits(float(state >> 16) / 65535.0f);
        }
        Device in(input.size()), out(tail_rows ? size_t(12) * w * tail_rows : result.size());
        gpu(cudaMemcpy(in.p, input.data(), input.size() * 2, cudaMemcpyHostToDevice));
        if (tail_rows) {
            gpu(net->body(in.p, false, w, h, nullptr));
            for (int r = 0; r < h; r += tail_rows) {
                const int end = std::min(r + tail_rows, h);
                const size_t owned = size_t(4) * w * (end - r);
                gpu(net->tail(w, h, r, end, out.p, false, nullptr));
                for (int c = 0; c < 3; ++c)
                    gpu(cudaMemcpy(result.data() + c * plane + size_t(4) * w * r, out.p + c * owned,
                                   owned * 2, cudaMemcpyDeviceToHost));
            }
        } else {
            gpu(net->run(in.p, false, out.p, false, w, h, nullptr));
            gpu(cudaMemcpy(result.data(), out.p, result.size() * 2, cudaMemcpyDeviceToHost));
        }
        require(check.error.empty(), check.error);
        results.push_back(std::move(result));
    }
    return results;
}

static void exact(const OnnxGraph &graph, Shape built, const std::vector<Shape> &shapes, int strip)
{
    const auto baseline = render(graph, built, shapes, strip, true);
    const auto candidate = render(graph, built, shapes, strip, false);
    for (size_t j = 0; j < shapes.size(); ++j) {
        const auto &a = baseline[j], &b = candidate[j];
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i] != b[i] || (b[i] & 0x7c00) == 0x7c00) {
                std::fprintf(stderr, "%dx%d built %dx%d tail %d element %zu: stock %04x, poisoned %04x\n",
                             shapes[j].first, shapes[j].second, built.first, built.second, strip, i, a[i], b[i]);
                throw std::runtime_error("FP16 output mismatch or nonfinite value");
            }
        std::printf("%dx%d built %dx%d tail %d: %zu FP16 values exact\n", shapes[j].first, shapes[j].second,
                    built.first, built.second, strip, a.size());
    }
}

static uint64_t account(aji_img_ctx *ctx, const std::string &path, int side, bool reference)
{
    const aji_img_model_params params{path.c_str(),side,side,32,AJI_IMG_LOAD_EVEN_TILES};
    LifetimeCheck probe_check, load_check;
    probe_check.edit = load_check.edit = reference ? stock : nullptr;
    const auto reported = account_native(ctx, params, probe_check, load_check);
    const auto total = reported[0] + reported[1] + reported[2];
    std::printf("%s %d: weights %llu, activations %llu, I/O %llu, total %llu\n", reference ? "stock" : "reuse",
                side, (unsigned long long)reported[0], (unsigned long long)reported[1],
                (unsigned long long)reported[2], (unsigned long long)total);
    return total;
}

static void set_env(const char *name, const char *val)
{
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

static void check_cpu_gpu_tiling(aji_img_ctx *ctx, const std::string &path, int side)
{
    const aji_img_model_params params{path.c_str(), side, side, 32, 0};
    aji_img_model *m = aji_img_load(ctx, &params);
    require(m != nullptr, aji_img_last_error(ctx));
    std::vector<uint8_t> in((size_t)side * side * 3);
    uint32_t state = 170;
    for (auto &px : in) {
        state = 1664525u * state + 1013904223u;
        px = (uint8_t)(state >> 24);
    }
    const int os = side * 2;
    std::vector<uint8_t> gpu_out((size_t)os * os * 3), cpu_out((size_t)os * os * 3);
    aji_img_buffer ib{side, side, 3, side * 3, in.data()};
    aji_img_buffer gb{os, os, 3, os * 3, gpu_out.data()};
    aji_img_buffer cb{os, os, 3, os * 3, cpu_out.data()};
    set_env("AJI_IMG_CPU_TILING", nullptr);
    require(aji_img_upscale(m, &ib, &gb, nullptr, nullptr) == AJI_IMG_OK, aji_img_last_error(ctx));
    set_env("AJI_IMG_CPU_TILING", "1");
    const int rc = aji_img_upscale(m, &ib, &cb, nullptr, nullptr);
    set_env("AJI_IMG_CPU_TILING", nullptr);
    aji_img_release(&m);
    require(rc == AJI_IMG_OK, aji_img_last_error(ctx));
    require(gpu_out == cpu_out, "CPU vs GPU tiling mismatch for split-tail ESRGAN");
    std::printf("cpu vs gpu tiling %dx%d: %zu bytes exact\n", side, side, gpu_out.size());
}

static void check_video_split(const OnnxGraph &graph, int w, int h, int strip)
{
    std::string why;
    const std::string saved = std::to_string(strip);
    set_env("AJI_IMG_TAIL_ROWS", saved.c_str());
    auto split = FrameNet::image(graph, w, h, nullptr, &why);
    require(split != nullptr, why + " (FrameNet::image split)");
    set_env("AJI_IMG_TAIL_ROWS", "0");
    auto unsplit = FrameNet::image(graph, w, h, nullptr, &why);
    set_env("AJI_IMG_TAIL_ROWS", saved.c_str());
    require(unsplit != nullptr, why + " (FrameNet::image unsplit)");
    require(split->device_bytes() < unsplit->device_bytes(), "video split tail did not reduce device_bytes");
    const size_t area = (size_t)w * h, plane = (size_t)split->out_w() * split->out_h();
    lifetime_test::Output input(3 * area), a(3 * plane), b(3 * plane);
    uint32_t state = 171;
    for (auto &px : input) {
        state = 1664525u * state + 1013904223u;
        px = float_to_half_bits(float(state >> 16) / 65535.0f);
    }
    Device din(input.size()), da(a.size()), db(b.size());
    gpu(cudaMemcpy(din.p, input.data(), input.size() * 2, cudaMemcpyHostToDevice));
    gpu(split->run(din.p, da.p, nullptr));
    gpu(unsplit->run(din.p, db.p, nullptr));
    gpu(cudaMemcpy(a.data(), da.p, a.size() * 2, cudaMemcpyDeviceToHost));
    gpu(cudaMemcpy(b.data(), db.p, b.size() * 2, cudaMemcpyDeviceToHost));
    require(a == b, "FrameNet::image split vs unsplit output mismatch");
    std::printf("video split %dx%d tail %d: %zu vs %zu bytes, %zu FP16 values exact\n", w, h, strip,
                split->device_bytes(), unsplit->device_bytes(), a.size());
}

int main(int argc, char **argv)
{
    const char *dir = std::getenv("AJI_TEST_IMAGE_MODELS");
    if (!dir || !*dir) { std::puts("Set AJI_TEST_IMAGE_MODELS to the shipped ONNX directory"); return 77; }
    if (argc != 2) return 1;
    const int strip = std::atoi(argv[1]);
    try {
        const auto path = (std::filesystem::u8path(dir) / "2x_MangaJaNai_2048p_V1_ESRGAN_95k_fp16.onnx").u8string();
        std::vector<char> blob;
        OnnxGraph graph;
        std::string why;
        require(ajicore::read_file_bytes(path, &blob), "cannot read the shipped ESRGAN fixture");
        const bool parsed = parse_onnx(blob.data(), blob.size(), &graph, &why);
        require(parsed, why);
        exact(graph, {1536,1536}, {{1536,1536}}, strip);
        exact(graph, {896,640}, {{896,640},{512,384}}, strip);

        aji_img_create_params make{};
        make.api_version = AJI_IMAGE_API_VERSION;
        make.backend = AJI_IMG_TENSORRT;
        char error[512]{};
        auto *ctx = aji_img_create(&make, error, sizeof(error));
        require(ctx, error);
        for (int side : {1536,2048}) {
            const uint64_t before = account(ctx, path, side, true), after = account(ctx, path, side, false);
            const uint64_t saved = strip ? uint64_t(side / 2) * (side / 2) * 64 * 2 : 0;
            require(before == after + saved, "unexpected ESRGAN arena size change");
        }
        if (strip > 0) {
            check_cpu_gpu_tiling(ctx, path, 600);
            check_video_split(graph, 640, 384, strip);
            check_video_split(graph, 640, 383, strip);
        }
        aji_img_destroy(&ctx);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}

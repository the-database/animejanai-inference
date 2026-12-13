#include "aji_image.h"
#include "cuda_allocations.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>

static bool exercise(aji_img_ctx *ctx, const char *path, const Allocations &state, bool probe)
{
    const aji_img_model_params params{path, 128, 128, 32, AJI_IMG_LOAD_EVEN_TILES};
    const auto baseline = state.live;
    for (int i = 0; i < 3; ++i) {
        const auto before = state.allocations;
        aji_img_memory info{};
        if (probe) {
            if (aji_img_native_probe(ctx, &params, &info) != AJI_IMG_OK) return false;
        } else {
            auto *model = aji_img_load(ctx, &params);
            if (!model) return false;
            const bool native = aji_img_memory_get(ctx, model, &info) == AJI_IMG_OK &&
                                info.model_activations && !info.activations_shared;
            aji_img_release(&model);
            if (!native) return false;
        }
        if (state.allocations == before || state.live != baseline) {
            size_t extra = 0;
            for (const auto &p : state.live)
                if (!baseline.count(p.first)) extra += p.second;
            std::fprintf(stderr, "%s iteration %d: %zu new live device bytes, %zu CUDA allocations observed\n",
                         probe ? "probe" : "release", i + 1, extra, state.allocations - before);
            return false;
        }
    }
    return true;
}

int main()
{
    const char *dir = std::getenv("AJI_TEST_IMAGE_MODELS");
    if (!dir || !*dir) {
        std::puts("Set AJI_TEST_IMAGE_MODELS to the shipped image ONNX directory");
        return 77;
    }
    const char *names[] = {
        "2x_MangaJaNai_2048p_V1_ESRGAN_95k_fp16.onnx",
        "2x_IllustrationJaNai_V3denoise_FDAT_M_unshuffle_30k_fp16.onnx",
        "4x_IllustrationJaNai_V3detail_DAT2_28k_bf16.onnx",
        "4x_IllustrationJaNai_V3detail_HAT_L_28k_bf16.onnx",
        "2x_IllustrationJaNai_V3denoise_SPAN_S_30k_fp16.onnx",
    };
    aji_img_create_params make{};
    make.api_version = AJI_IMAGE_API_VERSION;
    make.backend = AJI_IMG_TENSORRT;
    char err[512]{};
    auto *ctx = aji_img_create(&make, err, sizeof(err));
    if (!ctx) { std::fprintf(stderr, "%s\n", err); return 1; }

    Allocations state;
    CUpti_SubscriberHandle sub{};
    bool ok = trace_allocations(state, sub);
    if (ok) {
        for (const char *name : names) {
            const auto path = (std::filesystem::u8path(dir) / name).u8string();
            for (bool probe : {false, true}) {
                if (!exercise(ctx, path.c_str(), state, probe)) {
                    std::fprintf(stderr, "%s: %s failed, %s\n", name, probe ? "probe" : "release", aji_img_last_error(ctx));
                    ok = false;
                }
            }
        }
    }
    if (sub) cuptiUnsubscribe(sub);
    aji_img_destroy(&ctx);
    return ok ? 0 : 1;
}

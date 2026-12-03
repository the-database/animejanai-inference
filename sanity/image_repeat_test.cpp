// aji_image_repeat_test: every image model in AJI_TEST_IMAGE_MODELS that runs on the native kernels
// upscales the same image twice, and the two outputs must be the same bytes.
//
// The native kernels' channel sums and statistics (HAT's and DAT's channel gates, DAT's and FDAT's
// channel attention) once added their CTAs' partial sums with float atomics, whose order changes from
// run to run: outputs a level apart in ~5% of bytes, which made checksum comparisons of those models
// useless. They now add per-CTA rows in a fixed order (native/psum.h); this keeps it that way.
//
// Exit 77 (skipped) without AJI_TEST_IMAGE_MODELS or without a model the native kernels run.
#include "aji_image.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

// A page-like test image: smooth gradients, hard edges and some noise, the same on every run.
std::vector<uint8_t> image(int w, int h, int ch)
{
    std::vector<uint8_t> px((size_t)w * h * ch);
    uint32_t r = 12345;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            for (int c = 0; c < ch; c++) {
                r = r * 1664525u + 1013904223u;
                int v = (x * 255 / w + c * 60) % 256;
                if ((x / 24 + y / 24) % 3 == 0) v = 255 - v;
                if ((y / 7) % 5 == 2 && x % 40 < 3) v = 0;
                v += (int)(r >> 28) - 8;
                px[((size_t)y * w + x) * ch + c] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
            }
    return px;
}

}  // namespace

int main()
{
    const char *dir = std::getenv("AJI_TEST_IMAGE_MODELS");
    if (!dir || !*dir) {
        std::puts("Set AJI_TEST_IMAGE_MODELS to a directory of ONNX image models");
        return 77;
    }
    aji_img_create_params cp{};
    cp.api_version = AJI_IMAGE_API_VERSION;
    cp.backend = AJI_IMG_TENSORRT;
    char err[512]{};
    aji_img_ctx *ctx = aji_img_create(&cp, err, sizeof(err));
    if (!ctx) {
        std::printf("no CUDA image context: %s\n", err);
        return 77;
    }
    std::vector<std::string> paths;
    for (const auto &e : std::filesystem::directory_iterator(std::filesystem::u8path(dir)))
        if (e.is_regular_file() && e.path().extension() == ".onnx") paths.push_back(e.path().u8string());
    std::sort(paths.begin(), paths.end());
    // 300x200 at 128-pixel tiles: several tiles, ragged at the right and bottom
    constexpr int W = 300, H = 200, tile = 128, overlap = 32;
    int ran = 0, fails = 0;
    for (const std::string &path : paths) {
        const std::string name = std::filesystem::u8path(path).filename().u8string();
        const aji_img_model_params mp{path.c_str(), tile, tile, overlap, 0};
        aji_img_memory mem{};
        if (aji_img_native_probe(ctx, &mp, &mem) != AJI_IMG_OK) {
            std::printf("skip %s: not native (%s)\n", name.c_str(), aji_img_last_error(ctx));
            continue;
        }
        aji_img_model *m = aji_img_load(ctx, &mp);
        aji_img_model_info info{};
        if (!m || aji_img_model_info_get(m, &info) != AJI_IMG_OK) {
            std::printf("FAIL %s: load: %s\n", name.c_str(), aji_img_last_error(ctx));
            fails++;
            if (m) aji_img_release(&m);
            continue;
        }
        const int ch = info.in_channels == 1 ? 1 : 3, OW = W * info.scale, OH = H * info.scale;
        std::vector<uint8_t> in = image(W, H, ch), out[2];
        bool ok = true;
        for (auto &o : out) {
            o.assign((size_t)OW * OH * ch, 0);
            const aji_img_buffer bi{W, H, ch, (ptrdiff_t)W * ch, in.data()}, bo{OW, OH, ch, (ptrdiff_t)OW * ch, o.data()};
            if (aji_img_upscale(m, &bi, &bo, nullptr, nullptr) != AJI_IMG_OK) {
                std::printf("FAIL %s: upscale: %s\n", name.c_str(), aji_img_last_error(ctx));
                ok = false;
                break;
            }
        }
        if (ok) {
            size_t n = 0, first = 0;
            for (size_t i = out[0].size(); i-- > 0;)
                if (out[0][i] != out[1][i]) n++, first = i;
            if (n) {
                std::printf("FAIL %s: the second run differs in %zu of %zu bytes (first at %zu: %d vs %d)\n", name.c_str(), n,
                            out[0].size(), first, out[0][first], out[1][first]);
                ok = false;
            } else {
                std::printf("ok   %s: %dx%d -> %dx%d twice, the same bytes\n", name.c_str(), W, H, OW, OH);
            }
        }
        fails += !ok;
        ran++;
        aji_img_release(&m);
    }
    aji_img_destroy(&ctx);
    if (!ran) {
        std::puts("no native model found");
        return 77;
    }
    std::printf("image repeat: %s (%d models)\n", fails ? "FAIL" : "OK", ran);
    return fails ? 1 : 0;
}

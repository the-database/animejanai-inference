// Reconfigure one video context shared -> owned -> shared, then destroy it while sharing.
#include "aji.h"
#include "cuda_allocations.h"
#include "native/device.h"

#include <cstdlib>
#include <cstring>

int main(int argc, char **argv)
{
    if (argc != 2) return 1;
    const char *dir = std::getenv("AJI_TEST_VIDEO_MODELS");
    if (!dir || !*dir) {
        std::puts("Set AJI_TEST_VIDEO_MODELS to the shipped video ONNX directory");
        return 77;
    }
    const int sm = ajinative::current_cuda_sm();
    if (!ajinative::hd_span_fuses_sm(sm / 10, sm % 10)) return 77;

    aji_create_params params{};
    params.api_version = AJI_API_VERSION;
    params.conf_path = argv[1];
    params.model_dir = dir;
    params.slot = 1;
    auto *ctx = aji_create(&params);
    if (!ctx) return 1;

    Allocations state;
    CUpti_SubscriberHandle sub{};
    bool ok = trace_allocations(state, sub);
    constexpr int w = 640, h = 360;
    for (int slot : {1, 2, 1}) {
        if (!ok) break;
        const bool shared = slot == 1;
        int ow = 0, oh = 0;
        if (aji_set_slot(ctx, slot) != AJI_OK || aji_configure(ctx, w, h, 24, &ow, &oh) != 1 ||
            ow != (shared ? 2 * w : w / 2) || oh != (shared ? 2 * h : h / 2) ||
            !std::strstr(aji_current_log(ctx), "fused gate and projection")) {
            std::fprintf(stderr, "slot %d failed: %s\n%s\n", slot, aji_last_error(ctx), aji_current_log(ctx));
            ok = false;
            break;
        }
        // Balanced's 64-channel feature maps are distinct in size from either RGB frame.
        // At 25% pre-resize the two owned buffers are source-sized. The FP32 resize
        // scratch would also be source-sized at 50%, so avoid that ambiguity.
        constexpr size_t rgb = size_t(3) * w * h * 2;
        int source = 0, scaled = 0;
        for (const auto &p : state.live) {
            source += p.second == rgb;
            scaled += p.second == 4 * rgb;
        }
        std::printf("slot %d: %d source and %d scaled RGB allocations\n", slot, source, scaled);
        ok = !state.live.empty() && source == (shared ? 0 : 2) && scaled == 0;
    }
    aji_destroy(&ctx);
    if (sub) cuptiUnsubscribe(sub);
    if (ctx || state.failed_free || !state.live.empty()) {
        std::fprintf(stderr, "%zu live allocations after destroy, free failed: %d\n", state.live.size(), state.failed_free);
        return 1;
    }
    return ok ? 0 : 1;
}

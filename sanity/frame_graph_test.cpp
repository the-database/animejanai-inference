// Host-only checks for the capture key and per-plane argument rebinding.
#include "core/env_switch.h"
#include "frame_graph.h"
#include <cstdio>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main()
{
    aji_frame in{}, out{};
    in.format = AJI_FMT_NV12;
    in.siting = AJI_SITING_LEFT;
    const auto original = ajigraph::frame_key(in, out);
    for (aji_frame *frame : {&in, &out}) {
        for (auto field : {&aji_frame::width, &aji_frame::height, &aji_frame::format}) {
            ++(frame->*field);
            CHECK(ajigraph::frame_key(in, out) != original);
            --(frame->*field);
        }
    }
    for (auto field : {&aji_frame::matrix, &aji_frame::range, &aji_frame::siting}) {
        ++(in.*field);
        CHECK(ajigraph::frame_key(in, out) != original);
        --(in.*field);
        ++(out.*field);
        CHECK(ajigraph::frame_key(in, out) == original);
        --(out.*field);
    }
    for (int format : {AJI_FMT_YUV444P16, AJI_FMT_YUV444P10MSB, AJI_FMT_YUV444P12MSB}) {
        aji_frame planar = in;
        planar.format = format;
        planar.siting = AJI_SITING_LEFT;
        const auto left = ajigraph::frame_key(planar, out);
        planar.siting = AJI_SITING_CENTER;
        CHECK(ajigraph::frame_key(planar, out) == left);
    }
    for (int format : {AJI_FMT_BGRA8, AJI_FMT_RGBA8}) {
        aji_frame packed = in;
        packed.format = format;
        const auto key = ajigraph::frame_key(packed, out);
        ++packed.matrix;
        ++packed.range;
        ++packed.siting;
        CHECK(ajigraph::frame_key(packed, out) == key);
    }
    int pixels[4]{};
    out.plane[1] = &pixels[0]; out.stride[1] = 128;
    out.plane[2] = &pixels[1]; out.stride[2] = 192;
    CHECK(ajigraph::frame_key(in, out) == original);
    const ajigraph::PlaneKernel kernel{nullptr, 7, 2, 1, 2, true, true};
    ajigraph::KernelArgs args{};
    args.fill(&pixels[0]);
    kernel.bind(args.data(), out);
    CHECK(kernel.matches(args.data(), out));
    aji_frame next = out;
    next.stride[2] += 64;
    CHECK(!kernel.matches(args.data(), next));
    next = out;
    next.plane[1] = &pixels[3];
    CHECK(!kernel.matches(args.data(), next));
    next.stride[1] += 32;
    kernel.bind(args.data(), next);
    CHECK(kernel.matches(args.data(), next));
    CHECK(args[0] == &pixels[0] && args[1] == &pixels[0] && args[6] == &pixels[0]);
    CHECK(args[2] == &next.plane[1] && args[3] == &next.stride[1]);
    CHECK(args[4] == &next.plane[2] && args[5] == &next.stride[2]);

    // Argument values are kept by value and pointed at per update, so a node can move.
    ajigraph::PlaneKernel owned{nullptr, 4, 0, 0, 1, false, true};
    owned.size = {8, 8, 24, 4};
    owned.align = {8, 8, 4, 4};
    void *ptr = &pixels[2];
    ptrdiff_t pitch = 256;
    float csp[6] = {1, 2, 3, 4, 5, 6};
    int width = 77;
    void *src[4] = {&ptr, &pitch, csp, &width};
    std::vector<ajigraph::ArgValues> nodes(1);
    CHECK(owned.own(src, nodes[0]));
    ptr = nullptr, pitch = 0, csp[0] = 0, width = 0;  // the source may change after the copy
    nodes.resize(64);                                  // reallocates, moving the copy
    ajigraph::KernelArgs moved{};
    owned.point(nodes[0], moved.data());
    CHECK(*(void **)moved[0] == &pixels[2] && *(ptrdiff_t *)moved[1] == 256);
    CHECK(((float *)moved[2])[0] == 1 && ((float *)moved[2])[5] == 6 && *(int *)moved[3] == 77);
    for (int i = 0; i < 4; ++i)
        CHECK((unsigned char *)moved[i] >= nodes[0].bytes &&
              (unsigned char *)moved[i] < nodes[0].bytes + sizeof(nodes[0].bytes));
    owned.size[3] = 250;  // past the storage: refused, nothing copied
    CHECK(!owned.own(src, nodes[1]));

    // AJI_NO_GRAPH / AJI_NATIVE values
    using ajicore::env_switch;
    using ajicore::EnvSwitch;
    CHECK(env_switch(nullptr) == EnvSwitch::Unset);
    for (const char *v : {"", " ", "\t "})
        CHECK(env_switch(v) == EnvSwitch::Unset);
    for (const char *v : {"0", "0 ", " off", "FALSE", "no", "Off", "\tfalse\r\n"})
        CHECK(env_switch(v) == EnvSwitch::Off);
    for (const char *v : {"1", "yes", "2", "on", "o", "nope", "00", "0 0", "of"})
        CHECK(env_switch(v) == EnvSwitch::On);
    return 0;
}

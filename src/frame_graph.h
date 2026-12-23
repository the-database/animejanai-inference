// Host-side description of the caller-owned arguments in the CUDA frame conversion kernels.
#pragma once

#include <array>
#include <cstring>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "aji.h"

struct aji_plan;

namespace ajigraph {

using FrameKey = std::array<int, 9>;

inline FrameKey frame_key(const aji_frame &in, const aji_frame &out)
{
    // run_post uses input colorimetry and fixed left siting for subsampled output.
    if (aji_format_is_packed_rgb(in.format))
        return {in.format, in.width, in.height, 0, 0, 0, out.format, out.width, out.height};
    const int siting = aji_format_is_444(in.format) ? 0 : in.siting;
    return {in.format, in.width, in.height, in.matrix, in.range, siting,
            out.format, out.width, out.height};
}

// Byte storage for a kernel's argument values.
struct alignas(16) ArgValues {
    unsigned char bytes[256];
};

struct PlaneKernel {
    const void *symbol;
    int nargs, plane_arg, first_plane, planes;
    bool output, expected;
    std::array<unsigned short, 15> size{}, align{};

    bool matches(void *const *args, const aji_frame &frame) const
    {
        for (int j = 0; j < planes; ++j) {
            const int a = plane_arg + 2 * j, p = first_plane + j;
            if (std::memcmp(args[a], &frame.plane[p], sizeof(frame.plane[p])) ||
                std::memcmp(args[a + 1], &frame.stride[p], sizeof(frame.stride[p])))
                return false;
        }
        return true;
    }

    // Calls f(i, offset) for each argument's place in ArgValues; false if they don't all fit.
    template<class F>
    bool each_value(F &&f) const
    {
        size_t offset = 0;
        for (int i = 0; i < nargs; ++i) {
            offset = (offset + align[i] - 1) / align[i] * align[i];
            if (offset + size[i] > sizeof(ArgValues::bytes)) return false;
            f(i, offset);
            offset += size[i];
        }
        return true;
    }

    // Copy the argument values `src` points at into `values`; false (nothing copied) if they
    // don't fit.
    bool own(void *const *src, ArgValues &values) const
    {
        return each_value([](int, size_t) {}) &&
               each_value([&](int i, size_t at) { std::memcpy(values.bytes + at, src[i], size[i]); });
    }

    // Point `args` at the copies in `values`. Built for each update, never stored: a node that
    // holds `values` can move (its vector grows), which would leave stored pointers dangling.
    void point(ArgValues &values, void **args) const
    {
        each_value([&](int i, size_t at) { args[i] = values.bytes + at; });
    }

    void bind(void **args, const aji_frame &frame) const
    {
        for (int j = 0; j < planes; ++j) {
            const int a = plane_arg + 2 * j, p = first_plane + j;
            args[a] = const_cast<void **>(&frame.plane[p]);
            args[a + 1] = const_cast<ptrdiff_t *>(&frame.stride[p]);
        }
    }
};

using KernelArgs = std::array<void *, 15>;

template<int Arg, class Signature, size_t... J>
constexpr bool has_plane_pitches(std::index_sequence<J...>)
{
    return ((std::is_pointer_v<std::tuple_element_t<Arg + 2 * J, Signature>> &&
             std::is_same_v<std::tuple_element_t<Arg + 2 * J + 1, Signature>, ptrdiff_t>) && ...);
}

template<int Arg, int FirstPlane, int Planes, class... Args>
static PlaneKernel plane_kernel(void (*fn)(Args...), bool output, bool expected)
{
    static_assert(Arg + 2 * Planes <= sizeof...(Args) && sizeof...(Args) <= KernelArgs{}.size());
    static_assert(has_plane_pitches<Arg, std::tuple<Args...>>(std::make_index_sequence<Planes>{}),
                  "Each caller plane must be a pointer followed by a ptrdiff_t byte pitch");
    PlaneKernel kernel{reinterpret_cast<const void *>(fn), (int)sizeof...(Args), Arg, FirstPlane, Planes, output, expected};
    kernel.size = {(unsigned short)sizeof(Args)...};
    kernel.align = {(unsigned short)alignof(Args)...};
    return kernel;
}

std::vector<PlaneKernel> conversion_kernels(int in_fmt, int out_fmt, const aji_plan *post,
                                            const PlaneKernel *direct = nullptr);

}  // namespace ajigraph

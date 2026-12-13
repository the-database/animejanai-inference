// Host-side description of the caller-owned arguments in the CUDA frame conversion kernels.
#pragma once

#include <array>
#include <cstring>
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

// Byte storage for a kernel's argument values (the largest is an aji_csp of a few floats).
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
std::vector<PlaneKernel> conversion_kernels(int in_fmt, int out_fmt, const aji_plan *post);

}  // namespace ajigraph

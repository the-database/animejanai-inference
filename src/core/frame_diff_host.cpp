#include "core/frame_diff_host.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "frame_diff.h"

namespace ajicore {

namespace {

// One plane: the max over 8x8 tiles of mean |b - a| per component, and (luma) the signed sums
// per 4x4 region of tiles, as k_tile_diff.
template <typename T, int C>
void plane_diff(const uint8_t *a, ptrdiff_t sa, const uint8_t *b, ptrdiff_t sb, int w, int h, float scale,
                bool regions, float *max_tile, long long sum[16])
{
    const int tiles_x = (w + 7) >> 3, tiles_y = (h + 7) >> 3;
    for (int ty = 0; ty < tiles_y; ty++) {
        for (int tx = 0; tx < tiles_x; tx++) {
            const int x0 = tx * 8, y0 = ty * 8;
            const int nx = std::min(8, w - x0), ny = std::min(8, h - y0);
            unsigned int asum[C] = {};
            int ssum = 0;
            for (int y = 0; y < ny; y++) {
                const T *ra = (const T *)(a + (size_t)(y0 + y) * sa) + (size_t)x0 * C;
                const T *rb = (const T *)(b + (size_t)(y0 + y) * sb) + (size_t)x0 * C;
                for (int x = 0; x < nx; x++)
                    for (int k = 0; k < C; k++) {
                        const int d = (int)rb[x * C + k] - (int)ra[x * C + k];
                        asum[k] += (unsigned int)std::abs(d);
                        ssum += d;
                    }
            }
            const float inv = aji_frame_diff_tile_inv(scale, nx * ny);
            for (int k = 0; k < C; k++) *max_tile = std::max(*max_tile, (float)asum[k] * inv);
            if (regions) sum[(ty * 4 / tiles_y) * 4 + tx * 4 / tiles_x] += ssum;
        }
    }
}

} // namespace

int frame_diff_host(const aji_frame *a, const aji_frame *b, aji_frame_diff_result *out)
{
    if (!a || !b || !out || !a->plane[0] || !a->plane[1] || !b->plane[0] || !b->plane[1]) return AJI_ERR;
    const int f = a->format;
    if ((f != AJI_FMT_NV12 && f != AJI_FMT_P010) || b->format != f) return AJI_ERR_FORMAT;
    if (a->width != b->width || a->height != b->height || a->width < 1 || a->height < 1) return AJI_ERR_SHAPE;
    const float scale = aji_frame_diff_scale(f);
    float m = 0.0f;
    long long sum[16] = {};
    for (int p = 0; p < 2; p++) {
        const int w = p ? (a->width + 1) / 2 : a->width, h = p ? (a->height + 1) / 2 : a->height;
        const auto *pa = (const uint8_t *)a->plane[p];
        const auto *pb = (const uint8_t *)b->plane[p];
        const ptrdiff_t sa = a->stride[p], sb = b->stride[p];
        if (f == AJI_FMT_NV12) {
            if (p == 0) plane_diff<uint8_t, 1>(pa, sa, pb, sb, w, h, scale, true, &m, sum);
            else plane_diff<uint8_t, 2>(pa, sa, pb, sb, w, h, scale, false, &m, sum);
        } else {
            if (p == 0) plane_diff<uint16_t, 1>(pa, sa, pb, sb, w, h, scale, true, &m, sum);
            else plane_diff<uint16_t, 2>(pa, sa, pb, sb, w, h, scale, false, &m, sum);
        }
    }
    out->max_tile = m;
    aji_frame_diff_regions(a->width, a->height, f, 1, sum, out->region_mean);
    return AJI_OK;
}

} // namespace ajicore

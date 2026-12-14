/*
 * native/lane_attn.h — flash attention over windows or routed tiles with "position lanes": the
 * relative position bias of a head factorised into a few extra q / k dims (stationary Fourier
 * factors, SST's RIB, ...), concatenated to the content dims so that it costs MMA k-steps and no
 * bias matrix (as native/sst_kernels.h's tribattn, generalised):
 *
 *   - window mode: ws x ws windows on a grid that starts at (-shift, -shift); positions outside the
 *     image read the mirror-reflected pixel (reflection without repeating the edge) on every side,
 *     queries outside the image write nothing. ws * ws a multiple of 128 (16, 32, ...), or ws = 8
 *     (two windows per CTA). Lanes come from per-head tables over the window's positions.
 *   - tile mode: 16 x 16 query tiles; each (head, tile) attends to the 4 tiles listed for it (1024
 *     keys), tiles past the image's bottom / right reflected. The key lanes are [cos, sin] of the
 *     phase f . d for 4 frequencies f per head, d the key's offset from the query tile's centre, so
 *     they rotate with the tile displacement exactly (FlashRelay's Flash-IET). Optionally the share
 *     of each listed tile in the softmax, averaged over the tile's 256 queries (padding included),
 *     for routing the next blocks (tile_route).
 *
 * q . k = [q | qlane] . [k | klane] with q content of cd dims (8 or 24) and 8 lanes, v 32 dims; q and
 * qlane pre-scaled by the attention scale times log2(e). The output is multiplied by sigmoid(gate)
 * when a gate is given.
 */
#ifndef AJI_NATIVE_LANE_ATTN_H
#define AJI_NATIVE_LANE_ATTN_H

#include <cuda_runtime.h>

namespace ajinative {

struct TLaneAttn {
    const void *qkv = nullptr;  // tokens [H][W][sq] fp16
    int sq = 0;
    int qo = 0, ko = 0, vo = 0;  // columns of the launch's first head: q content, k content, v (16-byte aligned)
    int hqk = 0, hv = 0;         // column step per head: q / k, and v
    int ho = 0;                  // column step per head of the gate and the output (0: hv)
    int cd = 0;                  // content dims per head: 8 or 24
    int heads = 0, H = 0, W = 0;
    // window mode (tiles == null)
    int ws = 0, shift = 0;
    const void *qlane = nullptr;  // [heads][T][8] fp16, pre-scaled; tile mode: [heads][256][8]
    const void *klane = nullptr;  // [heads][T][8] fp16 (window mode)
    // tile mode
    const int *tiles = nullptr;    // [heads][nt][4] tile indices (row-major over the ceil(H/16) x ceil(W/16) grid)
    const float *kfreq = nullptr;  // [heads][4][2] (fy, fx)
    float *mass = nullptr;         // [heads][nt][4], accumulated into (zeroed by the caller), or null
    const void *gate = nullptr;    // gate logits [H][W][sg] fp16 at column go + h * ho, or null
    int sg = 0, go = 0;
    void *out = nullptr;  // [H][W][so] fp16 at column oo + h * ho
    int so = 0, oo = 0;
    bool rev = false;  // blocks in reverse order (see TBlk::rev)
};
cudaError_t tlaneattn(const TLaneAttn &a, cudaStream_t s);

// Tile routing for tlaneattn's tile mode (FlashRelay's Flash-IET), on the 16 x 16 tile grid of an
// H x W map (tiles past the edge reflected):
//   - tile_desc: per (head, tile) the L2-normalised means of q and k content (cd dims each) into
//     dq, dk [heads][nt][cd] floats;
//   - tile_route seed (explore = false): per (head, tile) the 16 tiles of a fixed neighbourhood;
//     explore: the seed's 3 tiles plus the seed lists of the two of them with the largest mass;
//     the best 3 distinct other tiles by dq . dk - lambda * distance / 16 (ties to the lower
//     index) after the tile itself: ids [heads][nt][4].
cudaError_t tile_desc(const void *qkv, int sq, int qo, int ko, int hqk, int cd, int heads, int H, int W, float *dq, float *dk, cudaStream_t s);
cudaError_t tile_route(const float *dq, const float *dk, int cd, int heads, int H, int W, bool explore, const int *seed_ids,
                       const float *seed_mass, float lambda, int *ids, cudaStream_t s);

}  // namespace ajinative

#endif

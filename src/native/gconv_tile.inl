// Shared kernel body. p selects one convolution and grid_z selects its output chunk and K split.
#if AJI_GCONV_ARCH_OK
    constexpr int TH = WARPS, CP = KCH + 8, SP = COUTP + 8, NT = COUTP / 8, NJ = NT / 2, KCK = KCH / 16;
    [[maybe_unused]] constexpr int VPP = KCH / 8;
    constexpr int TR = S == 1 ? TH + 2 : 2 * TH + 1, TC = S == 1 ? TW + 2 : 2 * TW + 1;
    static_assert(KCH % 16 == 0 && COUTP % 16 == 0, "channel counts are multiples of 16");
    static_assert(IN == 0 || KCH == 16, "NCHW inputs are one 16-channel chunk");
    extern __shared__ __align__(16) unsigned char smraw[];
    half *sm = reinterpret_cast<half *>(smraw);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int by = blockIdx.y;
#ifndef AJI_GCONV_NO_BAT
    if constexpr (BAT) {
        const int b = by / p.tiles_y;
        by -= b * p.tiles_y;
        const size_t ip = (size_t)b * p.IH * p.IW, op = (size_t)b * p.H * p.W;
        p.src += ip * p.sstride;
        p.dst += op * p.dstride;
        if (p.r1) p.r1 += op * p.r1s;
        if (p.r2) p.r2 += op * p.r2s;
        if (p.ws) p.ws += op * p.coutp_all;
    }
#endif
    const int tx0 = blockIdx.x * TW, ty0 = by * TH;
    const int iy0 = S * ty0 - 1, ix0 = S * tx0 - 1;
    const int och = grid_z / p.ksplit, kz = grid_z % p.ksplit;
    const uint4 *wt = p.w + och * p.wchunk;
    const int units = p.nchunks * 9, u0 = kz * units / p.ksplit, u1 = (kz + 1) * units / p.ksplit;

    uint32_t acc[NT][2];
    [[maybe_unused]] float accf[NT][4];
#pragma unroll
    for (int n = 0; n < NT; n++) {
        acc[n][0] = acc[n][1] = 0u;
#pragma unroll
        for (int k = 0; k < 4; k++) accf[n][k] = 0.f;
    }

    // Halo buffers: when a 32-channel-chunk convolution has several K chunks (and no K split) the next
    // chunk's cp.async is issued before the current chunk's MMAs (two buffers, alternating), so the
    // global load overlaps compute. 64-channel chunks keep one buffer: doubling their halo would halve
    // the CTAs per SM.
    constexpr int HALO = TR * TC * CP;  // halfs per halo buffer
    const int c0 = u0 / 9, c1 = min(p.nchunks, (u1 + 8) / 9);
    const bool dbl = KCH <= 32 && p.nchunks > 1 && p.ksplit == 1;  // next chunk's halo overlaps this chunk's MMAs
    // Weight block of one tap: p.kct 16-channel K chunks, each NJ vectors per lane. A tap's base is a
    // constant offset from the previous tap's, so the per-load address arithmetic is immediate-only.
    auto weight_tap = [&](int c, int t) {
        return wt + ((size_t)t * p.kct + c * KCK) * (NJ * 32) + lane;
    };
    auto load_chunk = [&](int c, half *dst) {
        for (int i = tid; i < TR * TC * VPP; i += WARPS * 32) {
            const int px = i / VPP, v = i % VPP, r = px / TC, col = px % TC;
            const int gc = S == 1 ? col : (col < TW + 1 ? 2 * col : 2 * (col - (TW + 1)) + 1);
            const int yy = iy0 + r, xx = ix0 + gc;
            const bool ok = yy >= 0 && yy < p.IH && xx >= 0 && xx < p.IW;
            const size_t sp = p.up2 ? (size_t)(yy >> 1) * (p.IW >> 1) + (xx >> 1) : (size_t)yy * p.IW + xx;
            g_cp16(dst + px * CP + v * 8, ok ? p.src + sp * p.sstride + c * KCH + v * 8 : p.src, ok ? 16 : 0);
        }
    };
    if constexpr (IN == 0) {
        if (dbl && c0 < c1) {
            load_chunk(c0, sm + (c0 & 1 ? HALO : 0));
            g_cp_commit();
        }
    }
#pragma unroll 1
    for (int c = c0; c < c1; c++) {
        half *buf = sm + (dbl && (c & 1) ? HALO : 0);
        const int t0 = max(u0 - c * 9, 0), t1 = min(u1 - c * 9, 9);
        if constexpr (IN == 0) {
            if (dbl) {
                if (c + 1 < c1) {
                    load_chunk(c + 1, sm + (!(c & 1) ? HALO : 0));
                    g_cp_commit();
                    g_cp_wait_group<1>();
                } else {
                    g_cp_wait_all();
                }
            } else {
                load_chunk(c, sm);
                g_cp_commit();
                g_cp_wait_all();
            }
        } else {
            // NCHW 3-channel input at stride 2: one aligned 4-byte load per (row, column pair) covers
            // the even column (high half) and the odd column to its left (low half), so consecutive
            // threads read consecutive words instead of striding over every other pixel.
            static_assert(S == 2, "NCHW input is stride 2");
            constexpr int PAIRS = TW + 1;
            auto store_vec = [&](int px, half a, half b, half c2, bool ok) {
                uint4 *o = reinterpret_cast<uint4 *>(buf + px * CP);
                o[0] = ok ? make_uint4((uint32_t)__half_as_ushort(a) | ((uint32_t)__half_as_ushort(b) << 16),
                                       (uint32_t)__half_as_ushort(c2), 0u, 0u)
                          : make_uint4(0u, 0u, 0u, 0u);
                o[1] = make_uint4(0u, 0u, 0u, 0u);
            };
            for (int i = tid; i < TR * PAIRS; i += WARPS * 32) {
                const int r = i / PAIRS, c = i % PAIRS;
                const int yy = iy0 + r;
                const int xe = ix0 + 2 * c;  // even tile column c
                const int xo = xe - 1;       // odd tile column TW + 1 + (c - 1)
                const bool row_ok = yy >= 0 && yy < p.IH;
                half he[3] = {__float2half(0.f), __float2half(0.f), __float2half(0.f)};
                half ho[3] = {__float2half(0.f), __float2half(0.f), __float2half(0.f)};
                const bool word_ok = row_ok && xo >= 0 && xo + 1 < p.IW;
                if (word_ok) {
#pragma unroll
                    for (int k = 0; k < 3; k++) {
                        const half2 w = *reinterpret_cast<const half2 *>(p.src + (size_t)k * p.sstride + (size_t)yy * p.IW + xo);
                        ho[k] = __low2half(w);
                        he[k] = __high2half(w);
                    }
                } else if (row_ok) {
                    const bool e_ok = xe >= 0 && xe < p.IW, o_ok = xo >= 0 && xo < p.IW;
#pragma unroll
                    for (int k = 0; k < 3; k++) {
                        const half *pl = p.src + (size_t)k * p.sstride + (size_t)yy * p.IW;
                        if (e_ok) he[k] = pl[xe];
                        if (o_ok) ho[k] = pl[xo];
                    }
                }
                store_vec(r * TC + c, he[0], he[1], he[2], row_ok && xe >= 0 && xe < p.IW);
                if (c > 0) store_vec(r * TC + TW + 1 + (c - 1), ho[0], ho[1], ho[2], row_ok && xo >= 0 && xo < p.IW);
            }
        }
        __syncthreads();
        auto tap = [&](int t) {
            const int dy = t / 3, dx = t % 3, px = lane & 15;
            const int row = S == 1 ? warp + dy : 2 * warp + dy;
            const int col = S == 1 ? px + dx : ((dx & 1) ? TW + 1 + px : px + (dx >> 1));
            const half *ab = buf + (row * TC + col) * CP + (lane >> 4) * 8;
            const uint4 *wb = weight_tap(c, t);
#pragma unroll
            for (int kc = 0; kc < KCK; kc++) {
                uint4 b[NJ];
#pragma unroll
                for (int j = 0; j < NJ; j++) {
                    b[j] = g_ldg_w(wb + kc * (NJ * 32) + j * 32);
                }
                uint32_t a[4];
                g_ldsm_x4(a, ab + kc * 16);
#pragma unroll
                for (int j = 0; j < NJ; j++) {
                    if constexpr (ACC) {
                        g_mma32(accf[2 * j], a, b[j].x, b[j].y);
                        g_mma32(accf[2 * j + 1], a, b[j].z, b[j].w);
                    } else {
                        g_mma(acc[2 * j], a, b[j].x, b[j].y);
                        g_mma(acc[2 * j + 1], a, b[j].z, b[j].w);
                    }
                }
            }
        };
        if (t0 == 0 && t1 == 9) {
            // full unroll lets ptxas hoist the next tap's weight loads above this tap's MMAs
#pragma unroll
            for (int t = 0; t < 9; t++) tap(t);
        } else {
#pragma unroll 1
            for (int t = t0; t < t1; t++) tap(t);
        }
        __syncthreads();
    }

    // epilogue: lane holds pixels g, g+8 of row `warp`, channels n*8 + 2tq, +1
    const int g = lane >> 2, tq = lane & 3, oy = ty0 + warp;
    if (p.ksplit > 1 || (ACC && p.outf)) {
        if constexpr (ACC) {
            if (p.ksplit == 1) {
                const half2 *bias = p.bias + och * COUTP / 2;
#pragma unroll
                for (int n = 0; n < NT; n++) {
                    const float2 b = __half22float2(__ldg(bias + n * 4 + tq));
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int ox = tx0 + g + h * 8;
                        if (oy >= p.H || ox >= p.W) continue;
                        float2 f = make_float2(accf[n][2 * h] + b.x, accf[n][2 * h + 1] + b.y);
                        const size_t pix = (size_t)oy * p.W + ox;
                        const int ch = och * COUTP + n * 8 + tq * 2;
                        if (p.r1f) {
                            const float2 r = *reinterpret_cast<const float2 *>(p.r1f + pix * p.r1fs + ch);
                            f.x += r.x;
                            f.y += r.y;
                        }
                        if (p.act == 1) {
                            f.x = fmaxf(f.x, 0.f);
                            f.y = fmaxf(f.y, 0.f);
                        } else if (p.act == 2) {
                            f.x = f.x < 0.f ? f.x * p.slopef : f.x;
                            f.y = f.y < 0.f ? f.y * p.slopef : f.y;
                        }
                        *reinterpret_cast<float2 *>(p.dstf + pix * p.dstride + ch) = f;
                    }
                }
                return;
            }
        }
#pragma unroll
        for (int n = 0; n < NT; n++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int ox = tx0 + g + h * 8;
                if (oy >= p.H || ox >= p.W) continue;
                const float2 f = ACC ? make_float2(accf[n][2 * h], accf[n][2 * h + 1]) : __half22float2(u2h(acc[n][h]));
                *reinterpret_cast<float2 *>(p.ws + ((size_t)kz * (BAT ? p.nb : 1) * p.H * p.W + (size_t)oy * p.W + ox) * p.coutp_all + och * COUTP + n * 8 +
                                            tq * 2) = f;
            }
        return;
    }
    const half2 *bias = p.bias + och * COUTP / 2;
    GParams q = p;
    if (q.r1) q.r1 += och * COUTP;
    if (q.r2) q.r2 += och * COUTP;
    // OUT==0 stores raw values in the staging buffer when the epilogue can run in the flatten loop:
    // there the residual loads are 16-byte and coalesced, with the activation applied after them.
    const bool late = OUT == 0 && !SUMS && p.act != 3 && (!p.r1 || p.r1s % 8 == 0) && (!p.r2 || p.r2s % 8 == 0);
#pragma unroll
    for (int n = 0; n < NT; n++) {
        const half2 bb = __ldg(bias + n * 4 + tq);
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int ox = tx0 + g + h * 8;
            half2 v;
            if constexpr (ACC) {
                const float2 bf = __half22float2(bb);
                v = __floats2half2_rn(accf[n][2 * h] + bf.x, accf[n][2 * h + 1] + bf.y);
            } else {
                v = __hadd2(u2h(acc[n][h]), bb);
            }
            if (!late && oy < p.H && ox < p.W) v = g_epi(q, v, oy, ox, n * 8 + tq * 2);
            *reinterpret_cast<half2 *>(sm + (warp * TW + g + h * 8) * SP + n * 8 + tq * 2) = v;
        }
    }
    __syncthreads();

    if constexpr (OUT == 0) {
        constexpr int VO = COUTP / 8, VPR = TW * VO;
        half *dst = p.dst + och * COUTP;
        for (int q2 = tid; q2 < TH * VPR; q2 += WARPS * 32) {
            const int r = q2 / VPR, w = q2 % VPR, px = w / VO, v = w % VO, yy = ty0 + r, xx = tx0 + px;
            if (yy >= p.H || xx >= p.W) continue;
            uint4 o = *reinterpret_cast<const uint4 *>(sm + (r * TW + px) * SP + v * 8);
            if (late) o = g_epi_vec(p, o, yy, xx, och * COUTP + v * 8);
            *reinterpret_cast<uint4 *>(dst + ((size_t)yy * p.W + xx) * p.dstride + v * 8) = o;
        }
        if constexpr (SUMS) {
            // the tile's channel sums of the stored (fp16) values, one atomic per channel per CTA
            for (int c = tid; c < COUTP; c += WARPS * 32) {
                float sum = 0.f;
                for (int r = 0; r < TH; r++)
                    if (ty0 + r < p.H)
                        for (int px = 0; px < TW && tx0 + px < p.W; px++) sum += __half2float(sm[(r * TW + px) * SP + c]);
                atomicAdd(p.sums + och * COUTP + c, sum);
            }
        }
    } else {
        // phase scatter: channel sx*CHP + c of all output channels -> dst[R*y + sy][R*x + sx][c]; this CTA
        // holds channels [och*COUTP, och*COUTP + COUTP) (CHP a multiple of 8, so no vector straddles sx)
        // phase_stack: both row phases are stacked in the channels (CHP = coutp_all / (R*R)), so the
        // sub-pixel row py comes from the channel group and one launch writes both rows
        const int R = p.R, OW = R * p.W;
        const int CHP = p.pstack ? p.coutp_all / (R * R) : p.coutp_all / R;
        constexpr int VO = COUTP / 8;
        for (int q2 = tid; q2 < TH * TW * VO; q2 += WARPS * 32) {
            const int v = q2 % VO, px = (q2 / VO) % TW, r = q2 / (VO * TW);
            const int yy = ty0 + r, xx = tx0 + px;
            if (yy >= p.H || xx >= p.W) continue;
            const int gc = och * COUTP + v * 8, gi = gc / CHP, sx = gi % R, ch = gc % CHP;
            const int py = p.pstack ? gi / R : p.sy;
            *reinterpret_cast<uint4 *>(p.dst + ((size_t)(R * yy + py) * OW + R * xx + sx) * p.dstride + ch) =
                *reinterpret_cast<const uint4 *>(sm + (r * TW + px) * SP + v * 8);
        }
    }
#else
    __trap();
#endif

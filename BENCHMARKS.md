# Benchmark ledger

Exact measured numbers, kept verbatim. All runs: RTX 5090, Windows 11
host (WSL2 noted where used), driver CUDA 13.3. Two methodologies:

- **In-package benchmark tool** (`animejanai/benchmarks/benchmark.ps1`,
  what the ConfEditor Benchmark button runs): inference-only device
  throughput (pre-processing + model + post-processing; decode
  excluded), 120 frames per cell over bundled testsrc2 seeds, built-in
  Balanced (slot 1010) / Performance (slot 1011) templates.
- **End-to-end playback**: 500 frames of the 3.3.0 package's bundled
  benchmark clips. 3.3.0 = ffms2 software decode + VapourSynth graph,
  fps as reported by vspipe. Native = hardware decode (NVDEC/D3D11VA)
  through mpv `--untimed --vo=null`, fps = 500 / (log timestamp at
  "Exiting" − timestamp at "Configured slot").

Models: `2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16`
("Balanced") and `2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16`
("Performance") — identical files on every side of every comparison.

## TensorRT 10.16 vs 11.0 — in-package tool (2026-06-12)

Both sweeps through the same tool; engines built fresh by each runtime
(TRT 11 cold builds ≈ 10 s vs ≈ 60 s on TRT 10).

Balanced (slot 1010):

| fps | 480x360 | 640x480 | 768x576 | 1280x720 | 1920x1080 |
|---|---|---|---|---|---|
| TRT 10.16 | 1904.8 | 1168.2 | 811.7 | 406.8 | 150.0 |
| TRT 11.0 | 1960.8 | 1242.2 | 865.1 | 427.4 | 155.9 |
| delta | +2.9% | +6.3% | +6.6% | +5.1% | +3.9% |

Performance (slot 1011):

| fps | 480x360 | 640x480 | 768x576 | 1280x720 | 1920x1080 |
|---|---|---|---|---|---|
| TRT 10.16 | 2994.0 | 1897.5 | 1246.9 | 652.3 | 280.9 |
| TRT 11.0 | 3164.6 | 1938.0 | 1379.3 | 709.2 | 286.0 |
| delta | +5.7% | +2.1% | +10.6% | +8.7% | +1.8% |

Counterpoint kept for honesty: a WSL2/Linux isolation on the older
`2x_AnimeJaNai_HD_V3_Performance` model measured TRT 11 ~6% *slower*
at the bare-engine level (trtexec --loadEngine: 3.42 vs 3.21 ms mean).
The in-package numbers above on the shipping V3.1 models are the
release-relevant measurement.

## 3.3.0 (VapourSynth) vs native — end-to-end playback (2026-06-12)

TensorRT backend (3.3.0 on its bundled TRT 10.16; native on TRT 10.16
the same day — predates the TRT 11 switch):

| fps | 480x360 | 640x480 | 768x576 | 1280x720 | 1920x1080 |
|---|---|---|---|---|---|
| Balanced 3.3.0 | 886.1 | 481.2 | 312.2 | 175.7 | 73.7 |
| Balanced native | 936.3 | 651.0 | 491.6 | 277.8 | 111.9 |
| delta | +5.7% | +35.3% | +57.5% | +58.1% | +51.8% |
| Performance 3.3.0 | 1108.9 | 507.3 | 337.8 | 176.2 | 77.2 |
| Performance native | 1075.3 | 818.3 | 647.7 | 378.8 | 174.7 |
| delta | −3.0% | +61.3% | +91.7% | +115.0% | +126.3% |

DirectML backend (3.3.0 via vsort; native via aji_dml, fp32 RIFE-era
models, 720p/1080p only):

| fps | 1280x720 | 1920x1080 |
|---|---|---|
| Balanced 3.3.0 | 104.0 | 43.4 |
| Balanced native | 122.9 | 55.3 |
| Performance 3.3.0 | 112.1 | 49.8 |
| Performance native | 184.8 | 91.9 |

Note: the native side runs a single frame in flight (no pipelining yet)
against VapourSynth's 8-deep request pipeline; the ~480x360 parity is
per-frame fixed cost, the target of the pipelining backlog item.

## In-package tool, DirectML (2026-06-12, fp32-era rife irrelevant here)

| fps | 480x360 | 640x480 | 768x576 | 1280x720 | 1920x1080 |
|---|---|---|---|---|---|
| Balanced | 442.7 | 389.7 | 291.7 | 157.2 | 65.7 |
| Performance | 667.1 | 588.6 | 467.5 | 265.9 | 126.2 |

## Pipelined inference (queue-depth 3) — 2026-06-12

Shim ABI v7 + filter pipelining (in-flight frame ring; see PLAN). The
in-package tool is unchanged by design (synchronous harness, one frame
in flight) — re-run with the v7 shim it reproduces the TRT 11.0 rows
within noise (Balanced 1920x1080 159.3 vs 155.9; Performance 293.4 vs
286.0), confirming no regression on the synchronous path.

End-to-end playback, same methodology as the 3.3.0-vs-native table but
on TRT 11 / live desktop, best of 3 runs per cell, `output-444=no` so
the `--vo=null` implicit hw-download stays NV12-sized and comparable
with the earlier rows (real playback maps output natively and has no
such download). depth 1 = the old synchronous behavior; depth 3 = the
shipping default.

TensorRT backend:

| fps | 480x360 | 640x480 | 768x576 | 1280x720 | 1920x1080 |
|---|---|---|---|---|---|
| Balanced depth 1 | 874.1 | 613.5 | 459.6 | 248.3 | 101.1 |
| Balanced depth 3 | 1012.1 | 679.3 | 509.7 | 269.8 | 107.1 |
| delta | +16% | +11% | +11% | +9% | +6% |
| Performance depth 1 | 1052.6 | 792.4 | 628.9 | 341.5 | 151.1 |
| Performance depth 3 | 1412.4 | 963.4 | 715.3 | 395.3 | 168.4 |
| delta | +34% | +22% | +14% | +16% | +11% |

DirectML backend (largest win — its per-frame CPU fence wait used to
serialize ORT dispatch with the device):

| fps | 1280x720 | 1920x1080 |
|---|---|---|
| Balanced depth 1 | 115.5 | 52.0 |
| Balanced depth 3 | 156.6 | 67.8 |
| Performance depth 1 | 177.1 | 87.5 |
| Performance depth 3 | 240.2 | 117.7 |
| Performance delta | +36% | +35% |

Correctness: framemd5 bit-identical depth 1 vs depth 3 on both
backends (TRT incl. RIFE slots and CUDA-graph replay, WSL; DML 2168
frames, Windows host). WSL2 isolation of the same sweep (V3
Performance, 1080p->4K, yuv444p16 + download): 100.7 -> 129.8 fps
(+29%) at depth 3.

## 3.3.0 (VapourSynth) fresh baseline vs pipelined native (2026-06-12)

User-run 3.3.0 benchmark the same day on the same machine (verbatim;
stronger than the older 3.3.0 rows above by 10-27%, so this is the
baseline of record):

```
1920x1080 2x (2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16)   :   78.99 fps
1920x1080 2x (2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16):   79.46 fps
1280x720  2x (2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16)   :  182.79 fps
1280x720  2x (2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16):  188.07 fps
768x576   2x (2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16)   :  368.96 fps
768x576   2x (2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16):  377.40 fps
640x480   2x (2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16)   :  539.62 fps
640x480   2x (2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16):  557.25 fps
480x360   2x (2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16)   : 1122.03 fps
480x360   2x (2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16): 1204.47 fps
```

Against the native depth-3 rows above (note the native side carries
the `--vo=null` hw-download handicap that the vspipe baseline does not):

| fps | 480x360 | 640x480 | 768x576 | 1280x720 | 1920x1080 |
|---|---|---|---|---|---|
| Balanced 3.3.0 | 1122.0 | 539.6 | 369.0 | 182.8 | 79.0 |
| Balanced native d3 | 1012.1 | 679.3 | 509.7 | 269.8 | 107.1 |
| delta | -10% | +26% | +38% | +48% | +36% |
| Performance 3.3.0 | 1204.5 | 557.3 | 377.4 | 188.1 | 79.5 |
| Performance native d3 | 1412.4 | 963.4 | 715.3 | 395.3 | 168.4 |
| delta | +17% | +73% | +90% | +110% | +112% |

Reading: the VS baseline plateaus at ~79 fps for BOTH models at 1080p
(Balanced == Performance), i.e. it is CPU-bound (ffms2 software decode
+ Python/zimg), not GPU-bound; the native path differentiates the
models properly and wins 9 of 10 cells. The sole loss (480x360
Balanced, -10%) is the per-frame fixed-cost corner at >1000 fps,
42x the realtime budget.

## RIFE interpolation cost, DirectML (aji_harness_dml --rife, ms/interp)

| | 1920x1080 | 3840x2160 |
|---|---|---|
| fp32 models | 13.8 | 55.4 |
| fp16 models (`models-rife-fp16-1`) | 11.1 | 41.0 |

TensorRT RIFE at 4K runs in single-digit ms (engine-dominated) on both
TRT versions.

## RIFE/upscale order — `aji_harness --rife-chain` (2026-06-17)

Built-in slots 1012/1013 are the same HD Balanced + RIFE 2x chain in the two
orders (1012 = upscale then RIFE; 1013 = RIFE then upscale, the new default).
`aji_harness --rife-chain` times the full chain per source frame:

```
aji_harness --conf test-animejanai.conf --model-dir onnx --rife-model-dir rife-fp16 \
    --trtexec trtexec.exe --slot 1012 \
    --input 1920x1080.raw --width 1920 --height 1080 --format nv12 --frames 240 --rife-chain
# then --slot 1013
```

RTX 5090, TRT 11, CUDA 13.3; 1920x1080 -> 3840x2160, RIFE v4.14 2x; device
chain time per source frame, 240-frame loop (237 timed):

| order | ms/source-frame | source fps | output fps |
|---|---|---|---|
| 1012 upscale -> RIFE | 31.2 | 32.1 | 64.2 |
| 1013 RIFE -> upscale (default) | 21.7 | 46.0 | 92.0 |

**RIFE-first wins ~1.4x — the opposite of the naive expectation.** The cost is
dominated by RIFE, not the upscaler: the SPAN Balanced upscale (1920->3840) is
~5 ms, RIFE at 1080p ~6 ms, RIFE at 4K ~25 ms. Upscale-first pays 4K RIFE every
frame; RIFE-first pays 1080p RIFE plus a second cheap upscale pass. The RIFE
factor scales the margin (5x widens it) but never flips the winner; a much
heavier upscale model eventually would. Measured synchronous/single-stream (the
harness model); real playback pipelines, but the per-frame ordering cost carries.

## Native kernels vs TensorRT (`[global] native=on`, 2026-11-14)

Branch `experimental/native-span`. RTX 5090 at a 402 W power limit (default 575 W), driver 621.14,
TensorRT 11.4.0.106 and TensorRT-RTX 1.7.1, every run with no other process on the GPU. The same
build with `native=off` and `native=on`; engines cached. Models: the shipped V3.1 non-sharp
`Performance` (SPANF3 b5f48) and `Balanced` (b8f64), and `SD_V1beta34_Compact` (SRVGG 64 ch).

`aji_harness`, device chain time (NV12 in → pre → model → post → NV12 out, CUDA graph), ms/frame,
1000 frames, two or three interleaved rounds:

| Case | TensorRT | native | |
|---|---|---|---|
| Performance 1920x1080 | 3.60–3.63 | 2.04–2.06 | 1.76x |
| Performance 1918x1078 | 3.55–3.58 | 2.13–2.14 | 1.67x |
| Performance 1280x642 (live action) | 1.24–1.25 | 0.86–0.87 | 1.44x |
| Performance 960x540 (50% resize first) | 0.84–0.85 | 0.67 | 1.26x |
| Performance 854x480 | 0.68–0.69 | 0.58 | 1.18x |
| Balanced 1920x1080 | 7.33–7.45 | 4.50–4.60 | 1.62x |
| Balanced 1918x1078 | 7.25–7.36 | 4.53–4.61 | 1.60x |
| Balanced 1440x1080 | 4.83–4.91 | 3.08–3.15 | 1.57x |
| Balanced 1280x720 | 2.67–2.73 | 1.87–1.90 | 1.43x |
| Balanced then Performance, 854x480 → 3416x1920 | 3.99–4.01 | 2.57–2.59 | 1.55x |
| Compact 1920x1080 (live action) | 16.0–16.2 | 11.4–11.5 | 1.41x |
| Compact 1280x720 | 6.93–7.10 | 4.63–5.05 | 1.4–1.5x |
| Compact 854x480 | 2.83–2.87 | 1.95–1.99 | 1.44x |
| Compact 768x576 (DVD) | 3.25–3.31 | 2.10–2.15 | 1.54x |
| Compact 720x480 | 2.33–2.38 | 1.60–1.64 | 1.45x |
| TensorRT-RTX: Performance 1920x1080 | 3.11–3.14 | 2.02 | 1.55x |
| TensorRT-RTX: Balanced 1920x1080 | 6.97–7.06 | 4.43–4.48 | 1.58x |
| TensorRT-RTX: Compact 768x576 | 3.36–3.38 | 2.15–2.16 | 1.56x |

Every case's output frames (12 per case, plus P010 input, a temporal + Performance chain and
4:2:0/4:4:4 `aji_encode` output) are within 1–2 8-bit levels of TensorRT's (Y 58–65 dB).

Playback, mpv-AnimeJaNai 3.10.0's mpv with the branch's `aji.dll` (`lib=`), NVDEC,
`--vo=null --untimed`, fps = frames / (Exiting − Configured slot), two rounds:

| 1080p source → 4K | TensorRT | native |
|---|---|---|
| Balanced, anime (1200 frames) | 129.2–130.8 | 177.8–179.2 |
| Compact, live action (600 frames) | 59.1–59.7 | 83.2–83.9 |
| Performance, anime (1200 frames) | 173.9–184.3 | 192.6–195.2 (decode-bound) |

`aji_encode`, 928-frame 1080p live-action clip → 4K `hevc_nvenc`, wall seconds, two rounds:
Compact 12.4–12.6 → 9.6–9.7; Balanced 8.0–8.1 → 7.6; Performance 7.3 → 7.2 (NVENC-bound at ~129 fps).
RIFE 2x after Performance (`--rife-chain`): 19.68 → 18.03 ms per source frame.

Linux (Ubuntu 26.04, gcc 15.2, CUDA 13.2 nvcc, TensorRT 11.4.0.106, driver 615.71, a second RTX 5090
at a 400 W limit), `experimental/native-span/phase3/matrix-linux.sh`, one run on cached engines: the
same 15 cases all within 1–2 8-bit levels of TensorRT, the native tests pass, and the speed-ups match
Windows (TensorRT itself is ~6% faster on Linux):

| Case | TensorRT | native | speed-up |
|---|---|---|---|
| Performance 1920x1080 | 3.40 | 2.02 | 1.68x |
| Balanced 1920x1080 | 6.80 | 4.29 | 1.58x |
| Balanced 1440x1080 | 4.65 | 3.04 | 1.53x |
| Performance 1280x642 | 1.19 | 0.83 | 1.43x |
| Performance 854x480 | 0.64 | 0.52 | 1.22x |
| Compact 1920x1080 (live action) | 14.52 | 10.15 | 1.43x |
| Compact 768x576 (DVD) | 3.00 | 2.06 | 1.46x |
| Balanced then Performance, 854x480 | 3.66 | 2.42 | 1.51x |
| RIFE 2x after Performance, per source frame | 19.01 | 17.55 | |

### RTX 4090 (Phase 4)

Runpod pod: RTX 4090 at its 450 W default, driver 595.91 (CUDA 13.2), Ubuntu 24.04, gcc 13.3,
nvcc 13.2, TensorRT 11.4.0.106 (CUDA 13.4 build, running under minor-version compatibility).
`experimental/native-span/phase4/matrix-pod.sh`; the P010 and 1918x1078 / 1440x1080 inputs are
generated on the pod from the 1080p NV12 frames (8-bit shifted up; top-left crops). The native
tests pass (worst conv error 0.0077 against 0.02), and all 15 cases are within 1–2 8-bit levels of
TensorRT. Two rounds on cached engines:

| Case | TensorRT | native | speed-up |
|---|---|---|---|
| Performance 1920x1080 | 4.90–5.05 | 2.87 | 1.71–1.76x |
| Performance 1918x1078 | 5.03 | 3.02–3.08 | 1.63–1.67x |
| Balanced 1920x1080 | 8.15–8.17 | 5.74 | 1.42x |
| Balanced 1440x1080 | 6.19–6.21 | 4.41–4.53 | 1.37–1.40x |
| Performance 1280x642 | 1.67 | 1.01 | 1.65x |
| Performance 854x480 | 0.81 | 0.62 | 1.31x |
| Compact 1920x1080 (live action) | 15.02–15.04 | 11.13–11.14 | 1.35x |
| Compact 854x480 | 3.16–3.17 | 2.74 | 1.15x |
| Compact 768x576 (DVD) | 3.36 | 2.85–2.86 | 1.18x |
| Balanced then Performance, 854x480 | 5.20–5.21 | 3.15 | 1.65x |
| RIFE 2x after Performance, per source frame | 37.18–37.24 | 35.20–35.30 | |

Faster everywhere, but the 64-channel models (Balanced, Compact) gain less than on the 5090
(Compact at SD sizes 1.15–1.18x against 1.44–1.54x): the two tile variants were tuned on sm_120,
so this is the first place to look when tuning for Ada.

### RTX A5000 (Ampere, Phase 4)

Runpod pod: RTX A5000 (GA102, 64 SMs, 6 MB L2, 230 W), driver 595.91, same image, script and inputs
as the 4090. The native tests pass (worst conv error 0.0077), all 15 cases are within 1–2 8-bit
levels of TensorRT. Two rounds on cached engines:

| Case | TensorRT | native | speed-up |
|---|---|---|---|
| Performance 1920x1080 | 10.19–10.26 | 5.96–5.97 | 1.71x |
| Performance 1280x642 | 4.33 | 2.77 | 1.56x |
| Performance 854x480 | 2.27 | 1.56 | 1.46x |
| Balanced 1920x1080 | 16.72–17.12 | 14.82–14.88 | 1.13–1.15x |
| Balanced 1440x1080 | 12.83–12.89 | 11.16–11.20 | 1.15x |
| Balanced then Performance, 854x480 | 11.81–11.85 | 8.05–8.06 | 1.47x |
| Compact 1920x1080 (live action) | 40.13–40.28 | 33.03–33.30 | 1.21x |
| Compact 854x480 | 7.66–7.67 | 7.55–7.61 | 1.01x |
| Compact 768x576 (DVD) | 8.28–8.51 | 8.10–8.14 | 1.02–1.05x |
| RIFE 2x after Performance, per source frame | 62.85 | 58.23 | |

Why the 64-channel models gain less off Blackwell: Compact is ~1.2 MFLOP per input pixel (16 64→64
3x3 convs), so 854x480 is ~0.5 TFLOP a frame. The native kernels run it at ~60% of dense fp16
tensor-core peak on every card measured (A5000 ~67 of 111 TFLOPS, 4090 ~187 of ~330, 5090 ~265 of
~419). TensorRT is at the same ~60% on the A5000, ~49% on the 4090 and ~43% on the 5090: the big
Blackwell gain on 64 channels is mostly TensorRT's weaker sm_120 kernels, and on Ampere both are
compute-bound, so native ties. The 48-channel Performance model is bound by memory traffic, which
the fusion removes, and gains ~1.7x on all three generations. Nothing is slower than TensorRT.

## Release benchmark baseline, v0.35.1 (`bench/release_bench.py`, 2026-12-07)

RTX 5090 at a 402 W power limit (default 575 W), driver 621.14. Video path (`aji_trt`, native kernels,
no TensorRT fallback), NV12 in. ms = median wall time per output frame (RIFE: per interpolated
frame) with frames in flight, 3 fresh processes per case; MB = device memory the backend holds.
Run-to-run spread 0.1-0.6%, except ESRGAN 2x at 480p (2.8%) and RIFE (1-2.5%). The same numbers are in
`bench/baseline-rtx5090.json`, which the next release is checked against.

| case | 640x480 ms | fps | MB | 1920x1080 ms | fps | MB | 1080p / 480p time |
|---|---|---|---|---|---|---|---|
| span-hd-balanced | 0.66 | 1519.2 | 62 | 4.75 | 210.6 | 384 | 7.2x |
| span-hd-performance | 0.32 | 3155.2 | 52 | 2.20 | 454.7 | 302 | 6.9x |
| compact-sd | 1.54 | 649.9 | 88 | 12.12 | 82.5 | 570 | 7.9x |
| span-s-2x | 1.49 | 673.2 | 162 | 11.74 | 85.2 | 1012 | 7.9x |
| esrgan-2x | 15.59 | 64.1 | 236 | 109.9 | 9.1 | 752 | 7.0x |
| esrgan-4x | 60.95 | 16.4 | 786 | 442.6 | 2.3 | 2826 | 7.3x |
| fdat-m-2x | 11.56 | 86.5 | 212 | 81.49 | 12.3 | 1224 | 7.1x |
| fdat-m-4x | 47.78 | 20.9 | 736 | 324.7 | 3.1 | 4748 | 6.8x |
| fdat-xl-4x | 227.8 | 4.4 | 1112 | 1545.9 | 0.6 | 7008 | 6.8x |
| hat-l-4x | 305.9 | 3.3 | 1232 | 2145.7 | 0.5 | 8022 | 7.0x |
| dat2-4x | 144.7 | 6.9 | 1178 | 977.2 | 1.0 | 7772 | 6.8x |
| tfdat-2x | 18.03 | 55.5 | 434 | 120.6 | 8.3 | 2684 | 6.7x |
| temporalfix-s3 | 0.63 | 1598.2 | 244 | 3.23 | 309.6 | 756 | 5.2x |
| rife-4.26 | 0.68 | 1479.6 | 90 | 2.02 | 495.7 | 390 | 3.0x |
| rife-4.26-heavy | 0.81 | 1229.2 | 120 | 2.57 | 389.0 | 584 | 3.2x |
| rife-4.22-lite | 0.63 | 1595.7 | 88 | 2.01 | 498.4 | 388 | 3.2x |

Time at 1080p is 6.7-7.9x the 480p time for the upscalers (6.75x the pixels), but only 5x for
TemporalFix and 3x for RIFE, whose 480p time is mostly fixed per-frame cost. So 480p does not
predict 1080p for every model, and the check runs both sizes.

## AMD Radeon RX 9070 XT (Vulkan) — baseline (2026-12-18)

AMD Radeon RX 9070 XT (RDNA4, `1002:7550`, 16 GiB VRAM), Windows 11 Pro (build 26300), Adrenalin
26.12.1 (`32.0.32031.5009`, Vulkan 1.4.367, LLPC). Video path (`bench/release_bench.py
--backend vulkan` vs `--backend directml`), NV12 in/out, median of 3 fresh processes per case;
MB = peak local VRAM increase held by the backend (`IDXGIAdapter3::QueryVideoMemoryInfo`).
The Vulkan baseline numbers are recorded in `bench/baseline-rx9070xt-vulkan.json`.

Notes:
- **Default family is `plain`:** RDNA4 reports subgroup size 64 with size control `[32..64]` (no
  16-lane subgroups), so `sg16` is unavailable and `device.cpp` falls back to `plain`.
- **`AJI_VK_FAMILY=cm16` runs 0 of 15 models today:** RDNA4 supports `16x16x16` fp16/fp32
  cooperative matrices (42/42 `c32`/`tail1`/`tail3` unit tests pass at 65–85 dB), but AMD Vulkan
  reports `maxComputeSharedMemorySize = 32768 B`, while the current `cm16` `c48`/`c64`/`gconv`
  kernels require 36,288–46,656 B of shared memory and are rejected at configure time.
- **Omissions:** `tfdat-2x` (`2x_bndl_animefilm_v3_..._fp16_op20`) is not in the shipped release
  packs. At 1920x1080 on Vulkan, `fdat-m-4x` exceeds the 4095 MB `maxStorageBufferRange` limit
  (needs an 8985 MB arena), and `fdat-xl-4x` / `hat-l-4x` / `dat2-4x` exceed the 16 GiB whole-frame
  memory budget. DirectML cannot load the bf16 `hat-l-4x` / `dat2-4x` exports or `fdat-m-2x` at
  1080p, and `fdat-xl-4x` at 1080p hits the 10 s ticket timeout.

640x480 input (next to RTX 5090 CUDA-native reference above):

| case | VK plain ms | fps | MB | DirectML ms | fps | MB | RTX 5090 CUDA ms | fps | MB |
|---|---|---|---|---|---|---|---|---|---|
| span-hd-balanced | 10.27 | 97.4 | 144 | 2.03 | 492.8 | 202 | 0.66 | 1519.2 | 62 |
| span-hd-performance | 4.25 | 235.3 | 193 | 1.00 | 999.8 | 134 | 0.32 | 3155.2 | 52 |
| compact-sd | 25.07 | 39.9 | 236 | 5.00 | 199.9 | 194 | 1.54 | 649.9 | 88 |
| span-s-2x | 16.49 | 60.6 | 317 | 5.65 | 176.9 | 321 | 1.49 | 673.2 | 162 |
| esrgan-2x | 200.44 | 5.0 | 412 | 31.17 | 32.1 | 1147 | 15.59 | 64.1 | 236 |
| esrgan-4x | 715.77 | 1.4 | 1435 | 145.67 | 6.9 | 4325 | 60.95 | 16.4 | 786 |
| fdat-m-2x | 118.68 | 8.4 | 471 | 98.16 | 10.2 | 583 | 11.56 | 86.5 | 212 |
| fdat-m-4x | 441.46 | 2.3 | 1616 | 588.15 | 1.7 | 2223 | 47.78 | 20.9 | 736 |
| fdat-xl-4x | 2301.40 | 0.4 | 2334 | 2784.11 | 0.4 | 2271 | 227.81 | 4.4 | 1112 |
| hat-l-4x | 4828.74 | 0.2 | 1636 | - | - | - | 305.93 | 3.3 | 1232 |
| dat2-4x | 1567.16 | 0.6 | 2146 | - | - | - | 144.67 | 6.9 | 1178 |
| temporalfix-s3 | 8.15 | 122.7 | 205 | 4.36 | 229.3 | 484 | 0.63 | 1598.2 | 244 |
| rife-4.26 | 6.24 | 160.2 | 124 | 2.51 | 398.9 | 247 | 0.68 | 1479.6 | 90 |
| rife-4.26-heavy | 6.67 | 149.9 | 155 | 4.18 | 239.0 | 375 | 0.81 | 1229.2 | 120 |
| rife-4.22-lite | 5.90 | 169.4 | 123 | 2.13 | 468.4 | 241 | 0.63 | 1595.7 | 88 |

1920x1080 input (next to RTX 5090 CUDA-native reference above):

| case | VK plain ms | fps | MB | DirectML ms | fps | MB | RTX 5090 CUDA ms | fps | MB |
|---|---|---|---|---|---|---|---|---|---|
| span-hd-balanced | 69.60 | 14.4 | 738 | 17.45 | 57.3 | 1336 | 4.75 | 210.6 | 384 |
| span-hd-performance | 27.74 | 36.1 | 703 | 9.06 | 110.3 | 822 | 2.20 | 454.7 | 302 |
| compact-sd | 173.87 | 5.8 | 862 | 36.45 | 27.4 | 1333 | 12.12 | 82.5 | 570 |
| span-s-2x | 115.37 | 8.7 | 1558 | 47.80 | 20.9 | 2356 | 11.74 | 85.2 | 1012 |
| esrgan-2x | 1214.83 | 0.8 | 2407 | 279.49 | 3.6 | 8550 | 109.85 | 9.1 | 752 |
| esrgan-4x | 5027.51 | 0.2 | 9313 | 1105.10 | 0.9 | 17490 | 442.58 | 2.3 | 2826 |
| fdat-m-2x | 789.92 | 1.3 | 2697 | - | - | - | 81.49 | 12.3 | 1224 |
| fdat-m-4x | - | - | - | 5197.00 | 0.2 | 17441 | 324.73 | 3.1 | 4748 |
| fdat-xl-4x | - | - | - | - | - | - | 1545.88 | 0.6 | 7008 |
| hat-l-4x | - | - | - | - | - | - | 2145.71 | 0.5 | 8022 |
| dat2-4x | - | - | - | - | - | - | 977.21 | 1.0 | 7772 |
| temporalfix-s3 | 33.47 | 29.9 | 1169 | 31.16 | 32.1 | 3418 | 3.23 | 309.6 | 756 |
| rife-4.26 | 15.72 | 63.6 | 561 | 13.82 | 72.4 | 1597 | 2.02 | 495.7 | 390 |
| rife-4.26-heavy | 18.01 | 55.5 | 752 | 23.83 | 42.0 | 2622 | 2.57 | 389.0 | 584 |
| rife-4.22-lite | 16.28 | 61.4 | 558 | 11.73 | 85.3 | 1595 | 2.01 | 498.4 | 388 |

## AMD Radeon RX 9070 XT (Vulkan cm16 — RDNA4 tuning, 2026-12-18)

Same RX 9070 XT (RDNA4, `1002:7550`, stock Adrenalin clocks, 16 GiB VRAM), Windows 11 Pro (build
26300), Adrenalin 26.12.1 (`32.0.32031.5009`, Vulkan 1.4.367, LLPC). Video path
(`bench/release_bench.py --backend vulkan`), NV12 in/out, median of 3 fresh processes per case with
fresh `.variants`/`.vkcache`, next to the `plain` baseline above, DirectML on the same GPU, and the
RTX 5090 CUDA-native reference. Recorded in `bench/baseline-rx9070xt-vulkan.json` (`rdna4-cm16`).

What changed (all gated to AMD `0x1002` hardware-WMMA GPUs via `DeviceInfo::cm16_col_b` in
`src/vk/device.cpp`; RDNA2 stays on `plain` and non-AMD shaders/defaults are untouched):
- Enabled `cm16` by default on AMD RDNA3/4 (`bf16` cooperative matrix or RADV), with column-major
  B weight packing (`[taps][COUTP][CINP]`) for coalesced `buffer_load_b64` WMMA loads and 32 KiB
  shared-memory tile variants (`cb_w4r2`, `cb_w8r1`).
- `conv3x3_cm16` / `concat1x1_cm16`: batched halo loads, unrolled horizontal taps, subgroup-local
  coalesced writer and gate epilogue (128-bit residual loads, zero 2nd barrier), single-source
  subgroup staging in `concat1x1_cm16` (4× less LDS, zero workgroup barriers, 8 warps).
- `gconv_cm16`: full-rate `fp32` WMMA accumulation (cast to fp16 on store, zero extra LDS — cuts
  `aji_vk_gconv_test` max error 18× from 0.0160 to 0.0009), power-of-2 shift/mask + 4× batched halo
  loads, subgroup-local coalesced writer with 128-bit bias loads.
- `vk/tnet` (`FDAT`, `HAT-L`, `DAT-2`): 8-warp `KC=64` column-major `tfm_gemm_cm16_cb` +
  `tfm_chanfold_cb`, zero-scratch `tfm_dw_amd` (304→0 B scratch) and `tfm_winattn_amd` (144→0 B
  scratch, 61→25 KB code), wave32 vectorized `tfm_ln_amd` (0 B LDS), vectorized `tfm_chanstats_amd`.

640x480 input (run-to-run spread 0.1–4.9%, RIFE 6–11% at ~1.3 ms):

| case | VK plain ms | VK cm16 ms | fps | speedup | MB | DirectML ms | vs DML | 5090 CUDA ms |
|---|---|---|---|---|---|---|---|---|
| span-hd-balanced | 10.27 | 1.61 | 619.3 | 6.38x | 146 | 2.03 | 1.26x | 0.66 |
| span-hd-performance | 4.25 | 0.78 | 1278.3 | 5.45x | 127 | 1.00 | 1.28x | 0.32 |
| compact-sd | 25.07 | 3.82 | 261.6 | 6.56x | 162 | 5.00 | 1.31x | 1.54 |
| span-s-2x | 16.49 | 3.01 | 332.0 | 5.48x | 253 | 5.65 | 1.88x | 1.49 |
| esrgan-2x | 200.44 | 36.49 | 27.4 | 5.49x | 412 | 31.17 | 0.85x | 15.59 |
| esrgan-4x | 715.77 | 144.25 | 6.9 | 4.96x | 1436 | 145.67 | 1.01x | 60.95 |
| fdat-m-2x | 118.68 | 37.68 | 26.5 | 3.15x | 467 | 98.16 | 2.60x | 11.56 |
| fdat-m-4x | 441.46 | 152.60 | 6.6 | 2.89x | 1612 | 588.15 | 3.85x | 47.78 |
| fdat-xl-4x | 2301.40 | 731.32 | 1.4 | 3.15x | 2330 | 2784.11 | 3.81x | 227.81 |
| hat-l-4x | 4828.74 | 1254.44 | 0.8 | 3.85x | 1618 | - | - | 305.93 |
| dat2-4x | 1567.16 | 520.56 | 1.9 | 3.01x | 2141 | - | - | 144.67 |
| temporalfix-s3 | 8.15 | 3.83 | 261.1 | 2.13x | 211 | 4.36 | 1.14x | 0.63 |
| rife-4.26 | 6.24 | 1.29 | 777.3 | 4.84x | 125 | 2.51 | 1.95x | 0.68 |
| rife-4.26-heavy | 6.67 | 1.62 | 616.5 | 4.12x | 155 | 4.18 | 2.58x | 0.81 |
| rife-4.22-lite | 5.90 | 1.26 | 795.4 | 4.68x | 123 | 2.13 | 1.69x | 0.63 |

1920x1080 input (run-to-run spread 0.2–4.9%):

| case | VK plain ms | VK cm16 ms | fps | speedup | MB | DirectML ms | vs DML | 5090 CUDA ms |
|---|---|---|---|---|---|---|---|---|
| span-hd-balanced | 69.60 | 10.35 | 96.6 | 6.72x | 739 | 17.45 | 1.69x | 4.75 |
| span-hd-performance | 27.74 | 5.07 | 197.2 | 5.47x | 639 | 9.06 | 1.79x | 2.20 |
| compact-sd | 173.87 | 25.16 | 39.7 | 6.91x | 862 | 36.45 | 1.45x | 12.12 |
| span-s-2x | 115.37 | 20.07 | 49.8 | 5.75x | 1492 | 47.80 | 2.38x | 11.74 |
| esrgan-2x | 1214.83 | 246.69 | 4.1 | 4.92x | 2408 | 279.49 | 1.13x | 109.85 |
| esrgan-4x | 5027.51 | 946.07 | 1.1 | 5.31x | 9313 | 1105.10 | 1.17x | 442.58 |
| fdat-m-2x | 789.92 | 256.16 | 3.9 | 3.08x | 2694 | - | - | 81.49 |
| temporalfix-s3 | 33.47 | 18.09 | 55.3 | 1.85x | 1169 | 31.16 | 1.72x | 3.23 |
| rife-4.26 | 15.72 | 4.40 | 227.2 | 3.57x | 560 | 13.82 | 3.14x | 2.02 |
| rife-4.26-heavy | 18.01 | 5.71 | 175.1 | 3.15x | 752 | 23.83 | 4.17x | 2.57 |
| rife-4.22-lite | 16.28 | 4.40 | 227.2 | 3.70x | 558 | 11.73 | 2.67x | 2.01 |

Correctness (`aji_vk_conv_test` 118/118, `aji_vk_gconv_test` 34/34 max err <= 0.0010, `aji_image --backend vulkan`
vs unmodified `plain` & DirectML): lowered models 61.9–65.7 dB (max 0.9–1.5 levels vs fp32 CPU ref),
FDAT-M 62.5 dB / HAT-L 64.8 dB / DAT-2 64.4 dB (all max 1 level vs `plain`), RIFE 61.6–64.3 dB,
TemporalFix 64.8 dB (max 2 levels), ESRGAN 45.7 dB vs `plain` (beats `plain` vs DirectML 43.7 dB on
MangaJaNai halftone screentone). RDNA2 iGPU (`device 1`) stays on `plain` and passes 118/118 + 34/34.

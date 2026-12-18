# Release benchmark

`release_bench.py` times every model the native CUDA kernels run, on the video path (`aji_trt`,
NV12 in, the chain's output format out), at 640x480 and 1920x1080 input. For each case and size it
records time per output frame, fps and the VRAM the backend holds. It checks a candidate build
against the last release so a release can't ship a speed or memory regression unnoticed.

`baseline-rtx5090.json` holds the numbers of the last release on the RTX 5090. Update it with each
release, and add a dated table to `BENCHMARKS.md`.

## Cases

| Case | Model | Kind |
|---|---|---|
| `span-hd-balanced`, `span-hd-performance` | AnimeJaNai HD V3.1 SPANF3 | 2x, lowered |
| `compact-sd` | AnimeJaNai SD V1beta34 Compact | 2x, lowered |
| `span-s-2x` | IllustrationJaNai V3detail SPAN_S | 2x, lowered |
| `esrgan-2x`, `esrgan-4x` | MangaJaNai 1200p V1 ESRGAN | image builder, whole frame |
| `fdat-m-2x`, `fdat-m-4x`, `fdat-xl-4x` | IllustrationJaNai V3detail FDAT | image builder, whole frame |
| `hat-l-4x`, `dat2-4x` | IllustrationJaNai V3detail HAT-L / DAT-2 (bf16) | image builder, whole frame |
| `tfdat-2x` | bndl animefilm v3 (TFDAT) | temporal |
| `temporalfix-s3` | TemporalFix s3 v1 | temporal, 1x |
| `rife-4.26`, `rife-4.26-heavy`, `rife-4.22-lite` | RIFE | interpolation, per interpolated frame |

The models come from the release packs (mpv-AnimeJaNai's `onnx` and `rife` folders, the
IllustrationJaNai and MangaJaNai packs); `--models` takes any folders holding them and searches
them recursively. SST has native kernels on the image path only, so it isn't here.

## Running it

Run on an idle GPU, with nothing else heavy running (no build, no training). The default runs
take about 15 minutes per build per size.

Check a candidate against the last release, both builds measured now, alternating:

```powershell
python bench\release_bench.py --reference <unpacked aji-windows-x64.zip of the last release> `
    --candidate build-win-release --models <model folders> `
    --cuda-runtime <CUDA>\bin\x64\cudart64_13.dll --dll-dir <TensorRT>
```

Against the committed baseline instead (no release build at hand; noisier, so read a small
"FAIL" with that in mind):

```powershell
python bench\release_bench.py --baseline bench\baseline-rtx5090.json --candidate build-win-release ...
```

Record the baseline from the build being released:

```powershell
python bench\release_bench.py --candidate build-win-release ... `
    --write-baseline bench\baseline-rtx5090.json --label v0.36.0
```

Run on the Windows Vulkan (`aji_vk.dll`) or DirectML (`aji_dml.dll`) backend without CUDA:

```powershell
python bench\release_bench.py --backend vulkan --candidate build-win-x64-vk --models <model folders>
python bench\release_bench.py --backend directml --candidate build-win-x64-vk --models <model folders>
```

Pass `--vk-family cm16|sg16|plain` to force `AJI_VK_FAMILY` on Vulkan, or `--adapter N` to select a
DXGI adapter. On Vulkan and DirectML, VRAM is the peak process local video memory growth reported
by `IDXGIAdapter3::QueryVideoMemoryInfo` after warmup and while timing.

Each row prints as soon as its case finishes. The exit code is 1 if any case fails.

## What it measures

- **ms/frame**: median wall time per output frame, with batches of frames in flight on one stream
  (throughput, as playback runs them). `gpu_ms` in the JSON is the CUDA-event time of the same batches.
- **VRAM**: free device memory before `aji_create` minus the lowest free memory seen after
  warmup and while timing. It leaves out the CUDA context and the caller's frames.
- Each case runs in `--runs` fresh processes per build (default 3), alternating builds. The
  result is the median; **spread** is the range of the process medians as a percent of it.

## Pass or fail

A case fails when the candidate:

- is slower than the reference by more than `--tolerance` (default 3% against a reference build,
  5% against the baseline) or the measured spread of either build, whichever is larger;
- holds more than `--vram-tolerance` MB more (default 64);
- errors or uses TensorRT, including a cached engine. By default the benchmark requests
  cached-only mode on both builds. Supplying `--trtexec` permits builds for diagnosis.

A failed reference run also fails the case. Only a missing baseline entry counts as new.
By default both backends must report `aji_stream_policy_version() >= 1`. Older builds
without cached-only support fail the comparison. Failed runs still write the requested
results JSON. If you asked for `--write-baseline`, the benchmark warns that it skipped the write.

Note: native support has a memory budget (weights and buffers must fit the free memory less 1 GiB
plus 10%). A GPU with less memory, or one shared with other work, can refuse the big models at
1080p, and those cases then fail.

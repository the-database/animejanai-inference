# Building libaji on Linux

Windows build: [`BUILD-WINDOWS.md`](BUILD-WINDOWS.md). Engine overview:
[`../CLAUDE.md`](../CLAUDE.md).

Unlike Windows, the Linux release is built in CI: `.github/workflows/build-linux.yml` produces
the `aji-linux-x64.tar.zst` release asset. `.github/workflows/ci.yml` runs the same build (and
`ctest -L cpu`) on pull requests and pushes to `main`. Local Linux work on this workstation
happens in WSL.

## Local build

```sh
CUDACXX=/usr/local/cuda/bin/nvcc cmake -B build -S .
cmake --build build -j
```

Requirements: **CUDA toolkit 13.x** and **TensorRT 11.x**.

`AJI_TRT_ROOT` defaults to `$HOME/sdk/tensorrt/usr` on Linux. For a system TensorRT from
NVIDIA's apt repo, pass `-DAJI_TRT_ROOT=/usr` instead. The Linux layout under that root is
`<root>/include/x86_64-linux-gnu` and `<root>/lib/x86_64-linux-gnu` — different from Windows.
`AJI_NVINFER` is plain `nvinfer` here and needs no override.

`aji_trt` gets `BUILD_RPATH`/`INSTALL_RPATH` pointing at `${AJI_TRT_LIB}` and links with
`-Wl,-Bsymbolic`, so the built `.so` finds TensorRT without `LD_LIBRARY_PATH` gymnastics.

> **Pass `-DCMAKE_CUDA_ARCHITECTURES` explicitly for anything you intend to ship.** The
> `if(NOT DEFINED ...)` default in `CMakeLists.txt` never fires — see the CUDA-architecture
> trap in [`../CLAUDE.md`](../CLAUDE.md). For local iteration on one machine,
> `-DCMAKE_CUDA_ARCHITECTURES=native` (or your SM, e.g. `120`) compiles far faster than the
> eight-architecture release list.

`aji_encode` builds only if pkg-config finds `libavformat libavcodec libavutil libavfilter
libswscale`; otherwise CMake prints
`-- ffmpeg/libav not found via pkg-config; skipping aji_encode target` and moves on. Install
your distro's ffmpeg dev packages if you need the offline encoder.

There are no DirectML targets on Linux — `aji_dml` and `aji_harness_dml` are `WIN32` only, so
TensorRT is the sole Linux backend.

### Quick manual test, no player needed

Build an engine:

```sh
trtexec --onnx=models/<model>.onnx --fp16 \
        --minShapes=input:1x3x64x64 --optShapes=input:1x3x1080x1920 \
        --maxShapes=input:1x3x1088x1920 --saveEngine=models/<model>.engine
```

then run frames through the harness:

```sh
ffmpeg -i clip.mkv -frames:v 12 -pix_fmt p010le -f rawvideo in.raw
./build/aji_harness --engine models/<model>.engine --input in.raw \
    --width 1400 --height 1080 --format p010 --output out.raw
```

It reports device-side ms/frame for the whole pre + infer + post chain.

Or through mpv directly:

```sh
mpv --hwdec=nvdec --vf=animejanai=engine=models/<model>.engine:lib=build/libaji.so video.mkv
```

## CI: `Build Linux (aji)`

```bash
gh workflow run "Build Linux (aji)" -R the-database/animejanai-inference \
  --ref main -f release_tag=v0.8.0
```

Dispatch is its only trigger. `release_tag` is **required** and must match `AjiVersion` in the
`mpv-upscale-2x_animejanai` assembler; a first job rejects anything that isn't `vX.Y.Z` (with an
optional `-suffix`), and **refuses a tag whose release already has Linux assets** unless you
pass `-f replace_assets=true`. Re-running a leg that failed before publishing needs no override.
The release (and the tag, on the dispatched commit) is created by this run; the Windows zips are
uploaded to it afterwards.

The job runs on `ubuntu-latest` inside `ghcr.io/the-database/animejanai-linux-build:ubuntu2204`
(GHCR login via `github.actor` + `GITHUB_TOKEN`). The dependency setup and the build live in the
composite action `.github/actions/linux-build`, shared with `ci.yml`. The toolchain comes from
that image, but **TensorRT does not**: the action fetches NVIDIA's `.deb`s (`TRT_VERSION` /
`TRT_CUDA` in the action, which must match `TrtVersion` / `TrtCudaVersion` in the assembler)
and copies them over the throwaway container's `/usr`, replacing whatever TensorRT the image
carries. TensorRT and FFmpeg are staged in `/opt/aji-deps`, which `actions/cache` keeps under a
key made of the pins, so most runs download neither.

That keeps this build pinned to the exact TensorRT the package ships without waiting on a
rebuild of an image three repos share, and because the destination is still `/usr`,
`-DAJI_TRT_ROOT=/usr` is unchanged — so the RPATH baked into the shipped `libaji_trt.so`
stays a system path instead of a CI workspace path.

Only `libnvinfer.so.11` is unpacked from the ~1.9 GB `libnvinfer11` package (the rest is
per-SM builder resources, which the *package* ships but this build does not need), and each
`.deb` is deleted immediately to stay inside the runner's disk budget.

Before configuring, the action fetches BtbN's FFmpeg 9.0 `linux64-gpl-shared` build
(pinned by `FFMPEG_URL` + `FFMPEG_SHA256`) into `/opt/aji-deps/ffmpeg` (`$FFMPEG_ROOT`) and puts
its `lib/pkgconfig` on `PKG_CONFIG_PATH`, so `aji_encode` builds. BtbN prunes old autobuilds;
when the pinned URL 404s, move to a current 9.0 build and update the checksum. It also fetches
the LunarG Vulkan SDK (`VKSDK_VERSION`) into `/opt/aji-deps/vulkansdk` (`$VULKAN_SDK`): glslc
and the headers for `libaji_vk.so`, build tools only (the shaders are embedded; the library opens
the driver's `libvulkan.so.1` at run time). Ubuntu 22.04's own glslc crashes on the
cooperative-matrix kernels.

```bash
cmake -B build -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DAJI_TRT_ROOT=/usr \
  -DCMAKE_CUDA_ARCHITECTURES="75-real;80-real;86-real;89-real;90-real;100-real;120-real;120-virtual" \
  -DAJI_VULKAN=ON -DAJI_GLSLC="$VULKAN_SDK/bin/glslc" -DAJI_VK_INCLUDE="$VULKAN_SDK/include" -DAJI_GLSLC_JOBS=4 \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$FFMPEG_ROOT/lib"
cmake --build build -j"$(nproc)"
ctest --test-dir build -L cpu --output-on-failure    # the CPU-only tests
```

`-rpath-link` lets the linker resolve the libav libraries' own dependencies (libswresample,
...), which are not on any default search path.

Staging ships **six files only**, flat, so the assembler extracts them straight into
`animejanai/inference/`:

```bash
cp build/libaji.so build/libaji_trt.so build/libaji_cuda.so build/libaji_vk.so build/aji_harness build/aji_kernel_test stage/
tar --zstd -C stage -cf aji-linux-x64.tar.zst .
```

Note what is **not** in that tarball: `aji_encode` and both DML targets (Windows-only). The
Windows zip carries nine files. `libaji_cuda.so` is the native CUDA kernels without TensorRT
(the dispatcher loads it for `backend=CUDA` / `TensorRT` when `libaji_trt.so` can't load). `libaji_vk.so` is the Vulkan backend for every GPU vendor:
Vulkan frames (`aji_create_vk`, mpv's `hwdec=vulkan`) and the image ABI; it needs no CUDA, so
`backend=Vulkan` runs on AMD and Intel machines that can't load `libaji_trt.so`.

`aji_encode` ships separately, for VideoJaNai, as `aji-encode-linux-x64.tar.zst`: the binary
plus the libav sonames it links (`libavcodec.so.63`, ...), with RPATH set to `$ORIGIN`, also
flat for `animejanai/inference/`. It is its own asset so the player package does not carry
~100 MB of libav it never loads. Like the player, it still needs `LD_LIBRARY_PATH` to include
the inference dir: `libaji_trt.so`'s RUNPATH points at system TensorRT/CUDA paths. It links
cudart statically (as `aji_harness` does), so with no TensorRT installed it runs on
`libaji_cuda.so` with the driver alone.

The image is built by `build-image.yml` in `the-database/mpv-AnimeJaNai` from
`build/Dockerfile.ubuntu2204`, and is shared with that repo's Linux release leg and the mpv
fork's Linux bundle build — rebuilding it affects all three.

> **CUDA comes from the image, TensorRT does not.** The image's CUDA toolkit supplies `nvcc`;
> the CMake build here does not hardcode a CUDA path, so it follows whatever the image has.
> CUDA minor versions are compatible within CUDA 13, so building against the image's toolkit
> while the package ships a `cudart` from a different CUDA 13.x minor is fine — check this
> first only if a sibling build fails looking for `nvcc`.

## Parity harness (WSL)

`parity/` checks the CUDA kernels against VapourSynth/zimg goldens produced by a shipped
package's `VSPipe.exe` — the reference the native pipeline replaced.

```sh
parity/gen_fixtures.sh     # generate the canonical planar fixtures once, via ffmpeg
parity/run_parity.sh       # the sweep
```

`run_parity.sh` is explicitly a **WSL** script: Linux paths for the aji tools, Windows paths for
VSPipe. The locations come from a block of variables at the top; the three machine-specific ones
are environment-overridable, so set these rather than editing the script:

```sh
export AJI_PARITY_WIN='C:\path\to\parity'      # what VSPipe.exe (a Windows binary) sees
export AJI_PARITY_WSL=/mnt/c/path/to/parity    # the same directory from WSL
export AJI_VSPIPE=/mnt/c/<package-install>/VSPipe.exe
```

What it assumes:

| Variable | Expects |
|---|---|
| `WROOT` / `LROOT` | the same shared `parity` working directory, spelled Windows-side and WSL-side |
| `KT` | `aji_kernel_test` from a Linux `build/` of this repo |
| `PY` | a Python venv with the VapourSynth bindings |
| `CMP` | `parity/compare.py` from this repo |
| `VSPIPE` | `VSPipe.exe` from an installed 3.3.0 package — the golden reference; override with the `AJI_VSPIPE` env var |

The reference stack is VS R73 / vsmlrt 3.22.38 / TRT 10.16.0.

`compare.py` does the PSNR comparison:

```
compare.py rgbf16 OURS GOLDEN W H [--crop N] [--label S]
compare.py yuv8   OURS GOLDEN W H [--crop N] [--label S]   # ours NV12, golden planar
compare.py yuv10  OURS GOLDEN W H [--crop N] [--label S]   # ours P010, golden planar 10-bit
```

`aji_kernel_test` is the unit-level counterpart and needs no VapourSynth — prefer it when the
question is "did I break a kernel" rather than "does this match the old pipeline".

## RIFE model conversion

```
tools/convert_rife_fp16.py SRC_DIR DST_DIR [model.onnx ...]
```

No model list converts every `*.onnx` in `SRC_DIR`. Needs `numpy` and `onnx`. The output is
published under its own release tag, which the assembler pins separately as
`RifeModelsVersion` (currently `models-rife-fp16-2`).

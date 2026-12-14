# Building libaji on Windows

CI (`.github/workflows/ci.yml`, on pull requests and pushes to `main`) builds the Windows
targets with `tools/build-windows-test.ps1`, runs the CPU-only tests and the configuration/packaging
checks, and uploads the binaries as the `aji-windows-test` artifact; dispatch it on a branch to
get test binaries. It does not publish a release. The `aji-windows-x64.zip` release asset that
`the-database/mpv-AnimeJaNai` downloads is built and uploaded **by hand**, with the two scripts
in [`ci/windows/`](../ci/windows/):

| Script | Does |
|---|---|
| `ci\windows\build-aji-release.bat` | the release build of this checkout (all architectures, clean) |
| `ci\windows\package-aji-release.ps1` | zips the engine artifacts and both observers into `aji-windows-x64.zip`, and `aji_trtrtx.dll` with the TensorRT-RTX runtime into `aji-trtrtx-windows-x64.zip` |

The SDKs they build against live **outside** the repo, in a working area. Linux build:
[`BUILD-LINUX.md`](BUILD-LINUX.md). Engine overview: [`../CLAUDE.md`](../CLAUDE.md).

### Paths in this document

| Placeholder | Means |
|---|---|
| `%AJI_WIN%` | the SDK working area. The scripts read the `AJI_WIN` environment variable and default to `%USERPROFILE%\aji-win`. |
| `%REPO%` | your checkout of this repository |

## Target layout

The build script passes every dependency path **explicitly and absolutely**, so the layout is
part of the contract:

```
%AJI_WIN%\
├── cuda134\                       CUDA 13.4 from NVIDIA's redistributable archives (see 1.)
│   ├── bin\                       nvcc.exe, ptxas.exe, ...
│   ├── include\  lib\x64\  nvvm\
├── trt114\                        TensorRT 11.4.0.106  <- the release TRT root (see 2.)
│   ├── include\                   NvInfer*.h + impl\
│   ├── nvinfer_11.lib  nvonnxparser_11.lib  nvinfer_plugin_11.lib  (+ lean/dispatch/vc)
│   ├── nvinfer_11.dll  nvinfer_plugin_11.dll  nvonnxparser_11.dll  trtexec.exe
│   ├── nvinfer_builder_resource_{ptx,sm75,sm80,sm86,sm89,sm90,sm100,sm120}_11.dll
│   └── Acknowledgements.txt
├── trtrtx171\                     TensorRT for RTX 1.7.1.116 (optional, aji_trtrtx; see 2b.)
│   ├── include\                   NvInfer*.h, NvOnnxParser.h (TRT_MAJOR_RTX 1, TRT_MINOR_RTX 7)
│   ├── tensorrt_rtx_1_7.lib  tensorrt_onnxparser_rtx_1_7.lib
│   ├── tensorrt_rtx_1_7.dll  tensorrt_onnxparser_rtx_1_7.dll  tensorrt_rtx.exe
│   └── doc\  cmake\  python\
├── ort\
│   ├── ort-dml-1.24.4.nupkg       +  Microsoft.ML.OnnxRuntime.DirectML\   (extracted)
│   └── directml-1.15.4.nupkg      +  Microsoft.AI.DirectML\               (extracted)
├── ffmpeg-shared\ffmpeg-9.0.2-full_build-shared\{include,lib,bin}
├── vulkan-headers\{vulkan,vk_video}\   the Vulkan headers for aji_vk (see 2c.)
└── dist\<tag>\aji-windows-x64.zip      packaging output
             aji-trtrtx-windows-x64.zip
%REPO%\build-win-release\               release build directory  [created by the build]
```

The release build directory sits in the checkout. It is not in `.gitignore`, so exclude it
locally: add `build-win-*/` to `.git/info/exclude`.

> Earlier releases were built from a junction, `%AJI_WIN%\animejanai-inference -> %REPO%`, with
> the scripts living only in `%AJI_WIN%`. Since the scripts moved into `ci/windows/`, they build
> the checkout they sit in, and the junction is not needed.

## Toolchain

| Tool | Version in use | Where |
|---|---|---|
| Visual Studio | 2026 (18.11) Build Tools, C++ workload | found with `vswhere` — Build Tools and Community both work |
| MSVC toolset | 14.51.36231 (`cl` 19.51.36260) | `.../VC/Tools/MSVC/14.51.36231/bin/Hostx64/x64/cl.exe` |
| CMake | 4.3.1 | **bundled with VS**: `.../Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe` |
| Ninja | 1.13.2, bundled with VS | `.../CommonExtensions/Microsoft/CMake/Ninja/ninja.exe` |
| CUDA | 13.4 (nvcc 13.4.59) | `%AJI_WIN%\cuda134` — not a system install (see 1.) |
| PowerShell 7 (`pwsh`) | — | only needed for `package-aji-release.ps1`; must be on `PATH` |
| glslc | shaderc 2026.2 | MSYS2's `C:\msys64\ucrt64\bin\glslc.exe` (see 2c.) — a build tool only: the shaders are embedded in `aji_vk.dll` |

Install Visual Studio with:

```
winget install --id Microsoft.VisualStudio.BuildTools -e --override "--quiet --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

`--includeRecommended` brings the Windows SDK (`aji_dml` links `d3d12`, `d3d11`, `dxgi`,
`d3dcompiler`) and the CMake/Ninja component. CMake and Ninja come from the Visual Studio
install — there is no standalone CMake on `PATH`. The build script locates VS 18 with
`vswhere`, sources `VsDevCmd.bat`, and puts `%AJI_WIN%\cuda134\bin` first on `PATH`.

> `VsDevCmd.bat` prints `'vswhere.exe' is not recognized as an internal or external command`
> because the VS installer directory is not on `PATH`. It is **harmless noise** — it appears at
> the top of every successful release build log. Do not chase it.

> `-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler` stays in the configure line for older
> toolkits: CUDA 13.3's `nvcc` did not recognise MSVC 14.51. CUDA 13.4's does — a trivial
> kernel compiles without the flag.

## Dependency setup, from scratch

### 1. CUDA 13.4 — from NVIDIA's redistributable archives

The build needs only the compiler and the runtime, so instead of running the CUDA installer
(which needs admin rights and installs a display driver by default), `cuda134` is assembled from
five archives listed in NVIDIA's public manifest, which publishes a SHA-256 for every file:

```
https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.4.1.json
  cuda_nvcc    13.4.59    nvcc, ptxas, fatbinary, nvlink, ...
  cuda_crt     13.4.59    nvcc's crt headers
  libnvvm      13.4.59    nvvm\ (cicc, libdevice)
  cuda_cudart  13.4.49    cuda_runtime.h, cuda_fp16.h, cudart.lib, cuda.lib
  cccl         13.3.4.2.1 include\cccl (FindCUDAToolkit adds it to the include path)
```

Download each `windows-x86_64` `relative_path` from `.../compute/cuda/redist/`, check it
against the manifest's `sha256`, and extract all five into `cuda134\`, merging their top-level
`bin\`, `include\`, `lib\` and `nvvm\` directories. `nvcc --version` should then report
`release 13.4, V13.4.59`. The build points CMake at it with `CMAKE_CUDA_COMPILER` and
`CUDAToolkit_ROOT`. This is the same manifest the package assembler pins `cudart` from
(`CudartVersion` in `the-database/mpv-AnimeJaNai`).

TensorRT 11.x requires CUDA 13.2 Update 2 or later; keep this on the CUDA flavour of the
TensorRT zip below.

### 2. TensorRT — one zip from NVIDIA

`trt114` is populated wholesale from NVIDIA's public redistributable archive — no login, and no
third-party redistributor:

```
https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/11.4.0/zip/
  TensorRT-Enterprise-11.4.0.106-Windows-amd64-cuda-13.4-Release-external.zip
  (sha256 b6fd86301ad803492adf7a06de29ce45e3968d29637a1437d0fb0994f412c980)
```

The `-external` suffix marks the publicly redistributable build. It carries everything this
build needs in one versioned place: `include/` headers, the real `lib/*.lib` import libraries,
the runtime DLLs, every per-SM builder resource, a prebuilt `trtexec.exe`, and
`doc/Acknowledgements.txt`. Extract it into `trt114` **flat** — `include/` as is, the contents
of `lib/` and `bin/` at the root — which is the layout `CMakeLists.txt` expects on Windows
(`AJI_TRT_INCLUDE = <root>/include`, `AJI_TRT_LIB = <root>`).

**Keep this, the Linux build's `TRT_VERSION` (`.github/actions/linux-build/action.yml`), and `TrtVersion` in the package assembler on
the same version.** `aji_trt` links `nvinfer_11`, which every TensorRT 11.x release ships under
the same name, so the DLL runs on any 11.x runtime. **Engines do not carry over**: a serialized
engine only loads on the TensorRT version that built it (the 11.4 runtime rejects 11.0 engines,
serialization version 243 vs 245). That is why the engine cache name carries the version
(`...trt-11.4.0.gpu-...engine`): a runtime upgrade rebuilds every engine once on first use, and
the stale-engine cleanup deletes the old version's files. Release builds are made against the
TensorRT they ship with.

> **The CUDA flavour is part of the URL and is not derivable from the TensorRT version.**
> NVIDIA's pairing wanders: 11.0 -> cuda-13.2, 11.1 -> 13.3, 11.2 -> 13.3, 11.3 -> 13.4,
> 11.4 -> 13.4. Guessing it yields a 404.

NVIDIA retains old versions (10.13.3.9 through 11.4.0.106 are all still live), so an older
release stays reproducible. Two archival fallbacks exist if a URL ever 404s:
`pypi.nvidia.com/tensorrt-cu13-libs/` (every version, sha256 in the index, but no `trtexec`)
and the CUDA apt repo (including `trtexec` via `libnvinfer-bin`).

Verify the end state:

```c
/* trt114\include\NvInferVersion.h */
#define TRT_MAJOR_ENTERPRISE 11
#define TRT_MINOR_ENTERPRISE 4
#define TRT_PATCH_ENTERPRISE 0
#define TRT_BUILD_ENTERPRISE 106
```

Previous releases assembled the headers and an `nvinfer_11.lib` (synthesized from the DLL's
export table) by hand. Both are obsolete — the zip ships NVIDIA's own headers and import
libraries.

### 2b. TensorRT for RTX — optional, for `aji_trtrtx`

`aji_trtrtx` (selected by `backend=TensorRT-RTX`) builds only when `AJI_TRTRTX_ROOT` is set.
`trtrtx171` comes from NVIDIA's public download (the `secure/` path redirects to a tokenized
CDN URL without a login):

```
https://developer.nvidia.com/downloads/trt/rtx_sdk/secure/1.7/
  tensorrt-rtx-1.7.1.116-windows-amd64-cuda-13.4-release-external.zip
  (served as TensorRT-RTX-1.7.1.116-Windows-amd64-cuda-13.4-Release-external.zip,
   99,783,796 bytes,
   sha256 2002294a19f81135e4cfd074faddf1f842eb46979f36f7e6db57ff83016ba71d)
```

The release list is on <https://developer.nvidia.com/tensorrt-rtx>; each version comes in a
CUDA 12.9 and a CUDA 13.x flavour, and the CUDA 13.4 one matches `cuda134`. Extract it like
TensorRT, **flat**: `include/` as is, the contents of `lib/` and `bin/` at the root. Check
`include\NvInferVersion.h` for `TRT_MAJOR_RTX 1` / `TRT_MINOR_RTX 7` / `TRT_PATCH_RTX 1`.
Then add `-DAJI_TRTRTX_ROOT=%AJI_WIN%/trtrtx171` to the configure line; it prints
`aji_trtrtx: TensorRT-RTX 1.7 (tensorrt_rtx_1_7;tensorrt_onnxparser_rtx_1_7)`, or
`AJI_TRTRTX_ROOT not set; skipping aji_trtrtx target` without it. A root that holds no SDK
stops the configure with `AJI_TRTRTX_ROOT=...: no TensorRT-RTX SDK there (missing
include/NvInferVersion.h)`.

**The release build requires it**: `build-aji-release.bat` always passes `AJI_TRTRTX_ROOT`
(default `%AJI_WIN%\trtrtx171`) because the release ships `aji_trtrtx.dll` and its runtime, so a
missing SDK fails the release configure with that error instead of silently producing a package
without the backend.

What differs from TensorRT:

- **Runtime is two DLLs, ~232 MB** (`tensorrt_rtx_1_7.dll` 229 MB +
  `tensorrt_onnxparser_rtx_1_7.dll` 2.3 MB), against ~2.4 GB for TensorRT 11.4's DLLs. There are
  no per-SM builder resources and no `trtexec`: `aji_trtrtx` builds engines in-process. The DLLs
  import only Windows system libraries — no CUDA DLL (the driver is reached at run time).
  `aji_trtrtx.dll` imports no CUDA DLL either: CUDA 13's `cudart.lib` binds to the driver's own
  runtime, as in `aji_trt` and `aji_cuda`.
- **GPUs**: compute capability 7.5+ per NVIDIA's support matrix (Turing through Blackwell; the
  header's build targets are sm75/80/86/89/120/121). Engines are built for the current GPU
  (`ComputeCapability::kCURRENT`), so Turing works too.
- **Licence**: the NVIDIA TensorRT for RTX SLA
  (<https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/reference/sla.html>) allows
  distributing the libraries only incorporated into an application with material added
  functionality; developer tools (`tensorrt_rtx.exe`) are internal use only, so do not ship it.
  The terms the libraries reach users under must be consistent with the SLA, and NVIDIA's
  notices may not be removed: the package therefore ships `TensorRT-RTX-NOTICE.txt` (from
  `ci\windows\`: what the DLLs are, NVIDIA's copyright, the SLA link, use with this application
  only) and the SDK's `doc\Acknowledgements.txt` unmodified as
  `TensorRT-RTX-Acknowledgements.txt` (the third-party licences inside the DLLs).

### 2c. glslc and the Vulkan headers — for `aji_vk`

`aji_vk.dll` (the Vulkan native kernels, `backend=Vulkan`) embeds its compute shaders as SPIR-V,
compiled at build time by glslc, and includes the Vulkan headers. Nothing Vulkan is linked or
shipped: the DLL opens the driver's `vulkan-1.dll` at run time. Both come from MSYS2:

```
pacman -S mingw-w64-ucrt-x86_64-shaderc mingw-w64-ucrt-x86_64-vulkan-headers
```

Copy the headers out (MSVC must not see the rest of MSYS2's include directory):

```
robocopy C:\msys64\ucrt64\include\vulkan   %AJI_WIN%\vulkan-headers\vulkan   /E
robocopy C:\msys64\ucrt64\include\vk_video %AJI_WIN%\vulkan-headers\vk_video /E
```

`build-aji-release.bat` reads `AJI_GLSLC` (default `C:\msys64\ucrt64\bin\glslc.exe`) and
`AJI_VK_HEADERS` (default `%AJI_WIN%\vulkan-headers`) and stops when either is missing. The LunarG
Vulkan SDK's glslc and `Include\` work too. An old glslc (Ubuntu 24.04's shaderc 2023.8) crashes on
the cooperative-matrix kernels.

### 3. `trtexec.exe` — NVIDIA's, not a patched fork

The package ships the `trtexec.exe` from this zip. Earlier packages took vs-mlrt's rebuild of
it, which carried a patch for long paths and a `CreateFileA` -> `CreateFileW` fix in the
timing-cache file lock. Neither is needed now:

- **Long paths** — NVIDIA's stock binary already embeds a `longPathAware` manifest
  (`<description>trtexec with long path support</description>`).
- **Non-ASCII paths** — fixed on *our* side instead, which is where it belonged.
  `run_build_process` used to spawn with `CreateProcessA`, so the UTF-8 paths in the command
  line were reinterpreted through the process ANSI code page and trtexec received a mangled
  path. It now widens the command line and calls `CreateProcessW`. trtexec itself still has a
  narrow `main()`, so it reads its arguments in the *system* ANSI code page: a path that code
  page can't spell (an `é` on a Japanese system, Japanese on a Western one) is passed as its
  8.3 short form (`trtexec_path_arg` in `core/trt_engine.cpp`), which works wherever the volume
  keeps 8.3 names (the default for the system drive).

### 4. ONNX Runtime DirectML + DirectML — NuGet packages

Both are plain NuGet packages, extracted in place (a `.nupkg` is a zip). Verified from their
nuspecs: `Microsoft.ML.OnnxRuntime.DirectML` **1.24.4** and `Microsoft.AI.DirectML` **1.15.4** —
the same versions the assembler pins as `OrtDmlVersion` / `DirectMLVersion` and fetches from:

```
https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.DirectML/1.24.4
https://www.nuget.org/api/v2/package/Microsoft.AI.DirectML/1.15.4
```

Required layout after extraction:

```
ort\Microsoft.ML.OnnxRuntime.DirectML\build\native\include\      (onnxruntime_c_api.h, ORT_API_VERSION 24)
ort\Microsoft.ML.OnnxRuntime.DirectML\runtimes\win-x64\native\   (onnxruntime.dll/.lib, onnxruntime_providers_shared.dll)
ort\Microsoft.AI.DirectML\include\                               (DirectML.h, DirectMLConfig.h)
ort\Microsoft.AI.DirectML\bin\x64-win\                           (DirectML.dll/.lib)
```

`AJI_ORT_ROOT` and `AJI_DML_ROOT` point at the two package roots.

> **These are the last DirectML-flavoured releases.** Microsoft moved DirectML to sustained
> engineering, so 1.24.x is the ORT ceiling until the WinML migration. Do not expect a newer
> pin to exist.

### 5. ffmpeg dev libraries — for `aji_encode` only

`AJI_FFMPEG_ROOT` needs a root containing `include/` and `lib/`. Only `aji_encode`, the offline
CLI encoder, links ffmpeg; the player path does not (mpv brings its own). In use:
`ffmpeg-shared\ffmpeg-9.0.2-full_build-shared\` — gyan.dev's shared "full build" of
**ffmpeg 9.0.2**, the same ffmpeg release the Linux mpv bundle builds against, carrying
`avcodec-63`, `avformat-63`, `avutil-61`, `swscale-10` plus the matching `.lib` import
libraries. gyan.dev publishes its release builds on GitHub:

```
gh release download 9.0.2 -R GyanD/codexffmpeg -p ffmpeg-9.0.2-full_build-shared.7z
```

Without `AJI_FFMPEG_ROOT`, `aji_encode` is silently skipped.

## The release build

```bat
%REPO%\ci\windows\build-aji-release.bat
```

It configures and builds this checkout into `%REPO%\build-win-release` with (`AJI_TRTRTX_ROOT`
defaults to `%AJI_WIN%\trtrtx171`):

```
cmake -S %REPO% -B %REPO%\build-win-release -G Ninja -DCMAKE_BUILD_TYPE=Release ^
      "-DCMAKE_CUDA_ARCHITECTURES=75-real;80-real;86-real;89-real;90-real;100-real;120-real;120-virtual" ^
      "-DCMAKE_CUDA_COMPILER=%AJI_WIN%/cuda134/bin/nvcc.exe" "-DCUDAToolkit_ROOT=%AJI_WIN%/cuda134" ^
      -DAJI_TRT_ROOT=%AJI_WIN%/trt114 -DAJI_NVINFER=nvinfer_11 ^
      "-DAJI_TRTRTX_ROOT:PATH=%AJI_TRTRTX_ROOT%" ^
      -DAJI_ORT_ROOT=%AJI_WIN%/ort/Microsoft.ML.OnnxRuntime.DirectML ^
      -DAJI_DML_ROOT=%AJI_WIN%/ort/Microsoft.AI.DirectML ^
      -DAJI_FFMPEG_ROOT=%AJI_WIN%/ffmpeg-shared/ffmpeg-9.0.2-full_build-shared ^
      "-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler"
cmake --build %REPO%\build-win-release --clean-first
```

Three things in there are deliberate and easy to lose:

- **Every dependency is passed explicitly**, so the build never silently reuses a stale cache
  value.
- **`--clean-first`**, because this is a release.
- **The full architecture list** — see "The CUDA-architecture trap" in `CLAUDE.md`.

### Expected output

```
'vswhere.exe' is not recognized as an internal or external command,
operable program or batch file.
-- The CUDA compiler identification is NVIDIA 13.4.59 with host compiler MSVC 19.51.36260.0
-- Found CUDAToolkit: %AJI_WIN%/cuda134/include;%AJI_WIN%/cuda134/include/cccl (found version "13.4.59")
-- aji_trtrtx: TensorRT-RTX 1.7 (tensorrt_rtx_1_7;tensorrt_onnxparser_rtx_1_7)
-- Configuring done
...
[960/960] Linking CXX executable aji_harness_dml.exe
AJI-RELEASE-BUILD-OK
```

**Check for the eleven default release artifacts plus `aji_msb444_test.exe`.** The exact edge
count varies with enabled targets. Check the configure output for the
`skipping aji_encode target` and `skipping aji_trtrtx target` messages. `AJI-RELEASE-BUILD-OK` on the last line is the success
marker; a MSVC warning C4819 about code page 932 is expected noise on a Japanese ANSI code page.

Quick GPU self-check after a build (TensorRT and CUDA on `PATH`):

```bat
set PATH=%AJI_WIN%\cuda134\bin;%AJI_WIN%\trt114;%PATH%
%REPO%\build-win-release\aji_msb444_test.exe
```

prints `MSB 4:4:4 GPU normalization and quantization passed`.

### Dev build (much faster)

For iterating on one machine, configure a separate directory with
`-DCMAKE_CUDA_ARCHITECTURES=native` (or `120` for RTX 50-series) and without
`AJI_FFMPEG_ROOT`, so `aji_encode.exe` is skipped. Keep it out of `build-win-release`, so a
single-arch build can never pollute the release cache, and be clear which TRT root a dev
artifact was built against before comparing it to a release.

For a fresh direct CMake configuration, the full release architecture list is selected
before `project()` enables CUDA. An explicit `-DCMAKE_CUDA_ARCHITECTURES=...` or
`CUDAARCHS` environment value takes precedence. Existing build directories retain their
cached choice; changing the source default does not repair an old single-architecture
cache. The release script therefore continues to pass the complete list explicitly.

## Performance check

Before packaging, run `bench/release_bench.py` with the last release as `--reference` and the
release build as `--candidate` (see `bench/README.md`). Every native model, 640x480 and 1080p,
time per frame and VRAM; it exits 1 on a regression. Then record the new numbers with
`--write-baseline bench/baseline-rtx5090.json --label <tag>`, and add the table to `BENCHMARKS.md`.

## Packaging and release

**Choosing the tag.** The tag is whatever value `AjiVersion` will hold in the package assembler
(`BuildMpvUpscale2xAnimeJaNai/Program.cs` in `the-database/mpv-AnimeJaNai`) — that one constant
builds *both* asset URLs. In practice the Linux CI job runs first and creates the release, so
use the tag you passed to its `release_tag` input; this step then only attaches a second asset
to the release that already exists. Build the Windows asset from the same commit the Linux job
built.

```powershell
pwsh %REPO%\ci\windows\package-aji-release.ps1 -Tag v0.11.2
```

It builds three zips, **throwing `missing build artifact: <path>` if any artifact is absent**,
and prints each one's entry list and size:

| Asset | Contents | Size |
|---|---|---|
| `aji-windows-x64.zip` | `aji.dll`, `aji_dml.dll`, `aji_trt.dll`, `aji_cuda.dll` (the native CUDA kernels without TensorRT), `aji_vk.dll`, `aji_analysis.dll`, `aji_analysis_trt.dll`, `aji_encode.exe`, `aji_harness.exe`, `aji_harness_dml.exe`, `aji_kernel_test.exe` | ~67.2 MiB with observers, ~55.8 MiB without |
| `aji-trtrtx-backend-windows-x64.zip` | `aji_trtrtx.dll` alone, for apps whose TensorRT-RTX runtime comes from a shared `trtrtx-runtime` pack (`aji-runtime.json`, see `CLAUDE.md`) | ~0.2 MB |
| `aji-trtrtx-windows-x64.zip` | `aji_trtrtx.dll` plus the TensorRT-RTX runtime from `-TrtRtxRoot` (default `%AJI_TRTRTX_ROOT%`, else `%AJI_WIN%\trtrtx171`): exactly one `tensorrt_rtx_*.dll` and one `tensorrt_onnxparser_rtx_*.dll`, or it throws; plus `TensorRT-RTX-NOTICE.txt` and `TensorRT-RTX-Acknowledgements.txt` (the SDK's `doc\Acknowledgements.txt`; throws if absent) | ~91 MB |

With the default release CUDA targets (CUDA 13.4, MSVC 19.51), the two observers
add 11.38 MiB to the ZIP. Installed, `aji_analysis.dll` takes 12.81 MiB and
`aji_analysis_trt.dll` takes 1.99 MiB. Set `AJI_BUILD_ANALYSIS=OFF` to omit
both. The ZIP excludes the IS-Net model, TensorRT runtime and engine cache.

Output:

```
%AJI_WIN%\dist\<tag>\aji-windows-x64.zip
%AJI_WIN%\dist\<tag>\aji-trtrtx-windows-x64.zip
%AJI_WIN%\dist\<tag>\aji-trtrtx-backend-windows-x64.zip
```

The contents are flat because consumers extract them straight into their inference directory
(the assembler: `animejanai/inference/`); the TensorRT-RTX zip goes on top of the engine zip.

**TensorRT-RTX is a separate asset so consumers opt in to its ~232 MB runtime.** It is
experimental and not offered by every consumer: mpv AnimeJaNai leaves it out for now (its
background-build mode starts each play with a short passthrough while the engine warms up),
while the offline and image consumers (VideoJaNai, MangaJaNaiConverterGui, yosh) block on the
load and gain the most from its fast builds. A consumer that skips the asset loses nothing: a
conf asking for `backend=TensorRT-RTX` without `aji_trtrtx.dll` logs `TensorRT-RTX failed to
start; using TensorRT instead` and plays on TensorRT. The runtime ships here because nothing
else pins it yet; **never `tensorrt_rtx.exe`**, which the SDK licence keeps for internal use.
Moving it to the consumers' own installers (from NVIDIA's zip, like `TrtVersion`) would restore
the rule below for this asset too.

The engine zip contains no TensorRT DLLs, no
`trtexec.exe`, no `onnxruntime.dll` and no `DirectML.dll`, even though the backends load those
from their own directory at runtime. The package assembler drops them into that same
`animejanai/inference/` directory from its own independently pinned sources:
`InstallInferenceRuntime()` takes the TensorRT runtime, the per-SM builder resources and
`trtexec.exe` from the same NVIDIA zip this build uses (`TrtVersion`) plus `cudart` from the
CUDA redistributable, and `InstallOrtDml()` pulls
`onnxruntime.dll` + `DirectML.dll` from the two NuGet packages (`OrtDmlVersion`,
`DirectMLVersion`). That is why this build needs those SDKs only to **compile and link**
against — it never ships them.

`-BuildDir` and `-OutDir` are overridable.

Then attach all three to the release that the Linux CI job created for the same tag:

```bash
gh release upload v0.11.2 %AJI_WIN%/dist/v0.11.2/aji-windows-x64.zip \
  %AJI_WIN%/dist/v0.11.2/aji-trtrtx-windows-x64.zip \
  %AJI_WIN%/dist/v0.11.2/aji-trtrtx-backend-windows-x64.zip \
  -R the-database/animejanai-inference
```

**Both platform assets must sit on the same tag** — the package assembler derives both URLs
from one `AjiVersion`.

The release is then complete, so ask the repos that pin libaji for their bump PRs:

```bash
gh workflow run notify-downstream.yml -R the-database/animejanai-inference -f tag=v0.11.2
```

To test the zip in a package build before releasing it, point the assembler at it with
`AJI_LOCAL_ZIP` instead of uploading.

## Windows on ARM64 (Snapdragon X)

`aji-windows-arm64.zip`: `aji.dll`, `aji_dml.dll`, `aji_vk.dll` and `aji_harness_dml.exe`, built
with `AJI_CUDA=OFF` (no CUDA or TensorRT on ARM64). Like the x64 zip it bundles no ONNX Runtime
or DirectML. CI builds it on `windows-11-arm` (the `windows-arm64` job, artifact
`aji-windows-arm64`); the release asset is built by hand on an ARM64 PC:

```powershell
# an ARM64 developer shell: vcvarsarm64.bat (Hostarm64\arm64), CMake and Ninja on PATH
.\tools\build-windows-arm64.ps1 -VulkanSdk C:\VulkanSDK\1.4.363.0
.\ci\windows\package-aji-release-arm64.ps1 -Tag v0.xx.y
```

The first fetches the pinned ONNX Runtime / DirectML nupkgs into `build-deps\`, builds into
`build-win-arm64\` and checks that the DLLs are ARM64; the second writes
`%AJI_WIN%\dist\<tag>\aji-windows-arm64.zip`. Upload it to the same tag as the other assets.
To run it, put the ARM64 `onnxruntime.dll` (`build-deps\ort\runtimes\win-arm64\native\`) and
`DirectML.dll` (`build-deps\dml\bin\arm64-win\`) beside the DLLs.

On Adreno drivers (X2-85, 2026-12) Vulkan can't import D3D12 memory, so `aji_vk` runs every model
on DirectML; it ships because the dispatcher's QNN fallback loads it. 2x V3.1 Performance on the
X2-85: DirectML 24 ms at 640x360, 95 ms at 1280x720; the Vulkan kernels alone (`plain` family)
85 / 287 ms.

## Testing

CI covers the build and CPU checks, not playback on a physical GPU; `ctest --test-dir <build> -L gpu`
runs the self-contained GPU tests locally.
The practical GPU check is to play
content through an installed package with the new engine dropped in: copy `aji.dll`,
`aji_trt.dll` and `aji_dml.dll` into a copy of an install's `animejanai\inference\`, run its
`mpv.exe --config-dir=<copy>\portable_config`, and confirm in the log (`--msg-level=all=v`)
that `[animejanai] Configured slot ...` reports the upscaled size. First play of each model and
resolution builds a TensorRT engine, which takes a few seconds to a minute.

### Concurrent CUDA loader regression

The optional analysis DLL and the upscaler can first load CUDA concurrently. Their
process-scoped Windows mutex serializes the loader setup in the context-creation paths;
it is not held during inference or analysis frames. An addon-enabled package needs
`AJI_BUILD_ANALYSIS=ON` (the release script default) and matching builds of
`aji_cuda.dll`, `aji_trt.dll`, `aji_analysis.dll` and `aji_analysis_trt.dll`.
The native observer uses the [pinned IS-Net export](ADDON-API.md) on sm_80+ without a
TensorRT pack. The companion handles masks on older GPUs, with `AJI_NATIVE=off`
or when the host approves a different export.

**Pre-release GPU checks.** Run the observer checks on Ampere (sm_80 and sm_86,
including RTX 3090), Ada (sm_89, RTX 4090) and Blackwell (sm_120, RTX 5090).
Use a fresh process and a writable test copy of the approved model. The first
command checks color and mask output without loading TensorRT. The second
needs the TensorRT runtime and either its builder or a matching cached engine.

```bat
python tools/test-analysis-native.py build-win-release isnetis.onnx
python tools/test-analysis-native.py build-win-release isnetis.onnx --compare-trt clip.nv12 clip.p010
```

Use tightly packed 1920×1080 limited-range BT.709 SDR frames with foreground
and background. For example, extract six frames each from two 1080p sources
with `ffmpeg -i input.mkv -vf fps=1/10 -frames:v 6 -pix_fmt nv12 -f rawvideo clip.nv12`
and repeat with `p010le` and `clip.p010` on a 10-bit source. Record the GPU,
driver, median and p95 `gpu_ms` for 96×54 samples. Require identical BGRA,
pooled mask IoU ≥ 0.98 at 0.5 and mean absolute error ≤ 0.005 on a 0–1 scale.
Append `--reexport other.onnx` to check automatic TensorRT selection and
parity for an equivalent export with different bytes.
`tools/test-analysis-cache.py` selects TensorRT explicitly for cache tests.

For native optimizations, compare with a separate baseline build on the same GPU.
This check requires byte-identical BGRA and 16-bit masks at 96×54 and 320×180.
On sm_120, set `AJI_NO_GRAPH=1` to test the observer without CUDA graph replay.

```bat
python tools/test-analysis-native.py build-win-release isnetis.onnx --compare-native build-baseline clip.nv12 clip.p010
```

From the configured Ninja build, run the two-DLL regression in a fresh process:

```bat
cmake --build "%REPO%\build-win-release" --target aji_cuda_init_test
"%REPO%\build-win-release\aji_cuda_init_test.exe" "%REPO%\build-win-release\aji_cuda_init_a.dll" "%REPO%\build-win-release\aji_cuda_init_b.dll"
```

These test targets are excluded from the normal build and release package. Also check
video replacement while analysis is active: both observation samples and upscaling must
continue after switching between 8-bit and 10-bit inputs. Passing the loader test alone
does not establish playback or physical-light correctness on other GPUs.

> The previous build workstation also carried a set of unversioned test rigs in its working
> area (engine prebuild, benchmark, screenshot A/B, installer simulation, and `run-mock.cmd`,
> which kept the build dir off `PATH` to catch DLL-resolution failures). They were never
> committed and are not available on the current workstation.

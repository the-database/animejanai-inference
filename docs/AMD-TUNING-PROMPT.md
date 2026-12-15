# Tuning libaji for your AMD GPU with Claude Code

libaji's native kernels are tuned for NVIDIA RTX 30, 40 and 50 cards. Nobody has tuned them
for AMD yet, because the maintainer has no AMD card. If you have a Radeon (an RX 9070 XT, for
example) and a Claude subscription, you can have Claude Code do that tuning on your machine and
send the result back as a pull request. You don't need to be a developer: Claude writes the code
and runs the measurements. Your part is installing the tools, starting the session, answering its
questions and keeping the PC idle while it benchmarks.

Part 1 is the setup, which you do once. Part 2 is the prompt you paste into Claude Code.

---

## Part 1: setup (Windows 10/11, about an hour, mostly downloads)

Install these in order and accept the defaults unless a step says otherwise.

1. **The AMD driver.** Use the latest AMD Software: Adrenalin Edition from
   <https://www.amd.com/en/support/download/drivers.html>. Write down the version: it goes in
   the pull request.
2. **A GitHub account.** Sign up at <https://github.com/signup> if you don't have one.
3. **Git.** Install Git for Windows from <https://git-scm.com/download/win>.
4. **GitHub CLI.** Install it from <https://cli.github.com/>. Then open a new PowerShell window
   and run `gh auth login`, choosing GitHub.com, HTTPS, and "Login with a web browser".
5. **Python 3.12 or newer.** Get it from <https://www.python.org/downloads/>. In the installer,
   tick **"Add python.exe to PATH"**.
6. **Visual Studio 2022 or newer Build Tools.** Get them from
   <https://visualstudio.microsoft.com/downloads/> (under "Tools for Visual Studio", "Build
   Tools"). In the installer, tick the **"Desktop development with C++"** workload, which
   includes CMake and Ninja.
7. **The Vulkan SDK.** Get it from <https://vulkan.lunarg.com/sdk/home#windows>. It provides
   `glslc` (the shader compiler the build needs), `vulkaninfo`, and the validation layers.
8. **AMD's profiling tools:**
   - The **Radeon Developer Tool Suite** from <https://gpuopen.com/tools/>. It contains Radeon
     GPU Profiler (RGP), which shows the GPU's timeline and each kernel's occupancy and stalls;
     Radeon Developer Panel (RDP), which takes RGP captures; and Radeon Memory Visualizer
     (RMV), which shows VRAM use.
   - **Radeon GPU Analyzer (RGA)** from
     <https://gpuopen.com/rga/>. It compiles a shader for your exact GPU without running it and
     reports registers, occupancy and the machine code. Claude uses it the most.

   You don't have to turn on any Windows or driver setting in advance. Radeon Developer Panel
   asks for what it needs when Claude first uses it.
9. **Claude Code.** Install the Claude desktop app from <https://claude.ai/download> and use its
   Code tab, or install the terminal version from <https://docs.claude.com/en/docs/claude-code>.
   A paid Claude plan is required. Tuning work uses many tokens: a Max plan goes a lot further
   than Pro.
10. **Optional, only for the "other backends" bonus in Part 2:** the **AMD HIP SDK for Windows**
    from <https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html>. Skip it unless you
    plan to do that bonus.

Next, get the code. Open PowerShell and run these:

```powershell
cd $HOME\Documents
```

```powershell
gh repo fork the-database/animejanai-inference --clone
```

```powershell
cd animejanai-inference
```

You also need the AnimeJaNai models. Download the latest **mpv-AnimeJaNai** release from
<https://github.com/the-database/mpv-AnimeJaNai/releases> and unzip it anywhere (its
`animejanai\onnx` and `rife` folders hold the models). For the larger models, also get the
IllustrationJaNai and MangaJaNai model packs. Claude will ask where you put them.

Before every benchmark run, close games, browsers playing video, and anything else that uses
the GPU, and plug in the power if you're on a laptop.

Finally, open Claude Code in the `animejanai-inference` folder and paste in the prompt below.

---

## Part 2: the prompt

Copy everything inside the box. If your card isn't a 9070 XT, change the first line. To keep
token use down, delete the priorities you don't want to do. Claude stops after each one anyway.

````text
I have an AMD Radeon RX 9070 XT (change this if your GPU differs) on Windows, with the latest
Adrenalin driver. I am not necessarily a developer: explain what you need from me in plain
words, and do everything you can yourself. The goal is to make libaji's Vulkan backend
(aji_vk) as fast as possible on my GPU while keeping VRAM use low, without slowing anything down
on other GPUs, and to send the work to the-database/animejanai-inference as pull requests from
my fork (this checkout; origin is my fork).

## Read first
- CLAUDE.md (the whole architecture; especially "The Vulkan backend", "Native kernels", "Build
  system" and "Conventions"), BENCHMARKS.md (the RTX 5090 numbers, mainly "Release benchmark
  baseline"), bench/README.md, docs/BUILD-WINDOWS.md (sections 2c and "Windows on ARM64"),
  src/vk/device.cpp (how a kernel family is picked per vendor), src/vk/shaders/shaders.txt.
- Important fact: the cm16 family (VK_KHR_cooperative_matrix, the fastest kernels on NVIDIA) is
  supported for AMD in code but has never run on an AMD GPU, so it's off by default on AMD
  (device.cpp: `cm16_default` is NVIDIA only; AJI_VK_FAMILY=cm16 forces it). AMD currently gets
  sg16. Validating and tuning cm16 on RDNA is probably the biggest single win.

## Rules
1. No regressions on other GPUs. The Vulkan kernels were developed on an RTX 5090 (NVIDIA,
   cm16), an Intel UHD 770 (sg16) and Snapdragon Adreno (plain), and I can only test on my own
   card. So:
   - Gate every behaviour change for AMD, the way the CUDA kernels pick tile variants per GPU
     generation (`tile_variant` in src/native/conv.cu). Gate on the vendor (0x1002) and, where
     RDNA3 and RDNA4 differ, on the architecture. Prefer the capabilities the device reports
     (cooperative-matrix shapes, subgroup sizes, VK_AMD_shader_core_properties, driverID) over
     lists of device IDs. Put the gates in one place with a comment that says why.
   - New tile variants and shader modules are fine for everyone, because the executor times the
     variants per device and caches the choice (the `.variants` file). But changing an existing
     shader's code, or the default family or variant, affects NVIDIA, Intel and Adreno. Avoid
     that, or make it AMD-only.
   - In every PR description, list exactly what could affect non-AMD GPUs, and ask the
     maintainer to run `ctest -L gpu` and the Vulkan benchmarks on an RTX 5090 and an Intel iGPU.
2. Correctness before speed. There is no CUDA on this machine, so check outputs with:
   `ctest -L cpu`; the Vulkan GPU tests (aji_vk_conv_test, aji_vk_gconv_test, run with the
   family under test forced through AJI_VK_FAMILY); `aji_vk_model_test` against its fp32 CPU
   reference; and the DirectML backend on the same GPU as a second opinion. Record PSNR / max
   difference before and after every change. A speed-up that moves the output by more than fp16
   rounding is a bug.
3. Measure properly. Use an idle GPU. Run before and after in alternating order, at least 3
   fresh processes each, and take medians. Record the driver version and the GPU clocks. Report
   ms/frame, fps and the VRAM the backend holds, at 640x480 and 1920x1080 input (the same cases
   and sizes as bench/release_bench.py), next to the RTX 5090 CUDA-native numbers in
   BENCHMARKS.md for reference. Don't expect to match a 5090; compare against our own baseline
   and against DirectML on this card.
4. VRAM matters as much as speed. Don't trade more than a few percent of VRAM for a small
   speed-up. Reductions are welcome.
5. Profile, don't guess. Use RGA on the compiled SPIR-V for my GPU's target (gfx1201 for the
   RDNA4 9070 XT; find the right target for other cards) for VGPR/SGPR use, occupancy, LDS and
   ISA. Use AJI_VK_PROFILE=1 / AJI_TNET_SKIP for per-step GPU time. Take RGP captures through
   the Radeon Developer Panel when a timeline view would help (our tools are compute-only and
   never present a frame, so work out which RDP capture mode works for them, and tell me exactly
   what to click if it needs me). Keep raw captures out of git.
6. Before any big redesign, stop and tell me what you plan and why.
7. Commits use my own git identity (CLAUDE.md's "author the-database" convention is the
   maintainer's), with short imperative subjects. Never commit build folders, models, profiler
   captures, `.variants` / `.vkcache` files, or anything from outside the repo. Keep each PR to
   one priority (or less) so it can be reviewed.

## Phase 0: setup (always)
- Check the tools from my setup are found: git, gh (`gh auth status`), python, MSVC + CMake +
  Ninja, the Vulkan SDK (glslc), RGA, and the Radeon Developer Panel. Tell me how to fix
  anything missing.
- Build an x64 `AJI_CUDA=OFF AJI_VULKAN=ON` build (tools/build-windows-arm64.ps1 is that build
  for ARM64; make an x64 equivalent or run its cmake lines from an x64 developer shell; it needs
  the same ONNX Runtime / DirectML nupkgs it downloads). Run `ctest -L cpu`, then the Vulkan GPU
  tests, and `aji_vk_model_test list` / `info` to show what my GPU offers (save that report).
- Ask me where the models are.

## Phase 1: baseline (always)
- Make the release benchmark run on the Vulkan backend (bench/release_bench.py is
  TensorRT-only today: add a backend option, keep the TensorRT path unchanged, and update
  bench/test_release_bench.py). Record a baseline for my GPU as bench/baseline-<gpu>-vulkan.json,
  with sg16 (the current default) and, separately, with AJI_VK_FAMILY=cm16 if it runs at all.
  Also time DirectML on the same cases where it can run them.
- Show me the table and the 5090 CUDA native reference. Open the first PR (the benchmark
  support and my baseline) and stop for my go-ahead.

## Phase 2: tuning, in priority order (stop after each, commit, PR, tell me the token cost so far,
## and ask whether to continue)
1. cm16 on AMD: make it correct on RDNA (wave32/wave64, the stride-0 matrix loads, element
   indexing: see the comment in device.cpp), then fast. Turn it on by default for the AMD
   architectures where it beats sg16 on every case measured, and leave sg16 where it doesn't.
2. SPANF3 HD Performance and Balanced (`span-hd-*`): the most-used models, real-time video.
   Tile shapes, LDS use, occupancy, fusions, the pre/post frame kernels, and the per-frame
   fixed cost at 480p.
3. RIFE (`rife-*`) and the other lowered models: Compact (`compact-sd`), SPAN_S (`span-s-2x`),
   and TemporalFix (`temporalfix-s3`).
4. ESRGAN (gconv) and the transformer pieces FDAT and TFDAT use (vk/tnet, tfm.comp: GEMM,
   LayerNorm, window attention). Use cooperative matrices for the GEMM where it pays
   (`tfm_gemm_cm16.comp`).
5. HAT-L and DAT-2 (large, slow, rarely real-time; lowest priority among the models).
- Skip SST: it's experimental.
- The image path (aji_img_vk.cpp, `aji_image --backend vulkan`) uses the same kernels, so
  check it doesn't break (aji_image on a test page against the same run before your changes),
  but don't tune it separately.

## Phase 3 (bonus, only if I say so): another AMD backend
Investigate whether a non-Vulkan backend would beat the tuned Vulkan numbers on my GPU: HIP
(the CUDA native kernels ported with hipify; mma.sync has no direct HIP equivalent, so look at
rocWMMA / the WMMA intrinsics for RDNA), MIGraphX or ONNX Runtime's MIGraphX EP, and anything
current I haven't named. First write a short feasibility report (what runs on Windows with my
GPU today, licences, install size for end users, how it would load at runtime like
aji_trt / aji_dml do, and expected gain) and stop. Only if I approve, prototype SPANF3
Performance alone under experimental/ and compare it with the tuned Vulkan numbers.
A new backend is a big change for the maintainer to ship and support, so PR only the report and
the measurements unless the maintainer asks for more.

## Before each PR: security and hygiene pass
- Run /security-review on the branch and fix what it finds.
- Pay particular attention to: sizes and offsets that come from ONNX files or frame
  dimensions (model files are untrusted input: check them, guard against integer overflow in
  buffer sizes, respect maxStorageBufferRange / maxComputeWorkGroup* limits), out-of-bounds
  shader reads and writes (pad buffers rather than reading past their end), and any new file
  writes (the variant/pipeline caches) staying inside the model directory.
- No new downloads at run time, no new dependencies unless pinned by SHA-256 like
  ci/windows/dependencies.json, no secrets, tokens or personal paths in code, logs or commits.
- Run `ctest -L cpu` and the Vulkan GPU tests one last time.

## Each PR
Open it with `gh pr create` against the-database/animejanai-inference main, from a branch on my
fork. Show me the title and description and wait for my OK before you open it. The description
should give: GPU, driver version, Windows version; what changed and why; the before/after table
(ms, fps, VRAM, at both sizes) next to the 5090 reference; correctness numbers; what is gated to
AMD and what could affect other GPUs; and what you couldn't test. Add a dated
"AMD <GPU> (Vulkan)" section to BENCHMARKS.md, and update CLAUDE.md where the Vulkan backend's
behaviour on AMD changed.
````

---

## For the maintainer: reviewing these PRs

- Before merging, run `ctest -L gpu` and the Vulkan benchmark on the RTX 5090, and if you can on
  the UHD 770, with `.variants` caches deleted (`AJI_VK_RETUNE=1`). The contributor can't check
  for NVIDIA or Intel regressions.
- Make sure each change is gated in `src/vk/device.cpp` (or next to it) rather than spread
  across the shaders.
- Anything from Phase 3 is a report, not a commitment to ship a backend.

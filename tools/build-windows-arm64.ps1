# Windows on ARM64 (Snapdragon X): the dispatcher, aji_dml and aji_vk, no CUDA or TensorRT.
# Run from the repository root in an ARM64 MSVC developer shell (vcvarsarm64, or vcvarsall
# arm64). Needs the Vulkan SDK's glslc and headers: -VulkanSdk, default $env:VULKAN_SDK.
# ONNX Runtime and DirectML are the same pinned nupkgs as x64's (they carry win-arm64 /
# arm64-win binaries; the build reads only their headers). Builds into build-win-arm64\ and
# copies what ships into build-win-arm64\Release\. Publishes nothing: package it with
# ci\windows\package-aji-release-arm64.ps1.
param([string]$VulkanSdk = $env:VULKAN_SDK, [string]$BuildDir = 'build-win-arm64')
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
# .NET resolves relative paths against the process directory, not PowerShell's location
$BuildDir = Join-Path $PWD.Path $BuildDir
if (-not $VulkanSdk) { throw 'Vulkan SDK not found: pass -VulkanSdk or set VULKAN_SDK' }
$glslc = @('Bin/glslc.exe', 'bin/glslc.exe') | ForEach-Object { Join-Path $VulkanSdk $_ } | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $glslc) { throw "no glslc.exe under $VulkanSdk" }
$vkInclude = @('Include', 'include') | ForEach-Object { Join-Path $VulkanSdk $_ } | Where-Object { Test-Path -LiteralPath (Join-Path $_ 'vulkan/vulkan_core.h') } | Select-Object -First 1
if (-not $vkInclude) { throw "no vulkan/vulkan_core.h under $VulkanSdk" }

$pins = Get-Content (Join-Path $PSScriptRoot '../ci/windows/dependencies.json') -Raw | ConvertFrom-Json
$deps = Join-Path $PWD.Path 'build-deps'
[IO.Directory]::CreateDirectory($deps) | Out-Null
foreach ($package in @(@('Microsoft.ML.OnnxRuntime.DirectML',$pins.onnxRuntime,'ort',$pins.onnxRuntimeSha256), @('Microsoft.AI.DirectML',$pins.directML,'dml',$pins.directMLSha256))) {
    if (Test-Path -LiteralPath "$deps/$($package[2])") { continue }
    $id = $package[0].ToLowerInvariant()
    $zip = "$deps/$($package[2]).zip"
    Invoke-WebRequest "https://api.nuget.org/v3-flatcontainer/$id/$($package[1])/$id.$($package[1]).nupkg" -OutFile $zip
    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $package[3]) { throw "SDK checksum mismatch: $zip" }
    Expand-Archive -LiteralPath $zip -DestinationPath "$deps/$($package[2])"
    Remove-Item -LiteralPath $zip
}

cmake -S . -B $BuildDir -G Ninja -DCMAKE_BUILD_TYPE=Release -DAJI_CUDA=OFF -DAJI_VULKAN=ON `
    "-DAJI_GLSLC=$glslc" "-DAJI_VK_INCLUDE=$vkInclude" "-DAJI_ORT_ROOT=$deps/ort" "-DAJI_DML_ROOT=$deps/dml"
if ($LASTEXITCODE -ne 0) { throw 'CMake configuration failed' }
cmake --build $BuildDir --parallel ([Environment]::ProcessorCount)
if ($LASTEXITCODE -ne 0) { throw 'Inference build failed' }
foreach ($name in @('aji.dll','aji_dml.dll','aji_vk.dll')) {
    $pe = [IO.File]::ReadAllBytes("$BuildDir/$name")
    $machine = [BitConverter]::ToUInt16($pe, [BitConverter]::ToInt32($pe, 0x3c) + 4)
    if ($machine -ne 0xAA64) { throw "$name is not ARM64 (machine 0x$('{0:X4}' -f $machine)): run in an ARM64 developer shell" }
}
[IO.Directory]::CreateDirectory("$BuildDir/Release") | Out-Null
foreach ($name in @('aji.dll','aji_dml.dll','aji_vk.dll','aji_harness_dml.exe','aji_vk_model_test.exe')) {
    Copy-Item -LiteralPath "$BuildDir/$name" -Destination "$BuildDir/Release"
}
[ordered]@{ commit = (git rev-parse HEAD); arch = 'arm64'; onnxRuntime = $pins.onnxRuntime; directML = $pins.directML;
    vulkanSdk = (Split-Path $VulkanSdk -Leaf);
    validation = 'Compiled on Windows ARM64; GPU tests are run separately.' } | ConvertTo-Json | Set-Content -LiteralPath "$BuildDir/build-info.json"

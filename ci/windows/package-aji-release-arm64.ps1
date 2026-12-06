# Zip tools\build-windows-arm64.ps1's artifacts flat into <OutDir>\<tag>\aji-windows-arm64.zip:
# the dispatcher, aji_dml (DirectML), aji_vk and aji_harness_dml. No CUDA or TensorRT on ARM64, and
# like the x64 zip it bundles no ONNX Runtime or DirectML (the shared runtime packs, or the
# consumer's install). aji_vk stays in it although Adreno drivers can't share memory with D3D12
# (it then runs DirectML): the dispatcher's QNN fallback loads aji_vk. aji_qnn.dll ships from
# aji-qnn, the QNN runtime as runtime packs.
param(
    [Parameter(Mandatory)][string]$Tag,
    [string]$BuildDir = (Join-Path $PSScriptRoot '..\..\build-win-arm64\Release'),
    [string]$OutDir = (Join-Path $(if ($env:AJI_WIN) { $env:AJI_WIN } else { Join-Path $env:USERPROFILE 'aji-win' }) 'dist')
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$files = foreach ($f in 'aji.dll', 'aji_dml.dll', 'aji_vk.dll', 'aji_harness_dml.exe') {
    $p = Join-Path $BuildDir $f
    if (-not (Test-Path -LiteralPath $p)) { throw "missing build artifact: $p" }
    $p
}
$stage = Join-Path $OutDir "$Tag\stage-arm64"
Remove-Item -Recurse -Force $stage -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $stage | Out-Null
foreach ($p in $files) { Copy-Item -LiteralPath $p $stage }
$zip = Join-Path $OutDir "$Tag\aji-windows-arm64.zip"
Remove-Item -Force $zip -ErrorAction SilentlyContinue
Compress-Archive -Path (Join-Path $stage '*') -DestinationPath $zip
Remove-Item -Recurse -Force $stage
$z = [IO.Compression.ZipFile]::OpenRead($zip)
$z.Entries | ForEach-Object { '{0,12:N0}  {1}' -f $_.Length, $_.FullName }
$z.Dispose()
'{0}  ({1:N1} MB)' -f $zip, ((Get-Item $zip).Length / 1MB)

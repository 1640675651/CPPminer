# Build cppminer on Windows via CMake (same pipeline as build.sh on *nix).
# Default: CPU backend only (no CUDA Toolkit required).
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File build.ps1
#   powershell -ExecutionPolicy Bypass -File build.ps1 -Backend Cpu
#   powershell -ExecutionPolicy Bypass -File build.ps1 -Backend Cuda -CudaArch 61
#   powershell -ExecutionPolicy Bypass -File build.ps1 -Backend Cpu,OneDnn
#   powershell -ExecutionPolicy Bypass -File build.ps1 -Backend Cpu,Wgpu
#   powershell -ExecutionPolicy Bypass -File build.ps1 -Backend Cpu,Cuda,OpenCl,OneDnn -CudaArch 75
#   powershell -ExecutionPolicy Bypass -File build.ps1 -Backend Cuda -EnableCublas
#   powershell -ExecutionPolicy Bypass -File build.ps1 -Backend Cpu,Cuda -CudaRoot 12.9,13.3 `
#       -CudaArch "61-real;70-real;75-real;80-real;86-real;89-real;120-real;120-virtual"
#     (release: one CUDA backend library per toolkit, cppminer_cuda12.dll and cppminer_cuda13.dll,
#      next to cppminer.exe, which loads the newest one the driver and the GPUs can run; CUDA 13
#      leaves out sm_61/sm_70)
#   powershell -ExecutionPolicy Bypass -File build.ps1 -Backend Cpu,IntelNpu
#     (IntelNpu: Pearl on the Intel NPU; the first build fetches, patches and builds OpenVINO and the NPU
#      compiler through src\pearl\intel_npu\prepare_intel_npu_deps.ps1, which takes hours)
#
# Requires: MSVC, CMake, and (for proofs / wgpu) cargo. OpenCL headers/CUTLASS are
# fetched as needed. The script snapshots and restores your shell environment.

param(
    [string[]]$Backend = @("Cpu"),
    [string]$CudaArch = "",
    [string[]]$CudaRoot = @(),
    [switch]$EnableCublas
)

$ErrorActionPreference = "Stop"
if ($Error.Count -gt 0) { $Error.Clear() }
$Root = $PSScriptRoot
$BuildDir = Join-Path $Root "build\win"
$B3Dir = Join-Path $BuildDir "b3"
$OutExe = Join-Path $Root "cppminer.exe"

$BackendList = @(
    $Backend |
        ForEach-Object { "$_".Split(',') } |
        ForEach-Object { "$_".Trim() } |
        Where-Object { $_ } |
        Select-Object -Unique
)
if ($BackendList.Count -eq 0) {
    $BackendList = @("Cpu")
}
foreach ($i in 0..($BackendList.Count - 1)) {
    switch -Regex ($BackendList[$i]) {
        '^(?i)onednn$' { $BackendList[$i] = 'OneDnn' }
        '^(?i)opencl$' { $BackendList[$i] = 'OpenCl' }
        '^(?i)cuda$'   { $BackendList[$i] = 'Cuda' }
        '^(?i)cpu$'    { $BackendList[$i] = 'Cpu' }
        '^(?i)wgpu$'   { $BackendList[$i] = 'Wgpu' }
        '^(?i)(intelnpu|intel_npu|npu)$' { $BackendList[$i] = 'IntelNpu' }
        default { throw "Unknown backend '$($BackendList[$i])' (valid: Cpu,Cuda,OpenCl,OneDnn,Wgpu,IntelNpu)" }
    }
}
$EnableCpu = $BackendList -contains "Cpu"
$EnableCuda = $BackendList -contains "Cuda"
$EnableOpenCl = $BackendList -contains "OpenCl"
$EnableOneDnn = $BackendList -contains "OneDnn"
$EnableWgpu = $BackendList -contains "Wgpu"
$EnableIntelNpu = $BackendList -contains "IntelNpu"
if (-not ($EnableCpu -or $EnableCuda -or $EnableOpenCl -or $EnableOneDnn -or $EnableWgpu -or $EnableIntelNpu)) {
    throw "Select at least one backend: -Backend Cpu,Cuda,OpenCl,OneDnn,Wgpu,IntelNpu"
}
if ($EnableCublas -and -not $EnableCuda) {
    throw "-EnableCublas requires -Backend Cuda (or Cpu,Cuda / ...)"
}
$script:VsPath = $null
$script:NinjaExe = $null
$script:ClExe = $null
$script:CmakeExe = $null
$script:OrigEnv = $null

function Save-ShellEnvironment {
    $script:OrigEnv = @{}
    Get-ChildItem Env: | ForEach-Object { $script:OrigEnv[$_.Name] = $_.Value }
}

function Restore-ShellEnvironment {
    if (-not $script:OrigEnv) { return }
    Get-ChildItem Env: | ForEach-Object {
        if (-not $script:OrigEnv.ContainsKey($_.Name)) {
            Remove-Item "env:$($_.Name)" -ErrorAction SilentlyContinue
        }
    }
    foreach ($kv in $script:OrigEnv.GetEnumerator()) {
        Set-Item -Path "env:$($kv.Key)" -Value $kv.Value
    }
    $script:OrigEnv = $null
}

function Clear-CondaToolchainOverrides {
    foreach ($var in @('CC', 'CXX', 'CFLAGS', 'CXXFLAGS', 'LDFLAGS', 'CPPFLAGS')) {
        if (Test-Path "env:$var") {
            Remove-Item "env:$var" -ErrorAction SilentlyContinue
        }
    }
    if ($env:CONDA_PREFIX) {
        Write-Host "=== Conda active ($env:CONDA_PREFIX); cleared CC/CXX for toolchain ==="
    }
}

function Initialize-MSVC {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        throw "Visual Studio Build Tools not found (vswhere missing)."
    }
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) { throw "MSVC toolchain not found." }
    $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
    if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found under $vsPath" }
    $script:VsPath = $vsPath
    Write-Host "=== MSVC: $vsPath ==="
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $clOut = $null
    try {
        $clOut = cmd /c "`"$vcvars`" >nul 2>&1 && where cl.exe" 2>&1
    } finally {
        $ErrorActionPreference = $prevEap
    }
    $script:ClExe = ($clOut | ForEach-Object {
        if ($_ -is [System.Management.Automation.ErrorRecord]) { $_.ToString() } else { $_ }
    } | Where-Object { $_ -and $_ -match 'cl\.exe' } | Select-Object -First 1)
    if ($script:ClExe) { $script:ClExe = $script:ClExe.Trim() }
    if (-not $script:ClExe) { throw "cl.exe not found after vcvars64" }
    Write-Host "=== cl.exe: $($script:ClExe) ==="
}

function Find-CMake {
    $cmd = Get-Command cmake -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -and (Test-Path $cmd.Source)) {
        return $cmd.Source
    }

    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $hits = @(& $vswhere -latest -products * -find "**/CMake/CMake/bin/cmake.exe" 2>$null)
        foreach ($hit in $hits) {
            if ($hit -and (Test-Path $hit)) { return $hit }
        }
        $hits = @(& $vswhere -latest -products * -find "**/cmake.exe" 2>$null)
        foreach ($hit in $hits) {
            if ($hit -and $hit -match '[\\/]CMake[\\/]bin[\\/]cmake\.exe$' -and (Test-Path $hit)) {
                return $hit
            }
        }
    }

    foreach ($p in @(
        "${env:ProgramFiles}\CMake\bin\cmake.exe",
        "${env:ProgramFiles(x86)}\CMake\bin\cmake.exe",
        "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
        "${env:ProgramFiles}\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
        "${env:ProgramFiles}\Microsoft Visual Studio\2022\Professional\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
        "${env:ProgramFiles}\Microsoft Visual Studio\2022\Enterprise\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
    )) {
        if (Test-Path $p) { return $p }
    }
    return $null
}

# -CudaRoot entries: a toolkit folder or a version ("12.9"); by default use the newest
# compatible toolkit. Pascal and Volta require CUDA 12.x or earlier.
# Each one builds the CUDA backend library of its major version, cppminer_cudaN.dll.
function Find-CudaToolkits {
    $base = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    $entries = @($CudaRoot | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
    if ($entries.Count -eq 0) {
        $targets = if ($CudaArch -eq 'native') { Get-GpuArch } else { $CudaArch }
        $needsLegacy = @($targets -split ';' | Where-Object {
            $_.Trim() -match '^(\d+)(?:-real|-virtual)?$' -and [int]$Matches[1] -lt 75
        }).Count -gt 0
        $latest = Get-ChildItem $base -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^v(\d+)\.\d+$' -and
                (-not $needsLegacy -or [int]$Matches[1] -lt 13) -and
                (Test-Path (Join-Path $_.FullName 'bin\nvcc.exe')) } |
            Sort-Object { [version]$_.Name.Substring(1) } -Descending | Select-Object -First 1
        if (-not $latest -and $needsLegacy) { throw "CUDA architectures $CudaArch include a target below 75. Install CUDA Toolkit 12.9 or specify its folder with -CudaRoot." }
        if (-not $latest) { throw "CUDA Toolkit not found (needed when -Backend includes Cuda)." }
        $entries = @($latest.FullName)
    }
    $toolkits = @()
    foreach ($entry in $entries) {
        $dir = if ($entry -match '^\d+\.\d+$') { Join-Path $base "v$entry" } else { $entry }
        $nvcc = Join-Path $dir "bin\nvcc.exe"
        if (-not (Test-Path $nvcc)) { throw "CUDA Toolkit not found: $dir (no bin\nvcc.exe)" }
        $release = (& $nvcc --version) -join "`n"
        if ($release -notmatch 'release (\d+)\.(\d+)') { throw "Cannot read the CUDA version of $nvcc" }
        $toolkit = [pscustomobject]@{
            Root = (Resolve-Path $dir).Path
            Version = "$($Matches[1]).$($Matches[2])"
            Major = [int]$Matches[1]
        }
        if (@($toolkits | Where-Object { $_.Major -eq $toolkit.Major }).Count -gt 0) {
            throw "Two CUDA $($toolkit.Major).x toolkits in -CudaRoot: one per major version (cppminer_cuda$($toolkit.Major).dll)"
        }
        $toolkits += $toolkit
    }
    return $toolkits
}

function Find-Ninja {
    $cmd = Get-Command ninja -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -and (Test-Path $cmd.Source)) { return $cmd.Source }
    # Visual Studio's CMake component ships Ninja.
    $vsNinja = Join-Path $script:VsPath "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
    if (Test-Path $vsNinja) { return $vsNinja }
    return $null
}

# Choose the newest installed compiler accepted by the toolkit's host_config.h.
# MSVC toolset 14.44 defines _MSC_VER=1944, and vcvars64 takes -vcvars_ver=14.44.
function Get-MsvcToolsetFor($Toolkit) {
    $minMsc = 0
    $maxMsc = if ([version]$Toolkit.Version -lt [version]'13.2') { 1950 } else { [int]::MaxValue }
    $hostConfig = Join-Path $Toolkit.Root 'include\crt\host_config.h'
    if ((Test-Path $hostConfig) -and
        ((Get-Content $hostConfig -Raw) -match '(?m)^\s*#\s*if\s+\(?\s*_MSC_VER\s*<\s*(\d+)\s*\|\|\s*_MSC_VER\s*>=\s*(\d+)')) {
        $minMsc = [int]$Matches[1]
        $maxMsc = [int]$Matches[2]
    }
    # The compatible v143 toolset may live only under a separate VS 2022 installation.
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $installations = & $vswhere -all -sort -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    $best = $null
    foreach ($install in $installations) {
        $vcvars = Join-Path $install 'VC\Auxiliary\Build\vcvars64.bat'
        if (-not (Test-Path $vcvars)) { continue }
        $toolDir = Join-Path $install 'VC\Tools\MSVC'
        foreach ($folder in (Get-ChildItem $toolDir -Directory -ErrorAction SilentlyContinue)) {
            $v = $null
            if (-not [version]::TryParse($folder.Name, [ref]$v)) { continue }
            $msc = ($v.Major + 5) * 100 + $v.Minor
            if ($msc -lt $minMsc -or $msc -ge $maxMsc -or ($best -and $v -le $best.Version)) { continue }
            if (-not (Test-Path (Join-Path $folder.FullName 'bin\Hostx64\x64\cl.exe'))) { continue }
            $best = [pscustomobject]@{ Version = $v; Vcvars = $vcvars }
        }
    }
    if (-not $best) {
        throw "No installed MSVC toolset is supported by CUDA $($Toolkit.Version). Add a compatible C++ x64/x86 toolset in the Visual Studio Installer."
    }
    return $best
}

# Builds cppminer_cudaN.dll with one toolkit, in its own Ninja build (CP_CUDA_BACKEND_ONLY) under
# an MSVC toolset that toolkit accepts. Returns nothing: the
# -Direct build writes to the output stream.
function Build-CudaBackend($Toolkit) {
    $toolset = Get-MsvcToolsetFor $Toolkit
    $dir = Join-Path $BuildDir "cuda$($Toolkit.Version)"
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $cmakeArgs = @(
        "-S", $Root, "-B", $dir, "-G", "Ninja",
        "-DCMAKE_MAKE_PROGRAM=$($script:NinjaExe)",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCP_CUDA_BACKEND_ONLY=ON",
        "-DCMAKE_CUDA_COMPILER=$(Join-Path $Toolkit.Root 'bin\nvcc.exe')",
        "-DCUDAToolkit_ROOT=$($Toolkit.Root)",
        "-DCP_ENABLE_CUBLAS=$(if ($EnableCublas) { 'ON' } else { 'OFF' })"
    )
    if ($CudaArch) { $cmakeArgs += "-DCP_CUDA_ARCH=$CudaArch" }
    $quoted = ($cmakeArgs | ForEach-Object { '"' + $_ + '"' }) -join ' '
    $toolVersion = $toolset.Version.ToString(2)
    $vcEnv = "call `"$($toolset.Vcvars)`" -vcvars_ver=$toolVersion >nul"
    Write-Host "=== CUDA $($Toolkit.Version) backend library (MSVC $toolVersion, Ninja): $dir ==="
    Invoke-External -Command { cmd /c "$vcEnv && `"$($script:CmakeExe)`" $quoted" } `
        -FailureMessage "cmake configure failed (CUDA $($Toolkit.Version) backend)"
    Invoke-External -Command { cmd /c "$vcEnv && `"$($script:CmakeExe)`" --build `"$dir`"" } `
        -FailureMessage "cmake build failed (CUDA $($Toolkit.Version) backend)" -Direct
    $dll = Join-Path $dir "cppminer_cuda$($Toolkit.Major).dll"
    if (-not (Test-Path $dll)) { throw "$dll not found after the build" }
}

# Every installed GPU's arch ("75;120" on a mixed rig): a GPU without its own arch in the build
# runs JIT-compiled PTX of another arch, with that arch's kernel tuning.
function Get-GpuArch {
    try {
        $archs = @(
            & nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$null |
                ForEach-Object { if ("$_" -match '(\d+)\.(\d+)') { "$($Matches[1])$($Matches[2])" } } |
                Sort-Object { [int]$_ } -Unique
        )
        if ($archs.Count -gt 0) { return ($archs -join ';') }
    } catch {}
    return "75"
}

function Ensure-Cutlass {
    $cutlassRoot = Join-Path $Root "third_party\cutlass"
    $cutlassHdr = Join-Path $cutlassRoot "include\cutlass\cutlass.h"
    if (Test-Path $cutlassHdr) { return $cutlassRoot }
    Write-Host "=== Fetching CUTLASS v2.11.0 ==="
    $zipPath = Join-Path $BuildDir "cutlass-v2.11.0.zip"
    $extractParent = Join-Path $Root "third_party"
    New-Item -ItemType Directory -Force -Path $extractParent | Out-Null
    Invoke-WebRequest -Uri "https://github.com/NVIDIA/cutlass/archive/refs/tags/v2.11.0.zip" `
        -OutFile $zipPath -UseBasicParsing
    Expand-Archive -Path $zipPath -DestinationPath $extractParent -Force
    $extracted = Join-Path $extractParent "cutlass-2.11.0"
    if (Test-Path $cutlassRoot) { Remove-Item $cutlassRoot -Recurse -Force }
    Rename-Item $extracted $cutlassRoot
    Remove-Item $zipPath -Force -ErrorAction SilentlyContinue
    if (-not (Test-Path $cutlassHdr)) {
        throw "CUTLASS fetch failed: missing $cutlassHdr"
    }
    return $cutlassRoot
}

function Ensure-OpenClHeaders {
    $hdrRoot = Join-Path $Root "third_party\opencl-headers"
    if (-not (Test-Path (Join-Path $hdrRoot "CL\cl.h"))) {
        Write-Host "=== Fetching Khronos OpenCL-Headers ==="
        if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
            throw "git required to fetch OpenCL headers into third_party/opencl-headers"
        }
        if (Test-Path $hdrRoot) { Remove-Item $hdrRoot -Recurse -Force }
        Invoke-External -Command {
            git clone --depth 1 --branch v2024.10.24 `
                https://github.com/KhronosGroup/OpenCL-Headers.git $hdrRoot
        } -FailureMessage "OpenCL-Headers clone failed"
    }
    if (-not (Test-Path (Join-Path $hdrRoot "CL\cl.h"))) {
        throw "OpenCL headers missing at $hdrRoot"
    }
    return $hdrRoot
}

function Find-OpenClLib {
    $vendored = Join-Path $Root "third_party\opencl\lib\x64\OpenCL.lib"
    if (Test-Path $vendored) { return $vendored }
    throw "Vendored OpenCL.lib missing at $vendored (see third_party/opencl/README.md)"
}

function Ensure-QuantusMiner {
    $qmRoot = Join-Path $Root "third_party\quantus-miner"
    $engineGpu = Join-Path $qmRoot "crates\engine-gpu\Cargo.toml"
    $engineGpuLib = Join-Path $qmRoot "crates\engine-gpu\src\lib.rs"
    $devicePatch = Join-Path $Root "src\qpow\wgpu\quantus-miner-v4.2.0-device-select.patch"
    if (-not (Test-Path $engineGpu)) {
        Write-Host "=== Fetching Quantus-Network/quantus-miner (v4.2.0) ==="
        if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
            throw "git required to fetch quantus-miner into third_party/quantus-miner"
        }
        if (Test-Path $qmRoot) { Remove-Item $qmRoot -Recurse -Force }
        $tp = Join-Path $Root "third_party"
        New-Item -ItemType Directory -Force -Path $tp | Out-Null
        Invoke-External -Command {
            git -c advice.detachedHead=false clone --depth 1 --branch v4.2.0 `
                https://github.com/Quantus-Network/quantus-miner.git $qmRoot
        } -FailureMessage "quantus-miner clone failed"
    }
    if (-not (Test-Path $engineGpu)) {
        throw "quantus-miner missing at $engineGpu"
    }
    if ((Test-Path $devicePatch) -and (Test-Path $engineGpuLib) -and
        -not (Select-String -Path $engineGpuLib -Pattern "fn list_mining_adapters" -Quiet)) {
        Write-Host "=== Applying quantus-miner device-select patch ==="
        Invoke-External -Command {
            git -C $qmRoot apply --whitespace=nowarn $devicePatch
        } -FailureMessage "quantus-miner device-select patch failed"
    }
    return $qmRoot
}

function Ensure-CargoOnPath {
    $cmd = Get-Command cargo -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source) {
        Write-Host "=== cargo: $($cmd.Source) ==="
        return $true
    }
    $dirs = @(
        $(if ($env:CARGO_HOME) { Join-Path $env:CARGO_HOME "bin" } else { $null }),
        (Join-Path $env:USERPROFILE ".cargo\bin")
    )
    if ($env:CONDA_PREFIX) {
        $dirs += @(
            (Join-Path $env:CONDA_PREFIX "Library\bin"),
            (Join-Path $env:CONDA_PREFIX "bin"),
            (Join-Path $env:CONDA_PREFIX "Scripts")
        )
    }
    foreach ($dir in $dirs) {
        if (-not $dir) { continue }
        $exe = Join-Path $dir "cargo.exe"
        if (Test-Path $exe) {
            $env:PATH = "$dir;$env:PATH"
            Write-Host "=== cargo: $exe (prepended to PATH for CMake) ==="
            return $true
        }
    }
    Write-Host "=== WARNING: cargo not found; CMake will link the proof stub ==="
    return $false
}

function Copy-OpenClKernels {
    $kernelDstDir = Join-Path $Root "kernels"
    New-Item -ItemType Directory -Force -Path $kernelDstDir | Out-Null
    $pairs = @(
        @{ Src = (Join-Path $Root "src\opencl\kernels"); Names = @(
            "case33_gemm_xor.cl",
            "cp_ocl_blake3.cl",
            "cp_ocl_merkle.cl",
            "cp_ocl_prep.cl",
            "cp_onednn_jackpot.cl"
        )},
        @{ Src = (Join-Path $Root "src\qpow\opencl\kernels"); Names = @(
            "qpow_mining.cl"
        )}
    )
    foreach ($group in $pairs) {
        foreach ($name in $group.Names) {
            $src = Join-Path $group.Src $name
            if (Test-Path $src) {
                Copy-Item $src (Join-Path $kernelDstDir $name) -Force
            }
        }
    }
}

function Ensure-OneDnnDeps {
    $onednnDir = Join-Path $Root "src\onednn"
    $prep = Join-Path $onednnDir "prepare_onednn_deps.bat"
    if (-not (Test-Path $prep)) { throw "Missing $prep" }
    $problemHpp = Join-Path $onednnDir "third_party\gemmstone\include\gemmstone\problem.hpp"
    $kernelDb = Join-Path $onednnDir "third_party\gemmstone\selector\db\kernel.db"
    $needsPrep = -not (Test-Path $kernelDb)
    if (-not $needsPrep -and (Test-Path $problemHpp)) {
        $needsPrep = -not (Select-String -Path $problemHpp -Pattern "case5TileXor" -Quiet)
    }
    if (-not $needsPrep) {
        Write-Host "=== OneDNN/gemmstone deps OK; syncing from the case5 oneDNN fork ==="
    } else {
        Write-Host "=== Fetching oneDNN/gemmstone deps for Intel GPU backend ==="
    }
    Push-Location $onednnDir
    try {
        # Full path: cmd does not always start in the PowerShell location (the script cd's to its own dir).
        cmd /c "`"$prep`""
        if ($LASTEXITCODE -ne 0) { throw "prepare_onednn_deps.bat failed" }
    } finally {
        Pop-Location
    }
    if (-not (Test-Path $kernelDb)) {
        throw "OneDNN deps missing after prepare_onednn_deps.bat ($kernelDb)"
    }
    if (-not (Select-String -Path $problemHpp -Pattern "case5TileXor" -Quiet)) {
        throw "Vendored gemmstone is not the case5 fork ($problemHpp) - run: cd src\onednn && prepare_onednn_deps.bat refresh"
    }
}

function Ensure-IntelNpuDeps {
    $prep = Join-Path $Root "src\pearl\intel_npu\prepare_intel_npu_deps.ps1"
    if (-not (Test-Path $prep)) { throw "Missing $prep" }
    Write-Host "=== Intel NPU deps: OpenVINO + patched NPU compiler (prepare_intel_npu_deps.ps1) ==="
    # Own process: the script imports the MSVC environment and runs long Ninja builds.
    & powershell -NoProfile -ExecutionPolicy Bypass -File $prep
    if ($LASTEXITCODE -ne 0) { throw "prepare_intel_npu_deps.ps1 failed" }
    $paths = Join-Path $Root "third_party\intel_npu\paths.cmake"
    if (-not (Test-Path $paths)) { throw "Intel NPU deps missing after prepare ($paths)" }
}

function Copy-IntelNpuRuntime([string]$BuiltDir) {
    # The OpenVINO runtime, the patched compiler and the TileXorAcc kernel, next to the root cppminer.exe.
    foreach ($name in @("openvino.dll", "openvino_intel_npu_plugin.dll", "openvino_intel_npu_compiler.dll",
                        "openvino_intel_npu_compiler_loader.dll", "tbb12.dll", "tbbbind_2_5.dll", "tbbmalloc.dll",
                        "plugins.xml")) {
        $src = Join-Path $BuiltDir $name
        if (Test-Path $src) { Copy-Item $src (Join-Path $Root $name) -Force }
    }
    $kernelDst = Join-Path $Root "kernels\intel_npu"
    New-Item -ItemType Directory -Force -Path $kernelDst | Out-Null
    Copy-Item (Join-Path $Root "src\pearl\intel_npu\kernels\*.elf") $kernelDst -Force
    Write-Host "=== Copied the OpenVINO runtime, patched NPU compiler and kernels\intel_npu ==="
}

function Ensure-Blake3 {
    $b3Src = Join-Path $Root "third_party\blake3"
    $b3Header = Join-Path $b3Src "blake3.h"
    $b3VersionMatches = (Test-Path $b3Header) -and
        ((Get-Content $b3Header -Raw) -match '#define BLAKE3_VERSION_STRING "1\.8\.5"')
    if (-not (Test-Path (Join-Path $b3Src "blake3.c")) -or
        -not (Test-Path (Join-Path $b3Src "blake3_neon.c")) -or
        -not $b3VersionMatches) {
        Write-Host "=== Fetching/upgrading BLAKE3 1.8.5 ==="
        New-Item -ItemType Directory -Force -Path $b3Src | Out-Null
        $base = "https://raw.githubusercontent.com/BLAKE3-team/BLAKE3/1.8.5/c"
        foreach ($f in @(
            "blake3.c", "blake3.h", "blake3_dispatch.c", "blake3_portable.c", "blake3_impl.h",
            "blake3_sse2.c", "blake3_sse41.c", "blake3_avx2.c", "blake3_avx512.c", "blake3_neon.c"
        )) {
            Invoke-WebRequest -Uri "$base/$f" -OutFile (Join-Path $b3Src $f) -UseBasicParsing
        }
    }
    New-Item -ItemType Directory -Force -Path $B3Dir | Out-Null
    Copy-Item (Join-Path $b3Src "*") $B3Dir -Force
}

function Invoke-External {
    param(
        [Parameter(Mandatory = $true)][scriptblock]$Command,
        [Parameter(Mandatory = $true)][string]$FailureMessage,
        # Write straight to the console instead of piping through PowerShell. MSBuild switches
        # the console to UTF-8 on non-English Windows; piped output would still be decoded
        # with the old code page (e.g. 936) and come out garbled.
        [switch]$Direct
    )
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $exitCode = 0
    try {
        if ($Direct) {
            & $Command
        } else {
            & $Command 2>&1 | ForEach-Object {
                if ($_ -is [System.Management.Automation.ErrorRecord]) {
                    Write-Host $_.ToString()
                } else {
                    Write-Host $_
                }
            }
        }
        if ($null -ne $LASTEXITCODE) { $exitCode = $LASTEXITCODE }
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($exitCode -ne 0) { throw $FailureMessage }
}

Save-ShellEnvironment
$buildExitCode = 0
try {
    Clear-CondaToolchainOverrides
    Initialize-MSVC
    $script:CmakeExe = Find-CMake
    if (-not $script:CmakeExe) {
        throw "cmake not found. Install VS 'CMake tools for Windows' or add cmake to PATH (same as build.sh)."
    }
    $cmakeBin = Split-Path -Parent $script:CmakeExe
    if ($env:PATH -notlike "*$cmakeBin*") {
        $env:PATH = "$cmakeBin;$env:PATH"
    }
    Write-Host "=== cmake: $($script:CmakeExe) ==="
    $null = Ensure-CargoOnPath

    New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
    Ensure-Blake3

    Write-Host "=== Backend: $($BackendList -join ',') (CPU=$EnableCpu CUDA=$EnableCuda OpenCL=$EnableOpenCl OneDNN=$EnableOneDnn WGPU=$EnableWgpu IntelNPU=$EnableIntelNpu CUBLAS=$EnableCublas) ==="

    if ($EnableOpenCl -or $EnableOneDnn) {
        $null = Ensure-OpenClHeaders
        $null = Find-OpenClLib
    }
    if ($EnableOneDnn) {
        Ensure-OneDnnDeps
    }
    if ($EnableIntelNpu) {
        Ensure-IntelNpuDeps
    }
    $cudaToolkits = @()
    if ($EnableCuda) {
        $null = Ensure-Cutlass
        if (-not $CudaArch) { $CudaArch = Get-GpuArch }
        $cudaToolkits = @(Find-CudaToolkits)
        foreach ($t in $cudaToolkits) { Write-Host "=== CUDA $($t.Version): $($t.Root) ===" }
        Write-Host "=== CUDA arch: $CudaArch ==="
        $script:NinjaExe = Find-Ninja
        if (-not $script:NinjaExe) {
            throw "ninja not found (the CUDA backend libraries build with Ninja): install VS 'C++ CMake tools for Windows' or add ninja to PATH"
        }
    }
    if ($EnableWgpu) {
        $null = Ensure-QuantusMiner
        if (-not (Ensure-CargoOnPath)) {
            throw "Wgpu backend requires cargo on PATH"
        }
    }

    $CmakeBuild = Join-Path $BuildDir "cmake"
    New-Item -ItemType Directory -Force -Path $CmakeBuild | Out-Null
    $cmakeArgs = @(
        "-S", $Root,
        "-B", $CmakeBuild,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCP_ENABLE_CPU=$(if ($EnableCpu) { 'ON' } else { 'OFF' })",
        "-DCP_ENABLE_CUDA=$(if ($EnableCuda) { 'ON' } else { 'OFF' })",
        "-DCP_ENABLE_OPENCL=$(if ($EnableOpenCl) { 'ON' } else { 'OFF' })",
        "-DCP_ENABLE_ONEDNN=$(if ($EnableOneDnn) { 'ON' } else { 'OFF' })",
        "-DCP_ENABLE_WGPU=$(if ($EnableWgpu) { 'ON' } else { 'OFF' })",
        "-DCP_ENABLE_INTEL_NPU=$(if ($EnableIntelNpu) { 'ON' } else { 'OFF' })",
        "-DCP_ENABLE_CUBLAS=$(if ($EnableCublas) { 'ON' } else { 'OFF' })"
    )
    if ($EnableCuda) {
        # The executable and its CUDA loader; the CUDA backend libraries are built below.
        $cmakeArgs += "-DCP_CUDA_BACKEND=OFF"
    }

    Write-Host "=== CMake configure ==="
    Invoke-External -Command { & $script:CmakeExe @cmakeArgs } -FailureMessage "cmake configure failed"
    Write-Host "=== CMake build ==="
    Invoke-External -Command { & $script:CmakeExe --build $CmakeBuild --config Release } -FailureMessage "cmake build failed" -Direct

    $built = @(
        (Join-Path $CmakeBuild "Release\cppminer.exe"),
        (Join-Path $CmakeBuild "cppminer.exe")
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $built) { throw "cppminer.exe not found under $CmakeBuild" }
    if ($EnableCuda) {
        foreach ($t in $cudaToolkits) { Build-CudaBackend $t }
        # Keep the previous executable and its libraries usable if any compilation fails.
        $dllNames = foreach ($t in $cudaToolkits) {
            $name = "cppminer_cuda$($t.Major).dll"
            Copy-Item (Join-Path $BuildDir "cuda$($t.Version)\$name") $Root -Force
            $name
        }
        Get-ChildItem -Path $Root -Filter "cppminer_cuda*.dll" -File |
            Where-Object { $_.Name -match '^cppminer_cuda\d{1,3}\.dll$' -and $_.Name -notin $dllNames } |
            Remove-Item -Force
    }
    $fp8Proof = Join-Path (Split-Path -Parent $built) "cp_fp8_ffi.dll"
    # The pearl_fp8 proof library ships with any backend that built it (CUDA, OpenCL, oneDNN).
    if (Test-Path -LiteralPath $fp8Proof) {
        Copy-Item -LiteralPath $fp8Proof -Destination $Root -Force
        # Its OpenCL scan kernels exist in the build output only when pearl_fp8 was built.
        $fp8Kernels = Get-ChildItem -Path (Join-Path (Split-Path -Parent $built) "kernels") `
            -Filter "cp_fp8_*.cl" -File -ErrorAction SilentlyContinue
        if ($fp8Kernels) {
            New-Item -ItemType Directory -Force -Path (Join-Path $Root "kernels") | Out-Null
            $fp8Kernels | Copy-Item -Destination (Join-Path $Root "kernels") -Force
        }
    }
    Copy-Item $built $OutExe -Force
    if ($EnableIntelNpu) {
        Copy-IntelNpuRuntime (Split-Path -Parent $built)
    }
    if ($EnableOpenCl -or $EnableOneDnn) {
        Copy-OpenClKernels
    }
    if ($EnableWgpu) {
        $wgpuDll = @(
            (Join-Path $CmakeBuild "Release\cp_quantus_wgpu_ffi.dll"),
            (Join-Path $CmakeBuild "cp_quantus_wgpu_ffi.dll"),
            (Join-Path $Root "rust\cp-quantus-wgpu-ffi\target\release\cp_quantus_wgpu_ffi.dll")
        ) | Where-Object { Test-Path $_ } | Select-Object -First 1
        if ($wgpuDll) {
            Copy-Item $wgpuDll (Join-Path $Root "cp_quantus_wgpu_ffi.dll") -Force
            Write-Host "=== Copied cp_quantus_wgpu_ffi.dll ==="
        }
        $pearlWgpuDll = @(
            (Join-Path $CmakeBuild "Release\cp_pearl_wgpu_ffi.dll"),
            (Join-Path $CmakeBuild "cp_pearl_wgpu_ffi.dll"),
            (Join-Path $Root "rust\cp-pearl-wgpu-ffi\target\release\cp_pearl_wgpu_ffi.dll")
        ) | Where-Object { Test-Path $_ } | Select-Object -First 1
        if ($pearlWgpuDll) {
            Copy-Item $pearlWgpuDll (Join-Path $Root "cp_pearl_wgpu_ffi.dll") -Force
            Write-Host "=== Copied cp_pearl_wgpu_ffi.dll ==="
        }
    }

    Write-Host "=== Done: $OutExe ==="
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $OutExe --help 2>&1 | Select-Object -First 20 | ForEach-Object { Write-Host $_ }
    } finally {
        $ErrorActionPreference = $prevEap
    }
} catch {
    Write-Host $_.Exception.Message
    $buildExitCode = 1
} finally {
    Restore-ShellEnvironment
    if ($Error.Count -gt 0) { $Error.Clear() }
}
exit $buildExitCode

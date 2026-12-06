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
#   powershell -ExecutionPolicy Bypass -File build.ps1 -Backend Cpu,IntelNpu
#     (IntelNpu: Pearl on the Intel NPU; the first build fetches, patches and builds OpenVINO and the NPU
#      compiler through src\pearl\intel_npu\prepare_intel_npu_deps.ps1, which takes hours)
#
# Requires: MSVC, CMake, and (for proofs / wgpu) cargo. OpenCL headers/CUTLASS are
# fetched as needed. The script snapshots and restores your shell environment.

param(
    [string[]]$Backend = @("Cpu"),
    [string]$CudaArch = "",
    [string]$CudaRoot = "",
    [switch]$EnableCublas,
    [switch]$EnableEsimd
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
if ($EnableEsimd -and -not $EnableOneDnn) {
    throw "-EnableEsimd requires -Backend OneDnn (or Cpu,Cuda,OpenCl,OneDnn)"
}
$script:VcvarsBat = $null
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
    $script:VcvarsBat = $vcvars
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
    Import-VcvarsEnvironment $vcvars
}

# Bring the vcvars64 toolchain variables into this process. MSBuild sets them for its own
# compile steps, but custom commands that run the oneAPI compiler get the LIB/INCLUDE that
# CMake captured at configure time from this process: from a plain shell (CI) that is empty
# and icx's link fails with LNK1104 msvcprt.lib. A Developer shell already has them, which
# is why local builds never saw it. Restore-ShellEnvironment undoes this at the end.
function Import-VcvarsEnvironment {
    param([string]$Vcvars)
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $lines = $null
    try {
        $lines = cmd /c "`"$Vcvars`" >nul 2>&1 && set" 2>&1
    } finally {
        $ErrorActionPreference = $prevEap
    }
    $wanted = @('PATH', 'INCLUDE', 'LIB', 'LIBPATH', 'VCINSTALLDIR', 'VCToolsInstallDir', 'VCToolsVersion',
                'VCToolsRedistDir', 'VSINSTALLDIR', 'VSCMD_VER', 'VSCMD_ARG_TGT_ARCH', 'VSCMD_ARG_HOST_ARCH',
                'WindowsSdkDir', 'WindowsSDKVersion', 'WindowsSdkBinPath', 'WindowsSdkVerBinPath', 'WindowsLibPath',
                'UCRTVersion', 'UniversalCRTSdkDir', 'ExtensionSdkDir', 'Platform')
    $imported = 0
    foreach ($line in $lines) {
        $text = if ($line -is [System.Management.Automation.ErrorRecord]) { $line.ToString() } else { "$line" }
        $eq = $text.IndexOf('=')
        if ($eq -le 0) { continue }
        $name = $text.Substring(0, $eq)
        if ($wanted -notcontains $name) { continue }
        Set-Item -Path "env:$name" -Value $text.Substring($eq + 1)
        $imported++
    }
    if ($imported -eq 0) { throw "vcvars64 environment could not be imported from $Vcvars" }
    if (-not $env:LIB) { throw "LIB is empty after vcvars64" }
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

function Find-CudaRoot {
    if ($CudaRoot -and (Test-Path (Join-Path $CudaRoot "bin\nvcc.exe"))) { return $CudaRoot }
    $base = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    if (Test-Path $base) {
        $latest = Get-ChildItem $base -Directory | Sort-Object Name -Descending | Select-Object -First 1
        if ($latest) { return $latest.FullName }
    }
    throw "CUDA Toolkit not found (needed when -Backend includes Cuda)."
}

# Every installed GPU's arch ("75;120" on a mixed rig): a GPU without its own arch in the build
# runs JIT-compiled PTX of another arch, with that arch's kernel tuning.
function Get-GpuArch {
    if ($CudaArch) { return $CudaArch.Trim() }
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
    if ($EnableEsimd -and $env:CP_ONEAPI_ROOT) {
        # The conda DPC++ package needs LIB for its internal SYCL link stages;
        # a compiler -L option only reaches the final host link. Restore these
        # variables with the rest of the caller's environment in finally.
        $intelBin = Join-Path $env:CP_ONEAPI_ROOT 'Library\bin'
        $intelLib = Join-Path $env:CP_ONEAPI_ROOT 'Library\lib'
        if (-not (Test-Path (Join-Path $intelBin 'icx.exe')) -or
            -not (Test-Path (Join-Path $intelLib 'libircmt.lib'))) {
            throw 'CP_ONEAPI_ROOT must point to the complete Windows oneAPI conda prefix'
        }
        $env:PATH = "$intelBin;$env:PATH"
        $env:LIB = "$intelLib;$env:LIB"
    }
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
    if ($EnableCuda) {
        $null = Ensure-Cutlass
        $CudaRoot = Find-CudaRoot
        Write-Host "=== CUDA: $CudaRoot ==="
        if (-not $CudaArch) { $CudaArch = Get-GpuArch }
        Write-Host "=== CUDA arch: $CudaArch ==="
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
        "-DCP_ENABLE_CUBLAS=$(if ($EnableCublas) { 'ON' } else { 'OFF' })",
        "-DCP_ENABLE_ESIMD=$(if ($EnableEsimd) { 'ON' } else { 'OFF' })"
    )
    if ($EnableCuda -and $CudaArch) {
        $cmakeArgs += "-DCP_CUDA_ARCH=$CudaArch"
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
    Copy-Item $built $OutExe -Force
    if ($EnableIntelNpu) {
        Copy-IntelNpuRuntime (Split-Path -Parent $built)
    }
    if ($EnableOpenCl -or $EnableOneDnn) {
        Copy-OpenClKernels
    }
    if ($EnableEsimd) {
        $esimdDll = Join-Path $CmakeBuild "kernels\cp_esimd.dll"
        if (-not (Test-Path $esimdDll)) { throw "ESIMD library missing at $esimdDll" }
        Copy-Item $esimdDll (Join-Path $Root "kernels\cp_esimd.dll") -Force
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

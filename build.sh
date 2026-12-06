#!/usr/bin/env bash
# Build cppminer on Linux/macOS/WSL.
# Default: CPU backend only (no CUDA Toolkit required).
#
# Usage:
#   ./build.sh
#   ./build.sh --backend cpu
#   ./build.sh --backend cuda --cuda-arch 61
#   ./build.sh --backend cpu,opencl
#   ./build.sh --backend cpu,wgpu
#   ./build.sh --backend cpu,hexagon   (Termux on Snapdragon; DSP library: src/pearl/hexagon/dsp)
#   ./build.sh --backend cpu,cuda,opencl --cuda-arch 75
#   ./build.sh --backend cuda --enable-cublas
#
# Dependencies downloaded:
#   BLAKE3 1.8.5          (always, for CPU hashing)
#   OpenCL-Headers          (only if OpenCL backend is enabled)
#   CUTLASS 2.11.0          (only if CUDA backend is enabled)
#   cp-proof-ffi (Rust)     (built by CMake via cargo, for proof build/verify)
#
# Install cmake + a C++ compiler first:
#   Debian/Ubuntu:  sudo apt install cmake g++ gcc
#   RHEL/Fedora:    sudo dnf install cmake gcc-c++ gcc
#   macOS:          brew install cmake libomp
# Proof FFI also needs Rust (rustup / cargo) and vendored crates under third_party/.

set -euo pipefail

# ── Defaults ──────────────────────────────────────────────────────────────────
BACKENDS=("cpu")
CUDA_ARCH=""
ENABLE_CUBLAS=0
PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${PROJECT_ROOT}/build"
B3_DIR="${BUILD_DIR}/b3"

# ── Argument parsing ──────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend)
            IFS=',' read -ra BACKENDS <<< "$2"
            BACKENDS=("${BACKENDS[@]// /}")          # strip spaces
            shift 2
            ;;
        --cuda-arch)
            CUDA_ARCH="$2"
            shift 2
            ;;
        --enable-cublas)
            ENABLE_CUBLAS=1
            shift
            ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --backend CPU[,CUDA[,OpenCl[,OneDnn[,wgpu[,hexagon]]]]]  Backends to build (default: cpu)"
            echo "  --cuda-arch ARCH               CUDA compute arch e.g. 75, 86 (default: auto)"
            echo "  --enable-cublas                Link cuBLAS (requires CUDA)"
            echo "  --help, -h                     Show this help"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2; exit 1
            ;;
    esac
done

# ── Validate backends ─────────────────────────────────────────────────────────
ENABLE_CPU=0
ENABLE_CUDA=0
ENABLE_OPENCL=0
ENABLE_ONEDNN=0
ENABLE_WGPU=0
ENABLE_HEXAGON=0
for b in "${BACKENDS[@]}"; do
    case "$b" in
        cpu)    ENABLE_CPU=1 ;;
        cuda)   ENABLE_CUDA=1 ;;
        opencl) ENABLE_OPENCL=1 ;;
        onednn) ENABLE_ONEDNN=1 ;;
        wgpu)   ENABLE_WGPU=1 ;;
        hexagon) ENABLE_HEXAGON=1 ;;
        *)
            echo "Unknown backend: $b (valid: cpu, cuda, opencl, onednn, wgpu, hexagon)" >&2
            exit 1
            ;;
    esac
done

if (( ENABLE_CUDA && ENABLE_CUBLAS == 0 )); then
    :  # fine, cuBLAS optional
fi
if (( ENABLE_CUBLAS && ENABLE_CUDA == 0 )); then
    echo "--enable-cublas requires --backend cuda" >&2; exit 1
fi
if (( ENABLE_CPU == 0 && ENABLE_CUDA == 0 && ENABLE_OPENCL == 0 && ENABLE_ONEDNN == 0 && ENABLE_WGPU == 0 && ENABLE_HEXAGON == 0 )); then
    echo "Enable at least one backend: --backend cpu,cuda,opencl,onednn,wgpu,hexagon" >&2; exit 1
fi

# ── Helpers ───────────────────────────────────────────────────────────────────
log()    { printf "=== %s ===\n" "$*"; }
fail()   { echo "ERROR: $*" >&2; exit 1; }

# ── Ensure-Blake3 ─────────────────────────────────────────────────────────────
ensure_blake3() {
    local src_dir="${PROJECT_ROOT}/third_party/blake3"
    if [[ -f "${src_dir}/blake3.c" && -f "${src_dir}/blake3_neon.c" &&
          $(sed -n 's/^#define BLAKE3_VERSION_STRING "\(.*\)"/\1/p' "${src_dir}/blake3.h") == "1.8.5" ]]; then
        log "BLAKE3 already present at ${src_dir}"
        return
    fi

    log "Fetching/upgrading BLAKE3 1.8.5"
    mkdir -p "${src_dir}"

    local base="https://raw.githubusercontent.com/BLAKE3-team/BLAKE3/1.8.5/c"
    local files=(
        blake3.c blake3.h blake3_dispatch.c blake3_portable.c blake3_impl.h
        blake3_sse2.c blake3_sse41.c blake3_avx2.c blake3_avx512.c blake3_neon.c
    )

    local url
    for f in "${files[@]}"; do
        url="${base}/${f}"
        if command -v curl &>/dev/null; then
            curl -fSL --retry 3 --retry-delay 2 -o "${src_dir}/${f}" "$url" \
                || fail "Failed to download ${url}"
        elif command -v wget &>/dev/null; then
            wget -q --retry-connrefused --tries=3 -O "${src_dir}/${f}" "$url" \
                || fail "Failed to download ${url}"
        else
            fail "Neither curl nor wget found — cannot download BLAKE3"
        fi
    done

    # Copy to build staging
    mkdir -p "${B3_DIR}"
    cp "${src_dir}"/* "${B3_DIR}/"
}

ensure_onednn_deps() {
    local onednn_dir="${PROJECT_ROOT}/src/onednn"
    local kernel_db="${onednn_dir}/third_party/gemmstone/selector/db/kernel.db"
    if [[ -n "${ONEDNN_SRC:-}" ]]; then
        ONEDNN_SRC="$(cd "$ONEDNN_SRC" && pwd)" || fail "Could not resolve ONEDNN_SRC"
        export ONEDNN_SRC
    fi
    if [[ "$OSTYPE" != msys* && "$OSTYPE" != cygwin* ]]; then
        # Idempotent: clones the case5 oneDNN fork once, then syncs the vendored copy on every build.
        (cd "${onednn_dir}" && sh prepare_onednn_deps.sh) || fail "prepare_onednn_deps.sh failed"
        [[ -f "${kernel_db}" ]] || fail "OneDNN deps missing after prepare script"
        return
    fi
    if [[ -f "${kernel_db}" ]]; then
        log "oneDNN/gemmstone deps already present"
        return
    fi
    log "Fetching oneDNN/gemmstone deps for Intel GPU backend"
    if [[ "$OSTYPE" == msys* || "$OSTYPE" == cygwin* ]]; then
        (cd "${onednn_dir}" && cmd /c prepare_onednn_deps.bat) \
            || fail "prepare_onednn_deps.bat failed"
    else
        (cd "${onednn_dir}" && sh prepare_onednn_deps.sh) \
            || fail "prepare_onednn_deps.sh failed"
    fi
    [[ -f "${kernel_db}" ]] || fail "OneDNN deps missing after prepare script"
}

# ── Ensure-OpenCL-Headers ─────────────────────────────────────────────────────
ensure_opencl_headers() {
    local hdr_dir="${PROJECT_ROOT}/third_party/opencl-headers"
    if [[ -f "${hdr_dir}/CL/cl.h" ]]; then
        log "OpenCL-Headers already present at ${hdr_dir}"
        return
    fi

    log "Fetching Khronos OpenCL-Headers"
    if ! command -v git &>/dev/null; then
        fail "git required to fetch OpenCL headers"
    fi

    rm -rf "${hdr_dir}"
    git clone --depth 1 --branch v2024.10.24 \
        https://github.com/KhronosGroup/OpenCL-Headers.git "${hdr_dir}" \
        || fail "OpenCL-Headers clone failed"

    [[ -f "${hdr_dir}/CL/cl.h" ]] || fail "OpenCL headers missing after clone"
}

# ── Ensure-CUTLASS ────────────────────────────────────────────────────────────
ensure_cutlass() {
    local cutlass_dir="${PROJECT_ROOT}/third_party/cutlass"
    if [[ -f "${cutlass_dir}/include/cutlass/cutlass.h" ]]; then
        log "CUTLASS already present at ${cutlass_dir}"
        return
    fi

    log "Fetching CUTLASS v2.11.0"
    local zip_path="${BUILD_DIR}/cutlass-v2.11.0.zip"

    mkdir -p "${BUILD_DIR}"

    if command -v curl &>/dev/null; then
        curl -fSL --retry 3 --retry-delay 2 \
            -o "${zip_path}" \
            "https://github.com/NVIDIA/cutlass/archive/refs/tags/v2.11.0.zip" \
            || fail "Failed to download CUTLASS"
    elif command -v wget &>/dev/null; then
        wget -q --retry-connrefused --tries=3 \
            -O "${zip_path}" \
            "https://github.com/NVIDIA/cutlass/archive/refs/tags/v2.11.0.zip" \
            || fail "Failed to download CUTLASS"
    else
        fail "Neither curl nor wget found — cannot download CUTLASS"
    fi

    mkdir -p "${PROJECT_ROOT}/third_party"
    unzip -qo "${zip_path}" -d "${PROJECT_ROOT}/third_party"

    local extracted="${PROJECT_ROOT}/third_party/cutlass-2.11.0"
    [[ -d "${cutlass_dir}" ]] && rm -rf "${cutlass_dir}"
    mv "${extracted}" "${cutlass_dir}"
    rm -f "${zip_path}"

    [[ -f "${cutlass_dir}/include/cutlass/cutlass.h" ]] \
        || fail "CUTLASS fetch failed: missing include/cutlass/cutlass.h"
}

# ── Auto-detect CUDA root ────────────────────────────────────────────────────
find_cuda_root() {
    # CUDA_HOME first so an explicit choice wins; ":-" keeps `set -u` quiet
    # when it is not exported (the usual case outside CUDA docker images).
    local candidates=(
        "${CUDA_HOME:-}"
        "/usr/local/cuda"
        "/usr/local/cuda-"*
    )
    local c
    for c in "${candidates[@]}"; do
        [[ -z "$c" || ! -d "$c" ]] && continue
        if [[ -x "${c}/bin/nvcc" ]]; then
            echo "$c"
            return 0
        fi
    done
    # Fallback: find latest CUDA directory
    if ls /usr/local/cuda-* &>/dev/null; then
        local latest
        latest=$(ls -d /usr/local/cuda-* 2>/dev/null | sort -r | head -n1)
        if [[ -x "${latest}/bin/nvcc" ]]; then
            echo "$latest"; return 0
        fi
    fi
    return 1
}

# ── Auto-detect CUDA arch ────────────────────────────────────────────────────
detect_cuda_arch() {
    if [[ -n "$CUDA_ARCH" ]]; then
        echo "$CUDA_ARCH"; return
    fi
    # Every installed GPU's arch ("75;120" on a mixed rig): a GPU without its own arch in the
    # build runs JIT-compiled PTX of another arch, with that arch's kernel tuning.
    if command -v nvidia-smi &>/dev/null; then
        local archs
        archs=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null |
                sed -n 's/^ *\([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1\2/p' | sort -n -u | paste -sd';' -)
        if [[ -n "$archs" ]]; then
            echo "$archs"; return
        fi
    fi
    echo "75"  # conservative default
}

# ── Ensure-Quantus-Miner ──────────────────────────────────────────────────────
ensure_quantus_miner() {
    local qm_dir="${PROJECT_ROOT}/third_party/quantus-miner"
    local engine_gpu="${qm_dir}/crates/engine-gpu/Cargo.toml"
    local engine_gpu_lib="${qm_dir}/crates/engine-gpu/src/lib.rs"
    local device_patch="${PROJECT_ROOT}/src/qpow/wgpu/quantus-miner-v4.2.0-device-select.patch"
    if [[ -f "${engine_gpu}" ]]; then
        log "quantus-miner already present at ${qm_dir}"
    else
        log "Fetching Quantus-Network/quantus-miner (v4.2.0)"
        if ! command -v git &>/dev/null; then
            fail "git required to fetch quantus-miner"
        fi

        rm -rf "${qm_dir}"
        mkdir -p "${PROJECT_ROOT}/third_party"
        git -c advice.detachedHead=false clone --depth 1 --branch v4.2.0 \
            https://github.com/Quantus-Network/quantus-miner.git "${qm_dir}" \
            || fail "quantus-miner clone failed"

        [[ -f "${engine_gpu}" ]] || fail "quantus-miner missing after clone"
    fi
    if [[ -f "${device_patch}" && -f "${engine_gpu_lib}" ]] &&
       ! grep -q "fn list_mining_adapters" "${engine_gpu_lib}"; then
        log "Applying quantus-miner device-select patch"
        git -C "${qm_dir}" apply --whitespace=nowarn "${device_patch}" \
            || fail "quantus-miner device-select patch failed"
    fi
}

# ── Find cmake ────────────────────────────────────────────────────────────────
find_cmake() {
    if command -v cmake &>/dev/null; then
        which cmake
        return 0
    fi
    return 1
}

# ── Main ──────────────────────────────────────────────────────────────────────
log "Backends: CPU=${ENABLE_CPU} CUDA=${ENABLE_CUDA} OpenCL=${ENABLE_OPENCL} OneDNN=${ENABLE_ONEDNN} WGPU=${ENABLE_WGPU} HEXAGON=${ENABLE_HEXAGON} CUBLAS=${ENABLE_CUBLAS}"

ensure_blake3

if (( ENABLE_WGPU )); then
    ensure_quantus_miner
    if ! command -v cargo &>/dev/null; then
        fail "Wgpu backend requires cargo on PATH"
    fi
fi

if (( ENABLE_CUDA )); then
    CUDA_ROOT=$(find_cuda_root) || fail "CUDA Toolkit not found (needed for --backend cuda). Set --cuda-arch or install CUDA."
    log "CUDA: ${CUDA_ROOT}"
    CUDA_ARCH=$(detect_cuda_arch)
    log "CUDA arch: ${CUDA_ARCH}"
    ensure_cutlass
fi

if (( ENABLE_OPENCL || ENABLE_ONEDNN )); then
    ensure_opencl_headers
fi

if (( ENABLE_ONEDNN )); then
    ensure_onednn_deps
fi

# ── CMake build (if cmake available) ─────────────────────────────────────────
CMAKE_EXE=""
if CMAKE_EXE=$(find_cmake); then
    log "cmake: ${CMAKE_EXE}"
else
    log "cmake not found; skipping CMake build (compile manually)"
fi

if [[ -n "$CMAKE_EXE" ]]; then
    CMAKE_BUILD_DIR="${BUILD_DIR}/cmake"
    mkdir -p "${CMAKE_BUILD_DIR}"

    cmake_args=(
        -S "${PROJECT_ROOT}"
        -B "${CMAKE_BUILD_DIR}"
        -DCMAKE_BUILD_TYPE=Release
        -DCP_ENABLE_CPU=$(( ENABLE_CPU ? 1 : 0 ))
        -DCP_ENABLE_CUDA=$(( ENABLE_CUDA ? 1 : 0 ))
        -DCP_ENABLE_OPENCL=$(( ENABLE_OPENCL ? 1 : 0 ))
        -DCP_ENABLE_ONEDNN=$(( ENABLE_ONEDNN ? 1 : 0 ))
        -DCP_ENABLE_WGPU=$(( ENABLE_WGPU ? 1 : 0 ))
        -DCP_ENABLE_HEXAGON=$(( ENABLE_HEXAGON ? 1 : 0 ))
        -DCP_ENABLE_CUBLAS=$(( ENABLE_CUBLAS ? 1 : 0 ))
    )

    if (( ENABLE_CUDA )); then
        cmake_args+=(-DCP_CUDA_ARCH="${CUDA_ARCH}")
    fi

    # On Windows CMake defaults to an MSVC generator (Visual Studio / NMake).
    # Under MSYS2 or Cygwin there is no MSVC on PATH, so configure dies with
    # "Running 'nmake' '-?' failed" and then "CMAKE_CXX_COMPILER not set".
    # Name a generator that exists here and the compilers to go with it, but
    # only when gcc/g++ really are present: a shell that has MSVC instead
    # should keep CMake's own defaults.
    if [[ "$OSTYPE" == msys* || "$OSTYPE" == cygwin* ]] &&
       command -v gcc >/dev/null 2>&1 &&
       command -v g++ >/dev/null 2>&1; then
        cp_generator="MinGW Makefiles"
        if command -v ninja >/dev/null 2>&1; then
            cp_generator="Ninja"
        fi
        cmake_args+=(
            -G "${cp_generator}"
            -DCMAKE_C_COMPILER=gcc
            -DCMAKE_CXX_COMPILER=g++
        )
        log "MSYS2/MinGW detected: generator ${cp_generator}, gcc/g++"
    fi

    log "CMake configure"
    cmake "${cmake_args[@]}" \
        || fail "CMake configure failed"

    log "CMake build"
    cmake --build "${CMAKE_BUILD_DIR}" --config Release \
        || fail "CMake build failed"

    # Locate the built binary
    exe=$(find "${CMAKE_BUILD_DIR}" -maxdepth 2 -name cppminer -o -name cppminer.exe 2>/dev/null | head -n1)
    if [[ -z "$exe" ]]; then
        fail "cppminer not found after build"
    fi
    # Keep the extension on Windows, or the copy is not runnable.
    cp_out_name="cppminer"
    if [[ "$OSTYPE" == msys* || "$OSTYPE" == cygwin* ]]; then
        cp_out_name="cppminer.exe"
    fi
    cp -f "$exe" "${PROJECT_ROOT}/${cp_out_name}"
    if (( ENABLE_WGPU )); then
        exe_dir=$(dirname "$exe")
        for runtime in \
            cp_quantus_wgpu_ffi.dll cp_pearl_wgpu_ffi.dll \
            libcp_quantus_wgpu_ffi.so libcp_pearl_wgpu_ffi.so \
            libcp_quantus_wgpu_ffi.dylib libcp_pearl_wgpu_ffi.dylib; do
            if [[ -f "${exe_dir}/${runtime}" ]]; then
                cp -f "${exe_dir}/${runtime}" "${PROJECT_ROOT}/${runtime}"
                log "Copied ${runtime} next to ${cp_out_name}"
            fi
        done
    fi
    # OpenCL kernels are compiled at run time from <exe dir>/kernels.
    if (( ENABLE_OPENCL || ENABLE_ONEDNN )); then
        mkdir -p "${PROJECT_ROOT}/kernels"
        for k in \
            src/opencl/kernels/case33_gemm_xor.cl \
            src/opencl/kernels/cp_ocl_blake3.cl \
            src/opencl/kernels/cp_ocl_merkle.cl \
            src/opencl/kernels/cp_ocl_prep.cl \
            src/opencl/kernels/cp_onednn_jackpot.cl \
            src/qpow/opencl/kernels/qpow_mining.cl; do
            if [[ -f "${PROJECT_ROOT}/${k}" ]]; then
                cp -f "${PROJECT_ROOT}/${k}" "${PROJECT_ROOT}/kernels/"
            fi
        done
        log "Copied OpenCL kernels to ${PROJECT_ROOT}/kernels"
    fi
    log "Done: ${PROJECT_ROOT}/${cp_out_name}"
else
    log "Skipping CMake build (cmake not available)"
fi

# ── Help summary ──────────────────────────────────────────────────────────────
log "Dependencies installed:"
log "  BLAKE3:      ${B3_DIR}"
(( ENABLE_OPENCL )) && log "  OpenCL-Headers: ${PROJECT_ROOT}/third_party/opencl-headers"
(( ENABLE_CUDA )) && log "  CUTLASS:     ${PROJECT_ROOT}/third_party/cutlass"
log "  cp-proof-ffi: built by CMake (cargo) when available"

if [[ -f "${PROJECT_ROOT}/cppminer" ]]; then
    "${PROJECT_ROOT}/cppminer" --help 2>&1 | head -n 15 || true
fi

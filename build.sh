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
#   ./build.sh --backend cpu,cuda --cuda-root /usr/local/cuda-12.9,/usr/local/cuda-13.3 \
#       --cuda-arch "61-real;70-real;75-real;80-real;86-real;89-real;120-real;120-virtual"
#     (release: one CUDA backend library per toolkit, libcppminer_cuda12.so and
#      libcppminer_cuda13.so, next to cppminer, which loads the newest one the driver and the
#      GPUs can run; CUDA 13 leaves out sm_61/sm_70)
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
CUDA_ROOTS=()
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
        --cuda-root)
            IFS=',' read -ra CUDA_ROOTS <<< "$2"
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
            echo "  --cuda-root DIR[,DIR]          CUDA toolkit(s), one CUDA backend library each"
            echo "                                 (default: CUDA_HOME, /usr/local/cuda, or latest compatible installation)"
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
cuda_version() {
    "$1/bin/nvcc" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\),.*/\1/p'
}

find_cuda_root() {
    # Prefer CUDA_HOME and the system default when compatible. An explicit --cuda-root
    # is handled separately and always wins.
    local root version latest="" latest_key=0 key
    for root in "${CUDA_HOME:-}" /usr/local/cuda /usr/local/cuda-*; do
        [[ -n "$root" && -x "$root/bin/nvcc" ]] || continue
        version=$(cuda_version "$root") || continue
        [[ -n "$version" ]] || continue
        if (( needs_legacy && ${version%%.*} >= 13 )); then continue; fi
        if [[ "$root" == "${CUDA_HOME:-}" || "$root" == /usr/local/cuda ]]; then
            echo "$root"; return 0
        fi
        key=$(( ${version%%.*} * 1000 + ${version#*.} ))
        if (( key > latest_key )); then latest=$root; latest_key=$key; fi
    done
    [[ -n "$latest" ]] || return 1
    echo "$latest"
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
    CUDA_ARCH=$(detect_cuda_arch)
    log "CUDA arch: ${CUDA_ARCH}"
    if (( ${#CUDA_ROOTS[@]} == 0 )); then
        needs_legacy=0
        targets=$CUDA_ARCH
        if [[ "$targets" == native ]]; then targets=$(CUDA_ARCH= detect_cuda_arch); fi
        IFS=';' read -ra requested_archs <<< "${targets// /}"
        for arch in "${requested_archs[@]}"; do
            if [[ "$arch" =~ ^([0-9]+)(-real|-virtual)?$ ]] && (( BASH_REMATCH[1] < 75 )); then
                needs_legacy=1
            fi
        done
        if ! CUDA_ROOT=$(find_cuda_root); then
            if (( needs_legacy )); then fail "CUDA architectures ${CUDA_ARCH} include a target below 75. Install CUDA Toolkit 12.9 or specify its folder with --cuda-root."; fi
            fail "CUDA Toolkit not found. Set --cuda-root or install CUDA."
        fi
        CUDA_ROOTS=("${CUDA_ROOT}")
    fi
    cuda_versions=()
    cuda_majors=()
    for cuda_root in "${CUDA_ROOTS[@]}"; do
        [[ -x "${cuda_root}/bin/nvcc" ]] || fail "No CUDA Toolkit at ${cuda_root} (no bin/nvcc)"
        version=$(cuda_version "$cuda_root")
        [[ -n "$version" ]] || fail "Cannot read CUDA toolkit version from ${cuda_root}/bin/nvcc"
        major=${version%%.*}
        for previous in "${cuda_majors[@]}"; do
            [[ "$previous" != "$major" ]] || fail "Two CUDA ${major}.x toolkits in --cuda-root: specify one per major version"
        done
        cuda_versions+=("$version")
        cuda_majors+=("$major")
        log "CUDA ${version}: ${cuda_root}"
    done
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
        # Keep the host's compiler cache independent of which CUDA toolkits were requested.
        cmake_args+=(-DCP_CUDA_BACKEND=OFF)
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
    if (( ENABLE_CUDA )); then
        cuda_libs=()
        for i in "${!CUDA_ROOTS[@]}"; do
            cuda_root=${CUDA_ROOTS[i]}
            cuda_dir="${BUILD_DIR}/cuda${cuda_versions[i]}"
            major=${cuda_majors[i]}
            log "CUDA backend library with ${cuda_root}: ${cuda_dir}"
            cmake -S "${PROJECT_ROOT}" -B "${cuda_dir}" -DCMAKE_BUILD_TYPE=Release \
                -DCP_CUDA_BACKEND_ONLY=ON \
                -DCMAKE_CUDA_COMPILER="${cuda_root}/bin/nvcc" -DCUDAToolkit_ROOT="${cuda_root}" \
                -DCP_CUDA_ARCH="${CUDA_ARCH}" -DCP_ENABLE_CUBLAS=$(( ENABLE_CUBLAS ? 1 : 0 )) \
                || fail "CMake configure failed (${cuda_root})"
            cmake --build "${cuda_dir}" --config Release || fail "CMake build failed (${cuda_root})"
            lib_name="libcppminer_cuda${major}.so"
            if [[ "$cp_out_name" == *.exe ]]; then lib_name="cppminer_cuda${major}.dll"; fi
            lib="${cuda_dir}/${lib_name}"
            if [[ -f "${cuda_dir}/Release/${lib_name}" ]]; then lib="${cuda_dir}/Release/${lib_name}"; fi
            [[ -f "$lib" ]] || fail "CUDA backend ${lib_name} missing from ${cuda_dir}"
            cuda_libs+=("$lib")
        done
        # Publish only the requested versions once every build has succeeded.
        cp -f "${cuda_libs[@]}" "${PROJECT_ROOT}/"
        for lib in "${PROJECT_ROOT}"/libcppminer_cuda*.so "${PROJECT_ROOT}"/cppminer_cuda*.dll; do
            [[ -f "$lib" ]] || continue
            name=${lib##*/}
            if [[ "$cp_out_name" == *.exe ]]; then
                [[ "$name" =~ ^cppminer_cuda([0-9]{1,3})\.dll$ ]] || continue
            else
                [[ "$name" =~ ^libcppminer_cuda([0-9]{1,3})\.so$ ]] || continue
            fi
            [[ " ${cuda_majors[*]} " == *" ${BASH_REMATCH[1]} "* ]] || rm -f "$lib"
        done
    fi
    cp -f "$exe" "${PROJECT_ROOT}/${cp_out_name}"
    # The pearl_fp8 proof library ships with any backend that built it (CUDA, OpenCL, oneDNN).
    fp8_runtime=libcp_fp8_ffi.so
    if [[ "$cp_out_name" == *.exe ]]; then fp8_runtime=cp_fp8_ffi.dll; fi
    if [[ -f "$(dirname "$exe")/${fp8_runtime}" ]]; then
        cp -f "$(dirname "$exe")/${fp8_runtime}" "${PROJECT_ROOT}/${fp8_runtime}"
        # Its OpenCL scan kernels exist in the build output only when pearl_fp8 was built.
        for k in "$(dirname "$exe")"/kernels/cp_fp8_*.cl; do
            [[ -f "$k" ]] || continue
            mkdir -p "${PROJECT_ROOT}/kernels"
            cp -f "$k" "${PROJECT_ROOT}/kernels/"
        done
    fi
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

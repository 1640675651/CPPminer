# Building CPPminer

How to build the miner from source. Release zips need none of this; see the [README](../README.md) to start mining.

## Build Requirements

- MSVC + **CMake** (Windows) or GCC/Clang + CMake (Linux/macOS)
- **Rust toolchain** (`cargo` / `rustup`, or `conda install -c conda-forge rust`) for in-process proof build and `--verify`
- **CPU build:** portable scalar baseline with runtime ISA dispatch: x86 AVX512-VNNI/AVX-VNNI-INT8/AVX-VNNI/AVX512-BW/AVX2/SSSE3/scalar and AArch64 I8MM/DotProd/NEON/scalar (`--simd`)
- **CUDA build:** NVIDIA GPU + CUDA Toolkit 12.x and/or 13.x (+ CUTLASS, fetched by `build.ps1`). The CUDA code is a library of its own per toolkit, `cppminer_cuda12.dll` / `cppminer_cuda13.dll` (`libcppminer_cudaN.so` on Linux) next to the executable, which loads one at run time ([CUDA runtime](cuda.md#cuda-runtime)). `build.ps1` builds them with **Ninja** (part of VS's "C++ CMake tools for Windows", or on `PATH`); CUDA 12 also needs the MSVC v143 (VS 2022) toolset, since its nvcc rejects VS 2026's compiler.
- **OpenCL build:** OpenCL 1.2 runtime ICD from the GPU driver. Windows builds link vendored `third_party/opencl/lib/x64/OpenCL.lib` + Khronos headers (no CUDA/oneAPI/AMD SDK). Optional `cl_khr_integer_dot_product`, `__builtin_amdgcn_sdot4`.
- **OneDNN build:** Intel XeLP/XeHPG GPU + OpenCL + vendored oneDNN gemmstone/ngen (see `src/onednn/README.md`).
- **Hexagon build:** Android/Linux on a Snapdragon with a cDSP (tested: Snapdragon 480, Hexagon v66). The miner needs no SDK; the DSP library `libpearlx_skel.so` is built with the Hexagon SDK (see [`src/pearl/hexagon/README.md`](../src/pearl/hexagon/README.md)).
- **Intel NPU build:** Windows on a Core Ultra (NPU3720 class) with the stock NPU driver; OpenVINO and the patched `npu_compiler` built from source at pinned commits by `src/pearl/intel_npu/prepare_intel_npu_deps.ps1` (Git, Ninja, Python 3; hours on the first run). See [`src/pearl/intel_npu/README.md`](../src/pearl/intel_npu/README.md).
- **Proxy backend:** built into every build with no extra dependencies (the host builds proofs with the Rust library above). `--proxy-worker` needs the CPU backend. The SG2002 board worker is a separate program: [SG2002 worker](#sg2002-worker).
- **wgpu build:** Rust toolchain. Enable with `-DCP_ENABLE_WGPU=ON` / `-Backend Wgpu`. Builds two FFI crates: `rust/cp-pearl-wgpu-ffi` (Pearl) and `rust/cp-quantus-wgpu-ffi` (Quantus; build scripts fetch [`Quantus-Network/quantus-miner`](https://github.com/Quantus-Network/quantus-miner) into `third_party/quantus-miner` for `engine-gpu`).

## Build options (CMake)

```bash
cmake -S . -B build \
  -DCP_ENABLE_CPU=ON \
  -DCP_ENABLE_CUDA=OFF \
  -DCP_ENABLE_OPENCL=OFF \
  -DCP_ENABLE_ONEDNN=OFF
cmake --build build --config Release
```

| Option | Default | Meaning |
|--------|---------|---------|
| `CP_ENABLE_CPU` | ON | CPU worker |
| `CP_ENABLE_CUDA` | OFF | CUDA/CUTLASS worker |
| `CP_ENABLE_OPENCL` | OFF | OpenCL worker |
| `CP_ENABLE_ONEDNN` | OFF | Intel GPU oneDNN/gemmstone worker |
| `CP_ENABLE_WGPU` | OFF | wgpu workers: Pearl (`cp-pearl-wgpu-ffi`) and Quantus GpuEngine (`cp-quantus-wgpu-ffi`; fetches `third_party/quantus-miner`) |
| `CP_ENABLE_HEXAGON` | OFF | Pearl Snapdragon cDSP (HVX) worker; Android/Linux only |
| `CP_ENABLE_INTEL_NPU` | OFF | Pearl Intel NPU worker (OpenVINO + patched NPU compiler; `CP_INTEL_NPU_OPENVINO_DIR`, `CP_INTEL_NPU_OPENVINO_BIN_DIR`) |
| `CP_ENABLE_CUBLAS` | OFF | Link cuBLAS for `--cublas-period` debug path (needs CUDA) |
| `CP_CUDA_ARCH` | native | e.g. `61` for Pascal; a CUDA 13 build leaves out archs below 75 |
| `CP_CUDA_BACKEND` | ON | With `CP_ENABLE_CUDA`: build the CUDA backend library `cppminer_cudaN` (N = CUDA major version) with this build's CUDA compiler. OFF: the executable and its loader only, no CUDA compiler needed |
| `CP_CUDA_BACKEND_ONLY` | OFF | Build only `cppminer_cudaN`, e.g. with a second CUDA toolkit; copy it next to the executable |
| `CP_ENABLE_PEARL_FP8` | ON if Cargo, Python 3.10+ and Git are found | Pearl V4 FP8 worker and its Rust verifier library (see [pearl_fp8.md](pearl_fp8.md)) |

Enable multiple backends in one binary and select at runtime with `--backend`. The algorithm and backend combinations are:

| | cpu | cuda | opencl | onednn | wgpu | hexagon | intel_npu | proxy |
|-|-----|------|--------|--------|------|---------|-----------|-------|
| pearl | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| quantus | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ |
| pearl_fp8 | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |

## Build (Windows)

Requires MSVC Build Tools and CMake (same CMake pipeline as `build.sh` on *nix). CPU-only default:

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1
# equivalent: -Backend Cpu
```

CUDA, OpenCL, or combinations (comma-separated list):

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1 -Backend Cpu,OpenCl,OneDnn
powershell -ExecutionPolicy Bypass -File build.ps1 -Backend Cpu,Wgpu
powershell -ExecutionPolicy Bypass -File build.ps1 -Backend Cpu,Cuda,OpenCl
# Intel NPU: the first build fetches, patches and builds OpenVINO and the NPU compiler (hours)
powershell -ExecutionPolicy Bypass -File build.ps1 -Backend Cpu,IntelNpu
# Optional debug: link cuBLAS (large DLLs; not needed for production CUTLASS path)
powershell -ExecutionPolicy Bypass -File build.ps1 -Backend Cuda -EnableCublas -CudaRoot 12.9 -CudaArch 61
```

Produces `cppminer.exe` in the repo root (plus `cppminer_cudaN.dll` with Cuda, `cp_pearl_wgpu_ffi.dll` and `cp_quantus_wgpu_ffi.dll` when wgpu is enabled, and the OpenVINO runtime, the patched NPU compiler and `kernels/intel_npu` with IntelNpu).

To build both CUDA backend libraries (GTX 10 through RTX 50 on CUDA 12 and 13 drivers), see [CUDA runtime](cuda.md#cuda-runtime).

### CUDA build customizations for MSBuild

`build.ps1` builds the CUDA backend with Ninja and invokes the selected toolkit's `nvcc.exe` directly. If you build a Visual Studio project with standalone Visual Studio 2022 Build Tools, the CUDA installer may leave the MSBuild customizations missing.

If MSBuild reports missing CUDA `.props` or `.targets` files, copy all files from the toolkit's `extras\visual_studio_integration\MSBuildExtensions` directory into `MSBuild\Microsoft\VC\v170\BuildCustomizations` under the Build Tools installation. This example uses CUDA 12.6 and Build Tools installed under `Program Files (x86)`.

```text
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\extras\visual_studio_integration\MSBuildExtensions\
C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\MSBuild\Microsoft\VC\v170\BuildCustomizations\
```

Substitute your installed CUDA Toolkit version and the actual Build Tools installation directory. Use the customization files that match the selected CUDA Toolkit. See the [NVIDIA Windows CUDA installation guide](https://docs.nvidia.com/cuda/archive/12.6.2/cuda-installation-guide-microsoft-windows/index.html#compiling-cuda-programs).

## Build (*nix)
```bash
./build.sh --backend cpu,opencl,onednn,cuda
./build.sh --backend cpu,wgpu
```
This script pulls third-party dependencies and runs CMake.

### Hexagon

`./build.sh --backend cpu,hexagon` builds only the miner (its Hexagon worker and FastRPC client), and `build.ps1` has no Hexagon option. Neither script builds the DSP libraries the miner loads on the cDSP, `libpearlx_skel.so` and `libworker_pool.so`: they need the Hexagon SDK on an x86 machine. See [Build in the Hexagon README](../src/pearl/hexagon/README.md#build) for those, and for cross-compiling the miner for Android.

## SG2002 worker

The Sophgo SG2002 (LicheeRV Nano) worker in `workers/sg2002` is a standalone C program for the board; `build.ps1` and `build.sh` do not build it. Cross-compile it on a PC with a RISC-V Linux musl C compiler, the Milk-V SG200x TPU SDK, the BLAKE3 C sources and yyjson (the tested revisions are linked in [workers/sg2002/README.md](../workers/sg2002/README.md#build)):

```sh
cd workers/sg2002
make CC=riscv64-unknown-linux-musl-gcc SDK=/path/to/tpu-sdk-sg200x \
  BLAKE3_C=/path/to/BLAKE3/c YYJSON_SRC=/path/to/yyjson/src \
  LDFLAGS='-Wl,--dynamic-linker=/lib/ld-musl-riscv64v0p7_xthead.so.1'
```

This produces `sg2002-worker`. The board's firmware supplies the TPU runtime (`/usr/bin/lib`), so the worker is a single file: copy it to the board and run it as shown in the [README](../README.md#remote-workers-proxy). The tested board binary was built with Zig and the board CPU's XThead extensions, which speed up packing and BLAKE3; the worker README has the flags and the board-side tests.

## Vendored proof stack (`third_party/`)

| Crate | Path | Purpose |
|-------|------|---------|
| pearl-blake3 | `third_party/pearl-blake3` | Merkle proof build |
| zk-pow | `third_party/zk-pow` | Jackpot verify (`--verify`) |
| plonky2 | `third_party/plonky2` | zk-pow compile dependency |

`build.ps1` / `build.sh` both drive CMake, which runs `cargo build --release` in `rust/cp-proof-ffi/` when `cargo` is available and links the static library into the miner (`cp_proof_ffi.lib` on Windows, `libcp_proof_ffi.a` on Linux/macOS). Proofs are built and verified in-process.

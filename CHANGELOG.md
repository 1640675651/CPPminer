# Changelog

## Unreleased

### New features
- Pearl V4 FP8 mining now uses exact integer tensor-core emulation on RTX 20/30 with K=1024. Native RTX 50 keeps K=4096.
- CUDA Pearl INT8 defaults to on-chip noise when supported. Use `--cuda-mma packed` for the previous materialized scan.
- `--m` and `--n` now take raw Pearl matrix dimensions. Multiply old explicit values by 1024 when migrating scripts. Omitted dimensions use the backend preference or common default.
- Pearl uses INT8 tensor cores on GeForce RTX 20 through RTX 50 and retains the DP4A kernel on GTX 10. The CUDA 12 and 13 backends can ship together. GTX 10 uses the CUDA 12 backend.
- Pearl V4 FP8 on Intel Arc (`--algo pearl_fp8 --backend opencl`): exact XMX GEMM with certificates, K=1024. Attempts too large for one cell buffer run in row bands instead of a slower kernel.
- Pearl V4 FP8 on Intel GPUs without XMX (UHD / Iris Xe): the same exact GEMM with dp4a (UHD 770: 0.15 TMAC/s, 61x the scalar kernel).
- Pearl V4 FP8 on the CPU (`--backend cpu`): exact AVX-VNNI FP8 emulation.
- `proxy` backend for remote Pearl INT8 workers (`--backend proxy`, `--proxy-listen`): CPPminer keeps the pool and proves every hit, workers scan tile ranges over a small TCP protocol (docs/proxy-protocol.md). `--proxy-worker HOST[:PORT]` turns CPPminer into such a worker with the CPU engine; `workers/sg2002` is a worker for the Sophgo SG2002 NPU.
- Quantus on AMD RDNA1/2 (`--backend opencl`): inline-assembly field arithmetic, probed at start-up as `mul=4`. RX 6700 XT at 1.88 GHz: 129.1 MH/s, up from 81.2.
- Pearl on Adreno GPUs without int8 dot product (`--backend opencl`): packed mad24 loop, two MACs per instruction, exact with constant-64 operands. Adreno 619: 51 GMAC/s, up from 9 (16 with the best manual flags).
- Pearl V4 FP8 logs the hashrate like INT8: in-attempt progress every 2 s for long attempts, attempt timing and the cumulative job rate (at most every 5 s).

## v1.1
### Fix & Enhancements
- Improved OneDNN and OpenCL efficiency
- CPU: interleave XOR with dot product instructions
- CPU: use 16x4 register tile to reduce B broadcast overhead and eliminate register spilling
- CPU: use 16x16 hash tiles to reduce blake overhead

### Pearl OneDNN
- Use constant, unsigned matrix, remove 512MiB A buffer and reduce power
- Cleaner code structure, use a fork of onednn instead of keeping patches
- Tiled A packing for higher GEMM throughput
- Lower XOR overhead on Xe2
- Taller boustrophedon walk slices on Arc GPUs to reduce power (Xe2 switches from the Hilbert walk)
- Unified 65536^2 GEMM launches on Arc GPUs (Xe2 used 32768^2)
- Keep two GEMM launches in flight
- Queue the first panel after the matrix preparation instead of waiting for it

## v1.0
### New features
- OneDNN backend now supports Xe-HPG and Xe2 GPU with XMX cores with optimized performance
- Experimental Hexagon backend
- Experimental Intel NPU backend
- (5 features below thanks to @danifest751)
- AVX512-VNNI and AVX512 CPU kernel (`--simd avx512vnni`, `--simd avx512` auto-selected)
- ARM i8mm kernel
- Quantus CUDA backend
- Kryptex Pearl stratum gzip protocol v2
- HTTP API for HiveOS


### Fix & Enhancements
- Light random A matrix generation on GPU and CPU, only fill one random row and hash incrementally
- OpenCL: `int` accumulates straight into the int32 tile instead of a separate panel, lower register pressure and overhead
- Fix Pearl wgpu hang on AMD Metal
- Reduce repetitive log output
- Refactored lengthy main.cpp
- (7 improvements below thanks to @danifest751)
- NEON DotProd and basic NEON kernel rewrite, reducing instruction count
- OpenCL: mad24 mode for AMD GCN GPU: `--ocl-cpm-type auto|float|int|mad24` (auto keeps it on AMD GCN gfx6-8)
- OpenCL: 2 launches in flight, reducing GPU idle time
- OpenCL: Faster noisy matrix preparation
- Improve pool connection robustness
- Quantus OpenCL kernel rewrite, improved performance
- Reject illegal CLI options


### Pearl OneDNN
- Rewrite gemmstone strategy selection logic to pick the best kernel
- Reduce XOR overhead by overlapping XOR with dpas
- Reduce XOR overhead with bfn 3-way XOR instruction on Xe-HPG, Xe-LPG, and Xe2
- In-register/SLM 16 XOR slot folding, reducing global memory writeout
- SIMD fused jackpot kernel on ARC GPU, beating a separate jackpot kernel, which is memory bound
- Prepack A and B to reduce data reordering in GEMM
- Layout parameter is deprecated, use optimal packed layout
- --ocl-throttle low to reduce CPU busy wait with cl_khr_throttle_hints (may cause intel GPU stall sometimes due to buggy intel driver, off by default)

### Pearl Hexagon
- Int8 acceleration with HVX instructions
- DSP self-guided loop, negligible kernel launch overhead
- Ahead of time B noise+prepack, per row-batch A noise+prepack, all on DSP

### Pearl Intel NPU
- Patched NPU compiler to expose int32 accumulator
- Custom XOR kernel on the SHAVE vector cores, thanks to the npunlock project
- Almost fully overlapped DPU (matrix engine) and SHAVE work

## v0.5
### New features
- Experimental OneDNN (gemmstone+nGEN) backend for intel GPU
- Wgpu backend
- Configurable matrix size: `--m` / `--n` in units of 1024 (default m=n=128)
- Introduce quantus algorithm

### Fixes & Enhancements
- Reduce host memory usage (All backends)
- Fix OpenCL dot product extension on intel GPU
- Shrink OpenCL macro size to 64x64 in 4x8 tile mode, prevent too many work items per work group
- (6 fixes below thanks to @danifest751)
- MinGW and MSYS2 support
- Fix CUDA compilation on Linux
- Fix OpenCL compilation on Adreno GPU
- Pearl CPU: scan macro blocks scheduled one at a time, better B cache reuse and better core utilization on hetrogeneous CPU
- Added `--threads N` option and unpin main thread from CPU 0
- Fix difficulty calculation for mock test

### Pearl wgpu
- vec4<u32> A/B panel loads in the GEMM shader
- Disable naga loop bounding on the GEMM shader (~36x faster, GTX 1070 86 GMAC/s -> ~4.0 TMAC/s)
- Rewrite prepack_a (one 256-WI group per 8 rows, noise hashed once, packed u32 stores); per-attempt prep 1.3s -> ~0.13s on GTX 1070
- GEMM accumulator tile as named vec4<i32> locals instead of array<i32, 64>; fixes Intel iGPU (UHD 770 35 -> ~540 GMAC/s)
- Single-buffered LDS GEMM (one 32 KiB k-block panel per barrier pair), `--wgpu-lds on|off`, default on for discrete GPUs (GTX 1070 ~4.0 -> ~5.0 TMAC/s)
- `--wgpu-tile 4x4|4x8|8x8|8x16[/64x64|/128x128]` and `--wgpu-macro`, same tiles/hash tiles as OpenCL; shader tile code generated at engine init (default stays 8x8/128)
- Bind a_pre / b_pre / a_sig in windows under `max_storage_buffer_binding_size` (512 MiB buffers vs 256 MiB on Mali); scan batches split only where a macro column exceeds the limit

### Host memory reduction
- GPU backend: per-hit D2H 512 MiB -> ~0.3-0.8 MiB, no 2x512 MiB host A/B buffers. See proof.md (CUDA, OpenCL, OneDNN, Wgpu)
- Wgpu: readback staging buffer 512 MiB -> 256 KiB (host-visible; was sized to the whole A matrix)
- CPU, OpenCL `--cpu-gen` and oneDNN host fallback: drop the 512 MiB all-zero host B^T buffer; proofs use zero-matrix Merkle sub-roots cached per job
- CPU `--prepack fused` is now the default (~1.5 GiB steady vs ~2.5 GiB for separate)
- Host-matrix proofs hash A/B^T in place: transient per-share peak ~1.5 GiB -> < 1 MiB (no flatten/pad/MerkleTree copies of the 512 MiB matrix)

### Quantus
- Quantus wgpu backend via quantus-miner GpuEngine FFI
- Quantus OpenCL Poseidon2 worker under src/qpow/opencl
- Optimized CPU backend with scalar + AVX2 hybrid ISA

## v0.4
- ARM CPU + NEON support.
- AVX-VNNI support.
- Termux OpenCL support.
- Dynamic openmp schedule for CPUs with big and small cores.
- Lightweight random matrix generation on CPU, only sparsely fill matrix elements (one random write per column).
- Zero-B on cuda worker (reduce VRAM usage, 2GiB -> 1.5 GiB).

## v0.3
- Switch to cert V3 to align with the salted seed hardfork. Old cert V2 shares are no longer accepted by the network.
- Separate OpenCL kernel compilation process with error handling. Improve compatibility for driver/compiler that crashes on specific compilation failure.
- Skip matrix prep kernel if --cpu-gen is on. This fixes unsupported intrinsics on some drivers like beignet.
- Add OpenCL **4×8** hash tile (`--ocl-tile 4x8`) to further reduce register pressure on small GPUs; make **4×8** the default OpenCL tile (AMD still auto-selects **8×16**).
- OpenCL issue mode `--ocl-issue auto|broadcast|packed` (default **auto** = DP4A detection then broadcast fallback).
- OpenCL int8 promotion selection `--ocl-cpm-type float|int`: broadcast B scalar in float (default) or int32. 

OpenCL mode note:
Broadcast+float issue may improve performance since some GPUs are weak in int but strong in float. For example, on UHD 630, broadcast+float yields 115GH/s, packed+int yields 100GH/s, and broadcast+int yields 90GH/s.

## v0.2.1
- Refactor CUTLASS GEMM main loop to reduce XOR overhead. This buys back the lost performance in the last version due to more frequent XOR boundary. 8.0TH -> 9.1TH on a GTX 1070.

## v0.2
- Use rank=128 to avoid pearl rank penalty. This adds a bit more overhead compared to rank=256, may hurt hashrate slightly.
- SSE fallback for non-AVX CPU.
- Add CPU thread affinity and prioritizing physical cores than SMT threads.
- Use 8x8 tile as default for the opencl worker, lowering register pressure for integrated GPUs. Use 8x16 tile if detects AMD GPU.

## v0.1

First public release of **CPPminer** — a cross-platform Pearl (LuckyPool plain_proof) miner in C++.

### Package contents

| Binary | Backends | Notes |
|--------|----------|--------|
| `cppminer_all.exe` | CUDA + OpenCL + CPU | Pick at runtime with `--backend` |
| `cppminer_opencl.exe` | OpenCL + CPU | AMD / OpenCL GPUs |
| `cppminer_cpu.exe` | CPU only | AVX2 x86_64 |

Also ship next to the CUDA-capable binary:

- `cudart64_12.dll` (CUDA runtime)

CUDA Toolkit is **not** required to run.

### Hardware support

- **Legacy NVIDIA** — Pascal cards via the CUDA CUTLASS fused kernel (e.g. GTX 10-series).
- **AMD GPUs** — OpenCL worker.
- **CPU** — AVX2 OpenMP worker.

### Basic usage

```powershell
# CPU
.\cppminer_cpu.exe --backend cpu --pool stratum+tcp://HOST:PORT --wallet prl1... --worker rig01

# NVIDIA (CUDA) — use cppminer_all.exe
.\cppminer_all.exe --backend cuda --pool stratum+tcp://pearl-cpu-eu1.luckypool.io:3370 --wallet prl1... --worker rig01

# AMD / OpenCL
.\cppminer_opencl.exe --backend opencl --pool stratum+tcp://pearl-eu1.luckypool.io:3360 --wallet prl1... --worker rig01
```

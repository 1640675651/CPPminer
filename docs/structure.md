# Architecture

Source layout, backends and modules, and the developer-fee schedule.

## Backends

| Backend | Directory | Status |
|---------|-----------|--------|
| CPU | `src/cpu/` | Pearl: SIMD GEMM+XOR |
| CUDA | `src/cuda/` | Pearl fused GEMM+XOR+jackpot using GTX 10 integer dot products or RTX 20–50 INT8 tensor cores; Pearl FP8 native and emulated |
| Pearl FP8 | `src/pearl_fp8/`, `src/opencl/cp_fp8_ocl.cpp`, `rust/cp-fp8-ffi` | Dense V4 E4M3 GEMM, tile lottery, `PlainProofV4` ([pearl_fp8.md](pearl_fp8.md)) |
| OpenCL | `src/opencl/` | Pearl: fused GEMM+XOR+jackpot (AMD / generic OpenCL); device detection and per-GPU defaults in `ocl_device_profile.cpp` |
| OneDNN | `src/onednn/` | Pearl: Intel GPU gemmstone IGEMM + tile XOR + GPU jackpot |
| wgpu | `src/pearl/wgpu/` + `rust/cp-pearl-wgpu-ffi` | Pearl: WGSL fused GEMM+XOR+jackpot (Vulkan / DX12 / Metal), optional LDS staging |
| Hexagon | `src/pearl/hexagon/` (+ DSP library in `dsp/`) | Pearl: Snapdragon cDSP HVX fused GEMM+XOR+jackpot ([README](../src/pearl/hexagon/README.md)) |
| Intel NPU | `src/pearl/intel_npu/` | Pearl: Core Ultra NPU via OpenVINO + patched NPU compiler, int8 GEMM on the DPU + tile XOR on the SHAVE cores ([README](../src/pearl/intel_npu/README.md)) |
| Quantus CPU | `src/qpow/cpu/` | Poseidon2 midstate search (scalar + AVX2 4-wide) |
| Quantus CUDA | `src/qpow/cuda/` | Poseidon2 kernel on the nonce line, self-tested per device |
| Quantus wgpu | `src/qpow/wgpu/` + `rust/cp-quantus-wgpu-ffi` | GpuEngine FFI |
| Quantus OpenCL | `src/qpow/opencl/` | Poseidon2 kernel on the nonce line (`qpow/nonce_line.hpp`); product/reduction variants probed and self-tested per device ([docs](quantus_opencl.md)) |

## Layout

```
include/          Public headers (pool, mine, worker, fee, …)
src/common/       Pool, job loop, fee scheduler, shared worker dispatch
src/cpu/          CPU worker + fused GEMM+XOR
src/cuda/         CUDA kernels, CUTLASS, CUDA worker adapter: the cppminer_cudaN library
src/opencl/       OpenCL fused path + kernels
src/pearl/hexagon/ Snapdragon cDSP worker; dsp/ = HVX kernel + FastRPC library (Hexagon SDK)
src/pearl/intel_npu/ Intel NPU worker: OpenVINO launch graph, prebuilt SHAVE kernel, npu_compiler patch + prepare script
rust/             cp-proof-ffi (plain_proof Merkle + bincode)
third_party/      blake3, pearl-blake3, zk-pow, plonky2, opencl (+headers), cutlass (CUDA)
```

## Modules

- **cp_pool** — LuckyPool stratum TCP, reader thread, plain_proof submit
- **cp_fee** — 1% tile-debt developer fee on fixed fee pools, your pool as fallback (reconnect + authorize)
- **cp_mine** — Job loop: A/B gen, noise fuse, worker scan, Rust proof build
- **cp_worker** — Backend selection (`cpu` / `cuda` / `opencl` / `onednn`)
- **cp_cpu** — Fused GEMM+XOR + host BLAKE3 jackpot
- **cp_gpu** — CUDA plain_proof path (under `src/cuda/`)
- **cp_cuda_loader** — Loads a CUDA backend library (`cppminer_cudaN`) and forwards the CUDA calls to it; the interface between the two is `include/cp_cuda_backend.h`
- **cp_fp8_mine** — Pearl FP8 job loop over the CUDA, OpenCL and CPU FP8 workers
- **cp_opencl** — OpenCL plain_proof path (under `src/opencl/`)
- **cp_onednn** — Intel GPU oneDNN/gemmstone path (under `src/onednn/`)
- **cp_pearl_hexagon** — Snapdragon cDSP HVX GEMM+XOR via FastRPC + host BLAKE3 jackpot (under `src/pearl/hexagon/`)
- **cp_noise** — Matrix generation and pearl noise

## Dev fee schedule

A transparent **1%** developer fee uses a **tile-debt** schedule:

- `T` = hash tiles in one full matrix scan for the active backend/layout/dims; CPU/OpenCL use the selected contiguous tile shape; CUDA periodic/CUTLASS may differ).
- User scans: `debt += tiles` (including cancelled partial scans).
- Fee window `W` = the fewest whole matrices (at least one) that take 10 s at the miner's measured user rate. The rate is the user tiles per second since the last fee cycle; the first fee cycle waits until 5 s of user work has been timed.
- When `debt >= 100*W`, reconnect and mine under the developer wallet.
- Fee scans: `debt -= 100 * tiles`; leave fee mode when `debt < 100*T` (so about `W` tiles of fee work, never a partial matrix).
- The fee stays 1%, but a fast miner switches wallets about once per 1000 s instead of once per 100 matrices; each switch costs a reconnect. Quantus uses a fixed 10 s turn instead.
- Seed `debt = 50*T` so the first fee cycle is centered in the period.

# CUDA backend

How the CUDA backend libraries are built and loaded, and how Pearl INT8 runs on GeForce GPUs. Build basics: [building.md](building.md).

## CUDA runtime

The miner loads one CUDA backend at startup. Package both backends to cover GTX 10 through RTX 50 across CUDA 12 and 13 drivers. On Windows, `-CudaRoot` accepts versions or folder paths. Without it the script picks the newest installed toolkit compatible with the requested targets, using CUDA 12 for GTX 10 when available.

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1 -Backend Cpu,Cuda -CudaRoot 12.9,13.3 `
    -CudaArch "61-real;70-real;75-real;80-real;86-real;89-real;120-real;120-virtual"
```

Each toolkit gets its own Ninja build in `build\win\cuda<version>` with a compatible MSVC toolset. On Linux, use the same architecture list with `./build.sh --backend cpu,cuda --cuda-root /usr/local/cuda-12.9,/usr/local/cuda-13.3 --cuda-arch '61-real;70-real;75-real;80-real;86-real;89-real;120-real;120-virtual'`.

| GeForce family | Native target | Pearl scan on that family | Compatible backend |
|---|---|---|---|
| GTX 10 (Pascal) | `sm_61` | DP4A integer dot product | CUDA 12 |
| RTX 20 (Turing) | `sm_75` | INT8 tensor cores, `m8n8k16` | CUDA 12 or 13 |
| RTX 30 (Ampere) | `sm_86` | INT8 tensor cores, `m16n8k32` | CUDA 12 or 13 |
| RTX 40 (Ada) | `sm_89` | INT8 tensor cores, `m16n8k32` | CUDA 12 or 13 |
| RTX 50 (Blackwell) | `sm_120` | INT8 tensor cores, `m16n8k32` | CUDA 12 or 13 |

CUDA 12.8 and later can compile native RTX 50 code. With earlier 12.x toolkits, the build uses `compute_89` PTX for the RTX 50 target and the driver compiles it on first use. CUDA 13 removed offline compilation for Pascal and Volta. [NVIDIA Blackwell compatibility guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/) · [CUDA 13 release notes](https://docs.nvidia.com/cuda/archive/13.0.1/cuda-toolkit-release-notes/index.html)

The miner checks the driver and the GPUs selected by `--devices` (device 0 by default) and loads the newest compatible library. Device listing checks all visible GPUs.

| Driver capability | Selected GPUs in the build above | Library |
|--------|------|---------|
| CUDA 13.x | Turing (sm_75) or newer | `cppminer_cuda13` |
| CUDA 13.x | any Pascal / Volta among them | `cppminer_cuda12` |
| CUDA 12.x | Any supported family recognized by the installed driver | `cppminer_cuda12` |

It prints its choice, e.g. `[cuda] backend: cppminer_cuda13.dll (CUDA 13.3)`. Use `--cuda-runtime 12` or `13` (env `CP_CUDA_RUNTIME`) to select a library explicitly. To check a card offline, run the two commands below with a compatible runtime. The first compares the GPU scan with a CPU reference. The second builds and verifies a share.

```powershell
.\cppminer.exe --backend cuda --devices 0 --cuda-runtime 12 --align-test --align-test-prod --m 1024 --n 1024
.\cppminer.exe --backend cuda --devices 0 --cuda-runtime 12 --mock --mock-diff 30 --m 1024 --n 1024
```

## CUDA INT8 matrix defaults

A single GeForce RTX 5070 Ti Laptop GPU uses these measured shapes for normal GPU-prepared mining. K is 4096. The rates are for complete warm attempts, including A preparation.

| Kernel | Default M x N | Previous 131072 x 131072 | Selected shape | First complete attempt on a new mock job |
|---|---:|---:|---:|---:|
| `--cuda-mma packed` | 65536 x 262144 | 68.37 TMAC/s | 69.49 TMAC/s | 2.35 s (previously 1.73 s) |
| Default (onchip-8x20) | 65536 x 163840 | 81.17 TMAC/s | 81.46 TMAC/s | 0.50 s (previously 0.83 s) |

The sweep covered 26 packed and 29 on-chip shapes using CUDA 13. Final comparisons used four interleaved rounds at a sustained 75 W cap, with at least three seconds of warm-up excluded before each timing interval. The table gives the median of those rounds. The wider packed B costs about 0.65 s more to prepare on a new job. For shorter jobs or lower memory use, packed 65536 x 131072 measured 68.38 TMAC/s and completed its first attempt in 1.15 s. On-chip 8192 x 161920 measured 81.07 TMAC/s and takes about 67 ms per warm attempt in a single scan launch.

Explicit `--m` and `--n` take precedence independently. With explicit M, the automatic tuned width fits the matrix area limit. Other GPU models and multi-GPU selections use the common INT8 default of 131072 x 131072 until measured.

## On-chip INT8 scan

CUDA Pearl INT8 automatically builds noisy operands in the scan when the selected GPUs support it. A group of native SM120a devices uses the 8×20 kernel. RTX 30/40 and mixed 30–50 groups use the compatible 8×8 path when every device supports it. A group containing an RTX 20 or GTX 10 uses materialized operands. Use `--cuda-mma packed` to request the previous automatic materialized scan. CPU matrix generation, explicit CUTLASS tile overrides and disabled GPU row updates also retain the materialized path.

For an unusually easy share target that overflows the verifier’s 256-bit bound with 8×20 tiles, automatic mode uses 8×8 for that job if M and N are multiples of 256. An explicit `onchip-8x20` selection keeps its requested tile and reports the incompatible target.

`--cuda-mma onchip-8x20` selects a native SM120a kernel for constant-64 mining. Each lane hashes one contiguous 8×20 tile. A persistent block scans 256×160 panels, retaining A when it advances along the same row and prefetching B into a second shared-memory buffer. The last panel scans every complete 20-column tile. At N=131072 this covers 131060 columns, and the reported rate counts only that work. The proof opens eight A rows and twenty B rows. To verify a share locally, run `cppminer --backend cuda --cuda-mma onchip-8x20 --mock --mock-diff 30 --m 1024 --n 1024`.

`--cuda-mma onchip` uses the miner’s existing V3 hash tiles and pool proof. Each scanned A and B signal byte is 64. The miner commits one additional A row with fresh entropy for each attempt and scans the original M rows. The CPU verifier checks the resulting proof against the full commitment. At M=N=131072, the two rank tables use 35 MiB in place of 1024 MiB of materialized noisy operands. Signal representation, seeds and proof buffers are separate.

A CUDA 12.8 or newer build targeting SM120 uses native Blackwell byte gathers. Ampere and Ada use portable 16-bit gathers. Both keep complete V3 proof tiles in each lane. Once per job, the miner uses B’s rank indices to choose a K order that reduces shared-memory bank conflicts. Reordering within each 128-product group preserves the accumulator at every transcript milestone. `--cuda-mma onchip-portable` selects the portable path on Blackwell. A mixed group of devices uses one compatible operand layout.

Run `--backend cuda --cuda-mma onchip --align-test-prod --m 1024 --n 1024` to compare the committed roots, all 16 transcript words per tile and hit coordinates against a materialized constant-64 reference. `--backend cuda --profile-scan 80` times a kernel using its production signal convention and a fixed offline job.

On an RTX 5070 Ti Laptop at 75 W, the native constant-64 path increased end-to-end throughput by 10.0% over the packed default in `12d2243` and used 1,500 MiB less peak GPU memory. The original 8×8 V3 proof geometry and work per attempt are the same for all rows below.

| CUDA 13.3 kernel on the 5070 Ti | Full sweep (TMAC/s) | Steady mining (TMAC/s) | New job to first completed attempt | Peak GPU memory |
|---|---:|---:|---:|---:|
| Packed | 69.56 | 69.76 | 1.680 s | 1,730 MiB |
| Constant-64, native byte gather | 76.05 | 76.72 | 0.874 s | 230 MiB |
| Constant-64, portable gather | 72.33 | 72.34 | 0.941 s | 230 MiB |

Runs used M=N=131072, K=4096 and one GPU. Full-sweep rates average three interleaved `--profile-scan 80` runs per kernel. Each on-chip mode also ran three paired offline jobs against the shipped packed executable (`--mock --mock-diff 250 --max-nonce 8`). Steady rates include preparation and scanning over the last six attempts per job. First-attempt times are medians from job receipt and include B ordering, which took about 6 ms per job. The packed mining figures above are from the native comparison. The separate portable comparison measured 69.10 TMAC/s for packed. Physical RTX 30/40 measurements are pending.

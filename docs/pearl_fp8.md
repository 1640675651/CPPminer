# Pearl FP8 (V4)

`--algo pearl_fp8` mines the proposed Pearl V4 proof of work: a dense E4M3 GEMM with the B200 arithmetic profile, a 16x16 tile lottery and an independently verified `PlainProofV4`. It needs a Pearl gateway (`--gateway`) or runs offline with `--mock`.

| Backend | Engine | Default K |
|---------|--------|-----------|
| `cuda` | Native E4M3 on GeForce RTX 50 (SM120); exact INT8 tensor-core emulation on RTX 20/30 (`--fp8-integer` forces it) | 4096 native, 1024 emulated |
| `opencl` | Intel Arc: XMX exact fixed-scale GEMM with certificates. Intel GPUs without XMX (UHD / Iris Xe): the same GEMM with dp4a. AMD GPUs: the same GEMM with int8 dot products (`sdot4` on GFX9 / RDNA2, `sudot4` on RDNA3/4). Other OpenCL GPUs: the exact scalar kernel | 1024 |
| `cpu` | Exact FP8 emulation with AVX-VNNI / AVX2 | 1024 |

On OpenCL the fixed-scale GEMM keeps all M x N FP32 cells of an attempt in one buffer; when that exceeds the device's allocation limit it runs in row bands of up to 4 GiB. `[fp8-ocl] M x N: ...` names the path a shape actually runs. `CP_FP8_NO_XMX=1` runs the dp4a form on an Arc card, `CP_FP8_NO_DP4A=1` the scalar kernel.

The AMD form is portable OpenCL (no vendor subgroup extensions); it prints `[fp8-ocl] fixq dot4 form: ...` with the dot instruction the driver accepted. An RX 6700 XT runs it at 2.3 TMAC/s per attempt at 2048 x 131072 (the scalar kernel: 0.05). `CP_FP8_PORTABLE=1` forces this form on any GPU, `CP_FP8_PORT_DOT=0..3` pins the dot spelling (0 scalar multiply-adds, 1 `sudot4`, 2 `sdot4`, 3 `cl_khr_integer_dot_product`), `CP_FP8_NO_PORTABLE=1` falls back to the scalar kernel, and `CP_FQ_SLICE=<columns>` sets the columns per GEMM launch (default 2048 for this form, 4096 for the Intel forms).

While mining, the worker logs the hashrate as described in [hashrate_calculation.md](hashrate_calculation.md#pearl-fp8---algo-pearl_fp8). Set `CP_FP8_TIMING=1` for per-attempt timings.

## CUDA

`pearl_fp8` uses the B200 arithmetic profile. On GeForce RTX 50 (SM120), a persistent CUDA kernel multiplies native E4M3 operands in 128×256 blocks, folds each 16×16 lottery tile directly from its FP32 accumulators, and checks the full 256-bit ticket. Only winning coordinates and digests are returned. On a hit, Rust reconstructs the tile from its Merkle openings, checks admission and compares the digest before submission.

On RTX 20 and RTX 30 the miner automatically selects integer tensor-core emulation with **K=1024**. It reproduces each B200 group of 32 products and folds each 16x16 tile on chip. RTX 20 uses four Turing 8x8x16 instructions per 16x8x32 multiply and synchronous shared-memory copies. RTX 30 uses Ampere 16x8x32 instructions and asynchronous copies. Use `--fp8-integer` to run this engine explicitly on a newer GPU for comparison. `--fp8-k N` overrides K for either engine (1024 to 65536 in multiples of 32). GTX 10 has no integer tensor cores. The native image in this build targets SM120a; native RTX 40 conformance is unverified.

The worker uses the immediate parent. The native FP8 default is K=4096. It defaults to 2048 scanned rows and chooses the column count to fit up to 1,048,576 tickets into a scan, aligning to full waves of CUDA blocks when possible. On the 46-SM RTX 5070 Ti Laptop this gives M=2048 and N=129536. Explicit `--m` and `--n` give the exact row and column counts. Either can be omitted independently. For example, `--m 4096` gives N=64768 on the same GPU. Run one CUDA device per process.

M counts scanned rows. With the default signal (`poshalf`), every scanned A row contains signed integer +1 in the first half of K and zero in the second. B rows use the opposite halves. Use `--fp8-signal zero` to select an all-zero signal. Both modes use unit BF16 scales. The worker derives the noise and quantization constants from the committed operands. It commits one additional A row with nonce-dependent bytes so every attempt has a fresh lottery. Both CUDA engines build the initial A and B value and scale Merkle trees on the GPU. The host caches their hashes for proof openings and updates one A path per nonce. The GPU also generates noise factors and prepares operands. The native kernel packs B in permuted groups of 64 rows. The integer kernel packs both operands into byte planes and caches B across nonces. B and the part of A's noise derived from B stay on the device across nonces. Set `CP_FP8_TIMING=1` to print the commitment, GPU operand preparation and scan times for each completed sweep. The `host_commit` field measures the whole commitment stage, including any CUDA hashing and hash readback.

```sh
cppminer --algo pearl_fp8 --devices 0 --mock
cppminer --algo pearl_fp8 --devices 0 --gateway tcp://127.0.0.1:8337
```

The second command expects a Pearl gateway with TCP miner RPC enabled and a V4 job. Configure the upstream node or pool and wallet on the gateway. CPPminer uses `getMiningInfo` and `submitPlainProof`. A gateway reply of `submitted` means it queued the plain proof for proving. Add `--dry-run` to exit after local proof verification without submitting. To test transport with a loopback fixture on an SM120 machine, run `python tests/fp8_gateway_smoke.py PATH_TO_CPPMINER`.

For a byte-for-byte replay, set `CP_FP8_DUMP_DIR` to a **new directory** under an existing parent and run the mock command. Before its first scan the worker writes `A.bin` and `B.bin` directly from device memory. Each byte encodes one E4M3 value and K is contiguous. `layout.txt` appears when both files are complete. It gives the logical dimensions, physical B row count and permutation, jackpot key, and little-endian target. The integer worker exports logical row-major A and B. The native fused layout stores B in permuted groups of 64 rows, padding its last group when needed. Pass these bytes directly to a kernel using that layout. Unset the variable before timing the miner.

For native builds enable CUDA, use a CUDA 12.8+ toolkit with SM120 in the architecture list, and install Cargo, Git and Python 3.10+. CMake builds the V4 verifier as a companion library and copies it alongside the miner. Its first build fetches the pinned proposal revision. To prime it from a local mirror, run `python rust/cp-fp8-ffi/prepare_upstream.py --repository PATH_TO_PEARL_GIT`. Set `-DCP_ENABLE_PEARL_FP8=OFF` for a build without the V4 worker. The current GeForce kernel does not dispatch on Hopper or datacenter Blackwell. [Pinned Pearl proposal](https://github.com/pearl-research-labs/pearl/tree/683a6d988d6379536769ae7004f609fe6b6906bd)

## CLI migration

Multiply each explicit `--m` or `--n` value from older scripts by 1024 to preserve the same matrix. For example, an old value of 8 becomes 8192. Regular CUDA INT8 takes multiples of 256 and CPU INT8 takes multiples of 128. Other INT8 backends retain multiples of 1024. CUDA INT8 `onchip-8x20` accepts raw dimensions from 64 rows and 65 columns (the minimum for its GPU commitments). FP8 needs at least 16 rows and 16 columns. Only complete proof tiles are scanned.

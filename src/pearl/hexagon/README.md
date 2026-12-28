# Pearl Hexagon backend (`--backend hexagon`)

Pearl mining on the compute DSP (cDSP) of Snapdragon phones. The DSP's HVX
vector units generate the noise, pack the matrices, and run the GEMM and the
milestone XOR. The host CPU keeps signal A's hash, derives the seeds, and
runs the BLAKE3 jackpot. Tested on a Snapdragon 480 (SM4350, Hexagon v66, 2 HVX
contexts).

| Device | Backend | Hashrate (m = n = 32768) |
|---|---|---|
| Snapdragon 480 cDSP | hexagon | ~404 GMAC/s while scanning and overall |
| Snapdragon 480 CPU (2x A76 + 6x A55) | cpu (NEON DotProd) | ~130 GMAC/s |

Signals are constant 64, as in the CPU and OpenCL backends: B^T is all 64, and
signal A is 64 in the m scanned rows plus one random row m, which only the
commitment and the proof cover (they span m + 1 rows). Neither matrix is stored:
the host keeps the random row and the hash of every 64-row block, which is what a
proof needs besides the few blocks its rows are in. So memory no longer depends
on m (see [Memory](#memory)).

The kernel multiplies signed by signed either way, so its speed is the same as
with zero-B. What constant-64 saves is around the kernel: the DSP adds 64 to the
noise instead of reading signal A from memory, and builds one hash tree per job
instead of two. `CP_HEXAGON_ZERO_B=1` restores zero-B. Measured alternately at m = n =
32768, two runs of two attempts each:

| Signals | While scanning | Job setup |
|---|---|---|
| Constant 64 | 403.9-405.2 GMAC/s | ~0.12 s |
| Zero-B | 401.7-402.0 GMAC/s | ~0.23 s |

Constant-64 needs a `libpearlx_skel.so` with `set_signal_fill`. With an older one
the miner prints a message and uses zero-B, so rebuild and ship the DSP library
together with the miner.

The job, hash and scan costs in the rest of this section were measured with
zero-B, which stores signal A and keeps a copy of its hash tree.

The overall rate includes about 2 ms of host work per 10.95 s attempt, while
the DSP is idle: the random row of signal A, its hash for the noise seed, and
the permutation pairs. Each new job also idles the DSP for ~0.30 s:
- ~0.03 s for the zero B's hash, which gives the B noise seed;
- ~0.11 s for the DSP to generate B;
- ~0.14 s to rebuild signal A's hash tree under the new job key, so the job's
  first attempt is incremental too.

Both hashes run on the DSP (`pearlx tree_cvs`, HVX BLAKE3): the 1 KB chunk
hashes, 32 chunks per vector, and every level of the tree above them, 64
parents per step. The host only merges the subtree tops into the root and keeps
a copy of signal A's tree for the incremental hash (~10 ms per 128 MiB). That
leaves ~0.08 s of host time per job, the calls included, against ~0.20 s when
the host built the trees on all six cores (`CP_HEXAGON_HOST_TREE=1`; ~45 ms per
128 MiB tree). At the default size a job's setup takes ~0.80 s instead of
~0.99 s. Hashing everything on the host takes ~0.36 s per 128 MiB.

Measured from `adb shell`, which limits the process to the six A55 cores.

The hash of signal A is incremental (`pearl_matrix_hash_digest` in
`cp_noise.c`). An attempt fills one random row of signal A, as the CPU and GPU
backends do (`pearl_fill_random_a_row`), so only 4 of signal A's 131,072 1 KB
chunks change. The worker keeps every chunk's chaining value and every complete
parent of the BLAKE3 tree, and hashes again only the changed chunks and their
ancestors: under 1 ms, against 0.35 s for a full hash. The earlier fill, one
random value per column (`CP_HEXAGON_PREP_ROWPOKE=0`), changes ~4,000 chunks
and takes 0.02-0.035 s. Set `CP_HEXAGON_HASH_CHECK=1` to compare the hashes
with full host hashes on every attempt and job.

Where the scan rate goes, against the kernel's ~413 GMAC/s peak:

| Cost | Share |
|---|---|
| Copying a 128 KB slice of B into VTCM per 128-column tile and K block, amortized over the launch's 1024 row tiles. An `l2fetch` of the slice before the copy cut this from ~1.6%; v66 has no user DMA (`dmstart` is v68+) to overlap it with compute | ~1.1% |
| Other fixed costs per column tile and K block (kernel entry, the first row tile's A) | ~0.3% |
| Generating and packing each row panel's noisy A (~9.7 ms per 8 launches) | ~0.7% |
| Writing each launch's records out of the DSP's cache before announcing it: one clean of the whole data cache (~0.07 ms; cleaning the 8 MiB slot by address took ~0.44 ms) | <0.1% |
| The DSP idle: starting the `scan_run` call, and the host checking the last launch after the DSP has finished | ~0.25% |

With one FastRPC call per launch, the call and the gap between launches cost
~1.1% (DSP busy 98.9% of the scan); the DSP now runs the launches itself (see
[How it works](#how-it-works)). The tile-XOR records live in an **uncached**
shared buffer, which the host reads while the DSP is still running. The host
jackpot copies each 256-byte record in with wide loads, which keeps uncached
reads cheap.

The jackpot runs on all cores with OpenMP but takes only ~43 ms of each ~170 ms
launch, so the worker turns off OpenMP's idle spinning for it
(`kmp_set_blocktime(0)`): by default LLVM OpenMP keeps a team spinning for 200
ms after each parallel region, which kept five otherwise idle cores at 100% (the
miner at ~510% CPU instead of ~100%). The price is ~0.35% of the rate: the
attempt's last check, which nothing overlaps, runs on clocked-down cores (~43 ms
instead of ~15 ms). One thread would also keep up (~82 ms per launch, ~44% CPU);
OpenMP stays for faster DSPs, whose launches would leave less time per check.

With `--fused-jackpot` the DSP runs the jackpot itself (HVX BLAKE3, 32 hash tiles
per vector) and reports only a hit: no records are written for the host, the
host thread just waits, and a hit is still recomputed on the host before it
becomes a share. It adds ~3 ms of DSP time per launch; at `--m 32768 --n 32768` the
scan runs at ~396 GMAC/s instead of ~401, with the miner at ~0% CPU instead of
~100% (`pearlx_test -L 4` checks its hits against the host jackpot). The default
keeps the jackpot on the host.

## Hash tile: 4 x 64

The DSP kernel keeps a 4 x 128 register tile of C in 16 HVX accumulators.
zk-pow accepts hash tiles of at most h*w = 256 elements, so 4 x 128 cannot be a
hash tile. The kernel instead XORs each 4 x 64 half separately (gemm_xor
Case 1.1):

- `mining_config`: rows 0..3, columns 0..63 (`PEARL_CONTIGUOUS_4x64_CONFIG`).
- Proof tile layout: `CP_TILE_LAYOUT_CONTIGUOUS_4x64` = 6, in `cp_proof.h` and
  in `rust/cp-proof-ffi`.
- Jackpot scale factor: 4 * 64 * (k/r) * 128.

The Rust tests build and zk-pow-verify a 4 x 64 proof. A share mined on the
phone was also proven and verified with `cp_proof_verify`. Whether a pool
accepts this new configuration has not been tested.

## How it works

The matrix is scanned in **launches** of 128 x 128 macro blocks, like the GPU
backends' macro panels: by default 32 x 32 macros, so 4096 rows x 4096 columns
(65,536 hash tiles) per DSP launch. A row of launches is a **row panel**.

| Step | Where | When |
|---|---|---|
| Hashes of the constant B^T and of signal A's constant rows under the job key: chunks and tree (`pearlx tree_cvs`); one tree covers both (zero-B: two) | cDSP | once per job |
| B noise seed from B^T's root, B permutation pairs; the roots, and the hash of every 64-row block (zero-B: a copy of signal A's tree) | host | once per job |
| Noisy B (64 + noise) generated in packed layout (`pearlx set_b_gen`) | cDSP | once per job |
| The random row m of signal A, A's root from the block hashes, `a_noise_seed`, A permutation pairs | host | every attempt |
| Noisy A of a row panel (64 + noise) generated in packed layout | cDSP | per panel, before its first launch |
| GEMM + milestone XOR of the panel against one block of columns | cDSP | per launch |
| BLAKE3 jackpot over the launch's tile XORs | host, OpenMP | per launch |

The DSP runs the launches itself (`pearlx scan_run`): one call covers the attempt. (With zero-B the
call maps its rows of signal A into the DSP, at most 128 MiB, so the default size
takes four.) A
dedicated host thread makes the calls back to back. Host and DSP follow each
other through a 256-byte uncached control block:

- **DSP → host:** after a launch's records are written out to memory, the DSP
  publishes the number of launches finished.
- **Host → DSP:** the mining thread polls that count, runs the jackpot over the
  new launch, and publishes the number of launches checked. Launch s writes to
  record slot s % 2 and starts once launch s - 2 is checked, so the host has a
  whole launch of slack; the DSP sleeps 100 µs at a time if it gets ahead.
- **Stop:** on a hit or a new job the host sets a stop word. The DSP checks it
  between launches and at every 128-column tile inside one, so it returns within
  ~12 ms (`pearlx_test -L 1` measures this).
- **Epoch:** the host changes an epoch word every attempt and ignores counts the
  DSP has not tagged with it, so nothing carries over from the previous attempt.

Each side writes only its own 128-byte half of the block, so neither side's
cache write-back can overwrite the other's words: the DSP flushes its half after
writing it and invalidates the host's half before reading it. The host's start
of the next launch no longer depends on its thread scheduling, and the DSP is
busy ~99.7% of the scan, against 98.9% with one call per launch.

Every hit is recomputed on the host before it becomes a share. The host builds
the tile's A rows and B columns from the seeds, using its
own noise code (`cp_noise.c`). A wrong result from the DSP, in the kernel or in
the noise it generated, can therefore never be submitted.

Proofs are built from a share witness (`cp_worker_fetch_share_witness`), as in the
OpenCL backend: the block hashes of A and B^T, and the blocks holding the tile's
rows, filled in when a share is found. With zero-B, proofs use the host signal A
and an all-zero B^T, and the DSP reads each panel's signal rows in place from
signal A, which lives in shared memory (`cp_worker_alloc_host_signal_a`).

**Noise generation on the DSP** reproduces `cp_noise.c` bit for bit; `pearlx_test
-G 1` checks every XOR word against host-generated matrices. For a noise row (a
row of A, or a column of B):
1. **Table:** 4 keyed-BLAKE3 digests (key: the noise seed; message: the block
   index and the label) give a 128-entry table of `(byte & 63) - 16`.
2. **Noise:** `noise[l] = table[first[l]] - table[second[l]]` over the k
   permutation pairs.

The DSP handles 128 rows at a time:
- An HVX BLAKE3 computes the tables, 32 digests per vector.
- A byte transpose makes them index-major, so one noise column for 128 rows is
  one vector subtract.
- For A, a second transpose turns 128 columns back into rows, which get the
  signal (64) added and are packed into the kernel's 4-row chunks. The gather, both
  transpose passes, the add and the packing run fused in registers.
- For B, four noise columns interleave directly into packed B's 4-byte words.

B takes ~0.1 s per job instead of ~0.75 s of host noise plus packing, and there
is no 128 MiB staging copy. A takes ~9.7 ms per 4096-row panel versus 6.8 ms
for packing host-built rows.

In each launch, for each 128-column tile of B and each K block of 1024, the DSP
copies a 128 KB slice of B into VTCM and streams the panel's row tiles through
the kernel. The kernel is the HVX `vrmpyz`
(Z-buffer) GEMM from `gemm_xor/hexagon`. After every 128 values of k it XORs
each half's 8 accumulators lane-wise, packs both halves into one vector with a
`vdeal`, and reduces the 8 milestones to words between tiles. The XOR costs
about 4.5% over the plain GEMM.

## Memory

All of it is phone RAM: the cDSP has no memory of its own, and its heap comes
from system memory. Noisy B dominates; the rest depends only on the
launch size. With r rows and c columns per launch (`--row-period-batch` x 128,
`--batch-size` x 128) and k = 4096:

| Buffer | Size | Default (m = n = 131072) | `--m 32768 --n 32768` | Held in | Kept |
|---|---|---|---|---|---|
| Noisy packed B | n·k | 512 MiB | 128 MiB | DSP heap | one job; freed before the next job's B |
| Panel buffer: packed A of one row panel plus partial sums | (r/4 + 2) x 28 KiB | 28 MiB | 28 MiB | DSP heap | reused by every panel |
| Tile-XOR records, 2 buffers | r·c in total | 16 MiB | 16 MiB | rpcmem, uncached | whole run |
| **Total** | | **~560 MiB** | **~175 MiB** | | |

Zero-B adds signal A (m·k: 512 or 128 MiB, rpcmem shared by host and DSP) and a
copy of its hash tree (~m·k / 16: 32 or 8 MiB, host heap), both for the whole run.
On the phone, available memory fell by ~575 MB at the default size, against
~1,117 MB when signal A was stored.

The panel buffer holds, for each 4-row tile, 16 KiB of packed A and 12 KiB of
partial sums. The kernel walks k in 4 blocks of 1024, the size of the B slice
that fits in VTCM, so after each of the first 3 blocks a tile's int32
accumulators (4 x 128, 2 KiB) are stored next to its A, one slot per DSP
thread. Each record buffer has 256 bytes per 4 x 128 register tile.

Job setup briefly needs another ~32 MiB at the default size, freed before the
scan: the hash tree from the DSP (max(m, n)·k / 16, rpcmem). VTCM (128 KB per thread) is on-chip and
not counted.

## Files

| Path | Contents |
|---|---|
| `cp_pearl_hexagon_worker.cpp` | Worker: job and attempt prep (seeds, signal A's hash), the launch pipeline, jackpot, hit recompute, share witness |
| `cp_pearlx_client.c` | FastRPC client: loads `libcdsprpc.so` at run time and marshals the `pearlx` calls by hand. No Hexagon SDK headers are needed |
| `dsp/inc/pearlx.idl` | DSP interface: `scan_run` (an attempt's launches, run by the DSP, with the control block), `set_b_gen` (noisy B generated on the DSP), `tree_cvs` (matrix hashes: the chunks and the tree above them; `chunk_cvs`, the chunks alone, is the fallback for an older library), `set_signal_fill` (constant-64 signals), `info`; `set_a_gen` and `gemm_xor` (one panel / one launch per call), `set_b`, `set_a` (pack host-built matrices) and `scan` (jackpot on the DSP) are used only by the self-test |
| `dsp/src/pearlx_imp.c` | DSP side: noise generation, packing, VTCM, threads over both HVX contexts, the DSP jackpot |
| `dsp/src/pearlx.S`, `dsp/src/pearlx_xor.inc` | HVX kernel (Case 1.1 fold and reduction) |
| `dsp/src/pearlx_test.c` | Android self-test against CPU references, plus timing: GEMM + XOR, the DSP jackpot (`-b` hit rate), the noise generators (`-G 1`), the chunk hashes (`-H 1`), the whole hash tree with incremental updates through the host's copy (`-H 2`), and `scan_run` against one call per launch with records read during the run and a mid-run stop (`-L 1`; `-L 2` with a host slower than the DSP; `-L 3` with the DSP idle after each launch, the case that catches missing cache cleaning), with the miner's `cp_noise.c` linked in as the reference. `-F 64` runs `-G`, `-H` and `-L` with constant-64 signals |
| `dsp/CMakeLists.txt`, `dsp/build.ps1` | Hexagon SDK build of the DSP library and the self-test |

## Build

There are two parts:

1. **The DSP library** `libpearlx_skel.so`. It needs the Hexagon SDK on an x86
   host (tested with SDK 5.5.7.0 on Windows):

   ```powershell
   cd src\pearl\hexagon\dsp
   .\build.ps1                                   # hexagon_Release_toolv87_v66\ship\libpearlx_skel.so
   .\build.ps1 -NoBuild -Test "-n 32768 -r 4096 -w 4096 -g 2"   # push + self-test on the phone
   .\build.ps1 -NoBuild -Test "-n 32768 -r 4096 -G 1 -F 64"     # DSP noise vs cp_noise.c
   .\build.ps1 -NoBuild -Test "-n 32768 -H 2"                    # DSP hash tree vs cp_noise.c
   ```

   Ship `libpearlx_skel.so` and the SDK's `libworker_pool.so` from
   `hexagon_Release_toolv87_v66\ship`.

2. **The miner.** It needs no SDK.
   - On the phone in Termux: `./build.sh --backend cpu,hexagon`.
   - Cross-compiled with the Android NDK, for example the one in the Hexagon
     SDK. It links the NDK's static OpenMP, so the miner needs no `libomp.so`
     or `LD_LIBRARY_PATH` on the phone.

     ```powershell
     cmake -S . -B build/android-hexagon -G Ninja `
       -DCMAKE_TOOLCHAIN_FILE=<ndk>/build/cmake/android.toolchain.cmake `
       -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_static `
       -DCMAKE_BUILD_TYPE=Release -DCP_ENABLE_CPU=ON -DCP_ENABLE_HEXAGON=ON
     cmake --build build/android-hexagon
     ```

     The proof library (`rust/cp-proof-ffi`) is cross-built by CMake for
     `aarch64-linux-android` when cargo is found and has that target's standard
     library: `rustup target add aarch64-linux-android`, or with conda's Rust,
     `conda install -c conda-forge rust-std-aarch64-linux-android=<rustc version>`.
     Pass `-DCARGO_EXECUTABLE=<path to cargo>` if cargo is not on `PATH`. Without
     it the build falls back to the proof stub, which can't submit shares. On the
     phone, a `--m 32768 --n 32768` share's proof builds in ~0.14 s and verifies in
     ~0.03 s.

## Run

The DSP library loads in an unsigned protection domain, so root is not needed.
FastRPC looks for `libpearlx_skel.so` and `libworker_pool.so` in the current
directory, then in the system DSP directories. Run the miner from the directory
that holds them, or list that directory in `ADSP_LIBRARY_PATH`. No other
environment is needed.

```sh
cd /path/to/dir/with/libpearlx_skel.so                    # or: export ADSP_LIBRARY_PATH=<that dir>
# the default 131072x131072 size needs ~560 MiB; --m 32768 --n 32768 needs ~175 MiB
./cppminer --backend hexagon --m 32768 --n 32768 --pool stratum+tcp://HOST:PORT --wallet prl1... --worker phone
./cppminer --backend hexagon --m 32768 --n 32768 --mock --mock-diff 40   # offline: first share + verify
```

| Option | Hexagon meaning |
|---|---|
| `--m N --n N` | Matrix rows and columns (default 131072 each). Memory is about n·k bytes plus ~45 MiB, whatever m is (see [Memory](#memory)): ~560 MiB at the default 131072; the measurements here use `--m 32768 --n 32768` (~175 MiB) |
| `--row-period-batch N` | 128-row macros per DSP launch (default 32 = 4096 rows). Rows set how far each VTCM slice of B and each FastRPC call are amortized. `pearlx_test` per call: 4096 rows 802 GOPS, 8192 rows 813, 16384 rows 818; each doubling also doubles the panel buffer and the record buffers (see [Memory](#memory)) |
| `--batch-size N` / `--col-period-batch N` | 128-column macros per DSP launch (default 32 = 4096 columns). Columns barely matter: a full-width launch is only 0.3% faster than 4096 columns |
| `--fused-jackpot` | Run the BLAKE3 jackpot on the DSP instead of the host: ~1% slower, almost no CPU (see above). Default off |

Testing was done from `adb shell` (`/data/local/tmp`). Running from Termux has
not been tested yet. If `cp_pearlx_open` fails, check that the app may open
`/dev/fastrpc-cdsp`, and that the two DSP libraries are in the current directory
or in `ADSP_LIBRARY_PATH` (error `0x80000406` when they are not found).

Only Hexagon v66 has been tested. `vrmpyz` (the Z buffer) is a v66 HVX
instruction, so other DSP versions need checking before use.

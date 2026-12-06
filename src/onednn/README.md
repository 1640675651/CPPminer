# Intel GPU oneDNN / gemmstone backend

Case 3.3 miner path for Intel XeLP (Gen12LP), XeHPG (Arc A, Core Ultra MTL/ARL) and Xe2 (Arc B, Lunar Lake) using oneDNN's gemmstone JIT catalog, nGEN OpenCL packaging, and milestoned tile XOR — adapted from [`gemm_xor/onednn`](../../gemm_xor/onednn).

## Requirements

- Windows + MSVC (or C++17 + CMake)
- Intel GPU with OpenCL (Intel oneAPI / graphics driver)
- Git (for `prepare_onednn_deps.bat`)

## Vendor deps

```bat
cd src\onednn
prepare_onednn_deps.bat
```

The Case 5 modifications to gemmstone and nGEN live in a fork of oneDNN, <https://github.com/1640675651/oneDNN>, branch `v3.13.2-prl-patch` (upstream v3.13.2 plus the Case 5 commits); gemm_xor builds from the same branch. The script clones it into project `third_party/onednn-src` and mirrors nGEN and gemmstone (`include`, `generator`, `selector` with `kernel.db`, `gemmstone_config.hpp`) into `src/onednn/third_party/`. `ONEDNN_SRC=<checkout>` uses a local clone instead (for editing gemmstone); `ONEDNN_REPO` / `ONEDNN_REF` select another repository or branch.

On Linux run `sh prepare_onednn_deps.sh` (same behaviour, `refresh` argument too); CMake does not run it automatically there. Arc (XeHPG) results: [docs/intel_a380_onednn.md](../../docs/intel_a380_onednn.md).

Optional ESIMD XMX scan (`-DCP_ENABLE_ESIMD=ON`, oneAPI icpx/icx) is described in [docs/intel_esimd.md](../../docs/intel_esimd.md).

**Important:** `third_party/gemmstone` is generated locally (gitignored). The build re-syncs it from the fork on every configure. If you see errors like `case5TileXorWrap is not a member of gemmstone::GEMMProblem`, the vendored copy is not from the fork (or the branch moved): re-fetch it:

```bat
cd src\onednn
prepare_onednn_deps.bat refresh
```

Then re-run CMake configure (`build.ps1 -Backend OneDnn` or delete `build/win/cmake` and configure again).

## Build

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1 -Backend OneDnn
# or combined:
powershell -ExecutionPolicy Bypass -File build.ps1 -Backend Cpu,OneDnn
```

CMake flag: `-DCP_ENABLE_ONEDNN=ON`

## Run

```bat
cppminer.exe --backend onednn --list-devices
cppminer.exe --backend onednn --wallet prl1... --worker rig01 --mock
cppminer.exe --backend onednn --onednn-layout NT --mock --mock-diff 50
```

Default panel batching: dp4a (non-XMX) kernels run an 8192×8192 GEMM per panel (512×512 hash tiles of 16×16, `CP_ONEDNN_DP4A_PANEL_MN`); systolic (XMX, Arc) kernels use 4096×4096 hash tiles (65536² GEMM) with the fused jackpot, which has no `tile_xor` buffer; the separate jackpot uses them only on cards with at least 12 GiB when the kernel writes the folded message (a 1 GiB `tile_xor` panel buffer), otherwise 2048×2048. Smaller dp4a panels cost the fused jackpot one host round trip per short panel (A770 test with the Xe-LPG kernel at 256×256 tiles: separate 2.39 s, fused 2.61 s per attempt; at 1024×1024: 2.26 / 2.27 s); 1024×1024 tiles made the UHD 770 hash rate less steady. The onednn limit is 4096 per dimension. Override with CLI flags. `CASE5_PROFILE_SCAN=1` prints GPU busy/idle and GEMM/jackpot time per attempt. Both jackpot modes keep two panels in flight (`CASE5_PIPELINE=0`: synchronous loop): the separate one overlaps the GEMM of panel i with the jackpot of panel i-1 on an out-of-order queue; the fused one (since 2026-11-19) queues each panel's resets, tile arguments, GEMM and an asynchronous read of the found flag and coordinates on the in-order queue and waits only for the previous panel's read, instead of finishing the queue and waiting for three small transfers per panel. Mock mining: A770 +0.42%, UHD 770 +0.1%, B580 neutral (at its power cap the removed idle time comes back as clock). The coop audit keeps the synchronous loop. The attempt prep does not wait for its kernels either (fused jackpot, `CASE5_PREP_ASYNC=0` restores the waits): the first panel queues behind the A rebuild on the same in-order queue, instead of the host finishing the queue after the dummy row and after the packed A, again at scan start, and writing the found flag; 2026-11-19 end-to-end A770 +0.10%, B580 +0.17%. The attempt log still splits prep / scan at the prep's end, taken from a completion callback on its last kernel. `--ocl-throttle low` (the host sleeps in its waits instead of spinning a core) cost the A770 1.36% with the old synchronous loop and 0.24% now (123.77 vs 124.07 TMAC/s; CPU 0.04 instead of 1.0 core); it stays off by default because of the A770's lost-wakeup stalls (see `cp_backend_setup.cpp`).

**Layout names** (C always column-major N): two letters for A then B — `TN` (default), `TT`, `NT`, `NN`. Override with `--onednn-layout` or env `CASE5_GEMM_LAYOUT=TN|TT|NT|NN` (legacy three-letter forms like `TNN` still work). Also `CASE5_A_LAYOUT` / `CASE5_B_LAYOUT`: `row`/`col`.

## Design

| Item | Choice |
|------|--------|
| Kernel | Three layers (`case5_kernel_select.cpp`): (1) per-device overrides keyed by PCI device id (empty placeholder), (2) per-family measured kernels, (3) oneDNN `kernel.db` `select()` in its own order + fallbacks; a kernel that does not build falls through to the next candidate, and `CASE5_PREFER=0` skips (1) and (2). Family kernels: **Xe2** (B580) `sB32x2+B64@96 sB32 aB wg 8x4 cb4x2 ks32 k128 af vav bo pt sr br bk0 sm sn dm grf256 sys pab` 32×64 (2×4 grid of 16×16 hash tiles) with packed A (32-row panels, block-loaded with two register copies and a 64-k prefetch 96 k ahead) and B (64 columns × 32 k, copied to SLM), ported from gemm_xor 47e9a71 (prefetch added 2026-11-01: the one gain of a 31-variant strategy screen, +2% pure GEMM / +1.8% separate / +0.5% fused in gemm_xor); the unpacked variant (2D transposed A) does not fit the miner's registers and falls through to catalog-915 (32×32); **XeHPG** (A770) `sB32 sB32 aB wg 16x2 cb4x2 ks32 k128 xaf ...` 16×64 with packed A and B (row-major-A variant `sS32x2 ...` above K = 4096), and since 2026-11-02 with Case 5.7 by default: the fold16 / wrap message blocks are staged in SLM instead of registers (`CASE5_XOR_ACC_SLM`, scan tag `+slmAcc`, SLM 16 -> 32 KB) and the freed registers take a double-buffered packed A (`packed_accslm` strategy `sB32x2 sB32 aB wg 16x2 cb4 ks32 k128 xaf ...`; gemm_xor Case 5.7: 221.1 vs 215.9 TOPS fused, 224.9 vs 220.7 fold16); **Gen12LP** (UHD 770) `ab16x2 ab8x2 ab int bm8192` 16×32 (kernel.db entry 24, gemmstone's packed int8 kernel), needs packed A and B (98.0% of the measured dp4a peak in gemm_xor pure GEMM; per 131072² attempt against catalog-30 plain: 51.96 → 47.91 s separate jackpot (register-folded 16-word messages, `CASE5_SEPARATE_WRAP`; 48.50 s with per-milestone stores), 53.20 → 48.33 s fused (SIMD-N judge, below; the generic tile-XOR fold emits its hash tiles' chains round-robin and uses 3-input `bfn` on XeHP and later, `CASE5_XOR_BFN=0` for 2-input `xor`); the hand strategy `sb16 sb16 sb l4 nse k16 cab1 wg 4x4` it replaced: 48.74 / 49.80 s); **Xe-LPG** (Meteor Lake iGPU: `HW::XeHPG` to gemmstone but without XMX, so the family table is keyed by (HW, XMX)) `aB16 aB16 aB wg 4x4 cab4 ks16 nse bo sr bk0 grf256 l4` 32×32 (kernel.db entry 329, label `xelpg-family (catalog-329)`) with A and B packed in 32-row / 32-column panels, crosspack 4: 7.4 TOPS pure GEMM on a 64-EU part at 1.9 GHz in gemm_xor (about 95% of the dp4a peak), ahead of the best plain NT kernel; verified on the A770, which builds the same code for this strategy (miner mock shares in both jackpot modes, prep byte checks), not yet in the miner on an Xe-LPG device. gemmstone's selector does not choose these: the miner asks it for plain TN, where it matches one Gen12LP entry (30); the catalog's packed int8 entries (Gen12LP 24, as fast as the Gen12LP family kernel in gemm_xor; XeHPG 287/289, whose tiled packed A the prep does not write) are only matched for packed problems. Operand alignment comes from the leading dimensions before catalog matching. |
| Walk | Boustrophedon on both XMX families (the B580 used the Hilbert walk before 2026-11-19), with the m-slice target 1.75× gemmstone's (`CASE5_BSLICE_SCALE`): 10 m-groups on the A770 (pair 10,-22 on its 256×512-group panels), 8 on the B580 (8,-16 on 128×128). Taller slices save power, and the power cap turns that into clock. Mock mining, 3 alternating rounds against the old walks: B580 scan 102.09 → 103.04 TMAC/s (+0.9%, 2655 → 2685 MHz), A770 124.09 → 124.37 (+0.2%; already at its 2000 MHz ceiling, 205.5 → 201.7 W). Coop audit clean on both (306M / 285M tiles). gemm_xor: Case 5.5 / 5.6 +1.7% on the A770 at 65536² where it is power-bound, +1.0-1.2% on the B580. Each slice pair is replayed on the host before launch (`case5_walk.hpp`). |
| XOR | Milestone K=128: `xor_period = 128/unrollK`, or every 128 k inside the panel when unrollK > 128; gemmstone `case5_tile_xor` hook |
| XMX fold | For one milestone per k-unroll and a 1×4/1×8 sub-tile grid (the preferred strategy): the fold is split at dpas chain boundaries (upper rows after pass 0 of the milestone's last step, lower rows after pass 0 of the next step), SIMD16 column pairs with 3-input `bfn` xor into 16-lane accumulators, one packed reduction, and per-pass dpas chains only in the first/last step of a milestone (`xaf` elsewhere). `CASE5_XOR_INTERLEAVE=0` restores the end-of-step fold. |
| tile_xor | **Tile-major**: the milestone words of spatial tile `sid` are contiguous at `sid * num_ms` (folded 16-word messages likewise at `sid * 16`). On XMX the kernel buffers 16 milestones per sub-tile and folds each block into the 16-word jackpot message (`rotl 13`, xor), writing it once per tile at `sid * 16`; the jackpot kernel then only hashes (`CASE5_XOR_FOLD16=0` writes the raw milestones instead). Elsewhere one dword per milestone. |
| Layout | Host A/B (Pearl) → device gemmstone layouts via GPU/CPU prep. Default **TN** (A row, B col). Also `TT`, `NT`, `NN` via `--onednn-layout` or `CASE5_GEMM_LAYOUT`. With a family kernel A is written in gemmstone's **packed** layout (panels of the tile height, 16 rows on both families, 4 consecutive k per dword: the dpas/dp4a operand layout) so the kernel block-loads it with fewer address updates (`CASE5_A_PACKED=0` keeps row-major A). B is written once per job in gemmstone's packed-rows layout: panels of the tile width with the family's crosspack (A770 64 columns × 32 k, UHD 770 32 × 4; `CASE5_B_PACKED=0` keeps column-major B). On XeHPG above K = 4096 only B is packed (single-buffered packed-A loads lose there). The prep writes packed B directly (`ocl_noisy_matrix_b_packed`, no column-major scratch) for panel widths up to 64 and crosspacks dividing 64, and the host upload takes any panel width and crosspack. Packed A: 16-row panels use `ocl_noisy_matrix_a_packed16`, other heights up to 64 rows `ocl_noisy_matrix_a_packed` (Xe-LPG: 32); crosspack 4 only. |
| Jackpot | GPU `cp_onednn_jackpot_scan` after GEMM (`tile_xor` buffer, tile-major) or fused in-kernel (`--fused-jackpot`). On XeHPG with the built-in strategy the fused path hashes **in the GEMM kernel**: the folded 16-word messages stay in registers and, after the k loop, every thread hashes its own N sub-tiles (N = 4 for the 16x64 strategy) as N SIMD lanes with keyed BLAKE3, after a register transpose; it judges them against the bound in the kernel and stores only a found flag and one winner's coordinates. No SLM, no barriers. The jackpot's key, bound and panel offsets travel in the found buffer (bound to the kernel's `tile_xor` argument) because the 16x64 strategy has no spare registers for them. Other strategies keep the older per-tile SIMD1 fused path. Xe2 (2026-11-01): any power-of-two grid up to 8 sub-tiles (the B580's 2x4 hashes 8 lanes), 1-GRF fold accumulators, the transpose writes single dwords where the lane stride would exceed 4 (not encodable), the found flag / coordinates / audit and digest copies use SIMD1 block stores (SIMD16 scattered A64 stores lost lanes there), and the judge's arguments are released before the Case 5 allocations (afterwards they fragmented the register file and the 32x64 k loop failed to allocate). `CASE5_COOP_AUDIT=1` clean on the B580 (948 panels of 262144 tiles) and the A770 (543 panels). |
| HW | Gen12LP, XeHPG or Xe2 (`case5_ngen::is_supported_device`). On Xe2 both jackpot modes run; the fused one uses the own-tile judge (below) and needs a kernel with 2, 4 or 8 sub-tiles per thread and the interleaved fold (the Xe2 family kernel: 2x4, 8 lanes; catalog-915: 2x2); other candidates are skipped in fused mode, and if none builds the miner falls back to the separate jackpot with a `[gemmstone]` log line. |

Arc A770, mock scan at 131072², sustained, per attempt (GEMM + folded message + device jackpot):
**100.5 TMAC/s** with the built-in strategy and 4096×4096 panels (was 95 with raw milestones and
1024×1024 panels); 67 TMAC/s with `CASE5_PREFER=0` (gemmstone's own top pick, catalog-354, 32x16; separate
jackpot); `--fused-jackpot` **108.5 TMAC/s** end-to-end with packed A and the in-kernel jackpot (0.648 s per attempt, scan 109.5 TMAC/s; 0.694 s with row-major A, 0.664 s with packed A and the separate jackpot; the older per-tile fused path was 66-80). Same kernel, 2026-11-02 build at the 210 W limit, 70 s mock runs: fused **115.7 TMAC/s**, separate fold16 112.3, separate with per-milestone stores (`CASE5_XOR_FOLD16=0`) 109.0; a double-buffered packed A (`sB32x2 ... cb4`, +2.7% in gemm_xor's Case 5) fits only that last path and would not catch the fused default, so it is not used (gemm_xor note.md, *A770 at 210 W: the B580 lessons retried*). With Case 5.7 (the fold16 / wrap message blocks staged in SLM, the register room spent on that double-buffered A; default on XeHPG since 2026-11-02): fused **116.9 TMAC/s** vs 115.8 with the register accumulators, interleaved 70 s runs at the same 1910 MHz / 209.5 W, separate 112.5 vs 112.3; cooperative audit clean on 16.7M tiles (gemm_xor note.md, *Case 5.7*). UHD 770 (catalog-30): 1.35 TMAC/s. Mock shares verify on both GPUs in both
jackpot modes. Arc B580 (2026-11-01, 2048×2048-tile panels): **94.5 TMAC/s** sustained fused, 94.2 separate (two alternating rounds; the in-kernel hash costs about what the jackpot pass does) with the Xe2 family kernel, 95.3 fused / 96.0 separate after the A prefetch (70 s mock runs later the same day, not an interleaved comparison), 86.9 with the catalog-915 fallback (`CASE5_PREFER=0`); the card runs power-capped at about 2.6 GHz under this load (gemm_xor note.md). Mock shares verify on the B580. Since 2026-11-19 the fused jackpot uses 4096×4096-tile panels (65536² GEMM) on every XMX card: it allocates no `tile_xor` buffer, so the 12 GiB check that kept the B580 (12 GB, reported just under 12 GiB) on 2048×2048 applies only to the separate jackpot. B580 mock scan 103.29 → 103.69 TMAC/s (+0.4%, 3 alternating rounds); coop audit clean at the larger panels (302M tiles). Proofs exist only for contiguous 4×8, 4×64, 8×8, 8×16 and 16×16 hash tiles
(`cp_contiguous_tile_layout_for_shape`), so kernel selection skips candidates whose hash tile is
anything else (`case5_ngen::set_hash_tile_filter`; `CASE5_DEBUG_SELECT=1` shows "has no proof layout").
Before this guard, `--onednn-layout NT` on XeHPG picked catalog-323 (8×4 tiles), whose shares could not
be proven (the proof side silently assumed 8×16); NT now runs catalog-330 (16×16 tiles, about 1.0 s per
attempt instead of 17.5) and NN catalog-292 (1.5 s instead of 3.1), and both verify. Non-TN layouts
remain diagnostics: only TN gets the family kernels.

## Matrix preparation (per attempt)

See [docs/prep.md](../../docs/prep.md) for the full write-up, including PR #27.

### Constant-64 operands (default since 2026-11-15)

The committed signal matrices are constant: B is 64 everywhere, and A is 64 in all of its m scanned
rows plus **one dummy row** (row m, so the proof's A has m + 1 rows). The dummy row gets K fresh random
values in [-64, 63] every attempt (`ocl_gen_random_matrix` over a K-byte buffer, from the attempt seed);
that changes A's commitment and so A's noise seed, which is what the row pokes did before. The GEMM never
reads the dummy row and no tile can contain it, so every operand byte the GEMM sees is 64 + noise, in
[1, 127]. The GEMM is built for **u8 x u8** (same results on [1, 127]).

Why: Arc power under the cap depends on the operand bytes. With both operands 64 + noise every product is
positive and bit 7 never toggles; at the same power the card clocks higher (gemm_xor note.md, "Constant
matrix 64": A770 +8..10%, B580 +5% at the power cap; u8 instead of s8 is another +1.5% on the B580).

How (no signal A buffer at all):
- Commitments hash the constant without a buffer: `ocl_keyed_chunk_roots_fill` (cp_ocl_merkle.cl) treats
  bytes below `fill_end` as the constant and reads the rest from a small buffer. B (all 64) is hashed once
  per job; its root gives B's noise seed (`pearl_b_noise_seed_from_root`) and its sub-roots go into the share
  witness. A is hashed in full on the first attempt of a job, then only the dummy row's 256-chunk group.
  A one-time self-test compares the fill path with the host BLAKE3 digest of the same bytes.
- Noisy matrices: the packed A and B kernels add the constant instead of reading a signal
  (`sig_from_buf = 0` / `sig_const = 0x40404040`), so the mode needs the packed layouts (A770 and B580
  family kernels); other kernels fall back to the zero-B mode with a message.
- Share witness: A blocks and B^T blocks are synthesized on the host (64s; the dummy row from its buffer),
  sub-roots and roots come from the GPU commitments. `cp_worker_proof_rows()` gives the share queue m + 1.
- zk-pow accepts any m (no divisibility rule; tiles must only lie inside the matrix) and signal values in
  [-64, 64], so the constant 64 is legal.

`CP_ONEDNN_CONST64=0` restores the zero-B / row-poke mode described below. Tested 2026-11-15 on the A770
and B580: mock shares verify, `CP_OCL_PREP_CHECK=1` (self-test, noise, seeds, incremental commitment) and
`CASE5_COOP_AUDIT=1` (every tile of the u8 GEMM recomputed on the host) clean.

Miner throughput, 75 s `--mock --mock-diff 80` runs, attempts after the first 20 s, 2 interleaved rounds
(A770 at a 140 W Sysman limit, B580 at ~99 W; fused jackpot):

| | constant-64 | zero B (`CP_ONEDNN_CONST64=0`) | |
|---|---:|---:|---:|
| A770 end-to-end TMAC/s (clock) | 90.3 (1459 MHz) | 84.2 (1360 MHz) | +7.2% |
| B580 end-to-end TMAC/s (clock) | 82.8 (2198 MHz) | 77.5 (2053 MHz) | +6.7% |

Same power in both modes: the gain is clock. At a 210 W limit the A770 runs near its 2000 MHz ceiling, so
expect much less there (about +2% by the harness measurements).

### Zero B and row pokes (`CP_ONEDNN_CONST64=0`, OpenCL backend)

Per nonce the GPU builds the noisy A (131072 x 4096, 512 MB). The random signal A_sig starts as
zeros (`clEnqueueFillBuffer`) and is hashed in full once; every nonce replaces one random row (the values
the full generator `ocl_gen_random_matrix16` gives that row for the nonce's seed, run over just that row) and
updates the BLAKE3 Merkle commitment incrementally: the row's 256-chunk group is rehashed by one work
group of the same kernel and the stored subroots are reduced again (`CP_OCL_PREP_ROWPOKE=0` restores the
full regeneration; a new job key triggers one full rehash since the hash is keyed). Then 128 uniform
noise bytes per row (`ocl_uniform_rows_b3`: one keyed
single-block BLAKE3 per 32-byte block, words in registers) and the noisy matrix
(`ocl_noisy_matrix_rowmajor_sg`: one 32-lane sub-group per row, 4 consecutive k per lane so an
instruction touches 128 contiguous bytes, 8 units in flight, the row's noise bytes in local memory).
A770 per attempt: row update 0.2 ms (was 4.3 for the full generation), commitment 0.7 ms (was 2.8),
uniform rows 0.3 ms (was 8.7 with the byte-array hash), noise 3.0 ms (was 6.1: the 16-byte-per-lane
access pattern alone cost 5.5 ms as a plain copy); prep 4 ms (was 22) of a 0.694 s attempt, so
end-to-end is 101.4 TMAC/s against about 102 scan-only. `CP_OCL_PREP_CHECK=1` also recomputes the full
commitment every nonce and compares roots. Both new kernels are checked byte for byte against
the simple per-row kernels with `CP_OCL_PREP_CHECK=1`; `CP_OCL_PREP_TIMING=1` prints the split;
`CP_OCL_PREP_UROWS_B3=0` / `CP_OCL_PREP_SG=0` restore the previous kernels;
`CP_OCL_PREP_DEFS="-DNSG_KPL=16 -DNSG_UNROLL=1 -DNSG_SLM_TABLE=0 -DNSG_DIAG=1"` passes build options
to the prep kernels for experiments (the `NSG_*` defines select the noise kernel's decomposition;
`NSG_DIAG` variants produce wrong output and are for timing only). The OpenCL backend shares
the signal update, commitment and uniform-rows steps but has its own prepack noise kernel (A770 via
OpenCL: prep 11 -> 4 ms of a 1.06 s attempt at 65536^2). The sub-group noise kernel is compiled only
where `cl_intel_subgroups` exists; other devices (the GTX 1070's OpenCL) keep the work-group kernel.

## Debug environment variables

All debug hooks read the env **once** at first use (`static` init). Unset or `=0` disables them with negligible runtime cost (one branch per call site).

### tile_xor coverage (mining panels)

| Variable | Default | Effect |
|----------|---------|--------|
| `CASE5_DEBUG_TILE_XOR_ZEROS` | off | `1` — after each GEMM panel, read back `tile_xor` before jackpot and log panels where many tiles are all-zero (incomplete GEMM coverage). Non-fused path only. |
| `CASE5_DEBUG_TILE_XOR_ZERO_WARN_PCT` | `1.0` | Warn when empty-tile fraction ≥ this percent. |
| `CASE5_DEBUG_TILE_XOR_ZERO_MAX_LOG` | `16` | Cap `SUSPICIOUS` log lines per run (`0` = unlimited). |

Example (PowerShell):

```powershell
$env:CASE5_DEBUG_TILE_XOR_ZEROS = "1"
$env:CASE5_DEBUG_TILE_XOR_ZERO_WARN_PCT = "1.0"
```

### tile_xor dump (full readback)

| Variable | Default | Effect |
|----------|---------|--------|
| `CASE5_DUMP_TILE_XOR` | off | `1` — print `tile_xor` grid after readback (used by gemm_xor-style verify tooling; not wired on every CPPminer path). |
| `CASE5_DUMP_TILE_XOR_VERBOSE` | off | `1` — also list every non-zero `(ms, lr, lc, idx)`. |

### Kernel launch / catalog

| Variable | Default | Effect |
|----------|---------|--------|
| `CASE5_DEBUG_LAUNCH` | off | `1` — log walk-order args passed to the kernel (`group_count_m/n`, boustrophedon slice, etc.) on each `bind_case5_kernel_args`, with where the slice pair came from. |
| `CASE5_BSLICE_SCALE` | `1.75` on XMX (A770, B580), `1` otherwise | Scale of the boustrophedon m-slice target over gemmstone's (A770: 10 m-groups instead of 6; B580: 8, and the B580 family kernel uses the boustrophedon walk instead of Hilbert). Taller slices save power, which the power cap turns into clock. `1` = gemmstone's walk. Grids sliced along n are never scaled. |
| `CASE5_BSLICE` / `CASE5_BTHRESH` | derived | Override the boustrophedon slice / threshold (tuning; the threshold stays the derived one unless set). Every pair is replayed on the host before launch (`case5_walk.hpp`); a pair that maps work groups twice or off the grid is refused with a warning and the default runs. |
| `CASE5_DEBUG_SELECT` | off | `1` — log each catalog candidate tried during JIT kernel build. |
| `CASE5_DEBUG_RANK` | off | `1` — print gemmstone's own catalog ranking for the problem (top 15, model score = predicted time, lower ranks first), before the miner reorders candidates. |

### Host/device transfers (scan stalls)

On the Arc A770 (Windows driver), `clEnqueueWriteBuffer` occasionally sleeps about 70 s (40-100 s seen)
waiting on a GPU fence in `D3DKMTWaitForSynchronizationObjectFromCpu` (stack captured during a stall),
while the CPU and GPU sit idle; then it returns normally with correct data. The scan shows `0 MAC/s` or
a frozen percentage with a falling rate until it returns, which can coincide with the next pool job.
The fused scan makes about 25 small transfers per attempt (per-panel arguments into the found buffer,
the found-flag read, prep seeds and the row update), so it hit this about once per 325 attempts. Every
variant that still called the transfer API stalled sooner or later: read-only or read-write buffers,
staging through an `ALLOC_HOST_PTR` buffer, non-blocking writes followed by `clFinish`.

`OpenClContext::write_buffer` / `read_buffer` therefore move transfers of up to 64 KB on Intel discrete
GPUs without a transfer call: the bytes go through a 64 KB host USM block
(`cl_intel_unified_shared_memory`) and a one-line copy kernel, completed with `clFinish`. Result: 0
stalls in 2000 fused attempts (about 6 expected before), prep 6.0 to 5.3 ms, scan unchanged. A kernel
must not write a `CL_MEM_READ_ONLY` buffer or read a `CL_MEM_WRITE_ONLY` one, so the small buffers the
host writes or reads (`a_key_buf_`, `bound_buf_`, the prep's `d_job_key_` and `d_noise_seed_`, the
OpenCL backend's hit coordinates) are now `CL_MEM_READ_WRITE`. Other read-only or write-only buffers
and larger transfers (such as the witness read after a hit) still use the transfer calls.

| Variable | Default | Effect |
|----------|---------|--------|
| `CP_OCL_XFER_STAGE` | on for Intel discrete GPUs | `0` — transfer calls for everything (the stalling path); `1` — the kernel path on any device with USM. Shared with the OpenCL backend. |
| `CP_OCL_XFER_WATCH` | off | `<ms>` — log every transfer slower than `<ms>` with its path, size, offset, the buffer's size and flags (`[ocl] SLOW write 32 B @0 (buffer 32 B, flags 0x4): host 70.2 s`), and GPU timestamps when `CP_OCL_QUEUE_PROFILING=1`. |
| `CP_ONEDNN_PANEL_WATCH` | off | `<ms>` — log GEMM panels slower than `<ms>`, split into host enqueue time (including the per-panel argument writes) and queue wait, with the kernel's GPU timestamps when `CP_OCL_QUEUE_PROFILING=1`. |
| `CP_ONEDNN_PANEL_TRACE` | off | `1` (with `CP_OCL_QUEUE_PROFILING=1`) — one `[panel-trace]` stderr line per panel of the fused scan (pipelined or synchronous) with the GEMM's device start / end and the host times around it, for measuring the gaps between launches. 2026-11-19, mock mining, synchronous loop: B580 1.06 ms, A770 1.34 ms, UHD 770 0.95 ms of GPU idle per panel boundary (the found-flag read and the two resets are each a copy kernel the host waits on, plus `clFinish`; profiling and the trace's own waits inflate this: the UHD 770's attempt took 48.40 s traced, 48.21 s untraced); pipelined 0.16 / 0.03 / 0.014 ms. The attempt boundary stays 6.1 / 5.7 / 27 ms (the host's per-attempt prep is 4 / 4 / 26 ms of it). The per-attempt A prep prints `[prep-trace]` (each kernel's device start / end) and `[prep-host]` lines too. Attempt boundary, traced (2026-11-19): B580 7.9 ms = 4.4 ms of prep kernels (the packed-A rebuild 4.2 ms, the rest 0.2 ms) + 1.6 ms GPU idle before the prep (scan teardown, progress-thread join, log, mining loop) + 1.6 ms after it (the prep's clFinish, scan setup with a blocking flag reset); A770 6.7 ms = 3.5 + 1.3 + 1.7 (+ 0.16 ms for `gen_random`'s clFinish). Untraced boundaries are ~6.1 / ~5.5 ms, so the idle part is ~2 ms per attempt (~0.3%). The rebuild is near the copy ceiling measured in docs/prep.md. |

### Kernel JIT (advanced)

| Variable | Default | Effect |
|----------|---------|--------|
| `CASE5_XOR_SPLIT` | `both` | XOR sub-tile split at **kernel build**: `both`/`2d`, `vertical`, `native`/`none`/`off`/`0`. See `CASE5_XOR_TILE.md` in gemm_xor. |
| `CASE5_XOR_SLM_FAST` | on | `0` — disable SLM fast path in tile_xor JIT (only if SLM staging enabled in build). |
| `CASE5_XOR_SLM_DEBUG_SPATIAL` | off | Set to any value — extra stderr from spatial-id store path inside generated kernel. |
| `CASE5_XOR_LINE_IDX` | on (64-byte GRFs) | Interleaved fold on Xe2: each milestone's scalar goes into its line slot through an `a0`-indirect write instead of rotating every line buffer by one dword, which also drops the line buffer's pad register; the 32×64 Xe2 kernel is one register short without it. `0` — rotating update (the Xe2 family kernel then falls through to catalog-915). |
| `CASE5_XOR_ACC_SLM` | off | Case 5.7: on the interleaved fold16 / fused paths the completed 16-milestone line block of every sub-tile is stored to SLM (one 64-byte block store per sub-tile every 16 milestones, through the idle fast-store header) and the 16-word message is folded from SLM after the k loop, in registers the finished C tile has released; the fold16 accumulators then cost no registers in the loop. It was the XeHPG default from 2026-11-02 to 2026-11-10, when the untiled packed A needed the freed registers for its second buffer; with the tiled packed A the double buffer fits without it and the A770 fused scan is faster without the staging (119.2 vs 118.7 TMAC/s). `1` — stage the blocks (both cards). Scan tag `+slmAcc`. |
| `CASE5_JACKPOT_COOP` | on | `0` — `--fused-jackpot` uses the wrap-GRF fused path (as on Gen12LP) instead of the XMX in-kernel SIMD-N epilogue. |
| `CASE5_JACKPOT_ARGBUF` | on | Wrap-GRF fused jackpot with the SIMD-N judge: key, bound, tile bases and tile count come from the found buffer (the cooperative path's layout, written by the host) instead of kernel arguments, and their registers are released before the Case 5 prologue, so the k loop allocates exactly as in the separate jackpot (Xe-LPG kernel: A operands at r26 in both modes, no padding rebuild). `0` — kernel arguments. |
| `CASE5_REG_PAD` | on | XeHPG kernels without XMX (Xe-LPG): when gemmstone's register allocation puts a dp4a A/B operand block on an odd GRF (the slow placement; the fused jackpot's extra arguments caused it on the Xe-LPG kernel), the kernel is rebuilt once with that register reserved so the block starts on an even GRF. A770 with the Xe-LPG strategy, fused attempt 2.97 → 2.54 s at 256×256-tile panels (the rest of the gap to separate is one host round trip per 2 ms panel at the 256×256 default; with `--row-period-batch 1024 --batch-size 1024` both run 2.26 s). `0` — off. `CASE5_DEBUG_SELECT=1` logs the rebuild, `CASE5_DEBUG_RA=1` prints the operand allocation. |
| `CASE5_SEPARATE_WRAP` | on | Separate jackpot on kernels without the XMX interleaved fold (Gen12LP, Xe-LPG): the milestones are folded into the 16-word jackpot message in registers (rotl 13, xor into word ms % 16, as in the fused path) and written once per tile, so the jackpot kernel only hashes (scan tag `igemm+wrapGRF+msg16+GPUjackpot`). `0` — one global store per hash tile and milestone in the k loop (the old path); the register fold won in gemm_xor once a thread holds two or more hash tiles (UHD 770 entry 24, Xe-LPG). |
| `CASE5_JACKPOT_SIMDN` | on | Wrap-GRF fused path (Gen12LP, e.g. UHD 770): each thread hashes its N logical tiles (any M x N sub-tile grid with 2..8 tiles: UHD 770 1x2, Xe-LPG 2x2) in one N-lane BLAKE3 compression with a branchless lane compare, and only winning lanes write the found buffer. `0` — the older per-tile SIMD1 judge (one compression and one found-buffer atomic per tile). UHD 770 fused attempt 49.45 → 48.44 s; first shares identical to the separate jackpot on fixed seeds. |
| `CASE5_COOP_AUDIT` | off | `1` — the cooperative kernel also writes every tile's digest and message into the found buffer and the host recomputes every digest after each panel (`[coop audit] ... mismatch=0 unwritten=0`); use small panels (`--row-period-batch 512 --batch-size 512`). |
| `CASE5_A_PACKED` | on (family kernels) | `0` — row-major A (A770: gathered A loads, about 7% slower; UHD 770: the family kernel is skipped, catalog entry 30 runs); `1` — force packed A onto every candidate, panel = unroll M, with `CASE5_A_CP=<crosspack>` (default 4; the prep writes crosspack 4 and panels up to 64 rows). |
| `CASE5_A_TILE` | family kernel's tile | Packed A tiled inside its panel (gemmstone `A4#r,c`, written by the GPU prep and the host fallback): A770 8x32, B580 16x32 since 2026-11-10 (the loads land in dpas operand order; A770 the double-buffered `sB32x2` then fits every path; fused scan A770 116.5 -> 119.2, B580 see below). `r,c` overrides, `0,0` — untiled (the old layout; on the A770 the double-buffered strategy then runs out of registers). Tiles wider than the strategy's k load are refused. |
| `CASE5_B_PACKED` | on (family kernels) | `0` — column-major B (A770 about 4% slower; UHD 770: catalog entry 30 runs); `1` — force packed B onto every candidate (panel = unroll N) with `CASE5_B_CP=<crosspack>` (default 32) and `CASE5_B_TILE=r,c`. |
| `CASE5_COOP_OWN` | on | `0` — SLM variant of the fused epilogue: every thread parks its messages in the k loop's dead SLM, one barrier, and 16 threads hash 8 tiles each as SIMD8 (`CASE5_COOP_LANES=16`: 8 threads, SIMD16). Same speed as the default; kept for comparison. The default (own tiles) cannot be combined with `CASE5_COOP_SKIP=2`. |
| `CASE5_COOP_ADD3` | on | `0` — the cooperative BLAKE3 computes `a + b + m` with two `add`s instead of one `add3` (A/B timing; no measurable difference). |
| `CASE5_COOP_SKIP` | `0` | Timing only (no shares): bit 1 skips the whole cooperative epilogue, bit 2 the hashing, bit 4 the stores. |
| `CASE5_SLM_PAD` | unset | Timing only: bytes added to (or, negative, removed from) the kernel's SLM allocation. The A770 loses about a quarter of its GEMM throughput above 16 KB. |
| `CASE5_DEBUG_RA` | off | `1` — print the number of free GRFs at the main generator phases (`2` also a free-register map before the k loop); for "Insufficient registers" diagnosis. |

### Related (not debug)

Layout: `CASE5_GEMM_LAYOUT`, `CASE5_A_LAYOUT`, `CASE5_B_LAYOUT` (see **Run** above). Fused jackpot test key: `CASE5_BLAKE3_KEY` (hex).


## Layout

```
src/onednn/
  cp_onednn_worker.*          miner worker (zero-B, scan loop)
  case33_gemm_onednn.*        gemmstone OpenCL GEMM + host jackpot
  case5_ngen_gemm.*           JIT build + HW dispatch
  case5_gemm_launch.*         kernel args + walk order
  case5_walk.hpp              boustrophedon walk arithmetic (slice derivation, host replay of the decode)
  case5_kernel_select.*       catalog selection + pearl tile filters
  case5_generator.cpp         gemmstone TU (patched pieces)
  case5_catalog.cpp           embedded kernel.db
  case5_patches/              gemmstone/ngen overlays (edit here only; applied by prepare script)
  prepare_onednn_deps.bat
  third_party/                ngen, gemmstone (generated — do not edit)
../../third_party/onednn-src   oneDNN checkout (after prepare)
```

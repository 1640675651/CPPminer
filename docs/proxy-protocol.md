# Proxy backend and remote worker protocol v1

The `proxy` backend lets small devices (an SG2002 board's NPU, another PC, a phone) mine Pearl INT8 for one CPPminer instance. CPPminer keeps the pool session, prepares each attempt's signal and noise seeds, hands tile ranges to the workers over TCP, and builds, verifies and submits the proof for every hit a worker reports. Workers never see the wallet or the pool, and nothing they send is submitted without passing the local proof verifier.

## Using it

Host (the PC with the pool connection):

```sh
cppminer --backend proxy --pool HOST:PORT --wallet WALLET [--proxy-listen 0.0.0.0:41381] [--m 2048 --n 2048]
cppminer --backend proxy --mock          # offline: mine until the first share verifies
```

- `--proxy-listen [ADDR:]PORT`: listen address, default `0.0.0.0:41381`. The link is unauthenticated: keep it on a private network (USB network, LAN) or tunnel it.
- Each worker chooses its own attempt shape: a worker that asks for `m` x `n` in its `hello` mines attempts of that size, so workers of different sizes (an SG2002 at 4096 x 4096, a CPU at 2048 x 2048) share one host and one pool job. A worker that asks for nothing gets the host's `--m` x `--n` (default 2048 x 2048 for this backend). Shapes are multiples of 128; `--proxy-max-m M` caps the height a worker may ask for (default max(`--m`, 16384); it sizes the host's signal A buffer, 4 MiB per 1024 rows). A hit is proven at the shape of the attempt it came from.
- By default every worker gets whole attempts of its own; `--proxy-chunk N` caps an assignment at N 16x16 tiles, and a worker can cap it itself with `max_units`.
- Two signal profiles (below): `const64` (A and B are 64 plus noise; the default whenever a worker offers it first) and `sparse1` (one random row of A, zero B). The host takes the first profile in the worker's `hello` list that it accepts; `--proxy-profile any|const64|sparse1` restricts what the host accepts (default `any`). Workers of both profiles can share one host.
- A worker that answers `unsupported` gets half the range next time; three failures in a row and the host stops using it. A disconnect puts its unfinished range back in the queue.

CPPminer as a worker (any machine with the CPU backend):

```sh
cppminer --proxy-worker HOST[:PORT] [--m M --n N] [--threads N] [--simd ...]
```

With `--m` / `--n` the worker asks the host for that attempt shape; without them it takes the host's. It offers `const64` then `sparse1`; `--proxy-profile const64` or `sparse1` offers only that one.

It reconnects every few seconds while the host is unreachable. In this version the worker scans with the CPU engine and computes the whole attempt even when it was given a smaller range.

The SG2002 NPU worker is a separate program that speaks the same protocol.

## Transport and messages


The worker opens a TCP connection to a configured host and port. One UTF-8 JSON object per LF-terminated line, maximum 16 KiB including LF. Each side buffers until LF and handles multiple lines in one read. Hex fields use lowercase digits, fixed lengths and no prefix. Identifiers are opaque 32-hex-digit strings assigned by the PC. Numeric fields are unsigned 32-bit JSON integers unless a profile uses a named byte-string encoding. Receivers ignore unknown optional fields. Unknown message types, duplicate keys, oversized lines or malformed required fields end the session. The initial deployment assumes a trusted, private worker link such as the board’s USB network. For an untrusted network, run the stream over an authenticated transport. [JSON syntax](https://www.rfc-editor.org/rfc/rfc8259)

| Message | Sender | Required fields and meaning |
|---|---|---|
| `hello` | Worker | `versions`: supported wire versions. `profiles`: supported profile strings. Optional `max_units` gives the largest assignment the worker accepts. Optional `m` and `n` (both or neither) ask for that attempt shape; without them the PC chooses. |
| `welcome` | PC | `version`, `profile`, and `m`, `n`: the attempt shape the PC will use for every `work` on this connection (the requested one, or the PC's default). Select one advertised combination for this connection. |
| `work` | PC | `job`, `attempt`, `work`, `first`, `count`, `params`. Scan the units in the half-open range starting at `first` with length `count > 0`. The profile defines each unit and its parameters. |
| `hit` | Worker | `work`, `unit`. Emit promptly for each qualifying unit, in any order. The worker continues scanning. A profile may define additional candidate fields. |
| `done` | Worker | `work`, `status`, `prefix`. Exactly one terminal response for a live assignment. Status is `complete`, `cancelled`, `unsupported` or `failed`. Optional `detail` is human-readable. |
| `cancel` | PC | `work`. Stop at the next bounded batch boundary and send `done`. A cancel crossing a previously sent `done` is harmless. |
| `error` | Either | `code` and optional `detail`, followed by connection close. Use `no_match` for incompatible negotiation, `bad_shape` for a requested `m` / `n` the PC cannot serve (not a multiple of 128, over its limits), `bad_frame` for malformed messages, `bad_state` for a session state violation. |

Shape negotiation is optional on both sides. A worker that asked for a shape and gets a `welcome` without `m` / `n` is talking to a PC that predates it; that PC picks the shape, carried in each `work`'s `params` as always. A worker that cannot accept the PC's choice ends the session with `no_match`.

Only one assignment is active per connection. A worker may advertise multiple profiles available with v1. The PC can serve many workers concurrently and choose batch sizes per worker. Each `work` frame is self-contained within the negotiated profile. A device can drop all cached job data on reconnect. Use `done/unsupported` with prefix zero for a structurally valid assignment whose dimensions exceed local capacity. The PC can try a smaller assignment or another worker.

### Assignment ownership

- **Job** identifies an immutable pool context, including header, certificate version, layout and target revision. The PC creates a new ID whenever any of these change. **Attempt** identifies reproducible signal inputs under that job. **Work** identifies one assignment on one connection. The scheduler gives concurrent workers disjoint ranges within the same attempt or distinct signal seeds for separate attempts. Retries get a fresh work ID and preserve the job, attempt and input parameters.
- **Progress** is a contiguous prefix. A prefix of `p` means all units in `[first, first+p)` were tested and all their hits were sent before `done`. A complete scan has `prefix=count`. Out-of-order execution is fine. On a partial scan the PC may reschedule the suffix. Check `0 ≤ prefix ≤ count`, containment and range sums using wide arithmetic.
- **Loss and cancellation.** A disconnect or host-side timeout with no terminal frame leaves the range unconfirmed. A current job can reissue that range. Reconnect always starts with `hello`. The host retires old assignments before reassignment, drops hits from retired work or obsolete jobs, and deduplicates candidates by `(job, attempt, unit)` across valid retries. Account completed coverage once. Choose a bounded assignment duration so slow workers respond to new pool jobs.
- **Share validity.** The PC range-checks the returned unit and reconstructs the candidate from retained job and attempt data. It builds and verifies the proof against the original pool target and checks the job is still acceptable before submitting. Worker messages cannot select the pool, wallet, target or proof inputs used by the PC.

## First profile: `pearl-int8-contig16-sparse1-v1`

This profile selects standard dense INT8 Pearl, certificate version 3, K=4096, rank=128, aligned contiguous 16×16 tiles, all-zero signal Bᵀ and one reproducible random signal row in A. `params` has these required fields:

| Field | Encoding | Meaning |
|---|---|---|
| `m`, `n`, `cert` | JSON integers | Positive full signal dimensions divisible by 16 and accepted by CPPminer's proof path. `cert=3`. Count tiles using the full dimensions even when scanning one range. |
| `signal_seed` | 8 bytes, hex in byte order | Seed for CPPminer's existing `pearl_fill_random_a_row`. Interpret the eight decoded bytes as little-endian u64. Begin each attempt with all-zero A. |
| `a_noise`, `b_noise` | 32 bytes each, hex in byte order | Final certificate-v3 noise seeds calculated on the PC from the job key and signal commitments. The A seed also keys the jackpot hash. |
| `bound_be` | 32-byte big-endian unsigned integer, hex | Effective scan threshold, already scaled for the selected profile. Interpret the 32 raw digest bytes as a little-endian unsigned integer. A hit satisfies `digest ≤ bound`, including equality. |

**PC preparation.** Retain the 76-byte header and the unscaled pool target. Use CPPminer's 52-byte `PEARL_CONTIGUOUS_16x16_CONFIG` and its version-3 commitment derivation, including the dimension-specific salts. The signal generator starts with fresh zero matrices each attempt, applies `pearl_fill_random_a_row` once and leaves Bᵀ zero. The PC keeps the 8-byte seed or the resulting row until proof completion. Compute the effective threshold once using the host's target-scaling code and reject overflow. For this profile the factor is 16 × 16 × (4096 / 128) × 128 = 1,048,576. Only the scaled value crosses the wire. [Signal generation, configuration and seed derivation](https://github.com/1640675651/CPPminer/blob/e9502ee8364b8ac7d87adbb25bfca38c8e323109/src/common/cp_noise.c) · [Target and proof verification](https://github.com/1640675651/CPPminer/blob/e9502ee8364b8ac7d87adbb25bfca38c8e323109/rust/cp-proof-ffi/src/verify.rs)

**Worker calculation.** A unit is the absolute row-major tile ordinal. Its top-left matrix coordinates are `row = 16 * (unit // (n/16))` and `column = 16 * (unit % (n/16))`. Require `first + count ≤ (m/16)*(n/16)` and each unit to fit the wire integer. Reconstruct the signal row, generate noise from the supplied seeds, and run signed INT8 multiplication. Every 128 products XOR the 256 cumulative INT32 cells. For checkpoint `s=0..31`, update one of 16 zero-initialized 32-bit words with `msg[s%16] = rotl32(msg[s%16],13) XOR checkpoint[s]`. Serialize the 16 words little-endian, hash them with BLAKE3 keyed by `a_noise`, and compare with `bound_be`. Device model, panel packing, internal order and native kernels are local choices. [CPPminer jackpot reference](https://github.com/1640675651/CPPminer/blob/e9502ee8364b8ac7d87adbb25bfca38c8e323109/src/cpu/cp_jackpot.hpp)

**In CPPminer.** `src/proxy/cp_proxy_host.cpp` sits behind `cp_worker_begin_job` and `cp_worker_mine_attempt`. It keeps one signal and commitment state per worker shape (signal A and its hash for m, the zero-B^T noise seed for n), all reset when the pool job changes, and every live attempt's 8-byte seed; when a hit arrives it writes that attempt's row into the signal buffer the share queue proves from (B^T is all zero and proven without a buffer), returns the tile's row and column to the miner loop and reports the attempt's shape (`cp_worker_hit_shape`) so the proof is built at that `m` x `n`. Without a hit the call returns once an attempt's worth of tiles has been confirmed, or after 2 s, so hashrate and dev-fee accounting count confirmed `done` prefixes only. A new pool job, a new target or a cancelled job gets a new job ID: every live assignment is cancelled, and hits for the old ID are dropped. When the miner loop leaves a job for any reason (dev-fee wallet switch, pool reconnect, stop) it calls `cp_worker_end_job`, which cancels all live assignments at once, so workers do not keep scanning work that can no longer be submitted while the next pool session connects. Every 10 s the host prints one line per connected worker: address, agent string, attempt shape, rate over the last 30 s (confirmed tiles x 16x16x4096 MAC), tiles, hits and state (scanning / idle / disabled), plus the total and whether the current job is a user or dev-fee job. Hits are deduplicated by (job, attempt, unit) and must fall inside the reporting worker's live assignment. The worker side, `src/proxy/cp_proxy_worker.cpp`, runs the CPU engine through `cp_cpu_worker_scan_remote`.

## Second profile: `pearl-int8-contig16-const64-v1`

Same job, units, checkpoints, jackpot hash and bound as `sparse1`; only the signal matrices differ. It follows the constant-64 mode of CPPminer's oneDNN backend: with both operands 64 + noise, every value the GEMM reads is in [1, 127], so a device can run an unsigned or signed INT8 GEMM without offsets or compensation, and operand bits that never flip can let power-limited hardware clock higher.

- **Signal.** A has m + 1 rows: rows 0 .. m-1 are all 64, row m (the dummy row) holds K fresh values in [-64, 63] each attempt. Bᵀ is n x K, all 64. Signal values of 64 are legal (Pearl accepts [-64, 64]). The dummy row lies outside every tile, so workers never read it; it exists only to change A's commitment, and so `a_noise`, every attempt.
- **`params`.** `m`, `n`, `cert`, `a_noise`, `b_noise`, `bound_be` as in `sparse1`; there is no `signal_seed`. A worker ignores one if present. `m` and `n` are the scanned dimensions; the proof's A has `m + 1` rows.
- **Worker calculation.** For rows 0 .. m-1, A = 64 + noise from `a_noise`; for every column, B = 64 + noise from `b_noise`. Noise depends only on the row or column index, so these rows match the host's (m + 1)-row A. The rest is the `sparse1` calculation.
- **PC preparation.** Per job and shape: the keyed digest of the all-64 Bᵀ (n x K) gives `b_noise`. Per attempt: a fresh 8-byte seed, the dummy row = `pearl_fill_random_a_row(seed, 8, 1, K)` (a one-row matrix, so the values do not depend on m) written at row m, the (m + 1) x K A rehashed incrementally (only the dummy row changes), and `a_noise` from that hash with m + 1 rows. A hit is proven at m + 1 rows with the all-64 Bᵀ.
- **In CPPminer.** The host keeps one state per (m, n, profile). Each const64 shape holds its all-64 Bᵀ until shutdown, and a const64 hit hands it to the share queue (`CpShareHit.bt_shared`); the host signal A buffer has one row more than `--proxy-max-m` for the dummy row. The CPU worker (`cp_cpu_worker_scan_remote` with `const64`) builds 64 + noise for both operands and scans them with the raw u8s8 kernels (no +128 offset or compensation, docs/simd.md).

## Conformance

[`proxy/example.ndjson`](proxy/example.ndjson) is a complete five-frame exchange for a 32x32 job: the worker is assigned tiles 1-3 and tile 3 (row 16, column 16) is the only hit. [`proxy/expected.json`](proxy/expected.json) holds the host-side values (header, configuration, pool target, checkpoints, transcripts, digests). A worker fed the third line must answer with lines four and five. [`proxy/conformance.py`](proxy/conformance.py) recomputes that fixture from first principles (NumPy and blake3; `--proof-lib` also builds and verifies the proof with CPPminer's `cp-proof-ffi`), and [`proxy/wire_test.py`](proxy/wire_test.py) is a minimal reference host and worker that exchange it over TCP. `workers/sg2002/test_peer.py` and `bench_peer.py` use this directory as their `--reference`.

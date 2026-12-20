# CPPminer worker for Sophgo SG2002

This worker connects to a CPPminer proxy host over TCP. The host supplies the seeds, inclusive scan threshold and tile range. The board generates noisy operands in bounded TPU-mapped buffers, computes and folds all 32 checkpoints on the SG2002 NPU, hashes each assigned tile on its CPU and returns qualifying tile ordinals. The PC owns proof construction and pool submission. [Wire protocol](../../docs/proxy-protocol.md) · [Reference host, worker and fixture](../../docs/proxy/)

## Run on the LicheeRV Nano

```sh
cd /root/pearl-worker
LD_LIBRARY_PATH=/usr/bin/lib ./sg2002-worker HOST PORT
```

Use the PC’s address and its proxy listening port. The worker reconnects after a disconnect. Append `--one-session` for tests that should end when the host closes. Stop a foreground worker with Ctrl-C. Each completed assignment prints its status, tile prefix, hit count and board-side elapsed time.

By default (`--proxy-profile any`), the board offers these profiles in order and prints the selected one on connection.

- `const64` (`pearl-int8-contig16-const64-v1`) uses 64 plus noise for both operands. Every value fits in signed INT8 (1 through 127). The host keeps the extra signal row outside the scan and sends only the two noise seeds.
- `sparse1` (`pearl-int8-contig16-sparse1-v1`) regenerates a single signal row in A using `signal_seed`. Older hosts select this profile.

Use `--proxy-profile const64` or `--proxy-profile sparse1` on the worker to require that profile. A host and worker with no common profile reject the connection.

To select the matrix size on the board, add both dimensions, for example
`./sg2002-worker HOST PORT --m 4096 --n 4096` with the same library path.
Use positive multiples of 128 within the host's limits. The worker checks
the host's reply and prints the negotiated dimensions. Omit both options
to use the host default, including with older v1 hosts. The board still
accepts at most 65,536 tiles per assignment, so larger matrices can be split
across assignments.

Fastest measured setting: `--m 16384 --n 4096` (120.9 GMAC/s on the board,
within the default host limits).

Over the board’s USB network the board is usually `10.80.2.1` and the PC `10.80.2.100`. If the board cannot reach a listener on the PC’s USB address (a host firewall often blocks it), tunnel through the SSH connection instead and let the worker connect to a PC loopback listener. With OpenSSH, run this from the PC with your board login:

```sh
ssh -o ExitOnForwardFailure=yes -R 127.0.0.1:41483:127.0.0.1:41381 USER@10.80.2.1 \
  'cd /root/pearl-worker && LD_LIBRARY_PATH=/usr/bin/lib ./sg2002-worker 127.0.0.1 41483 --one-session'
```

## Build

Use a RISC-V Linux musl C compiler compatible with the board firmware. This image provides the TPU runtime in `/usr/bin/lib` and has no native C compiler on its PATH. We cross-compiled on the PC and ran the resulting executable on the attached physical board. The build uses the Milk-V SG200x SDK, the portable C implementation of BLAKE3, and yyjson. [SDK revision](https://github.com/milkv-duo/tpu-sdk-sg200x/tree/6fa0d80a635db13b6b9dc061d68b8da0593b79f3) · [BLAKE3 1.8.2](https://github.com/BLAKE3-team/BLAKE3/tree/df610ddc3b93841ffc59a87e3da659a15910eb46/c) · [yyjson 0.10.0](https://github.com/ibireme/yyjson/tree/9ddba001a4ea88e93b46932e5c5b87b222e19a5f)

```sh
make CC=riscv64-unknown-linux-musl-gcc SDK=/path/to/tpu-sdk-sg200x \
  BLAKE3_C=/path/to/BLAKE3/c YYJSON_SRC=/path/to/yyjson/src \
  LDFLAGS='-Wl,--dynamic-linker=/lib/ld-musl-riscv64v0p7_xthead.so.1'
```

The installed binary was cross-compiled with Zig using `-O3 -target riscv64-linux-musl -mcpu=generic_rv64+m+a+f+d+c+xtheadbb+xtheadba+xtheadmemidx`. These CPU extensions accelerate packing and BLAKE3 on the SG2002. The C code also builds for generic RV64GC. The worker uses POSIX threads and links the board runtime dynamically.

The NPU scans 256 × 128 × 4096 blocks, up to four column blocks per submission. A spans eight rows of blocks in the cache and B spans up to 32 column panels, for up to 24 MiB of packed operands. If less device memory is available the worker uses fewer slots. While the NPU runs, the CPU prepares inputs and checks the preceding batch for hits. On a disconnect or cancellation the worker drains outstanding device reads before reusing any buffers. A fresh B seed invalidates all B panels. A profile change invalidates both caches even when the noise seeds are unchanged.

At 2048 × 2048 × 4096 the final worker measured **96.7 GMAC/s with a cold B cache** and **113.3 GMAC/s** as the median of five subsequent attempts with fresh A seeds. At 4096 × 4096 × 4096 it measured **112.9 cold and 118.7 GMAC/s warm**. The PC measured from sending the work frame through receiving the completion frame, including operand generation, scan, hashing and transport. It prepared commitments before these intervals.

## Test

`test_peer.py` is a PC-side test host. Its `--reference` directory is `docs/proxy` in this repository, which holds the v1 reference implementation (`conformance.py`, `wire_test.py`) and the wire fixture. It requires Python, NumPy and blake3. Provide CPPminer’s `cp-proof-ffi` shared library to run its independent proof verifier on the returned hit.

```sh
python test_peer.py --reference ../../docs/proxy --proof-lib /path/to/cp_proof_ffi.dll
```

Connect the board to that listener. The suite checks the published three-tile fixture, equality and minus-one thresholds, changed seeds, partial and multi-block leases, the maximum 32-bit tile ordinal, cache replacement across 33 B panels, unsupported work, cancellation before and during a scan, and reuse of the connection.

For `const64`, run `python test_peer.py --reference ../../docs/proxy --proxy-profile const64` and reconnect the board. This checks both sides of panel boundaries, changed noise keys, the last 32-bit tile, exact thresholds and an extra ignored signal seed. To test proof construction, use the offline mock host below with `--proxy-profile const64 --mock-diff 28`.

To time full worker attempts over the same connection, run the following on the PC and connect the board using the command above. Each complete assignment uses an all-zero threshold. The first assignment starts cold. Each subsequent assignment changes A and keeps B.

```sh
python bench_peer.py --reference ../../docs/proxy --size 2048 --attempts 6 --proxy-profile const64
```

Both Python listeners default to `sparse1` for compatibility with older workers. For the rate displayed by CPPminer itself, use its proxy host with an offline mock job. This command keeps the target difficult enough to measure several 30-second windows. Stop the host after recording the worker table. To exercise proof construction and verification, rerun with `--mock-diff 28`.

```sh
cppminer --algo pearl --backend proxy --proxy-listen 127.0.0.1:41381 --mock --mock-diff 1e18 --cert-version 3 --m 2048 --n 2048
```

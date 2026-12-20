"""Recompute the CPPminer proxy v1 wire example. Requires numpy and blake3.

python conformance.py                  # compare both checked-in files
python conformance.py --proof-lib DLL  # also call CPPminer's proof FFI
"""
import argparse
import ctypes as ct
import json
from pathlib import Path
import struct
import sys

from blake3 import blake3
import numpy as np

HERE = Path(__file__).resolve().parent
PROFILE = "pearl-int8-contig16-sparse1-v1"
M, N, K, R = 32, 32, 4096, 128
CONFIG = bytes.fromhex("0010000080000000000f00000000000f") + bytes(36)
HEADER = bytes(range(72)) + bytes.fromhex("ffff001d")
SEED = bytes.fromhex("0102030405060708")
JOB, ATTEMPT, WORK = (f"{i:032x}" for i in (1, 2, 3))
MASK64 = (1 << 64) - 1
GOLD = 0x9E3779B97F4A7C15


def h(data, key=None):
    return (blake3(data) if key is None else blake3(data, key=key)).digest()


def mix(x):
    x = (x + GOLD) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return x ^ (x >> 31)


def sparse_signal(seed, m):
    s = int.from_bytes(seed, "little")
    row = mix(s ^ 0xD1B54A32D192ED03) % m
    a = np.zeros((m, K), dtype=np.int8)
    for j in range(K):
        index = row * K + j
        a[row, j] = ((mix(s ^ ((index * GOLD) & MASK64)) >> 32) & 127) - 64
    return a, row


def noise_seed(job_or_b, raw_signal, job_key, dim, side):
    root = h(raw_signal, job_key)  # lengths here are multiples of 1024
    salt = h(b"pearl/cert-v3/noise-seed/" + side)
    bound_root = h(root + struct.pack("<I", dim) + bytes(28), salt)
    return h(job_or_b + bound_root)


def noisy(signal, seed, side):
    label = (side + b"_tensor").ljust(32, b"\0")

    def block(index, offset):
        msg = bytearray(32)
        struct.pack_into("<I", msg, offset, index + 1)
        return h(msg + label, seed)

    first, second = [], []
    for i in range(K // 8):
        for x in struct.unpack("<8I", block(i, 4)):
            p = x & (R - 1)
            first.append(p)
            second.append(p ^ (1 + (((R - 1) * x) >> 32)))
    rows = []
    for i, sigrow in enumerate(signal):
        buf = b"".join(block(i * (R // 32) + j, 0) for j in range(R // 32))
        vals = (np.frombuffer(buf, dtype=np.uint8).astype(np.int32) & 63) - 16
        rows.append(sigrow + vals[first] - vals[second])
    return np.stack(rows)


def scan_tiles(signal, n, a_seed, b_seed, first, count):
    a = noisy(signal, a_seed, b"A")
    b = noisy(np.zeros((n, K), dtype=np.int8), b_seed, b"B")
    tiles = []
    for ordinal in range(first, first + count):
        row, col = (ordinal // (n // 16)) * 16, (ordinal % (n // 16)) * 16
        acc = np.zeros((16, 16), dtype=np.int32)
        message = [0] * 16
        checkpoints = []
        for step in range(K // R):
            span = slice(step * R, (step + 1) * R)
            acc += a[row:row + 16, span] @ b[col:col + 16, span].T
            word = int(np.bitwise_xor.reduce(acc.view(np.uint32).ravel()))
            checkpoints.append(word)
            i = step % 16
            prev = message[i]
            message[i] = (((prev << 13) | (prev >> 19)) & 0xffffffff) ^ word
        transcript = struct.pack("<16I", *message)
        tiles.append(dict(tile=ordinal, row=row, col=col, first_xor=f"{checkpoints[0]:08x}",
                          last_xor=f"{checkpoints[-1]:08x}", transcript=transcript.hex(),
                          digest=h(transcript, a_seed).hex()))
    return tiles


def value(tile):
    return int.from_bytes(bytes.fromhex(tile["digest"]), "little")


def execute_work(work):
    """Fixture worker. Uses only the proposed work frame, with a small local size limit."""
    params = work["params"]
    m, n = params["m"], params["n"]
    first, count = work["first"], work["count"]
    if (work["type"] != "work" or params["cert"] != 3 or
        not all(isinstance(x, int) and 16 <= x <= 256 and x % 16 == 0 for x in (m, n)) or
        not (0 <= first and count >= 1 and first + count <= (m // 16) * (n // 16))):
        return [dict(type="done", work=work["work"], status="unsupported", prefix=0)]
    seed, a_seed, b_seed, bound = [bytes.fromhex(params[key]) for key in
                                  ("signal_seed", "a_noise", "b_noise", "bound_be")]
    if list(map(len, (seed, a_seed, b_seed, bound))) != [8, 32, 32, 32]:
        raise ValueError("invalid work parameters")
    signal, _ = sparse_signal(seed, m)
    limit = int.from_bytes(bound, "big")
    events = [dict(type="hit", work=work["work"], unit=t["tile"])
              for t in scan_tiles(signal, n, a_seed, b_seed, first, count) if value(t) <= limit]
    return events + [dict(type="done", work=work["work"], status="complete", prefix=count)]


def calculate():
    signal, sparse_row = sparse_signal(SEED, M)
    job_key = h(HEADER + CONFIG)
    bt = np.zeros((N, K), dtype=np.int8)
    b_seed = noise_seed(job_key, bt.tobytes(), job_key, N, b"B")
    a_seed = noise_seed(b_seed, signal.tobytes(), job_key, M, b"A")
    tiles = scan_tiles(signal, N, a_seed, b_seed, 1, 3)
    hit = min(tiles, key=value)
    factor = 16 * 16 * (K // R) * 128
    target = (value(hit) + factor - 1) // factor
    bound = target * factor
    assert bound < 1 << 256 and sum(value(t) <= bound for t in tiles) == 1
    ids = dict(job=JOB, attempt=ATTEMPT, work=WORK)
    frames = [
        dict(type="hello", versions=[1], profiles=[PROFILE]),
        dict(type="welcome", version=1, profile=PROFILE),
        dict(type="work", **ids, first=1, count=3,
             params=dict(m=M, n=N, cert=3, signal_seed=SEED.hex(), a_noise=a_seed.hex(),
                         b_noise=b_seed.hex(), bound_be=f"{bound:064x}")),
        dict(type="hit", work=WORK, unit=hit["tile"]),
        dict(type="done", work=WORK, status="complete", prefix=3),
    ]
    oracle = dict(header=HEADER.hex(), config=CONFIG.hex(), pool_target_be=f"{target:064x}",
                  job_key=job_key.hex(), sparse_row=sparse_row, tiles=tiles)
    return frames, oracle, signal


def check_proof(libpath, oracle, signal, hit):
    lib = ct.CDLL(str(Path(libpath).resolve()))
    ptr, size, integer = ct.c_void_p, ct.c_size_t, ct.c_int32
    build = lib.cp_proof_build
    build.argtypes = [ptr, size, ptr, size, ptr, ptr, *([integer] * 7), ptr, size, ptr, size]
    verify = lib.cp_proof_verify
    verify.argtypes = [ptr, size, ptr, size, ptr, ct.c_uint32, ptr, size]
    proof, error = ct.create_string_buffer(512 * 1024), ct.create_string_buffer(4096)
    tile = next(t for t in oracle["tiles"] if t["tile"] == hit)
    rc = build(HEADER, len(HEADER), CONFIG, len(CONFIG), signal.ctypes.data, None, M, N,
               K, R, tile["row"], tile["col"], 5, proof, len(proof), error, len(error))
    assert rc == 0, error.value
    target = int(oracle["pool_target_be"], 16)
    for test, want in [(target, True), (target - 1, False)]:
        rc = verify(HEADER, len(HEADER), proof, len(proof.value), test.to_bytes(32, "big"),
                    3, error, len(error))
        assert (rc == 0) == want, error.value
        if not want:
            assert b"jackpot" in error.value.lower(), error.value
    print("CPPminer proof built. Verifier accepts the example target and rejects target minus one.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--proof-lib", help="path to CPPminer cp-proof-ffi built as a shared library")
    parser.add_argument("--write", action="store_true", help="regenerate the two fixtures")
    parser.add_argument("--scan", action="store_true", help="read one work frame on stdin and emit hit/done")
    args = parser.parse_args()
    if args.scan:
        for event in execute_work(json.loads(sys.stdin.readline())):
            print(json.dumps(event, separators=(",", ":")))
        return
    frames, oracle, signal = calculate()
    wire = "".join(json.dumps(f, separators=(",", ":")) + "\n" for f in frames)
    oracle_text = json.dumps(oracle, indent=2) + "\n"
    for name, content in [("example.ndjson", wire), ("expected.json", oracle_text)]:
        path = HERE / name
        if args.write:
            path.write_bytes(content.encode("utf-8"))
        else:
            assert path.read_bytes() == content.encode("utf-8"), name
    assert execute_work(frames[2]) == frames[3:]
    hit = frames[3]["unit"]
    # Equal to the raw digest must pass. One less must miss, without rescaling.
    candidate = next(t for t in oracle["tiles"] if t["tile"] == hit)
    for delta, expected in [(0, ["hit", "done"]), (-1, ["done"])]:
        params = dict(frames[2]["params"], bound_be=f"{value(candidate)+delta:064x}")
        probe = dict(frames[2], first=hit, count=1, params=params)
        assert [e["type"] for e in execute_work(probe)] == expected
    print("Wire replay and inclusive bound checked. Winning ordinal", hit)
    if args.proof_lib:
        check_proof(args.proof_lib, oracle, signal, hit)


if __name__ == "__main__":
    main()

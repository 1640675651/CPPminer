"""Exercise a connected board against the independent v1 reference in docs/proxy.

python test_peer.py --reference ../../docs/proxy --bind HOST_USB_IP --port 41381
"""
import argparse
from copy import deepcopy
from pathlib import Path
import socket
import struct
import sys


CONST64 = "pearl-int8-contig16-const64-v1"


def tile_digest(params, unit, const64):
    """Oracle for a single tile without allocating the entire matrix."""
    import numpy as np
    from conformance import h, mix

    m, n = params["m"], params["n"]
    row0, col0 = divmod(unit, n // 16)
    if not const64:
        seed = int.from_bytes(bytes.fromhex(params["signal_seed"]), "little")
        sparse = mix(seed ^ 0xD1B54A32D192ED03) % m
        assert sparse // 16 != row0  # The sparse1 fixture tile has zero signal.

    def side_rows(key, label, start):
        def digest(index, offset):
            data = bytearray(32)
            struct.pack_into("<I", data, offset, index + 1)
            return h(data + label.ljust(32, b"\0"), key)

        p, q = [], []
        for k in range(512):
            for value in struct.unpack("<8I", digest(k, 4)):
                p.append(value & 127)
                q.append(p[-1] ^ (1 + ((127 * value) >> 32)))
        matrix = []
        for row in range(start, start + 16):
            raw = b"".join(digest(row * 4 + j, 0) for j in range(4))
            vector = (np.frombuffer(raw, dtype=np.uint8).astype(np.int32) & 63) - 16
            matrix.append((64 if const64 else 0) + vector[p] - vector[q])
        return np.stack(matrix)

    a_key = bytes.fromhex(params["a_noise"])
    a = side_rows(a_key, b"A_tensor", row0 * 16)
    b = side_rows(bytes.fromhex(params["b_noise"]), b"B_tensor", col0 * 16)
    accum = np.zeros((16, 16), dtype=np.int32)
    message = [0] * 16
    for s in range(32):
        panel = slice(s * 128, (s + 1) * 128)
        accum += a[:, panel] @ b[:, panel].T
        old = message[s % 16]
        message[s % 16] = ((((old << 13) | (old >> 19)) & 0xffffffff)
                           ^ int(np.bitwise_xor.reduce(accum.view(np.uint32).ravel())))
    return int.from_bytes(h(struct.pack("<16I", *message), a_key), "little")


def run_board_suite(sock, ref, proof_lib=None, const64=False):
    sys.path.insert(0, str(Path(ref).resolve()))
    from conformance import calculate, check_proof, execute_work, scan_tiles, sparse_signal, value
    from wire_test import encode, read

    frames, oracle, signal = calculate()
    _, welcome, original, expected_hit, _ = frames
    if const64:
        welcome["profile"] = CONST64
        del original["params"]["signal_seed"]
    next_id = 100
    sock.settimeout(60)
    with sock.makefile("rb") as reader:
        hello = read(reader)
        assert 1 in hello["versions"] and welcome["profile"] in hello["profiles"]
        sock.sendall(encode(welcome))

        def request(first, count, **params):
            nonlocal next_id
            next_id += 1
            w = deepcopy(original)
            w.update(work=f"{next_id:032x}", first=first, count=count)
            w["params"].update(params)
            return w

        def collect(w, trailer=b"", cancel_after_hit=False):
            raw = encode(w)
            sock.sendall(raw[:7])
            sock.sendall(raw[7:] + trailer)
            hits = []
            while True:
                event = read(reader)
                assert event["work"] == w["work"]
                if event["type"] == "done":
                    return hits, event
                assert event["type"] == "hit"
                assert w["first"] <= event["unit"] < w["first"] + w["count"]
                hits.append(event["unit"])
                if cancel_after_hit and len(hits) == 1:
                    sock.sendall(encode(dict(type="cancel", work=w["work"])))

        def reference(w):
            expected = execute_work(w)
            hits, done = collect(w)
            assert done == expected[-1]
            assert sorted(hits) == sorted(e["unit"] for e in expected[:-1])
            return hits

        if const64:
            # Test both sides of the 256-row and 128-column panel boundaries,
            # partial panels, changed seeds and the largest wire ordinal.
            for m, n, first, count in [(32, 32, 0, 4), (272, 144, 142, 11),
                                       (1 << 20, 1 << 20, 0xffffffff, 1)]:
                w = request(first, count, m=m, n=n)
                if m == 272:
                    w["params"].update(a_noise="42" * 32, b_noise="a7" * 32)
                values = {u: tile_digest(w["params"], u, True) for u in range(first, first + count)}
                for threshold in values.values():
                    for delta in (0, -1):
                        w["params"]["bound_be"] = f"{threshold + delta:064x}"
                        hits, done = collect(w)
                        expected = [u for u, val in values.items() if val <= threshold + delta]
                        assert sorted(hits) == expected and done["status"] == "complete"
                        assert done["prefix"] == count
                        w["work"] = request(0, 1)["work"]
                # An unrelated extra field must not change the signal.
                w["params"]["signal_seed"] = "08" * 8
                assert sorted(collect(w)[0]) == expected
            print("const64 bounds, panel edges, changed keys and last uint32 tile passed")
            return

        hits = reference(original)
        assert hits == [expected_hit["unit"]]
        if proof_lib:
            check_proof(proof_lib, oracle, signal, hits[0])
        print("Conformance fixture passed")

        tile = next(t for t in oracle["tiles"] if t["tile"] == hits[0])
        for delta, want in ((0, 1), (-1, 0)):
            assert len(reference(request(hits[0], 1, bound_be=f"{value(tile)+delta:064x}"))) == want
        print("Inclusive digest bound and bound-minus-one passed")

        # Reuse the job-independent receiver arithmetic with deterministic synthetic
        # noise keys. A middle interval crosses both dimensions of 128x128 NPU blocks.
        wide = request(3, 92, m=160, n=160, bound_be="7f" + "ff" * 31)
        assert 0 < len(reference(wide)) < wide["count"]
        wide["params"]["signal_seed"] = "08" * 8
        wide["params"]["a_noise"] = "42" * 32
        wide["params"]["b_noise"] = "a7" * 32
        wide["work"] = request(0, 1)["work"]
        reference(wide)
        print("Two distinct 92-unit cross-block ranges matched the scalar reference")

        high = request(0xffffffff, 1, m=1 << 20, n=1 << 20)
        threshold = tile_digest(high["params"], high["first"], False)
        for delta, expected in ((0, [0xffffffff]), (-1, [])):
            high["work"] = request(0, 1)["work"]
            high["params"]["bound_be"] = f"{threshold + delta:064x}"
            hits, done = collect(high)
            assert hits == expected and (done["status"], done["prefix"]) == ("complete", 1)
        print("Last uint32 tile ID and absolute row/column noise offsets matched")

        # Force B cache replacement, then overlap several row and column groups.
        # Repeat the second range with the same keys to exercise warm traversal.
        for m, n, first, count in [(32, 4224, 0, 528), (560, 656, 7, 1420),
                                   (560, 656, 7, 1420)]:
            lease = request(first, count, m=m, n=n, bound_be="07" + "ff"*31)
            p = lease["params"]
            sig, _ = sparse_signal(bytes.fromhex(p["signal_seed"]), m)
            candidates = scan_tiles(sig, n, bytes.fromhex(p["a_noise"]), bytes.fromhex(p["b_noise"]),
                                    first, count)
            hits, done = collect(lease)
            expected = [t["tile"] for t in candidates if value(t) <= int(p["bound_be"], 16)]
            assert expected and sorted(hits) == expected and done["prefix"] == count
            assert done["status"] == "complete"
            print(f"All {count} units matched across {m} rows and {n} columns")

        unsupported = request(0, 1, cert=4)
        hits, done = collect(unsupported)
        assert not hits and (done["status"], done["prefix"]) == ("unsupported", 0)
        pending = request(1, 2)
        hits, done = collect(pending, encode(dict(type="cancel", work=pending["work"])))
        assert not hits and (done["status"], done["prefix"]) == ("cancelled", 0)

        long_work = request(0, 8192, m=128, n=16384, bound_be="ff" * 32)
        hits, done = collect(long_work, cancel_after_hit=True)
        assert done["status"] == "cancelled" and 0 < done["prefix"] < long_work["count"]
        assert len(set(hits)) == len(hits) and set(range(done["prefix"])).issubset(hits)
        sock.sendall(encode(dict(type="cancel", work=long_work["work"])))
        reference(request(0, 4))
        print("Unsupported work, cancellation before and during scan, stale cancel and reuse passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, help="unpacked proxy v1 reference directory")
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=41381)
    parser.add_argument("--proof-lib")
    parser.add_argument("--proxy-profile", choices=("sparse1", "const64"), default="sparse1")
    args = parser.parse_args()
    if args.proof_lib and args.proxy_profile == "const64":
        parser.error("--proof-lib verifies the sparse1 fixture only. Use the mock host for const64 proofs.")
    with socket.socket() as listener:
        listener.bind((args.bind, args.port))
        listener.listen(1)
        print("Board test host listening on", listener.getsockname(), flush=True)
        conn, _ = listener.accept()
        with conn:
            run_board_suite(conn, args.reference, args.proof_lib, args.proxy_profile == "const64")

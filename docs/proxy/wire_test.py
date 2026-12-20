"""TCP interchange fixture for one CPPminer proxy assignment. Contains no pool client."""
import argparse
import json
import socket
from concurrent.futures import ThreadPoolExecutor

from conformance import HERE, PROFILE, check_proof, execute_work, sparse_signal


def encode(frame):
    return (json.dumps(frame, separators=(",", ":")) + "\n").encode("utf-8")


def read(reader):
    line = reader.readline(16 * 1024 + 1)
    if not line or len(line) > 16 * 1024 or not line.endswith(b"\n"):
        raise ValueError("incomplete or oversized frame")

    def unique(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError("duplicate JSON key")
            result[k] = v
        return result

    obj = json.loads(line.decode("utf-8"), object_pairs_hook=unique)
    if not isinstance(obj, dict) or not isinstance(obj.get("type"), str):
        raise ValueError("expected a message object with a type")
    return obj


def exchange(sock, proof_lib=None):
    frames = [json.loads(line) for line in (HERE / "example.ndjson").read_bytes().splitlines()]
    _, welcome, work, expected_hit, _ = frames
    sock.settimeout(60)
    with sock.makefile("rb") as reader:
        hello = read(reader)
        if (hello["type"] != "hello" or 1 not in hello.get("versions", []) or
                PROFILE not in hello.get("profiles", [])):
            sock.sendall(encode(dict(type="error", code="no_match")))
            raise ValueError("worker must advertise the fixture profile")
        if hello.get("max_units", 3) < work["count"]:
            raise ValueError("this three-unit fixture requires max_units >= 3")
        sock.sendall(encode(welcome) + encode(work))
        hits = set()
        while True:
            event = read(reader)
            if event["type"] not in ("hit", "done"):
                raise ValueError("expected hit or done")
            if event.get("work") != work["work"]:
                continue  # retired assignment
            if event["type"] == "done":
                if (event.get("status") != "complete" or type(event.get("prefix")) is not int or
                        event["prefix"] != work["count"]):
                    raise ValueError("fixture scan incomplete")
                break
            unit = event.get("unit")
            if type(unit) is not int or not work["first"] <= unit < work["first"] + work["count"]:
                raise ValueError("hit outside assigned range")
            hits.add(unit)
        if hits != {expected_hit["unit"]}:
            raise ValueError(f"incorrect candidates: {sorted(hits)}")
        if proof_lib:
            oracle = json.loads((HERE / "expected.json").read_bytes())
            params = work["params"]
            a, _ = sparse_signal(bytes.fromhex(params["signal_seed"]), params["m"])
            check_proof(proof_lib, oracle, a, next(iter(hits)))
    print("TCP fixture passed. One distinct hit across three tiles.")


def worker(addr, stress=False):
    with socket.create_connection(addr, timeout=60) as sock, sock.makefile("rb") as reader:
        hello = encode(dict(type="hello", versions=[1], profiles=[PROFILE]))
        sock.sendall(hello[:9])
        sock.sendall(hello[9:])
        welcome = read(reader)
        if (welcome.get("type"), welcome.get("version"), welcome.get("profile")) != (
                "welcome", 1, PROFILE):
            raise ValueError("unexpected welcome")
        events = execute_work(read(reader))
        if stress:
            events = [dict(events[0], work="f" * 32), events[0], *events]
        response = b"".join(encode(event) for event in events)
        sock.sendall(response[:13])
        sock.sendall(response[13:])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", nargs="?", choices=("selftest", "host", "worker"), default="selftest")
    p.add_argument("--address", default="127.0.0.1", help="listen address (host) or peer (worker)")
    p.add_argument("--port", type=int, default=41381, help="fixture port; selftest uses a free port")
    p.add_argument("--proof-lib", help="also run CPPminer's proof builder and verifier on the host")
    args = p.parse_args()
    if args.mode == "worker":
        worker((args.address, args.port))
        return
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0) if args.mode == "selftest" else (args.address, args.port))
        server.listen(1)
        if args.mode == "host":
            print("Fixture listening on", server.getsockname(), flush=True)
            conn, _ = server.accept()
            with conn:
                exchange(conn, args.proof_lib)
            return
        with ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(worker, server.getsockname(), True)
            server.settimeout(60)
            conn, _ = server.accept()
            with conn:
                exchange(conn, args.proof_lib)
            job.result()


if __name__ == "__main__":
    main()

"""Run an SM120 miner against a loopback-only V4 gateway fixture."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import socketserver
import struct
import subprocess
import tempfile
import threading
import time


def smoke(exe):
    parent = bytes(108)
    parent_hash = hashlib.sha256(hashlib.sha256(parent).digest()).digest()
    header = bytes(4) + parent_hash + bytes(36) + struct.pack("<I", 0x03000001)
    job = {
        "cert_version": 4,
        "incomplete_header_bytes": base64.b64encode(header).decode(),
        "ancestor_headers": [base64.b64encode(parent).decode()],
        "target": 2**249 + 9,  # Gateway share target differs from network nBits.
    }
    state = {"polls": 0, "proofs": set(), "failure": None}
    done = threading.Event()

    class Gateway(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                request = json.loads(self.rfile.readline(4 * 1024 * 1024))
                assert request["jsonrpc"] == "2.0"
                response = {"jsonrpc": "2.0", "id": request["id"]}
                if request["method"] == "getMiningInfo":
                    assert request["params"] == {}
                    state["polls"] += 1
                    if state["polls"] == 1:
                        response["result"] = dict(job, cert_version=3)
                    elif state["polls"] == 2:
                        # Change only the target while the first share is in flight.
                        response["result"] = dict(job, target=job["target"] + 1)
                    else:
                        response["result"] = job
                else:
                    assert request["method"] == "submitPlainProof"
                    params = request["params"]
                    assert params["mining_job"] == job, "submitted stale or rounded job"
                    proof = base64.b64decode(params["plain_proof"], validate=True)
                    assert len(proof) > 1024
                    fingerprint = hashlib.sha256(proof).digest()
                    assert fingerprint not in state["proofs"], "duplicated submission"
                    state["proofs"].add(fingerprint)
                    if len(state["proofs"]) == 1:
                        response["error"] = {"code": -32000, "message": "stale job"}
                    else:
                        response["result"] = "submitted"
                self.wfile.write(json.dumps(response).encode() + b"\n")
                if response.get("result") == "submitted":
                    done.set()
            except Exception as exc:
                state["failure"] = exc
                done.set()

    with socketserver.TCPServer(("127.0.0.1", 0), Gateway) as server, tempfile.TemporaryFile() as log:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        address = f"tcp://127.0.0.1:{server.server_address[1]}"
        proc = subprocess.Popen([str(exe.resolve()), "--algo", "pearl_fp8", "--gateway", address],
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 90
            while not done.wait(0.1) and proc.poll() is None and time.monotonic() < deadline:
                pass
        finally:
            proc.terminate()
            proc.wait(timeout=10)
            server.shutdown()
            thread.join()
        log.seek(0)
        output = log.read().decode(errors="replace")
    if state["failure"] or len(state["proofs"]) < 2:
        raise RuntimeError(f"gateway smoke failed: {state['failure']}\n{output}")
    print("Verified V4 gateway flow with version filtering, target change, stale rejection and resubmission on a new attempt.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cppminer", type=Path)
    smoke(parser.parse_args().cppminer)

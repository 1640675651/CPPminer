"""Send complete strict-target leases with a cold B seed, then fresh A seeds."""
import hashlib
import json
import time
from pathlib import Path


def benchmark(sock, reference, size=2048, attempts=4, profile="sparse1"):
    frames = [json.loads(line) for line in (Path(reference) / 'example.ndjson').read_text().splitlines()]
    work = frames[2]
    if profile == "const64":
        frames[1]["profile"] = "pearl-int8-contig16-const64-v1"
        del work["params"]["signal_seed"]
    count = (size // 16) ** 2
    def send(f):
        sock.sendall((json.dumps(f) + '\n').encode())
    def key(text):
        return hashlib.sha256(text.encode()).hexdigest()
    with sock.makefile('rb') as r:
        hello = json.loads(r.readline())
        assert hello['type'] == 'hello' and hello['max_units'] >= count
        assert frames[1]["profile"] in hello["profiles"]
        send(frames[1])
        for i in range(attempts):
            work.update(work=f'{10+i:032x}', attempt=f'{10+i:032x}', first=0, count=count)
            if profile == "sparse1":
                work["params"]["signal_seed"] = f"{555+i:016x}"
            work['params'].update(m=size, n=size,
                                  a_noise=key(f'a{i}'), b_noise=key('constant B'), bound_be='00'*32)
            start = time.perf_counter()
            send(work)
            answer = json.loads(r.readline())
            elapsed = time.perf_counter() - start
            assert answer == dict(type='done', work=work['work'], status='complete', prefix=count), answer
            print(f'{size} attempt={i+1} host_ms={elapsed*1000:.3f} GMAC/s={size*size*4096/1e9/elapsed:.3f}', flush=True)


if __name__ == '__main__':
    import argparse
    import socket

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--bind', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=41381)
    parser.add_argument('--size', type=int, choices=range(16, 4097, 16), metavar='N', default=2048)
    parser.add_argument('--attempts', type=int, default=6)
    parser.add_argument('--proxy-profile', choices=('sparse1', 'const64'), default='sparse1')
    args = parser.parse_args()
    if args.attempts < 1:
        parser.error('--attempts must be positive')
    with socket.create_server((args.bind, args.port)) as listener:
        print(f'Waiting for the worker on {args.bind}:{args.port}', flush=True)
        sock, _ = listener.accept()
        with sock:
            sock.settimeout(60)
            benchmark(sock, args.reference, args.size, args.attempts, args.proxy_profile)

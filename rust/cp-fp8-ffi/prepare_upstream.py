"""Stage Pearl's pinned proof verifier and expose the miner adapter to its Rust crate."""

import argparse
from pathlib import Path
import subprocess


REV = "683a6d988d6379536769ae7004f609fe6b6906bd"
URL = "https://github.com/pearl-research-labs/pearl.git"
ROOT = Path(__file__).resolve().parent
TREE = ROOT / "upstream"
VERIFY = "zk-pow/src/v4/api/verify.rs"
ADAPTER = '\n#[path = "../../../../../upstream_adapter.rs"]\npub mod cppminer;\n'


def git(*args, output=False):
    result = subprocess.run(
        ["git", "-c", f"safe.directory={TREE.as_posix()}", "-C", str(TREE), *args],
        check=True,
        stdout=subprocess.PIPE if output else None,
    )
    if output:
        return result.stdout.decode("utf-8").replace("\r\n", "\n")


def prepare(repository):
    if Path(repository).is_dir():
        repository = str(Path(repository).resolve())
    TREE.mkdir(exist_ok=True)
    if not (TREE / ".git").exists():
        if any(TREE.iterdir()):
            raise SystemExit(f"Expected an empty source cache at {TREE}")
        git("init", "--quiet")
    if not (TREE / VERIFY).is_file():
        git("config", "remote.origin.url", repository)
        git("config", "remote.origin.promisor", "true")
        git("config", "remote.origin.partialclonefilter", "blob:none")
        git("sparse-checkout", "set", "--cone", "zk-pow", "pearl-blake3", "plonky2")
        git("fetch", "--no-tags", "--filter=blob:none", "--depth=1", "origin", REV)
        git("checkout", "--quiet", "--detach", REV)
    if git("rev-parse", "HEAD", output=True).strip() != REV:
        raise SystemExit(f"Unexpected revision in {TREE}")
    git("diff", "--quiet", "HEAD", "--", "zk-pow", "pearl-blake3", "plonky2",
        f":(exclude){VERIFY}")
    original = git("show", f"{REV}:{VERIFY}", output=True)
    dest = TREE / VERIFY
    current = dest.read_text(encoding="utf-8")
    expected = original + ADAPTER
    if current == original:
        dest.write_text(expected, encoding="utf-8", newline="\n")
    elif current != expected:
        raise SystemExit(f"Unexpected local changes in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", default=URL, help="alternate local Git mirror or URL")
    prepare(parser.parse_args().repository)

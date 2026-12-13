"""Collect notices from the locked Cargo sources used by the Windows V4 DLL."""

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess


NOTICE = re.compile(r"^(?:licen[cs]e|unlicense|copyright|copying|notice)(?:$|[-._])", re.I)
# These crate archives publish their grants in source headers or a README in
# place of standalone workspace license files.
HEADER_LICENSES = {
    **dict.fromkeys(("fixed-hash", "impl-codec", "impl-serde", "keccak-hash", "primitive-types", "uint"),
                    "MIT OR Apache-2.0"),
    "parity-scale-codec-derive": "Apache-2.0",
    "impl-trait-for-tuples": "Apache-2.0/MIT",
}


def runtime_packages(manifest):
    cargo = shutil.which("cargo")
    if not cargo:
        raise RuntimeError("Cargo is required to collect notices for cp_fp8_ffi.dll")
    proc = subprocess.run(
        [cargo, "metadata", "--locked", "--offline", "--format-version", "1",
         "--filter-platform", "x86_64-pc-windows-msvc", "--manifest-path", str(manifest)],
        capture_output=True, text=True, encoding="utf-8",
    )
    if proc.returncode:
        raise RuntimeError(f"cannot read the locked V4 Cargo sources: {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    packages = {p["id"]: p for p in data["packages"]}
    nodes = {n["id"]: n for n in data["resolve"]["nodes"]}
    seen = set()
    todo = [data["resolve"]["root"]]
    while todo:
        pkg_id = todo.pop()
        if pkg_id in seen:
            continue
        seen.add(pkg_id)
        # Include normal dependencies and procedural macros emitting runtime code.
        # Cargo already filtered the graph for the release target.
        todo.extend(d["pkg"] for d in nodes[pkg_id]["deps"]
                    if any(k["kind"] is None for k in d["dep_kinds"]))
    return [packages[i] for i in sorted(seen)]


def source_notices(pkg, source, generated, plonky):
    # Retain the published legal comments verbatim, including uint's Bitcoin/CC0 notice.
    headers = set()
    for file in sorted(source.rglob("*.rs")):
        lines = []
        for line in file.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("//"):
                break
            if line.startswith(("///", "//!")):
                break
            lines.append(line)
        header = "\n".join(lines).strip()
        if header.startswith("// Copyright") and "Apache License" in header:
            headers.add(header)
    if pkg["name"] == "impl-trait-for-tuples":
        readme = (source / "README.md").read_text(encoding="utf-8")
        _, found, license_section = readme.rpartition("## License")
        if found and "Apache License" in license_section and "MIT license" in license_section:
            headers.add("Authors (Cargo.toml): " + ", ".join(pkg["authors"]) + "\n\n" + found + license_section)
    if not headers:
        raise RuntimeError(f"{source.name}: missing published license grant")
    generated.mkdir(parents=True)
    header_file = generated / "SOURCE-NOTICES.txt"
    header_file.write_text("\n\n".join(sorted(headers)) + "\n", encoding="utf-8")
    notices = [(header_file, header_file.name), (plonky / "LICENSE-APACHE", "LICENSE-APACHE")]
    if "MIT" not in pkg["license"]:
        return notices
    # Supply the standard MIT terms referenced by the grant. Attribution stays
    # in the crate's SOURCE-NOTICES instead of using Plonky2's attribution.
    mit = (plonky / "LICENSE-MIT").read_text(encoding="utf-8")
    start = mit.find("Permission is hereby granted,")
    if start < 0:
        raise RuntimeError("pinned MIT license text is missing its permission grant")
    mit_file = generated / "LICENSE-MIT"
    mit_file.write_text(mit[start:], encoding="utf-8")
    return notices + [(mit_file, mit_file.name)]


def fp8_license_files(root, scratch):
    crate = root / "rust" / "cp-fp8-ffi"
    upstream = crate / "upstream"
    plonky = upstream / "plonky2"
    files = [(root / "LICENSE", "licenses/CPPminer.txt"), (upstream / "LICENSE", "licenses/Pearl.txt"),
             (plonky / "LICENSE-MIT", "licenses/Plonky2-MIT.txt"),
             (plonky / "LICENSE-APACHE", "licenses/Plonky2-Apache.txt")]
    for src, _ in files:
        if not src.is_file():
            raise RuntimeError(f"missing required project notice: {src}")
    for pkg in runtime_packages(crate / "Cargo.toml"):
        source = Path(pkg["manifest_path"]).resolve().parent
        if pkg["source"] is None:
            if (source == crate or source.is_relative_to(plonky)
                    or source.is_relative_to(upstream / "zk-pow") or source == upstream / "pearl-blake3"):
                continue  # These workspace packages use the four project notices above.
            raise RuntimeError(f"no project notice associated with local package {source}")
        label = f"{pkg['name']}-{pkg['version']}"
        declared = (source / pkg["license_file"]).resolve() if pkg["license_file"] else None
        if declared and (not declared.is_relative_to(source) or not declared.is_file()):
            raise RuntimeError(f"{label}: missing declared license file {declared}")
        candidates = sorted(f for f in source.rglob("*") if f.is_file() and (
            NOTICE.match(f.name) or "licenses" in (p.lower() for p in f.relative_to(source).parts[:-1])))
        if declared and declared not in candidates:
            candidates.append(declared)
        if declared or any(f.parent == source and NOTICE.match(f.name)
                           and not f.name.lower().startswith(("notice", "copyright")) for f in candidates):
            notices = [(f, f.relative_to(source)) for f in candidates]
        elif pkg["name"] in HEADER_LICENSES and pkg["license"] == HEADER_LICENSES[pkg["name"]]:
            notices = source_notices(pkg, source, scratch / label, plonky)
        else:
            raise RuntimeError(f"{label}: no required license text found in {source}")
        seen = set()
        for file, rel in notices:
            text = file.read_bytes().replace(b"\r\n", b"\n")
            if not text.strip():
                raise RuntimeError(f"{label}: empty notice {file}")
            digest = hashlib.sha256(text).digest()
            if digest not in seen:
                seen.add(digest)
                files.append((file, str(Path("licenses", "cargo", label, rel))))
    return files

"""Build and resolve local adapter pairs from an approved, current identity snapshot."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

TARGETS = ("compact", "tied")
LIMIT = 45_000_000


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _read_pair(directory, snapshot, bases):
    manifest = json.loads((directory / "manifest.json").read_text("utf8"))
    if (
        manifest["identity"] != snapshot.identity
        or manifest["revision"] != snapshot.revision
        or manifest["bases"] != bases
    ):
        raise ValueError("adapter pair does not match the requested identity, revision or bases")
    files = {}
    for target in TARGETS:
        file = directory / (target + ".gguf")
        if _digest(file) != manifest["adapters"][target]:
            raise ValueError("adapter bytes differ from the published pair")
        files[target] = file
    return files


def resolve_pair(memory, spec, bases, *, build=None, reserved_bytes=0):
    """Return both adapters for the currently authorised revision, or build both on demand.

    bases maps compact and tied to verified base SHA-256s. A trusted local build callback accepts
    (target, profile, output_path) and writes a stock GGUF. It must use the corresponding base.
    Call at session admission and after a ledger change. A running server must reload on a change.
    """
    if not isinstance(reserved_bytes, int) or not 0 <= reserved_bytes <= LIMIT:
        raise ValueError("invalid fixed deployment size")
    if set(bases) != set(TARGETS) or any(
        not isinstance(h, str) or len(h) != 64 or any(c not in "0123456789abcdef" for c in h)
        for h in bases.values()
    ):
        raise ValueError("provide the SHA-256 of each base GGUF")
    snapshot = memory.memory45_snapshot(spec)
    root = memory.root / "memory45-pairs"
    key = hashlib.sha256(json.dumps(bases, sort_keys=True).encode()).hexdigest()
    directory = root / snapshot.revision / key
    if not directory.exists():
        if build is None:
            raise LookupError("the two adapters for the current Hakua revision are not ready")
        directory.parent.mkdir(parents=True, exist_ok=True)
        temp = Path(tempfile.mkdtemp(prefix=".building-", dir=directory.parent))
        try:
            hashes = {}
            for target in TARGETS:
                path = temp / (target + ".gguf")
                build(target, snapshot.writer_profile(target), path)
                if path.is_symlink() or not path.is_file() or not 4 < path.stat().st_size <= LIMIT:
                    raise ValueError("builder must produce a bounded regular GGUF")
                with path.open("rb") as stream:
                    if stream.read(4) != b"GGUF":
                        raise ValueError("builder did not produce a GGUF")
                hashes[target] = _digest(path)
            manifest = dict(
                identity=snapshot.identity,
                revision=snapshot.revision,
                bases=dict(bases),
                adapters=hashes,
            )
            (temp / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), "utf8")
            if (
                reserved_bytes + sum(f.stat().st_size for f in temp.iterdir() if f.is_file())
                > LIMIT
            ):
                raise ValueError("current deployment exceeds 45,000,000 bytes")
            memory.memory45_snapshot(spec, expected_revision=snapshot.revision)
            try:
                os.rename(temp, directory)
            except OSError:
                if not directory.is_dir():
                    raise
        finally:
            if temp.exists():
                shutil.rmtree(temp)
    files = _read_pair(directory, snapshot, bases)
    if reserved_bytes + sum(f.stat().st_size for f in directory.iterdir() if f.is_file()) > LIMIT:
        raise ValueError("current deployment exceeds 45,000,000 bytes")
    memory.memory45_snapshot(spec, expected_revision=snapshot.revision)
    return files

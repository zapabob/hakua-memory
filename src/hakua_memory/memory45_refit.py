"""Compile or resolve a current pair with the separately installed stock GGUF writers."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from ._runtime import local_process_env
from .composite import CompositeMemory
from .memory45_pair import _digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="existing Hakua identity root")
    p.add_argument(
        "--spec", type=Path, required=True, help="approved identity and question bindings"
    )
    p.add_argument("--mini-kit", type=Path, required=True)
    p.add_argument("--qwen-base", type=Path, required=True)
    p.add_argument("--tied-writer", type=Path, required=True)
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--lookup-only", action="store_true")
    args = p.parse_args()
    spec = json.loads(args.spec.read_text("utf-8-sig"))
    uid = str(UUID(spec["identity"]))
    if not (args.root / "identities" / uid / "ebbinghaus.db").is_file():
        p.error("existing identity ledger required")
    kit = args.mini_kit.resolve(strict=True)
    bases = {"compact": _digest(kit / "compact.gguf"), "tied": _digest(args.qwen_base)}
    fixed = sum(
        f.stat().st_size for f in kit.rglob("*") if f.is_file() and f != kit / "persona.gguf"
    )
    if any("scope" in binding for binding in spec["bindings"]):
        # Count the deployed scope settings and Python routing modules alongside the kit.
        modules = Path(__file__).parent
        fixed += args.spec.stat().st_size + sum(
            (modules / name).stat().st_size for name in ("memory45_recall.py", "memory45_scope.py")
        )

    def build(target, profile, output):
        with TemporaryDirectory(dir=output.parent) as tmp:
            path = Path(tmp) / "profile.json"
            path.write_text(json.dumps(profile, ensure_ascii=False), "utf8")
            if target == "compact":
                command = [
                    kit / "writer/refit.py",
                    "--kit",
                    kit,
                    "--server",
                    args.server,
                    "--profile",
                    path,
                    "--out",
                    output,
                ]
            else:
                command = [
                    args.tied_writer,
                    "--model",
                    args.qwen_base,
                    "--profile",
                    path,
                    "--dest",
                    output,
                ]
            subprocess.run(
                [sys.executable, "-B", *map(str, command)],
                check=True,
                env=local_process_env(writer=True),
                stdin=subprocess.DEVNULL,
                stdout=sys.stderr,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

    memory = CompositeMemory.for_identity(args.root, uid)
    try:
        pair = memory.memory45_pair(
            spec, bases, build=None if args.lookup_only else build, reserved_bytes=fixed
        )
        print(json.dumps({key: str(file) for key, file in pair.items()}))
    finally:
        memory.close()


if __name__ == "__main__":
    main()

"""Build one fresh llama-server chat request for an existing Hakua identity."""

import argparse
import json
import sys
from pathlib import Path
from uuid import UUID

from hakua_memory.composite import CompositeMemory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--identity", required=True, type=UUID)
    parser.add_argument("--model", required=True, help="target server model name or alias")
    parser.add_argument(
        "--episode", action="append", default=[], help="approved belief ID; repeat as needed"
    )
    parser.add_argument("--with-provenance", action="store_true")
    parser.add_argument("--question", help="latest user question; defaults to standard input")
    args = parser.parse_args()
    uid = str(args.identity)
    if not (args.root / "identities" / uid / "ebbinghaus.db").is_file():
        parser.error("no existing Hakua store for this identity under the selected root")
    question = args.question if args.question is not None else sys.stdin.read()
    if not question.strip() or not args.model.strip():
        parser.error("a non-empty question and target model are required")
    memory = CompositeMemory.for_identity(args.root, uid)
    try:
        context = memory.continuity_message(
            episode_beliefs=tuple(args.episode), include_provenance=args.with_provenance
        )
    finally:
        memory.close()
    print(
        json.dumps(
            {"model": args.model, "messages": [context, {"role": "user", "content": question}]}
        )
    )


if __name__ == "__main__":
    main()

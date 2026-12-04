"""Compile one authorised Hakua revision for the compact and tied-head GGUF writers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

ABSENT = {"en": "No record.", "ja": "記録がない"}


@dataclass(frozen=True)
class Memory45Snapshot:
    identity: str
    versions: tuple[tuple[str, int], ...]
    examples: tuple[tuple[str, str, str | None], ...]

    @property
    def revision(self) -> str:
        payload = json.dumps(
            [self.identity, self.versions, self.examples], ensure_ascii=False, separators=(",", ":")
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def writer_profile(self, target: str) -> dict:
        """Both formats retain the same revision and source question/answer pairs."""
        if target not in {"compact", "tied"}:
            raise ValueError("expected compact or tied writer")
        rows = []
        for lang, question, answer in self.examples:
            row = {"question": question, "answer": answer}
            if target == "compact":
                row.update(language=lang, approved=True)
            else:
                # The compact writer adds this prefix in its capture path.
                row["question"] = "/recall " + question
            rows.append(row)
        return {
            "schema": "memory45.approved-profile.v1"
            if target == "compact"
            else "memory45.training.v1",
            "identity": self.identity,
            "versions": dict(self.versions),
            "hakua_revision": self.revision,
            "examples": rows,
        }


def _text(value: str, limit: int) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > limit
        or "<|" in value
        or "<__media_" in value
    ):
        raise ValueError("expected bounded non-empty natural text")
    return value.strip()


def compile_snapshot(memory, spec: dict, expected_revision: str | None = None) -> Memory45Snapshot:
    """Resolve all answers from one scoped read. Withdrawn records teach explicit abstention."""
    bindings = spec["bindings"]
    ids = tuple(b["belief_id"] for b in bindings)
    if len(set(ids)) != len(ids):
        raise ValueError("repeated belief ID")
    current = memory.continuity(episode_beliefs=ids, limit=256)
    if current["identity_id"] != spec["identity"] or current["truncated"]:
        raise ValueError("wrong identity or truncated snapshot")
    live = {r["belief_id"]: r for r in current["entries"]}
    rows = {}
    versions = {}

    def add(cue, value):
        language = cue["language"]
        if language not in ABSENT:
            raise ValueError("expected en or ja")
        q = _text(cue["question"], 2048)
        if len(("/recall " + q).encode()) > 4096 or q.startswith(("/recall ", "想起：")):
            raise ValueError("use a bounded question without a recall prefix")
        item = (language, q, None if value is None else _text(value, 256))
        if q in rows and rows[q] != item:
            raise ValueError("conflicting approved question")
        rows[q] = item

    for binding in bindings:
        key = binding["belief_id"]
        kind = binding["kind"]
        if kind not in {"portable_persona", "portable_episode"} or not binding["questions"]:
            raise ValueError("expected a portable binding with approved cues")
        entry = live.get(key)
        values = ABSENT
        if entry is not None:
            if entry["kind"] != kind:
                raise ValueError("belief kind changed")
            versions[key] = entry["version"]
            content = entry["content"]
            try:
                record = json.loads(content)
            except ValueError:
                record = None
            if isinstance(record, dict) and record.get("schema") == "memory45.dialogue.v1":
                values = record.get("answers")
                if not isinstance(values, dict):
                    raise ValueError("expected a language-to-answer mapping")
            else:
                values = dict.fromkeys(ABSENT, content)
        for cue in binding["questions"]:
            lang = cue["language"]
            if lang not in ABSENT or not isinstance(values.get(lang), str):
                raise ValueError("approved answer missing for requested language")
            add(cue, values[lang])
    for cue in spec["unknown"]:
        add(cue, ABSENT.get(cue["language"]))
    for cue in spec["neutral"]:
        add(cue, None)
    if not spec["neutral"] or len(rows) > 256 or not any(v[2] is not None for v in rows.values()):
        raise ValueError("supply positive and neutral examples within the two writers' limit")
    result = Memory45Snapshot(
        current["identity_id"], tuple(sorted(versions.items())), tuple(sorted(rows.values()))
    )
    if expected_revision is not None and expected_revision != result.revision:
        raise ValueError("stale Memory45 revision; rebuild or reload both adapters")
    return result

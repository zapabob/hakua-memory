import pytest

from hakua_memory import CompositeMemory

UID = "008058e4-9d0e-440d-bc06-9344a8c836be"
BASES = {"compact": "1" * 64, "tied": "2" * 64}


def spec_for(belief):
    return dict(
        identity=UID,
        bindings=[
            dict(
                belief_id=belief,
                kind="portable_episode",
                questions=[
                    dict(language="en", question="Which seal?"),
                    dict(language="ja", question="印は？"),
                ],
            )
        ],
        unknown=[dict(language="en", question="Which postcode?")],
        neutral=[dict(language="ja", question="こんにちは。")],
    )


def test_revision_bound_pair(tmp_path):
    mem = CompositeMemory.for_identity(tmp_path, UID)
    try:
        record = mem.remember("Aster", memory_type="portable_episode")
        mem.remember("not approved", memory_type="portable_episode")
        spec = spec_for(record["belief_id"])
        calls = []

        def build(target, profile, dest):
            calls.append((target, profile["hakua_revision"]))
            assert "not approved" not in str(profile)
            dest.write_bytes(b"GGUF" + profile["hakua_revision"].encode())

        p1 = mem.memory45_pair(spec, BASES, build=build)
        assert len(calls) == 2 and calls[0][1] == calls[1][1]
        assert mem.memory45_pair(spec, BASES) == p1
        outsider = CompositeMemory.for_identity(tmp_path, "067bb112-354f-4f16-a880-6204a7dedd9f")
        try:
            with pytest.raises(ValueError, match="wrong identity"):
                outsider.memory45_pair(spec, BASES)
        finally:
            outsider.close()
        rev = mem.memory45_snapshot(spec).revision
        known = mem.memory45_recall(spec, "Which seal?", "en", expected_revision=rev)
        assert known.question == "/recall Which seal?" and known.abstention is None
        unknown = mem.memory45_recall(spec, "Which postcode?", "en", expected_revision=rev)
        assert unknown.question is None and unknown.abstention == "No record."
        revised = mem.ebbinghaus.revise_memory(record["memory_id"], "Birch", reason="correction")
        with pytest.raises(LookupError):
            mem.memory45_pair(spec, BASES)
        p2 = mem.memory45_pair(spec, BASES, build=build)
        assert p1 != p2
        mem.ebbinghaus.retract_memory(revised["new_memory_id"], reason="withdraw")
        with pytest.raises(LookupError):
            mem.memory45_pair(spec, BASES)
        snap = mem.memory45_snapshot(spec)
        assert (
            mem.memory45_recall(spec, "印は？", "ja", expected_revision=snap.revision).abstention
            == "記録がない"
        )
        with pytest.raises(ValueError, match="stale"):
            mem.memory45_recall(spec, "印は？", "ja", expected_revision=rev)
        assert {a for _, _, a in snap.examples} == {None, "記録がない", "No record."}
        with pytest.raises(ValueError, match="exceeds"):
            mem.memory45_pair(spec, BASES, build=build, reserved_bytes=45_000_000)
        p3 = mem.memory45_pair(spec, BASES, build=build)
        p3["tied"].write_bytes(b"GGUFchanged")
        with pytest.raises(ValueError, match="bytes differ"):
            mem.memory45_pair(spec, BASES)
    finally:
        mem.close()


def test_interrupted_or_revoked_build(tmp_path):
    mem = CompositeMemory.for_identity(tmp_path, UID)
    try:
        row = mem.remember("v1", memory_type="portable_episode")
        spec = spec_for(row["belief_id"])

        def interrupted(target, profile, dest):
            if target == "tied":
                raise RuntimeError("writer failed")
            dest.write_bytes(b"GGUFcompact")

        with pytest.raises(RuntimeError):
            mem.memory45_pair(spec, BASES, build=interrupted)
        with pytest.raises(LookupError):
            mem.memory45_pair(spec, BASES)

        def revoke(target, profile, dest):
            dest.write_bytes(b"GGUFcandidate")
            if target == "tied":
                mem.ebbinghaus.retract_memory(row["memory_id"], reason="revoked during fitting")

        with pytest.raises(ValueError, match="stale"):
            mem.memory45_pair(spec, BASES, build=revoke)
        assert not list(tmp_path.rglob("manifest.json"))
    finally:
        mem.close()

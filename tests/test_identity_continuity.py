import json
from uuid import uuid4

import pytest

from hakua_memory.composite import CompositeMemory


def test_handoff_across_reopen_and_revisions(tmp_path):
    uid, other = str(uuid4()), str(uuid4())
    origin = CompositeMemory.for_identity(tmp_path, uid)
    try:
        origin.remember("I use short replies.", memory_type="portable_persona", source="user")
        first = origin.remember(
            "Our rendezvous is Cedar.", memory_type="portable_episode", source="confirmed-with-mini"
        )
        origin.remember("unapproved draft")
    finally:
        origin.close()
    other_model = CompositeMemory.for_identity(tmp_path, uid)
    outsider = CompositeMemory.for_identity(tmp_path, other)
    try:
        approved = (first["belief_id"],)
        assert [r["kind"] for r in other_model.continuity()["entries"]] == ["portable_persona"]
        before = other_model.continuity(episode_beliefs=approved)
        assert before["identity_id"] == uid and len(before["entries"]) == 2
        assert (
            not before["truncated"]
            and other_model.continuity(episode_beliefs=approved, limit=1)["truncated"]
        )
        result = other_model.ebbinghaus.revise_memory(
            first["memory_id"],
            "Our rendezvous is Birch.",
            reason="user correction",
            source="confirmed-with-2b",
        )
        snapshot = other_model.continuity(episode_beliefs=approved)
        data = json.dumps(snapshot)
        assert "Birch" in data and "Cedar" not in data and "unapproved" not in data
        assert snapshot["entries"][1]["belief_id"] == before["entries"][1]["belief_id"]
        assert snapshot["entries"][1]["version"] == 2
        message = other_model.continuity_message(episode_beliefs=approved)
        assert message["role"] == "system"
        assert "Birch" in message["content"] and "Cedar" not in message["content"]
        assert "memory_id" not in message["content"] and "belief_id" not in message["content"]
        full = other_model.continuity_message(episode_beliefs=approved, include_provenance=True)
        assert json.loads(full["content"].split(": ", 1)[1]) == snapshot
        other_model.ebbinghaus.retract_memory(result["new_memory_id"], reason="user deletion")
        assert [
            row["kind"] for row in other_model.continuity(episode_beliefs=approved)["entries"]
        ] == ["portable_persona"]
        view = json.loads(
            other_model.continuity_message(episode_beliefs=approved)["content"].splitlines()[-1]
        )
        assert view["current_episodes"] == [] and view["identity_and_preferences"] == [
            "I use short replies."
        ]
        stranger = outsider.remember(
            "The other meeting is Amber.", memory_type="portable_episode", source="user"
        )
        foreign = outsider.continuity(episode_beliefs=(stranger["belief_id"],))
        assert [row["content"] for row in foreign["entries"]] == ["The other meeting is Amber."]
        assert "Amber" not in json.dumps(other_model.continuity(episode_beliefs=approved))
    finally:
        outsider.close()
        other_model.close()
    with pytest.raises(ValueError):
        CompositeMemory.for_identity(tmp_path, "../other")

from unittest.mock import patch

import pytest

from hakua_memory.ebbinghaus.store import EbbinghausMemoryStore


def test_sleep_preserves_persona_recent_protected_and_current_revisions(tmp_path):
    clock = [1_700_000_000.0]
    store = EbbinghausMemoryStore(tmp_path / "memory.db", time_fn=lambda: clock[0])
    try:

        def add(text, salience=0.1, kind="portable_episode", tags=()):
            return store.remember(text, memory_type=kind, tags=tags, salience=salience)

        weak = add("an old disposable code")
        important = add("remember the concert", 0.95)
        pinned = add("a protected reference", tags=("pinned",))
        persona = add("our call sign is IVY", kind="portable_persona")
        other = add("an unrelated legacy note", kind="episodic")
        old = add("original revision", 0.95)
        gone = add("withdrawn", 0.95)
        store.retract_memory(gone["memory_id"], reason="fixture")
        clock[0] += 365 * 86400
        revised = store.revise_memory(old["memory_id"], "current revision", reason="fixture")
        fresh = add("today's new note")
        result = store.sleep_portable_episodes()
        assert result["latent"] == [weak["memory_id"]]
        assert set(result["rehearsed"]) == {important["memory_id"], pinned["memory_id"]}
        beliefs = tuple(r["belief_id"] for r in (weak, important, pinned, old, gone, fresh))
        entries, truncated = store.continuity_entries(beliefs)
        assert not truncated
        ids = {row["memory_id"] for row in entries}
        assert ids == {
            important["memory_id"],
            pinned["memory_id"],
            fresh["memory_id"],
            persona["memory_id"],
            revised["new_memory_id"],
        }
        assert store.get(other["memory_id"])["access_state"] == "accessible"
        assert store.get(weak["memory_id"])["access_state"] == "latent"
        assert store.sleep_portable_episodes()["rehearsed"] == []
    finally:
        store.close()


def test_failed_sleep_rolls_back_access_and_event(tmp_path):
    clock = [1_700_000_000.0]
    store = EbbinghausMemoryStore(tmp_path / "memory.db", time_fn=lambda: clock[0])
    try:
        row = store.remember("a fading note", salience=0.05, memory_type="portable_episode")
        clock[0] += 365 * 86400
        for invalid in (0, 1001, 1.5, True):
            with pytest.raises(ValueError, match="limit"):
                store.sleep_portable_episodes(limit=invalid)
        with patch.object(store, "_apply_replay_rows", side_effect=RuntimeError("fixture")):
            with pytest.raises(RuntimeError, match="fixture"):
                store.sleep_portable_episodes(limit=1)
        assert store.get(row["memory_id"])["access_state"] == "accessible"
        count = store._conn.execute(
            "SELECT count(*) FROM memory_events WHERE event_type='memory_became_latent'"
        ).fetchone()[0]
        assert count == 0
        assert store.sleep_portable_episodes(limit=1)["latent"] == [row["memory_id"]]
    finally:
        store.close()

import io
import json
import sys
from uuid import uuid4

import pytest

from hakua_memory import handoff
from hakua_memory.composite import CompositeMemory


def test_fresh_request_and_missing_identity(tmp_path, monkeypatch, capsys):
    uid = str(uuid4())
    args = ["handoff", "--root", str(tmp_path), "--identity", uid, "--model", "my-gguf"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        handoff.main()
    assert not (tmp_path / "identities").exists()
    store = CompositeMemory.for_identity(tmp_path, uid)
    try:
        store.remember("呼び名はルナ", memory_type="portable_persona")
        fact = store.remember("集合場所は白塔", memory_type="portable_episode")
        monkeypatch.setattr(sys, "argv", args + ["--episode", fact["belief_id"]])
        for chosen in (True, False):
            if not chosen:
                store.ebbinghaus.retract_memory(fact["memory_id"], reason="withdrawn")
            monkeypatch.setattr(sys, "stdin", io.StringIO("どこ？"))
            handoff.main()
            body = json.loads(capsys.readouterr().out)
            assert body["model"] == "my-gguf"
            context, question = body["messages"]
            assert question == {"role": "user", "content": "どこ？"}
            assert "ルナ" in context["content"] and ("白塔" in context["content"]) == chosen
    finally:
        store.close()

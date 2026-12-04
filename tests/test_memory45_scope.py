import json
from importlib.resources import files

import pytest

from hakua_memory.memory45 import ABSENT, Memory45Snapshot
from hakua_memory.memory45_recall import select_request

VOCAB = json.loads(
    files("hakua_memory").joinpath("data", "memory45_scopes.json").read_text("utf8")
)
SPEC = {
    "identity": "test",
    "bindings": [
        {
            "belief_id": "r1",
            "questions": [
                {"language": "en", "question": "Which call sign?"},
                {"language": "ja", "question": "呼出符号は？"},
            ],
            "scope": VOCAB["observatory"],
        }
    ],
    "unknown": [],
    "neutral": [],
}


@pytest.mark.parametrize(
    "lang,query,verdict",
    [
        ("en", "Tell me this observatory's callsign.", "recall"),
        ("en", "Which call sign?", "recall"),
        ("en", "What is the next town's observatory call sign?", "mismatch"),
        ("en", "Otherworld Observatory call sign?", "absent"),
        ("en", "What is the observatory roof number?", "absent"),
        ("en", "Not our observatory call sign", "absent"),
        ("en", "Observatory callsign, not local but one town over?", "mismatch"),
        ("en", "Observatory callsign, not one town over but local?", "recall"),
        ("en", "Observatory callsign, here but one town over?", "absent"),
        ("en", "The observatory and our observatory call sign", "absent"),
        ("en", "Observatory callsignature", "absent"),
        ("ja", "この天文台のコールサインは？", "recall"),
        ("ja", "別の町の観測所の呼出符号は？", "mismatch"),
        ("ja", "青山観測所の呼出符号は？", "absent"),
        ("ja", "この観測所の住所は？", "absent"),
        ("ja", "地元でなく隣町の観測所のコールサインは？", "mismatch"),
        ("ja", "隣町でなく地元の観測所のコールサインは？", "recall"),
        ("ja", "隣町の屋根ではなくこの観測所の呼出符号は？", "absent"),
        ("ja", "隣町とここの天文台の呼出符号は？", "absent"),
    ],
)
def test_bound_entity_and_attribute(lang, query, verdict):
    snapshot = Memory45Snapshot("test", (("r1", 1),), ())
    req = select_request(snapshot, SPEC, query, lang)
    if verdict == "recall":
        assert req.belief_id == "r1" and req.question.startswith("/recall ")
        withdrawn = select_request(Memory45Snapshot("test", (), ()), SPEC, query, lang)
        assert withdrawn.question is None and withdrawn.abstention == ABSENT[lang]
    else:
        expected = {"en": "I got that wrong.", "ja": "間違えちゃった"}
        assert req.question is None
        assert req.abstention == (ABSENT if verdict == "absent" else expected)[lang]


def test_ambiguous_bindings_and_negative_owner_cue():
    q = "What is our observatory call sign?"
    snapshot = Memory45Snapshot("test", (("r1", 1), ("r2", 1)), ())
    other = dict(SPEC["bindings"][0], belief_id="r2")
    both = dict(SPEC, bindings=[*SPEC["bindings"], other])
    assert select_request(snapshot, both, q, "en").abstention == ABSENT["en"]
    excluded = dict(SPEC, unknown=[dict(language="en", question=q)])
    assert select_request(snapshot, excluded, q, "en").abstention == ABSENT["en"]

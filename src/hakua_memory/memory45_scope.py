"""Closed-vocabulary entity and attribute matching for opt-in Memory45 bindings."""

import re
import unicodedata

from .memory45 import ABSENT
from .memory45_recall import Memory45Request

MISMATCH = {"en": "I got that wrong.", "ja": "間違えちゃった"}
# Only grammatical and request phrases belong here. Entity names, places and
# requested attributes must be explicitly configured by the identity owner.
GRAMMAR = {
    "en": """a an the is was are does do did what which how its it s on of for to at in by
        give tell remind me us please can could you i recall remember need use uses used
        enter again assigned belongs belong""".split(),
    "ja": """は が を の に で として には では なら 何 なに どの どれ
        です でした か かな でしょう ですか 教えて 教えてください ください くれる ほしい
        覚えてる 覚えていますか 思い出して もう一度 一度 使う 使っている 割り当てた
        付けた 開ける""".split(),
}
ROLES = ("entity", "attribute", "same", "other")


def _normal(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def _roles(question, vocab, language):
    if not isinstance(vocab, dict) or set(vocab) != set(ROLES):
        raise ValueError("scope requires entity, attribute, same and other lists")
    phrases = {word: "grammar" for word in GRAMMAR[language]}
    if language == "en":
        phrases.update({"not": "negate", "but": "instead"})
    else:
        phrases.update(dict.fromkeys(("ではなく", "でなく", "じゃなくて", "じゃなく"), "instead"))
    for role in ROLES:
        values = vocab[role]
        if not isinstance(values, list) or not 1 <= len(values) <= 64:
            raise ValueError("scope requires 1 to 64 aliases per role")
        for value in values:
            if (
                not isinstance(value, str)
                or not 1 <= len(value) <= 128
                or not (term := _normal(value))
            ):
                raise ValueError("expected a bounded nonempty scope alias")
            if phrases.setdefault(term, role) != role:
                raise ValueError("ambiguous scope alias")
    # Longest approved phrase first. Unconsumed words (including unknown
    # proper names and negation) make this binding ineligible.
    alternatives = sorted(phrases, key=len, reverse=True)
    pattern = "(?:" + "|".join(re.escape(v) for v in alternatives) + ")"
    if language == "en":
        pattern += r"(?= |$)"
    token = re.compile(pattern)
    text = _normal(question)
    pos = 0
    result = []
    while pos < len(text):
        match = token.match(text, pos)
        if not match:
            return ()
        role = phrases[match.group()]
        # Only reduce an adjacent contrast between two known locations.
        # Retaining grammatical tokens until here prevents crossing clauses.
        if role in ("same", "other") and result[-1:] == ["instead"]:
            previous = "other" if role == "same" else "same"
            prefix = ["negate", previous, "instead"] if language == "en" else [previous, "instead"]
            if result[-len(prefix) :] != prefix:
                return ()
            del result[-len(prefix) :]
        result.append(role)
        pos = match.end()
        if pos < len(text) and text[pos] == " ":
            pos += 1
    if "negate" in result or "instead" in result:
        return ()
    return [role for role in result if role != "grammar"]


def scoped_request(snapshot, spec, question, language):
    absent = Memory45Request(None, ABSENT[language], None)
    # Negative examples supplied by the owner take precedence over grammar.
    normal = _normal(question)
    if any(
        cue["language"] == language and _normal(cue["question"]) == normal
        for cue in (*spec["unknown"], *spec["neutral"])
    ):
        return absent
    matches = []
    available = dict(snapshot.versions)
    for binding in spec["bindings"]:
        scope = binding.get("scope")
        if not isinstance(scope, dict) or language not in scope:
            raise ValueError("all scoped bindings require aliases for the requested language")
        roles = _roles(question, scope[language], language)
        cues = [c["question"] for c in binding["questions"] if c["language"] == language]
        approved = any(_normal(cue) == normal for cue in cues)
        if not approved and (roles.count("entity") != 1 or roles.count("attribute") != 1):
            continue
        if "other" in roles and "same" in roles:
            return absent
        key = binding["belief_id"]
        if "other" in roles:
            matches.append(Memory45Request(None, MISMATCH[language], None))
        elif key in available and cues:
            matches.append(Memory45Request("/recall " + cues[0], None, key))
        else:
            matches.append(absent)
    return matches[0] if len(matches) == 1 else absent

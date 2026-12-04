"""Optional local query routing using only approved question text. No answer text is indexed."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from .memory45 import ABSENT


@dataclass(frozen=True)
class Memory45Request:
    question: str | None
    abstention: str | None
    belief_id: str | None


def _terms(question):
    text = unicodedata.normalize("NFKC", question).casefold()
    words = re.findall(r"[a-z0-9]+|[^\W\d_a-z]+", text)
    # Character bigrams and trigrams retain shared subwords in Japanese without a dictionary.
    return {
        term
        for word in words
        for term in ([word] + [word[i : i + n] for n in (2, 3) for i in range(len(word) - n + 1)])
    }


def select_request(snapshot, spec, question, language):
    """Route an explicit memory lookup conservatively; ordinary conversation can skip routing."""
    if language not in ABSENT or not isinstance(question, str) or not 0 < len(question) <= 2048:
        raise ValueError("expected a bounded English or Japanese question")
    if snapshot.identity != spec["identity"]:
        raise ValueError("wrong identity")
    if any("scope" in binding for binding in spec["bindings"]):
        from .memory45_scope import scoped_request

        return scoped_request(snapshot, spec, question, language)
    live = dict(snapshot.versions)
    negative = Memory45Request(None, ABSENT[language], None)
    documents = []
    canonical = {}
    for binding in spec["bindings"]:
        key = binding["belief_id"] if binding["belief_id"] in live else None
        for cue in binding["questions"]:
            if cue["language"] == language:
                documents.append((key, _terms(cue["question"])))
                if key:
                    canonical.setdefault(key, cue["question"])
    documents.extend(
        (None, _terms(cue["question"]))
        for cue in (*spec["unknown"], *spec["neutral"])
        if cue["language"] == language
    )
    query = _terms(question)
    if not documents or not query:
        return negative
    frequency = Counter(term for _, doc in documents for term in doc)
    weights = {
        term: 1 + math.log((1 + len(documents)) / (1 + count)) for term, count in frequency.items()
    }

    unseen_weight = 1 + math.log(1 + len(documents))

    def weight(terms):
        return math.fsum(weights.get(term, unseen_weight) for term in terms)

    scores = {}
    for key, doc in documents:
        overlap = weight(query & doc)
        score = 2 * overlap / (weight(doc) + weight(query)) if overlap else 0
        scores[key] = max(score, scores.get(key, 0))
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    key, score = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0
    if key is None or score < 0.28 or score - runner_up < 0.09:
        return negative
    return Memory45Request("/recall " + canonical[key], None, key)

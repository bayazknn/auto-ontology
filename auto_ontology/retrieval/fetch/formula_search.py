"""Find the knowledge entries a question needs when nobody names them.

Only the question and the entries' own text are read: no model call, nothing
about one database. An entry is chosen when the question carries most of the
words of its name, weighed by how rare each word is among the database's
entries, or when its abbreviation appears. What the chosen ones build on comes
along, as in `StoredLayer.formulas_for`.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

_WORD = re.compile(r"[a-z0-9]+")
_ABBREVIATION = re.compile(r"\(([^()]*)\)\s*$")
_STOP = frozenset(
    """a an and are as at be by for from has have how in into is it its of on or
    per that the their them then there these this those to was were what when
    where which who whose why with within without each every all any our your we
    i me my you can could would should will do does did show list give find get
    tell let see need want like also please only than more most less least over
    under about between based value values level score""".split()
)
# Words that may stand for each other in a question. Kept short and general.
_SAME = {
    "pct": "percent",
    "percentage": "percent",
    "avg": "average",
    "mean": "average",
    "no": "number",
    "num": "number",
    "qty": "quantity",
    "amt": "amount",
}


def stem(word: str) -> str:
    """A light English stem: enough that "claims", "claim" and "claimed" meet."""
    word = _SAME.get(word, word)
    for suffix, keep in (
        ("ational", "ate"),
        ("iveness", "ive"),
        ("fulness", "ful"),
        ("ization", "ize"),
        ("ations", "ate"),
        ("ation", "ate"),
        ("ities", "ity"),
        ("ments", ""),
        ("ment", ""),
        ("ness", ""),
        ("ings", ""),
        ("ing", ""),
        ("ies", "y"),
        ("ied", "y"),
        ("ed", ""),
        ("es", ""),
        ("ly", ""),
        ("s", ""),
    ):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: len(word) - len(suffix)] + keep
            break
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    return word


def words(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKC", text).casefold().replace("-", " ")
    return [stem(w) for w in _WORD.findall(folded) if w not in _STOP]


@dataclass
class Entry:
    id: int
    name: str
    description: str = ""
    builds_on: list[str] = field(default_factory=list)


@dataclass
class Hit:
    id: int
    name: str
    score: float
    why: str


def search(
    question: str,
    entries: Sequence[Entry],
    threshold: float = 0.6,
    with_parts: bool = True,
    top: int = 3,
    described: float = 0.25,
) -> list[Hit]:
    """The entries the question needs, best first, then what they build on.

    *threshold*: the share of the name's weight the question must carry. At most
    *top* are chosen before their parts are added. *described*: how much the
    description's words add to a name's score, to order close ones.
    """
    asked = set(words(question))
    asked_raw = set(_WORD.findall(question.casefold()))
    names = {e.id: _name_words(e.name) for e in entries}
    rare = _idf(names.values())
    texts = {e.id: set(words(e.description)) - set(names[e.id]) for e in entries}
    common = _idf(texts.values())
    hits: dict[int, Hit] = {}
    for entry in entries:
        name = names[entry.id]
        if abbreviation := _abbreviation(entry.name):
            if abbreviation in asked_raw:
                hits[entry.id] = Hit(
                    entry.id, entry.name, 1.0, f"abbreviation {abbreviation}"
                )
                continue
        if not name:
            continue
        weight = sum(rare[w] for w in name)
        present = sum(rare[w] for w in name if w in asked)
        score = present / weight if weight else 0.0
        if score >= threshold:
            text = texts[entry.id]
            extra = sum(common[w] for w in text & asked) / (
                sum(common[w] for w in text) or 1
            )
            hits[entry.id] = Hit(
                entry.id,
                entry.name,
                round(score + described * extra, 3),
                "name words in the question",
            )
    best = sorted(hits.values(), key=lambda h: -h.score)[:top]
    hits = {h.id: h for h in best}
    if with_parts:
        by_name = {_key(e.name): e for e in entries}
        todo = list(hits.values())
        while todo:
            hit = todo.pop()
            parent = next(e for e in entries if e.id == hit.id)
            for part in parent.builds_on:
                child = by_name.get(_key(part))
                if child and child.id not in hits:
                    hits[child.id] = Hit(
                        child.id, child.name, 0.0, f"part of {parent.name}"
                    )
                    todo.append(hits[child.id])
    return sorted(hits.values(), key=lambda h: -h.score)


def _name_words(name: str) -> list[str]:
    return list(dict.fromkeys(words(_ABBREVIATION.sub("", name))))


def _abbreviation(name: str) -> str:
    match = _ABBREVIATION.search(name)
    if not match:
        return ""
    text = match[1].split(",")[0].strip().casefold()
    return (
        text if re.fullmatch(r"[a-z][a-z0-9_]{1,11}", text) and len(text) >= 3 else ""
    )


def _key(name: str) -> str:
    return " ".join(name.split()).casefold()


def _idf(names: Iterable[list[str]]) -> dict[str, float]:
    names = list(names)
    counts = Counter(w for n in names for w in set(n))
    total = len(names) + 1
    return {w: math.log(total / c) + 0.5 for w, c in counts.items()}


def by_meaning(
    question: Sequence[float], vectors: dict[int, Sequence[float]], top: int = 2
) -> list[int]:
    """The *top* entries whose vectors are closest to the question's (cosine)."""

    def cosine(a: Sequence[float], b: Sequence[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b, strict=True))
        norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
        return dot / norm if norm else 0.0

    ranked = sorted(vectors, key=lambda i: -cosine(question, vectors[i]))
    return ranked[:top]

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep the owner's own words about a column in front of what a model wrote.

An organization's documentation uses the words its people ask with, which a
model's draft made from sample values does not. A documented description is
stored as ``<the owner's text> (documented) <anything else>``: first, so that
it survives clipping and keeps the type a JSON key's text may open with, and
marked, so that a second run can tell it from a draft and replace either.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from auto_ontology.retrieval.text_to_sql.react.jsonb_render import is_json_type

DOCUMENTED = "(documented)"
DRAFT = "(draft)"

#: A key's line as this module writes it; keys may hold spaces or dashes.
_KEY_LINE = re.compile(r"^\s*(?P<path>[^\s:][^:]*?):\s+(?P<text>.+)$")
#: The same in a comment a person wrote, where "Please note: ..." is no key.
_PLAIN_KEY = re.compile(r"[A-Za-z_][\w$-]*(?:\.[A-Za-z_][\w$-]*)*")


@dataclass(frozen=True)
class Described:
    """A stored text split into the owner's part and the rest."""

    documented: str = ""
    other: str = ""

    def __str__(self) -> str:
        if not self.documented:
            return self.other
        return f"{self.documented} {DOCUMENTED} {self.other}".strip()


@dataclass(frozen=True)
class Change:
    """A new description for one column, and the one it replaces."""

    column_id: str
    column: str
    before: str
    after: str


def split(text: str | None) -> Described:
    text = " ".join((text or "").split())
    head, mark, rest = text.partition(DOCUMENTED)
    if not mark:
        return Described(other=text)
    # Reading a description closes it with a full stop, also after the mark.
    rest = rest.strip()
    return Described(head.strip(), "" if rest == "." else rest)


def stored(column: Mapping[str, Any]) -> str:
    """The column's own description, not its semantic attribute's."""
    return column.get("own_description") or column.get("description") or ""


def split_keys(text: str) -> tuple[str, dict[str, str]]:
    """A JSON column's description as its summary and its texts by key path."""
    lines = [line for line in text.splitlines() if line.strip()]
    keys = [m for line in lines[1:] if (m := _KEY_LINE.match(line))]
    return (lines[0].strip() if lines else ""), {m["path"]: m["text"] for m in keys}


def documented_texts(tables: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """What is stored as documented, by ``table.column`` or ``table.column.key``."""
    found = {}
    for table in tables:
        for column in table["columns"]:
            name = f"{table['name']}.{column['name']}"
            texts = {name: stored(column)}
            if is_json_type(column.get("data_type")):
                texts[name], keys = split_keys(stored(column))
                texts |= {f"{name}.{path}": text for path, text in keys.items()}
            found |= {n: d for n, t in texts.items() if (d := split(t).documented)}
    return found


def from_comment(name: str, data_type: object, comment: str) -> dict[str, str]:
    """A database comment by name; one written key by key gives a text per key."""
    if not is_json_type(data_type):
        return {name: " ".join(comment.split())} if comment.strip() else {}
    summary, keys = split_keys(comment)
    if not keys or not all(_PLAIN_KEY.fullmatch(path) for path in keys):
        summary, keys = " ".join(comment.split()), {}
    return {
        n: t
        for n, t in {
            name: summary,
            **{f"{name}.{p}": t for p, t in keys.items()},
        }.items()
        if t
    }


def plan(
    tables: Sequence[Mapping[str, Any]],
    documentation: Mapping[str, str],
    drafts: Mapping[str, Mapping[str, str]] | None = None,
) -> list[Change]:
    """The descriptions to write so that *documentation* comes first everywhere.

    *documentation* is by ``table.column`` or ``table.column.key``, in any case;
    what an earlier run stored as documented stays unless it says otherwise.
    *drafts*, by column and key path, are texts a model wrote knowing the
    documentation, and replace the drafts of the columns they name. Without
    them, a stored draft for a key documented only now is left out: it was
    written without that text and may contradict it. A description certified in
    the UI is a person's decision and is never changed.
    """
    given = {n: " ".join(t.split()) for n, t in documentation.items()}
    by_name = {n.lower(): t for n, t in given.items()}
    drafted = {n.lower(): keys for n, keys in (drafts or {}).items()}
    changes = []
    for table in tables:
        for column in table["columns"]:
            if column.get("own_description_certified"):
                continue
            name, before = f"{table['name']}.{column['name']}", stored(column)
            if is_json_type(column.get("data_type")):
                after = _json(name.lower(), before, given, drafted.get(name.lower()))
            else:
                after = str(_beside(by_name.get(name.lower(), ""), before))
            # Reading a description closes it with a full stop: no change by itself.
            if after and after.rstrip(".") != before.strip().rstrip("."):
                changes.append(Change(str(column["id"]), name, before, after))
    return changes


def _beside(new: str, before: str) -> Described:
    """*new*, or what was documented before, with the rest of *before* kept."""
    old = split(before)
    documented = new or old.documented
    same = _plain(old.other) in ("", _plain(documented))
    return Described(documented, "" if documented and same else old.other)


def _json(
    name: str,
    before: str,
    given: Mapping[str, str],
    drafts: Mapping[str, str] | None,
) -> str:
    summary, keys = split_keys(before)
    documented = {
        path: text
        for full, text in given.items()
        if full.lower().startswith(f"{name}.") and (path := full[len(name) + 1 :])
    }
    first_line = next((t for n, t in given.items() if n.lower() == name), "")
    if not documented and not first_line and drafts is None:
        return before.strip()
    by_path = {p.lower(): t for p, t in documented.items()}
    # Paths as the rows and the store spell them; JSON keys differ by case.
    paths = list(dict.fromkeys([*keys, *(drafts or {})]))
    known = {p.lower() for p in paths}
    lines = []
    for path in [*paths, *(p for p in documented if p.lower() not in known)]:
        old = split(keys.get(path))
        text = _beside(by_path.get(path.lower(), ""), keys.get(path, ""))
        if drafts is not None:
            text = Described(text.documented, " ".join(drafts.get(path, "").split()))
        elif text.documented and not old.documented:
            text = Described(text.documented)
        if str(text):
            lines.append(f"{path}: {text}")
    first = str(_beside(first_line, summary)) or "JSON object."
    return "\n".join([first, *lines])


def _plain(text: str) -> str:
    return " ".join(text.casefold().split()).rstrip(".")

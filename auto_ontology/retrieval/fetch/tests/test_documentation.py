# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

from auto_ontology.retrieval.fetch.bundle import column_entries
from auto_ontology.retrieval.fetch.documentation import (
    documented_texts,
    from_comment,
    plan,
    split,
)

DOCS = {
    "Loaves.crust": "How dark the crust is, from 1 to 5.",
    "loaves.oven.heat": "REAL. Oven heat in degrees.",
}


def _tables(oven: str = "", crust: str = "", **column: Any) -> list[dict[str, Any]]:
    return [
        {
            "name": "loaves",
            "columns": [
                {
                    "id": "c1",
                    "name": "crust",
                    "data_type": "integer",
                    "own_description": crust,
                    **column,
                },
                {
                    "id": "c2",
                    "name": "oven",
                    "data_type": "jsonb",
                    "own_description": oven,
                },
            ],
        }
    ]


def _after(tables: list[dict[str, Any]], docs: Any, drafts: Any = None) -> dict:
    return {c.column: c.after for c in plan(tables, docs, drafts)}


def test_the_owners_words_come_first_and_a_second_run_changes_nothing() -> None:
    drafts = {"loaves.oven": {"heat": "(draft) 180 to 260.", "fan-speed": "(draft) x"}}
    before = _tables("An oven.\nheat: (draft) old", "A shade.")
    after = _after(before, DOCS, drafts)
    assert after == {
        "loaves.crust": "How dark the crust is, from 1 to 5. (documented) A shade.",
        "loaves.oven": "An oven.\n"
        "heat: REAL. Oven heat in degrees. (documented) (draft) 180 to 260.\n"
        "fan-speed: (draft) x",
    }
    stored = _tables(after["loaves.oven"], after["loaves.crust"])
    assert plan(stored, DOCS) == plan(stored, {}) == []
    closed = _tables(f"{after['loaves.oven']}.", f"{after['loaves.crust']}.")
    assert plan(closed, DOCS) == []
    # The documentation of an earlier run stays when only the drafts are new.
    again = _after(stored, {}, {"loaves.oven": {"heat": "(draft) new"}})
    assert "Oven heat in degrees. (documented) (draft) new" in again["loaves.oven"]
    changed = _after(stored, {"loaves.crust": "Darkness."})
    assert changed == {"loaves.crust": "Darkness. (documented) A shade."}


def test_an_older_draft_stays_behind_the_documentation() -> None:
    before = _tables("An oven.\nheat: (draft) A percentage.\nfan: (draft) On or off.")
    after = _after(before, DOCS)["loaves.oven"]
    assert "degrees. (documented) (draft) A percentage.\n" in after
    assert "fan: (draft) On or off." in after


def test_an_attributes_text_is_not_written_into_the_column() -> None:
    before = _tables(description="An attribute's text.")
    after = _after(before, DOCS)["loaves.crust"]
    assert after == "How dark the crust is, from 1 to 5. (documented)"
    column = {**before[0]["columns"][0], "own_description": after}
    shown = column_entries("loaves", column)[0].description
    assert shown == f"{after} An attribute's text."


def test_without_documentation_nothing_is_marked() -> None:
    before = _tables("An oven.\nsome prose", "A shade.")
    assert plan(before, {}) == []
    drafts = {"loaves.oven": {"heat": "(draft) Heat."}}
    assert _after(_tables(), {}, drafts) == {
        "loaves.oven": "JSON object.\nheat: (draft) Heat."
    }


def test_a_text_the_catalog_already_has_is_not_said_twice() -> None:
    after = _after(_tables(crust=DOCS["Loaves.crust"]), DOCS)["loaves.crust"]
    assert after == "How dark the crust is, from 1 to 5. (documented)"


def test_a_certified_description_is_never_changed() -> None:
    before = _tables(crust="Checked.", own_description_certified=True)
    assert "loaves.crust" not in _after(before, DOCS)


def test_a_comment_can_describe_each_key() -> None:
    assert from_comment("t.j", "jsonb", "All.\nheat: Hot.\nfan.speed: Fast.") == {
        "t.j": "All.",
        "t.j.heat": "Hot.",
        "t.j.fan.speed": "Fast.",
    }
    prose = "All.\nPlease note: it is old."
    assert from_comment("t.j", "jsonb", prose) == {"t.j": " ".join(prose.split())}
    assert from_comment("t.c", "integer", " ") == {}


def test_the_bundle_shows_the_documentation_before_an_attributes_text() -> None:
    after = _after(_tables("An oven.", "A shade."), DOCS)
    tables = _tables(after["loaves.oven"], after["loaves.crust"])
    crust, oven = (
        {**c, "description": "An attribute's text."} for c in tables[0]["columns"]
    )
    assert column_entries("loaves", crust)[0].description == after["loaves.crust"]
    whole, heat = column_entries("loaves", oven)
    assert whole.description == "An oven."
    assert (heat.name, heat.type) == ("loaves.oven.heat", "REAL")
    assert heat.description == "Oven heat in degrees. (documented)"
    assert documented_texts(tables) == {
        "loaves.crust": DOCS["Loaves.crust"],
        "loaves.oven.heat": DOCS["loaves.oven.heat"],
    }
    assert split("Hot. (documented).").other == ""

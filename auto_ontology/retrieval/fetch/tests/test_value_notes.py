# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the value notes in the context bundle."""

from __future__ import annotations

from typing import Any

from auto_ontology.retrieval.fetch.bundle import _table
from auto_ontology.retrieval.fetch.contract import FetchTable
from auto_ontology.retrieval.fetch.prompts import CHECKS

ROW: dict[str, Any] = {
    "id": "t1",
    "columns": [
        {"name": "crust", "data_type": "text", "value_notes": {"": ["a", "b"]}},
        {
            "name": "oven",
            "data_type": "jsonb",
            "description": "An oven.\nheat: REAL. Heat.",
            "value_notes": {"Heat": ["hot"], "fan": ["off"]},
        },
        {"name": "flour", "data_type": "text", "value_notes": {}},
        {"name": "salt", "data_type": "text"},
    ],
}
TABLE = FetchTable(name="l", table="loaves", grain="one row per loaf", row_key=[])


def _notes() -> dict[str, list[str]]:
    return {c.name: c.value_notes for c in _table(TABLE, ROW, []).columns}


def test_notes_reach_their_column_or_key_under_the_querys_alias() -> None:
    token = CHECKS.set(frozenset({"value_notes"}))
    try:
        notes = _notes()
    finally:
        CHECKS.reset(token)
    assert notes == {
        "l.crust": ["a", "b"],
        "l.oven": [],
        "l.oven.heat": ["hot"],
        "l.oven.fan": ["off"],  # the catalog does not describe this key
        "l.flour": [],
        "l.salt": [],
    }


def test_without_the_check_the_bundle_is_as_before() -> None:
    notes = _notes()
    assert "l.oven.fan" not in notes
    assert not any(notes.values())

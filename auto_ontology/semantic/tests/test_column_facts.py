# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the measured facts the catalog keeps, on an invented bakery."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from auto_ontology.semantic import column_facts

TABLE = {
    "id": "t1",
    "name": "cakes",
    "schema_name": "public",
    "columns": [
        {"id": "c1", "name": "code", "data_type": "text"},
        {"id": "c2", "name": "price", "data_type": "text"},
        {"id": "c3", "name": "spec", "data_type": "jsonb"},
        {"id": "c4", "name": "baker", "data_type": "text"},
    ],
}


class _Bakery:
    """Shows four rows of a table in which ``code`` repeats further on."""

    dialect = "postgres"
    database_name = "bakery"

    def __init__(self, counted: bool = True) -> None:
        self.counted = counted
        self.asked: list[str] = []

    def qualify(self, schema: str | None, table: str) -> str:
        return f"{schema}.{table}"

    def execute(self, sql: str, **_: Any) -> pd.DataFrame:
        self.asked.append(sql)
        if "DISTINCT" in sql:
            if not self.counted:
                raise TimeoutError
            return pd.DataFrame([[8, 4]])
        if "COUNT(*)" in sql:
            return pd.DataFrame({"n": [4]})
        return pd.DataFrame(
            {
                "code": ["a", "b", "c", "d"],
                "price": ["4", "4", "4", "n/a"],
                "spec": [{"size": {"cm": None}, "layers": 2}] * 4,
            }
        )


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    kept: dict[str, Any] = {}
    for name in ("value_notes", "distinct_ratios", "uniqueness"):
        monkeypatch.setattr(
            column_facts,
            f"store_column_{name}",
            lambda table_id, values, name=name: kept.update({name: values}),
        )
    monkeypatch.setattr(column_facts, "pii_column_names", lambda columns: {"baker"})
    return kept


def test_the_facts_of_a_table_are_kept(stored: dict[str, Any]) -> None:
    bakery = _Bakery()
    profiles, skipped = column_facts.profile_tables(bakery, [TABLE])
    assert skipped == {}
    assert column_facts.store_facts(bakery, [TABLE], profiles) == 2
    assert stored["value_notes"] == {
        "code": {},
        "price": {"": ['probably a missing value: "n/a" (1)']},
        "spec": {"size.cm": ["no row has a value"]},
    }
    # The rows read never repeat a code; the whole table does.
    assert stored["distinct_ratios"] == {"code": 0.5, "price": 0.5}
    assert stored["uniqueness"] == {"code": False, "price": False}
    assert not any("baker" in sql for sql in bakery.asked)


def test_without_the_count_nothing_is_called_unique(stored: dict[str, Any]) -> None:
    bakery = _Bakery(counted=False)
    profiles, _ = column_facts.profile_tables(bakery, [TABLE])
    column_facts.store_facts(bakery, [TABLE], profiles)
    assert "code" not in stored["uniqueness"]


def test_a_table_that_cannot_be_read_is_named(stored: dict[str, Any]) -> None:
    class Closed(_Bakery):
        def execute(self, sql: str, **_: Any) -> pd.DataFrame:
            raise PermissionError("closed")

    profiles, skipped = column_facts.profile_tables(Closed(), [TABLE])
    assert profiles == []
    assert skipped == {"cakes": "PermissionError: closed"}

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for profiling columns on all their rows, on an invented bakery."""

from __future__ import annotations

import datetime as dt
import random
from decimal import Decimal
from typing import Any

import pandas as pd
import pytest

from auto_ontology.semantic.column_profile import (
    as_number,
    find_relations,
    flatten,
    name_words,
    profile_table,
    profile_values,
)


class _Rows:
    """A connector that serves one frame and remembers what it was asked."""

    dialect = "postgres"

    def __init__(self, frame: pd.DataFrame, total: int | None = None) -> None:
        self.frame, self.total = frame, total
        self.asked: list[str] = []

    def execute(self, sql: str, **_: Any) -> pd.DataFrame:
        self.asked.append(sql)
        if "COUNT(*)" in sql:
            return pd.DataFrame({"n": [self.total or len(self.frame)]})
        return self.frame


@pytest.mark.parametrize(
    ("text", "number", "notation"),
    [
        ("12.5", 12.5, "#"),
        ("$1,200.50", 1200.5, "$#"),
        ("-3%", -3, "#%"),
        ("$-7", -7, "$#"),
        ("18.2 °C", 18.2, "#°C"),
        ("4 km/h", 4, "#km/h"),
        ("USD 30", 30, "USD#"),
    ],
)
def test_numbers_written_as_text(text: str, number: float, notation: str) -> None:
    assert as_number(text) == (number, notation)


@pytest.mark.parametrize("text", ["", "n/a", "2024-01-02", "00123", "A7", "1-2"])
def test_texts_that_are_not_numbers(text: str) -> None:
    assert as_number(text) is None


def test_text_numbers_get_a_range_and_keep_the_exceptions() -> None:
    stored = [f"{i}%" for i in range(1, 100)] + ["n/a", None]
    profile, numbers = profile_values("oven.humidity", "text", stored)
    assert profile.kind == "number as text"
    assert (profile.min, profile.median, profile.max) == (1, 50, 99)
    assert profile.notations == {"#%": 99}
    assert profile.not_numbers == ["n/a"]
    assert profile.missing == round(1 / 101, 4)
    assert numbers is not None and numbers[-2:] == [None, None]


def test_codes_with_letters_stay_text() -> None:
    stored = [f"{i}{letter}" for i, letter in enumerate("ABCDEFGH")]
    assert profile_values("shelf.code", "text", stored)[0].kind == "text"


def test_a_unit_that_contradicts_the_name_is_noted() -> None:
    stored = [f"{i} m/s" for i in range(30)]
    notes = profile_values("van.speed_kmh", "text", stored)[0].notes
    assert notes == [
        'numbers stored as text, like "29 m/s" (30 rows)',
        "the name says km/h but the texts are written in m/s",
    ]
    assert len(profile_values("van.share_pct", "text", ["5%"] * 30)[0].notes) == 1


def test_a_short_list_is_complete_and_a_long_one_left_out() -> None:
    few = profile_values("loaf.kind", "text", ["rye"] * 3 + ["oat"])[0]
    assert few.values == {"rye": 3, "oat": 1}
    many = profile_values("loaf.name", "text", [f"loaf {i}" for i in range(50)])[0]
    assert many.values is None and many.distinct == 50


def test_names_of_rows_are_keys() -> None:
    def key(stored: list[Any]) -> bool:
        return profile_values("loaf.x", "", stored)[0].key

    assert key(list(range(5, 25)))
    assert key([f"loaf {i}" for i in range(20)])
    assert not key([i * 3 for i in range(20)])
    assert not key(["rye", "oat"] * 10)


def test_other_kinds() -> None:
    days = [dt.date(2024, 1, 2), dt.date(2023, 5, 1)]
    assert profile_values("a.b", "date", days)[0].min == "2023-05-01"
    assert profile_values("a.b", "bool", [True, False])[0].kind == "boolean"
    assert profile_values("a.b", "numeric", [Decimal("1.5"), 2])[0].kind == "number"
    assert profile_values("a.b", "text", [None, None])[0].missing == 1
    assert "several types" in profile_values("a.b", "json", [1, "x"])[0].notes[0]


def test_a_json_key_is_missing_where_a_row_lacks_it() -> None:
    found = flatten("t.c", [{"a": {"b": 1}}, '{"a": {}, "d": 2}', None])
    assert found == {"t.c.a.b": [1, None, None], "t.c.d": [None, 2, None]}


def test_name_words() -> None:
    assert name_words("t.info.netSpeed_kmh") == ["net", "speed", "kmh"]
    assert name_words("t.SECRating") == ["sec", "rating"]


def _bakery(rows: int = 200) -> dict[str, list[float | None]]:
    pick = random.Random(4)
    price = [round(pick.uniform(2, 90), 2) for _ in range(rows)]
    pieces = [float(pick.randint(1, 60)) for _ in range(rows)]
    tip = [round(pick.uniform(1, 20), 2) for _ in range(rows)]
    return {
        "price": price,
        "pieces": pieces,
        "tip": tip,
        "revenue": [round(p * n, 2) for p, n in zip(price, pieces)],
        "paid": [round(p + t, 2) for p, t in zip(price, tip)],
        # A share stored a hundred times too large.
        "tip_pct": [round(t / p * 10_000, 2) for p, t in zip(price, tip)],
        "grams": [n * 450 for n in pieces],
    }


def test_calculated_columns_are_found_with_their_scale() -> None:
    found = {str(r) for r in find_relations(_bakery())}
    assert "revenue = price × pieces" in found
    assert "paid = price + tip" in found
    assert "tip = 0.0001 × (price × tip_pct)" in found
    assert "grams = 450 × pieces" in found
    assert len(found) == 4


def test_close_prices_are_not_a_formula() -> None:
    pick = random.Random(7)
    base = [pick.uniform(900, 40_000) for _ in range(300)]
    numbers = {
        name: [round(b * pick.uniform(0.999, 1.001), 2) for b in base]
        for name in ("open", "close", "mark")
    }
    numbers["fee"] = [round(pick.uniform(0.01, 0.05), 4) for _ in base]
    assert find_relations(numbers) == []


def test_row_numbers_in_step_are_not_reported() -> None:
    ids = [float(i) for i in range(1, 100)]
    assert find_relations({"id": ids, "link": list(ids)}) == []


def test_a_few_wrong_rows_break_a_relation() -> None:
    numbers = {k: v for k, v in _bakery().items() if k in ("price", "pieces")}
    revenue = _bakery()["revenue"]
    numbers["revenue"] = [1.0] * 10 + revenue[10:]
    assert find_relations(numbers) == []


def test_profile_table_reads_all_rows_and_samples_only_large_tables() -> None:
    table = {
        "name": "sales",
        "schema_name": "shop",
        "columns": [
            {"name": "Price", "data_type": "numeric"},
            {"name": "info", "data_type": "jsonb"},
            {"name": "gone", "data_type": "text"},
        ],
    }
    frame = pd.DataFrame({"Price": [1.0, None], "info": [{"note": "x"}, None]})
    small = _Rows(frame)
    profile = profile_table(small, table)  # type: ignore[arg-type]
    assert small.asked[-1] == 'SELECT * FROM "shop"."sales"'
    assert [c.name for c in profile.columns] == ["sales.Price", "sales.info.note"]
    assert [c.missing for c in profile.columns] == [0.5, 0.5]
    assert profile.as_dict()["relations"] == []

    large = _Rows(frame, total=1_000_000)
    profile = profile_table(large, table, max_rows=1000)  # type: ignore[arg-type]
    assert large.asked[-1].endswith("TABLESAMPLE BERNOULLI (0.100000)")
    assert (profile.rows, profile.rows_read) == (1_000_000, 2)


def _columns(**types: str) -> dict[str, Any]:
    return {
        "name": "cakes",
        "columns": [{"name": n, "data_type": t} for n, t in types.items()],
    }


def test_a_withheld_column_is_never_selected() -> None:
    rows = _Rows(pd.DataFrame({"price": [1, 2, 3]}))
    table = _columns(price="integer", baker="text")
    found = profile_table(rows, table, withheld={"baker"})
    assert [c.name for c in found.columns] == ["cakes.price"]
    assert not any(
        "baker" in sql or "*" in sql.replace("COUNT(*)", "") for sql in rows.asked
    )
    assert profile_table(rows, table, withheld={"baker", "price"}).columns == []


def test_only_a_table_read_in_full_shows_that_a_column_is_empty() -> None:
    frame = pd.DataFrame({"glaze": [None] * 4})
    read = profile_table(_Rows(frame), _columns(glaze="text")).columns[0]
    part = profile_table(_Rows(frame, total=400), _columns(glaze="text"), 4).columns[0]
    assert read.notes == ["no row has a value"]
    assert part.notes == []


def test_a_code_is_explained_by_the_column_with_its_name() -> None:
    frame = pd.DataFrame(
        {
            "oven_code": ["D", "S", "D", "S"],
            "oven_name": ["Deck", "Stone", "Deck", "Stone"],
            "shelf": ["Top", "Low", "Top", "Low"],
        }
    )
    table = _columns(oven_code="text", oven_name="text", shelf="text")
    notes = {c.name: c.notes for c in profile_table(_Rows(frame), table).columns}
    assert notes["cakes.oven_code"] == ["codes, by `oven_name`: D = Deck, S = Stone"]
    assert notes["cakes.oven_name"] == notes["cakes.shelf"] == []

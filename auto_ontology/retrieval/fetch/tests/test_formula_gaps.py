# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for finding formula quantities linked to nothing, on an invented bakery."""

from __future__ import annotations

from typing import Any

import pandas as pd

from auto_ontology.retrieval.fetch.context_review import review
from auto_ontology.retrieval.fetch.formula_gaps import (
    Column,
    FormulaReview,
    quantities,
    review_formulas,
)

COLUMNS = [
    Column("ovens.bakeHours", "Hours the oven baked."),
    Column("ovens.oven_state", "", "text", {"Hot": 4, "Cold": 2}),
    Column("ovens.servCycleHrs", "Hours between two services."),
    Column("loaves.info.crust_grade", "", "text", {"A": 3, "B": 2}),
    Column("loaves.info.unit_price", "Price of one loaf."),
    Column("loaves.info.flour_cost", "Cost of the flour."),
]


def _formula(
    position: int,
    name: str,
    definition: str,
    inputs: dict[str, str] | None = None,
    builds_on: list[int] | None = None,
    kind: str = "calculation_knowledge",
) -> dict[str, Any]:
    return {
        "position": position,
        "name": name,
        "kind": kind,
        "description": "",
        "definition": definition,
        "inputs": [
            {"name": n, "column": c, "meaning": ""} for n, c in (inputs or {}).items()
        ],
        "builds_on": builds_on or [],
    }


def _review(*formulas: dict[str, Any]) -> list[FormulaReview]:
    return review_formulas(formulas, COLUMNS)


def test_quantities_of_each_way_to_write_a_calculation() -> None:
    kind = "calculation_knowledge"
    latex = (
        r"WS = \frac{\text{bake hours}}{\text{service cycle hours}} \times 100, "
        r"\text{where higher values mean more wear.}"
    )
    assert quantities(kind, latex) == ["bake hours", "service cycle hours"]
    words = "LM = (loaf price) minus (flour cost plus one)"
    assert quantities(kind, words) == ["loaf price", "flour cost"]
    symbols = "$$M = P_l - C_f$$ where $P_l$ is Loaf Price and $C_f$ is Flour Cost."
    assert quantities(kind, symbols) == ["Loaf Price", "Flour Cost"]
    prose = "Calculated as the crumb weight divided by the crust weight (g)."
    assert quantities(kind, prose) == ["crumb weight", "crust weight"]


def test_quantities_a_rule_compares() -> None:
    rule = "A loaf whose crust thickness exceeds 5 and crumb moisture is below 0.4"
    assert quantities("domain_knowledge", rule) == [
        "crust thickness",
        "crumb moisture",
    ]


def test_a_missing_link_is_reported_with_its_column() -> None:
    definition = r"WS = \frac{\text{bake hours}}{\text{service cycle hours}}"
    found = _review(
        _formula(
            0,
            "Wear Score (WS)",
            definition,
            {"service cycle hours": "ovens.servCycleHrs"},
        )
    )[0]
    assert [g.quantity for g in found.gaps] == ["bake hours"]
    assert found.gaps[0].columns[0] == "ovens.bakeHours"
    assert not found.linked_to_nothing


def test_a_complete_formula_has_nothing_open() -> None:
    found = _review(
        _formula(
            0,
            "Loaf Margin (LM)",
            "LM = (loaf price) minus (flour cost)",
            {
                "loaf price": "loaves.info.unit_price",
                "flour cost": "loaves.info.flour_cost",
            },
        ),
        _formula(1, "Margin Share", "LM divided by 100", builds_on=[0]),
    )
    assert not any(found)


def test_an_entry_that_defines_the_quantity_is_suggested() -> None:
    found = _review(
        _formula(
            0, "Loaf Crust Grade", "A is best, B is good", kind="value_illustration"
        ),
        _formula(
            1,
            "Bakery Score",
            "BS = (crust grade value) multiplied by (1 if the oven state is hot)",
            {"oven state": "ovens.oven_state"},
        ),
    )[1]
    assert [g.quantity for g in found.gaps] == ["crust grade value"]
    assert found.gaps[0].columns == ["loaves.info.crust_grade"]
    assert found.gaps[0].entries == ["Loaf Crust Grade"]


def test_one_link_does_not_hide_a_similar_quantity() -> None:
    found = _review(
        _formula(
            0,
            "Price Gap",
            "PG = (highest loaf price) - (lowest cake price)",
            {"highest loaf price": "loaves.info.unit_price"},
        )
    )[0]
    assert [g.quantity for g in found.gaps] == ["lowest cake price"]


def test_texts_used_as_a_number_are_reported() -> None:
    link = {"crust grade": "loaves.info.crust_grade"}
    open_, ruled = _review(
        _formula(0, "Crust Points", "CP = (crust grade) times (2)", link),
        _formula(1, "Crust Marks", "CM = (crust grade) times 2, where A is 3", link),
    )
    assert open_.text_inputs == [
        "crust grade = loaves.info.crust_grade stores texts: A, B"
    ]
    assert not ruled.text_inputs


def test_review_reports_and_goes_on_after_a_bad_table() -> None:
    class Bakery:
        dialect = "postgres"

        def execute(self, sql: str, **_: Any) -> pd.DataFrame:
            if "broken" in sql:
                raise RuntimeError("no such table")
            if "COUNT(*)" in sql:
                return pd.DataFrame({"n": [30]})
            return pd.DataFrame({"bakeHours": [f"{i}h" for i in range(30)]})

    tables = [
        {"name": n, "schema_name": "public", "columns": [column]}
        for n, column in (
            ("ovens", {"name": "bakeHours", "data_type": "text"}),
            ("broken", {"name": "x", "data_type": "text"}),
        )
    ]
    formulas = [_formula(0, "Wear", "W = (bake hours) / 8")]
    report = review(Bakery(), tables, formulas)  # type: ignore[arg-type]
    assert [t["table"] for t in report["tables"]] == ["ovens"]
    assert list(report["tables not profiled"]) == ["broken"]
    assert report["formulas"][0]["gaps"][0]["columns"] == ["ovens.bakeHours"]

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
    TextInput,
    propose_links,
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
        TextInput("crust grade", "loaves.info.crust_grade", ["A", "B"])
    ]
    assert not ruled.text_inputs


def _proposed(*formulas: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return propose_links(_review(*formulas), COLUMNS)


def test_a_clear_column_is_proposed_as_unconfirmed() -> None:
    grade = _formula(0, "Loaf Crust Grade", "A is best", kind="value_illustration")
    score = _formula(1, "Loaf Score", "LS = (crust grade value) times (bake hours)")
    links = _proposed(grade, score)["Loaf Score"]
    assert links["inputs"] == [
        {
            "name": "crust grade value",
            "column": "loaves.info.crust_grade",
            "meaning": "unconfirmed, matched by name; stores A, B; see Loaf Crust Grade",
        },
        {
            "name": "bake hours",
            "column": "ovens.bakeHours",
            "meaning": "unconfirmed, matched by name",
        },
    ]
    assert links["builds_on"] == ["Loaf Crust Grade"]


def test_nothing_is_proposed_when_two_columns_fit_or_none_does() -> None:
    twins = [
        Column("a.crumb_weight", kind="number"),
        Column("b.crumb_weight", kind="number"),
    ]
    formula = _formula(0, "Crumbs", "C = (crumb weight) / 2")
    assert not propose_links(review_formulas([formula], twins), twins)
    assert not _proposed(_formula(0, "Cakes", "C = (icing thickness) / 2"))


def test_keys_dates_and_free_texts_are_not_proposed_to_a_calculation() -> None:
    formula = _formula(0, "Crumbs", "C = (crumb weight) / 2")
    for column in (
        Column("a.crumb_weight", kind="number", key=True),
        Column("a.crumb_weight", kind="date"),
        Column("a.crumb_weight", kind="text"),
    ):
        assert not propose_links(review_formulas([formula], [column]), [column])


def test_an_entry_for_a_ratio_of_the_quantity_is_not_that_quantity() -> None:
    links = _proposed(
        _formula(0, "Flour Cost Ratio", "FCR = (flour cost) / (loaf price)"),
        _formula(1, "Waste", "W = (flour cost) times 2"),
    )["Waste"]
    assert links["builds_on"] == []


def test_an_entry_on_another_subject_is_not_proposed() -> None:
    crust = _formula(0, "Pizza Crust Grade", "A is best", kind="value_illustration")
    score = _formula(1, "Loaf Score", "LS = (crust grade) times (bake hours)")
    links = _proposed(crust, score)["Loaf Score"]
    assert links["builds_on"] == []
    assert "see" not in links["inputs"][0]["meaning"]


def test_a_short_form_that_fits_two_words_is_not_proposed() -> None:
    columns = [Column("ovens.vol_meter", "", "number")]
    swing = _formula(0, "Heat Risk", "HR = (volatility) times (2)")
    other = _formula(1, "Oven Load", "OL = (loaf volume) times (2)")
    assert propose_links(review_formulas([swing], columns), columns)
    review = review_formulas([swing, other], columns)
    assert review[0].gaps[0].columns == ["ovens.vol_meter"]
    assert "Heat Risk" not in propose_links(review, columns)


def test_the_form_and_the_last_part_of_a_name_decide() -> None:
    columns = [
        Column("ovens.heat_profile.heat_idx", "", "number"),
        Column("ovens.heat_profile.heat_pct", "", "number"),
        Column("ovens.heat_profile.door_count", "", "number"),
    ]
    formula = _formula(0, "Bake Load", "BL = (heat percent) times (3)")
    links = propose_links(review_formulas([formula], columns), columns)["Bake Load"]
    assert [i["column"] for i in links["inputs"]] == ["ovens.heat_profile.heat_pct"]


def test_a_number_replaces_a_text_where_the_formula_calculates() -> None:
    columns = [
        Column("ovens.heat_level", "", "text", {"High": 3, "Low": 2}),
        Column("ovens.heat_score", "", "number"),
    ]
    linked = _formula(
        0,
        "Bake Risk",
        "BR = (heat level) multiplied by (2)",
        {"heat level": "ovens.heat_level"},
    )
    unlinked = _formula(1, "Bake Load", "BL = (heat level) multiplied by (3)")
    tested = _formula(
        2,
        "Bake Fee",
        "BF = (2 if heat level is High, 1 otherwise)",
        {"heat level": "ovens.heat_level"},
    )
    links = propose_links(review_formulas([linked, unlinked, tested], columns), columns)
    assert links["Bake Risk"]["replaces"] == [
        {"name": "heat level", "column": "ovens.heat_level"}
    ]
    for name in ("Bake Risk", "Bake Load"):
        assert [i["column"] for i in links[name]["inputs"]] == ["ovens.heat_score"]
    assert "Bake Fee" not in links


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

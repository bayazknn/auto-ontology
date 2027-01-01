# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for what is said about a column's values, and what is left unsaid."""

from __future__ import annotations

import pytest

from auto_ontology.semantic.column_profile import profile_values
from auto_ontology.semantic.value_notes import (
    SHARE,
    code_notes,
    missing_texts,
    placeholder_number,
)


def test_texts_that_stand_for_a_missing_value() -> None:
    assert missing_texts({"Rye": 5, "N/A": 2}) == 'probably a missing value: "N/A" (2)'
    # A state with its opposite, and a column with nothing else.
    assert missing_texts({"Known": 5, "Unknown": 2}) is None
    assert missing_texts({"unknown": 2}) is None


@pytest.mark.parametrize("text", ["Missing", "None", "Not Applicable"])
def test_an_answer_is_a_gap_only_among_numbers(text: str) -> None:
    assert missing_texts({"Complete": 5, text: 2}) is None
    assert missing_texts({"2010 to 2014": 5, text: 2}) == (
        f'probably a missing value: "{text}" (2)'
    )


def test_spellings_of_one_text_are_counted_together() -> None:
    written = {"2010": 5, "Not applicable": 3, "NOT\tApplicable": 2, "": 4}
    assert missing_texts(written) == (
        'probably a missing value: "Not applicable" (5), case and spaces vary'
    )


def test_a_number_far_off_the_others_stands_for_a_missing_value() -> None:
    weights = [float(v) for v in range(20)]
    assert placeholder_number([-999.0] * 3 + weights) == (
        "probably a missing value: -999 (3 rows)"
    )
    assert placeholder_number(weights + [9999.0] * 4) == (
        "probably a missing value: 9999 (4 rows)"
    )


@pytest.mark.parametrize(
    "known",
    [
        [-1.0] * 9 + [1.0, 2.0, 3.0],  # few values: a code of its own
        [-1.0] * 2 + [float(v) for v in range(20)],  # too rare to be a habit
        sorted([float(v) for v in range(-40, 20)] + [-9.0] * 5),  # among others
        [float(v) for v in range(900, 999)] + [999.0] * 3,  # just the largest
    ],
)
def test_numbers_that_are_measurements_or_codes(known: list[float]) -> None:
    assert placeholder_number(known) is None


def test_a_percent_column_that_stores_shares() -> None:
    shares = [0.1, 0.25, 0.9]
    assert profile_values("t.waste_pct", "real", shares)[0].notes == [SHARE]
    assert profile_values("t.score", "real", shares)[0].notes == [
        "every value is between 0 and 1"
    ]


def test_mixed_notations_and_texts_among_numbers_are_told() -> None:
    stored = ["$12"] * 20 + ["USD 15"] * 10 + ["ask"] * 2
    assert profile_values("t.cost", "text", stored)[0].notes == [
        "numbers stored as text in more than one way, "
        'like "$12" (20 rows), "USD 15" (10 rows)',
        'rows with a text and no number: "ask" (2)',
    ]


@pytest.mark.parametrize(
    ("code", "label"),
    [
        (["Y", "N"], ["Yes please", "No thanks"]),  # says itself
        (["A", "A"], ["Apple", "Almond"]),  # one code, two texts
        (["Gold", "Blue"], ["First", "Second"]),  # words, not codes
    ],
)
def test_columns_that_explain_nothing(code: list[str], label: list[str]) -> None:
    assert code_notes({"t.kind_code": code, "t.kind_name": label}) == {}


def test_only_a_column_about_the_same_thing_explains_a_code() -> None:
    values = ["1", "2"]
    assert code_notes({"t.tier": values, "t.age_band": ["young", "old"]}) == {}
    assert code_notes({"t.tier_id": values, "t.tier": ["Low", "High"]}) == {
        "t.tier_id": "codes, by `tier`: 1 = Low, 2 = High"
    }

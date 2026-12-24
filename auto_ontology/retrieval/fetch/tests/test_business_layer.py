# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.retrieval.fetch import business_layer
from auto_ontology.retrieval.fetch import business_layer_build as build
from auto_ontology.retrieval.fetch.business_layer import StoredLayer, spelling_issues
from auto_ontology.retrieval.fetch.business_layer_build import agree, merge_same
from auto_ontology.retrieval.fetch.contract import (
    BusinessLayer,
    ColumnValue,
    FetchFilter,
    FetchJoin,
    Formula,
    FormulaInput,
    JoinKey,
    JoinPath,
    JoinStep,
    KnowledgeEntry,
    ValueDictionary,
)
from auto_ontology.retrieval.fetch.join_graph import join_cost, table_edges
from auto_ontology.retrieval.fetch.rules import join_issues
from auto_ontology.retrieval.fetch.structure import FetchStructure, Source

STATUS = ValueDictionary(
    column="orders.status",
    untidy=True,
    values=[
        ColumnValue(value="Open", also=["o", "pending"], rows=9),
        ColumnValue(value="Closed", rows=4),
    ],
)


@pytest.fixture(autouse=True)
def _no_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests make no network calls: the search by meaning fails unless a test gives vectors."""
    from auto_ontology.retrieval.fetch import business_layer
    from auto_ontology.utils import embedding

    def fail(*_args: object, **_kw: object) -> None:
        raise RuntimeError("no network in tests")

    monkeypatch.setattr(embedding, "embed_texts", fail)
    monkeypatch.setattr(business_layer, "_VECTORS", {})


LAYER = StoredLayer(
    [
        Formula(
            id=1,
            name="Net Revenue (NR)",
            definition="price - fee",
            inputs=[FormulaInput(name="fee", column="payments.fee")],
        ),
        Formula(
            id=2, name="Margin", definition="NR / cost", builds_on=["Net Revenue (NR)"]
        ),
        Formula(id=3, name="Churn", definition="lost / all"),
    ],
    [
        STATUS,
        ValueDictionary(
            column="payments.kind", values=[ColumnValue(value="Card", rows=1)]
        ),
    ],
)


def test_a_formula_comes_with_those_it_uses() -> None:
    found = LAYER.formulas_for("What is the margin per region?", [])
    assert [f.name for f in found] == ["Net Revenue (NR)", "Margin"]
    assert found[0].definition == "price - fee" and not found[0].given


def test_a_formula_the_request_brings_keeps_the_requests_id_and_no_text() -> None:
    entry = KnowledgeEntry(id=40, name="net revenue (nr)", definition="price - fee")
    (found,) = LAYER.formulas_for("What did we earn?", [entry])
    assert (found.id, found.given, found.definition) == (40, True, "")
    assert found.inputs[0].column == "payments.fee"


def test_values_come_with_the_tables_read_or_a_value_the_question_names() -> None:
    assert LAYER.values_for("How many pending orders?", []) == [STATUS]
    assert LAYER.values_for("How many orders?", []) == []
    assert LAYER.values_for("How many orders?", [], {"orders", "payments"}) == [STATUS]


def test_a_filter_must_cover_every_spelling() -> None:
    layer = BusinessLayer(values=[STATUS])
    part = FetchFilter(column="orders.status", op="=", value="open", source="question")
    missed, untidy = spelling_issues(layer, [part])
    assert "'o', 'pending'" in missed and "LOWER" in untidy
    tidy = layer.model_copy(
        update={"values": [STATUS.model_copy(update={"untidy": False})]}
    )
    full = part.model_copy(update={"op": "in", "value": ["Open", "o", "pending"]})
    assert spelling_issues(tidy, [full]) == []


def test_values_merge_under_the_most_frequent_and_agree_across_columns() -> None:
    values = [
        ColumnValue(value=v, rows=n) for v, n in (("Yes", 5), ("y", 2), ("No", 1))
    ]
    merged = merge_same(
        ValueDictionary(column="a.b", values=values), [["y", "yes"], ["made up"]]
    )
    assert [(v.value, v.also, v.rows) for v in merged.values] == [
        ("Yes", ["y"], 7),
        ("No", [], 1),
    ]
    rows = [
        {"entries": [{"value": v, "also": [], "rows": n}]}
        for v, n in (("GAMA", 2), ("Gama", 40))
    ]
    assert [r["entries"][0]["value"] for r in agree(rows)] == ["Gama", "Gama"]


def _structure(*joins: FetchJoin, tables: tuple[str, ...]) -> FetchStructure:
    return FetchStructure(None, [Source(t, t, t) for t in tables], list(joins), [])


def _join(
    left: str, right: str, verified: bool = True, kind: str = "inner"
) -> FetchJoin:
    a, b = left.split(".")[0], right.split(".")[0]
    return FetchJoin(
        left=a,
        right=b,
        kind=kind,
        on=[JoinKey(left=left, right=right)],
        verified=verified,
    )


PATH = JoinPath(
    tables=["audit", "flow"],
    via=["profile"],
    steps=[
        JoinStep(
            left="audit", right="profile", left_matched=1, right_matched=0.3,
            on=[JoinKey(left="audit.profile_id", right="profile.id")],
        )
    ],
)  # fmt: skip


def test_a_join_off_the_path_names_the_path() -> None:
    structure = _structure(
        _join("audit.id", "flow.id", False), tables=("audit", "flow")
    )
    (issue,) = join_issues(structure, PATH, ["audit.profile_id = profile.id"])
    assert "audit.profile_id = profile.id" in issue


def test_an_inner_join_that_drops_rows_is_raised_and_a_left_join_is_not() -> None:
    path = PATH.model_copy(update={"via": []})
    drops = _join("profile.id", "audit.profile_id")
    tables = ("profile", "audit")
    (issue,) = join_issues(_structure(drops, tables=tables), path, [])
    assert "keeps only 30% of the profile rows" in issue
    kept = drops.model_copy(update={"kind": "left"})
    assert join_issues(_structure(kept, tables=tables), path, []) == []
    keeps_all = _join("audit.profile_id", "profile.id")
    assert join_issues(_structure(keeps_all, tables=tables), path, []) == []


def test_fewer_joins_win_then_the_one_that_keeps_more_rows() -> None:
    assert join_cost(1, 0.9, True) < join_cost(1, 0.2, True) < 2 * join_cost(1, 1, True)
    assert join_cost(1, 1, False) == 2


def test_the_columns_of_a_composite_key_are_one_edge(monkeypatch) -> None:
    def edge(source: str, target: str) -> dict:
        return {
            "kind": "declared", "source_table": "s", "target_table": "t",
            "source_column": source, "target_column": target,
        }  # fmt: skip

    monkeypatch.setattr(
        "auto_ontology.retrieval.fetch.join_graph.fetch_direct_join_edges",
        lambda _: [edge("a", "x"), edge("b", "y")],
    )
    both = [{"id": 1, "name": "s", "pk": []}, {"id": 2, "name": "t", "pk": ["x", "y"]}]
    assert [e["on"] for e in table_edges(both)] == [[("a", "x"), ("b", "y")]]
    both[1]["pk"] = ["x"]  # two roles, not one key
    assert len(table_edges(both)) == 2


def test_a_quantity_another_entry_calculates_is_not_linked_to_a_column(
    monkeypatch,
) -> None:
    prompts = []

    def reply(_llm, messages, _schema):
        prompts.append(messages[0].content)
        return build.FormulaLinks.model_validate(
            {
                "entries": [
                    {
                        "id": 2,
                        "inputs": [
                            {"name": "EER", "column": "kit.energy"},
                            {"name": "safety", "column": "KIT.safety"},
                            {"name": "other", "column": "kit.made_up"},
                        ],
                    }
                ]
            }
        )

    monkeypatch.setattr(build, "invoke_with_structured_output", reply)
    monkeypatch.setattr(
        build,
        "schema_text",
        lambda _: ("", {"kit.energy": "kit.energy", "kit.safety": "kit.safety"}),
    )
    entries = [
        KnowledgeEntry(
            id=1,
            name="Equipment Efficiency Rating (EER)",
            description="",
            definition="",
            kind="calculation_knowledge",
        ),
        KnowledgeEntry(
            id=2,
            name="Safety",
            description="",
            definition="",
            kind="calculation_knowledge",
            children=[1],
        ),
    ]
    rows = build.link_formulas(None, "shop", [], entries)
    assert [i["column"] for i in rows[1]["inputs"]] == ["kit.safety"]
    assert "Equipment Efficiency Rating (EER); Safety" in prompts[0]


def test_a_search_finds_a_formula_the_question_only_paraphrases() -> None:
    question = "Which regions earned the most net of revenue fees?"
    assert LAYER.formulas_for(question, []) == []
    found = LAYER.formulas_for(question, [], search=True)
    assert [f.name for f in found] == ["Net Revenue (NR)"]


def test_the_search_stays_off_when_the_request_brings_its_formulas() -> None:
    entry = KnowledgeEntry(id=40, name="Churn", definition="lost / all")
    question = "Which regions earned the most net of revenue fees?"
    assert LAYER.formulas_for(question, [entry], search=True) == LAYER.formulas_for(
        question, [entry]
    )


def test_a_short_list_is_sent_whole_when_the_request_brings_none() -> None:
    every = [f.name for f in LAYER.formulas]
    assert [
        f.name for f in LAYER.formulas_for("Anything?", [], all_up_to=10_000)
    ] == every
    assert LAYER.formulas_for("Anything?", [], all_up_to=1) == []
    entry = KnowledgeEntry(id=40, name="Churn", definition="lost / all")
    assert [f.name for f in LAYER.formulas_for("Q?", [entry], all_up_to=10_000)] == [
        "Churn"
    ]


def test_the_search_adds_the_formula_closest_in_meaning(monkeypatch) -> None:
    from auto_ontology.retrieval.fetch import business_layer
    from auto_ontology.utils import embedding

    def embed(texts, params, input_type):
        return [
            [1.0, 0.0] if "Churn" in t or "lose" in t else [0.0, 1.0] for t in texts
        ]

    monkeypatch.setattr(embedding, "embed_texts", embed)
    monkeypatch.setattr(embedding, "get_embed_params", lambda: None)
    monkeypatch.setattr(business_layer, "_VECTORS", {})
    found = LAYER.formulas_for("How many customers do we lose?", [], search=True)
    assert "Churn" in [f.name for f in found]


def test_a_failed_embedding_leaves_the_search_by_words(monkeypatch) -> None:
    from auto_ontology.retrieval.fetch import business_layer
    from auto_ontology.utils import embedding

    def fail(*_args, **_kw):
        raise RuntimeError("no network")

    monkeypatch.setattr(embedding, "embed_texts", fail)
    monkeypatch.setattr(business_layer, "_VECTORS", {})
    found = LAYER.formulas_for(
        "Which regions earned the most net of revenue fees?", [], search=True
    )
    assert [f.name for f in found] == ["Net Revenue (NR)"]


def test_proposed_links_are_read_only_when_switched_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def row(position: int, name: str, inputs: list[dict[str, str]]) -> dict[str, Any]:
        return {
            "position": position,
            "name": name,
            "kind": "calculation_knowledge",
            "description": "",
            "definition": "",
            "inputs": inputs,
            "builds_on": [],
        }

    fee = {"name": "fee", "column": "payments.fee", "meaning": ""}
    rows = [row(4, "Net Revenue", [fee]), row(7, "Price Class", [])]
    monkeypatch.setattr(business_layer, "fetch_formulas", lambda _: rows)
    monkeypatch.setattr(business_layer, "fetch_value_dictionaries", lambda _: [])
    price = {"name": "price", "column": "orders.price", "meaning": "unconfirmed"}
    proposed = {
        "Net Revenue": {
            "inputs": [price, {**fee, "column": "orders.fee"}],
            "builds_on": ["Price Class", "Gone"],
        }
    }
    (tmp_path / "shop.json").write_text(json.dumps(proposed), encoding="utf-8")

    monkeypatch.delenv("PROPOSED_LINKS_DIR", raising=False)
    revenue = StoredLayer.load("shop").formulas[0]
    assert [i.column for i in revenue.inputs] == ["payments.fee"]

    monkeypatch.setenv("PROPOSED_LINKS_DIR", str(tmp_path))
    revenue = StoredLayer.load("shop").formulas[0]
    assert [i.column for i in revenue.inputs] == ["payments.fee", "orders.price"]
    assert revenue.inputs[1].meaning == "unconfirmed"
    assert revenue.builds_on == ["Price Class"]
    assert len(StoredLayer.load("other").formulas[0].inputs) == 1

    better = {"name": "fee", "column": "payments.fee_number", "meaning": ""}
    proposed["Net Revenue"] = {
        "inputs": [better],
        "builds_on": [],
        "replaces": [{"name": "fee", "column": "payments.fee"}],
    }
    (tmp_path / "shop.json").write_text(json.dumps(proposed), encoding="utf-8")
    revenue = StoredLayer.load("shop").formulas[0]
    assert [i.column for i in revenue.inputs] == ["payments.fee_number"]


@pytest.mark.parametrize(("setting", "found"), [("", 2), ("3", 3), ("many", 2)])
def test_how_many_formulas_the_search_by_meaning_takes(
    monkeypatch: pytest.MonkeyPatch, setting: str, found: int
) -> None:
    from auto_ontology.utils import embedding

    def embed(texts: list[str], *_: object) -> list[list[float]]:
        return [[1.0, float(i)] for i, _text in enumerate(texts)]

    monkeypatch.setattr(embedding, "embed_texts", embed)
    monkeypatch.setattr(embedding, "get_embed_params", lambda: None)
    monkeypatch.setenv("FORMULAS_BY_MEANING", setting)
    layer = StoredLayer([Formula(id=i, name=f"Loaf {i}") for i in range(5)])
    assert len(layer._by_meaning("How many loaves?")) == found

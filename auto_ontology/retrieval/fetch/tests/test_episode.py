# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage

from auto_ontology.retrieval.fetch import (
    bundle,
    business_layer,
    episode,
    join_graph,
    submit,
)
from auto_ontology.retrieval.fetch.bundle import column_entries
from auto_ontology.retrieval.fetch.catalog import Edge, FetchCatalog
from auto_ontology.retrieval.fetch.contract import (
    ContextRequest,
    FetchRequest,
    FetchResponse,
    KnowledgeEntry,
    RefetchHint,
    TableRef,
)
from auto_ontology.retrieval.fetch.prompts import user_message
from auto_ontology.retrieval.fetch.structure import Source
from auto_ontology.retrieval.fetch.tests.fakes import table
from auto_ontology.retrieval.text_to_sql.react import empty_result, loop
from auto_ontology.retrieval.text_to_sql.react import run_sql as run_sql_module
from auto_ontology.retrieval.text_to_sql.react.fanout import KeyProfile
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import (
    SHOP_CATALOG,
    SHOP_SCRIPT,
    FakeCatalog,
    ScriptedModel,
    SQLiteConnector,
    call,
    show_shop_tables,
)

SQL = (
    "SELECT o.*, c.* FROM orders o JOIN customers c ON c.customer_id = o.cust_ref "
    "WHERE c.status = 'ACTIVE'"
)
ACTIVE = {"condition": "c.status = 'ACTIVE'", "source": "kb", "knowledge_id": 7}
KNOWLEDGE = KnowledgeEntry(
    id=7, name="Active customer", definition="status is ACTIVE", children=[8]
)
FORMULAS = [
    {
        "position": 7,
        "name": "Active customer",
        "kind": "",
        "description": "",
        "definition": "status is ACTIVE",
        "inputs": [{"name": "status", "column": "customers.status", "meaning": ""}],
        "builds_on": [],
    }
]
VALUES = [
    {
        "table": "customers",
        "column": "status",
        "json_path": "",
        "untidy": False,
        "entries": [{"value": "ACTIVE", "also": [], "rows": 2}],
    }
]


@pytest.fixture(autouse=True)
def shop(monkeypatch: pytest.MonkeyPatch) -> None:
    tables = [
        table(
            "orders",
            ["order_id"],
            order_id="integer",
            cust_ref="integer",
            amount="real",
            discount="real",
        ),
        table("customers", ["customer_id"], customer_id="integer", status="text"),
    ]
    catalog = FetchCatalog(
        {t["name"]: t for t in tables},
        [Edge(("orders", "cust_ref"), ("customers", "customer_id"), True)],
        {t["name"]: KeyProfile(pk=tuple(t["pk"])) for t in tables},
    )
    for module in (run_sql_module, empty_result):
        monkeypatch.setattr(module, "catalog_for", lambda *_: FakeCatalog(SHOP_CATALOG))
    for module in (submit, episode):
        monkeypatch.setattr(module, "load_catalog", lambda *_: catalog)

    monkeypatch.setattr(episode, "all_tables", lambda *_: tables)
    monkeypatch.setattr(join_graph, "_driver", lambda: None)
    monkeypatch.setattr(business_layer, "fetch_formulas", lambda _: FORMULAS)
    monkeypatch.setattr(business_layer, "fetch_value_dictionaries", lambda _: VALUES)

    def retrieve(ctx: Any, query: str, kinds: Any = None) -> str:
        show_shop_tables(ctx)
        return "TABLE orders"

    monkeypatch.setattr(loop, "retrieve", retrieve)
    monkeypatch.setattr(
        bundle,
        "fetch_terms_representing",
        lambda ids: [
            {
                "table_id": "id-orders",
                "term_id": "t1",
                "name": "Order (shop.public.orders)",
                "description": "A purchase.",
                "synonyms": ["sale"],
            }
        ],
    )
    monkeypatch.setattr(
        bundle, "fetch_sql_attributes_by_term_id", lambda term_id: [{"id": "a1"}]
    )
    monkeypatch.setattr(
        bundle,
        "fetch_sql_attributes_with_sql",
        lambda ids: [
            {
                "id": "a1",
                "name": "Revenue",
                "description": "",
                "expression": "SUM(amount - discount)",
                "sql": "SELECT ...",
                "term_name": "Order",
            }
        ],
    )


def _run(
    *calls: dict, knowledge: list[KnowledgeEntry] | None = None, **request: Any
) -> tuple[FetchResponse, ScriptedModel]:
    replies = [AIMessage(content="", tool_calls=[c]) for c in calls]
    model = ScriptedModel([*replies])
    response = episode.run_fetch(
        FetchRequest(
            question="Revenue of active customers?",
            database="shop",
            external_knowledge=[KNOWLEDGE] if knowledge is None else knowledge,
            **request,
        ),
        SQLiteConnector(SHOP_SCRIPT),
        model,
    )
    return response, model


def _submissions(response: FetchResponse) -> list[str]:
    return [s.content for s in response.fetch.trajectory if s.name == "submit_fetch"]


def test_a_fetch_returns_the_structured_query_and_its_context() -> None:
    response, model = _run(
        call("retrieve", "1", query="active customers"),
        call("submit_fetch", "2", sql=SQL, filters=[ACTIVE], assumptions=["None."]),
    )

    fetch, context = response.fetch, response.context
    assert (fetch.status, fetch.sql, fetch.warnings) == ("submitted", SQL, [])
    assert [(t.name, t.grain, t.row_key) for t in fetch.tables] == [
        ("orders", "one row per Order", ["orders.order_id"]),
        ("customers", "one row per customers", ["customers.customer_id"]),
    ]
    assert fetch.joins[0].cardinality == "N:1"
    assert fetch.filters[0].model_dump() == {
        "column": "customers.status",
        "op": "=",
        "value": "ACTIVE",
        "source": "kb",
        "knowledge_id": 7,
    }
    assert _submissions(response) == ["Accepted: 3 rows."]
    assert context is not None
    assert context.tables[0].terms[0].synonyms == ["sale"]
    assert context.foreign_keys[0].left == "orders.cust_ref"
    assert context.definitions[0].sql == "SUM(amount - discount)"
    assert context.external_knowledge == [KNOWLEDGE]
    assert model.bound_tool_names[0] == ["retrieve", "run_sql", "submit_fetch"]


def test_the_tables_it_did_not_read_are_listed_when_asked() -> None:
    sql = "SELECT o.* FROM orders o"
    submit_it = call("submit_fetch", "2", sql=sql)
    look = call("retrieve", "1", query="orders")

    asked, _ = _run(look, submit_it, checks=["other_tables"])
    assert [t.table for t in asked.context.other_tables] == ["customers"]
    assert asked.context.other_tables[0].columns == ["customer_id", "status"]
    assert _run(look, submit_it)[0].context.other_tables == []


def test_tables_a_key_links_to_the_fetch_come_first() -> None:
    orders = table("orders", ["id"], id="integer", store="integer")
    orders["columns"][1]["semantic_fk"] = "public.stores.id"
    lines = table("lines", ["id"], id="integer", order_ref="integer")
    lines["columns"][1]["semantic_fk"] = "public.orders.id"
    others = bundle.other_tables(
        [Source("o", "o", "orders")],
        [table("audit", ["id"], id="integer"), orders, lines, table("stores", ["id"])],
    )
    assert [(t.table, t.linked) for t in others] == [
        ("lines", True),
        ("stores", True),
        ("audit", False),
    ]


def test_tables_the_caller_chose_get_the_same_bundle() -> None:
    fetched, _ = _run(
        call("retrieve", "1", query="active customers"),
        call("submit_fetch", "2", sql=SQL, filters=[ACTIVE], assumptions=[]),
    )
    request = ContextRequest(
        database="shop",
        tables=[TableRef(name=t, table=t.upper()) for t in ("orders", "customers")],
        external_knowledge=[KNOWLEDGE],
    )

    assert (
        episode.describe_tables(request, SQLiteConnector(SHOP_SCRIPT))
        == fetched.context
    )


def test_an_unknown_table_is_named() -> None:
    request = ContextRequest(
        database="shop", tables=[TableRef(name="refunds", table="refunds")]
    )

    with pytest.raises(KeyError, match="refunds"):
        episode.describe_tables(request, SQLiteConnector(SHOP_SCRIPT))


def test_the_model_reads_the_knowledge_and_why_it_fetches_again() -> None:
    _, model = _run(
        refetch=RefetchHint(
            previous_sql="SELECT 1",
            answer_status="partial",
            next_step="Add the discounts.",
        )
    )

    message = model.seen[0][1].content
    assert "<external_knowledge>\n[7] Active customer" in message
    assert "Builds on: [8]" in message
    assert "Add the discounts." in message


def test_math_is_refused_until_the_query_returns_raw_rows() -> None:
    response, _ = _run(
        call("retrieve", "1", query="x"),
        call("submit_fetch", "2", sql="SELECT SUM(amount) FROM orders", filters=[]),
        call("submit_fetch", "3", sql=SQL, filters=[ACTIVE]),
    )

    assert "SUM(amount)" in _submissions(response)[0]
    assert response.fetch.status == "submitted"


def test_a_judgement_is_raised_once_and_then_becomes_a_warning() -> None:
    narrow = SQL.replace("o.*", "o.order_id, o.amount")
    response, _ = _run(
        call("retrieve", "1", query="x"),
        call("submit_fetch", "2", sql=narrow, filters=[ACTIVE]),
        call("submit_fetch", "3", sql=narrow, filters=[ACTIVE]),
    )

    first, second = _submissions(response)
    assert "orders leaves out 2 of 4 columns" in first
    assert second.startswith("Accepted")
    assert len(response.fetch.warnings) == 1


def test_a_filter_of_unknown_origin_is_an_assumption_with_a_warning() -> None:
    wrong = {**ACTIVE, "knowledge_id": 99}
    response, _ = _run(
        call("retrieve", "1", query="x"),
        call("submit_fetch", "2", sql=SQL, filters=[]),
        call("submit_fetch", "3", sql=SQL, filters=[]),
    )
    cited, _ = _run(
        call("retrieve", "1", query="x"),
        call("submit_fetch", "2", sql=SQL, filters=[wrong]),
    )

    assert response.fetch.filters[0].source == "assumption"
    assert "c.status" in response.fetch.warnings[0].replace('"', "")
    assert "knowledge_id" in _submissions(cited)[0]


def test_a_filter_may_cite_a_formula_of_the_business_layer() -> None:
    def cite(knowledge_id: int) -> FetchResponse:
        return _run(
            call("retrieve", "1", query="x"),
            call(
                "submit_fetch",
                "2",
                sql=SQL,
                filters=[{**ACTIVE, "knowledge_id": knowledge_id}],
            ),
            knowledge=[],
            checks=["search_formulas"],
        )[0]

    response = cite(7)
    assert "[7] Active customer" in response.fetch.trajectory[1].content
    assert _submissions(response) == ["Accepted: 3 rows."]
    assert response.fetch.filters[0].knowledge_id == 7
    assert response.fetch.warnings == []
    assert "knowledge_id" in _submissions(cite(99))[0]


def test_no_rows_is_questioned_once() -> None:
    sql = SQL.replace("ACTIVE", "Active")
    filters = [{"condition": "c.status = 'Active'", "source": "question"}]
    response, _ = _run(
        call("retrieve", "1", query="x"),
        call("submit_fetch", "2", sql=sql, filters=filters),
        call("submit_fetch", "3", sql=sql, filters=filters),
    )

    assert "0 rows" in _submissions(response)[0]
    assert response.fetch.warnings == ["The query returns no rows."]


def test_an_episode_without_a_query_has_no_context() -> None:
    response, _ = _run()

    assert response.fetch.status == "no_submission"
    assert response.context is None


def test_a_json_column_becomes_one_entry_per_key() -> None:
    entries = column_entries(
        "cases",
        {
            "name": "wage",
            "data_type": "jsonb",
            "description": "Wages.",
            "sample_values": [
                "offer.to [unit: offer.unit]",
                "offer.unit [e.g. 'Year', 'Hour']",
                "paid_on [date format: YYYY-MM-DD]",
            ],
        },
    )

    assert [(e.name, e.unit, e.sample_values) for e in entries] == [
        ("cases.wage", None, []),
        ("cases.wage.offer.to", "in cases.wage.offer.unit", []),
        ("cases.wage.offer.unit", None, ["Year", "Hour"]),
        ("cases.wage.paid_on", None, []),
    ]
    assert entries[3].description == "Format: YYYY-MM-DD."


def test_json_keys_keep_their_meaning_when_an_attribute_summarizes_the_column() -> None:
    entries = column_entries(
        "returns",
        {
            "name": "cost",
            "data_type": "jsonb",
            "description": "Costs of a return.",
            "own_description": "JSON costs.\n"
            "disposal.method: Method used. Possible values: Landfill, Recycle.\n"
            "carbon: REAL. Carbon footprint in kg.",
            "sample_values": ["disposal.method", "carbon [e.g. '12.5']"],
        },
    )

    assert [(e.name, e.description) for e in entries] == [
        ("returns.cost", "Costs of a return."),
        (
            "returns.cost.disposal.method",
            "Method used. Possible values: Landfill, Recycle",
        ),
        ("returns.cost.carbon", "Carbon footprint in kg"),
    ]
    assert entries[2].type == "REAL" and entries[2].sample_values == ["12.5"]


def test_a_profiling_warning_is_not_a_sample_value() -> None:
    (entry,) = column_entries(
        "cases",
        {
            "name": "day",
            "data_type": "text",
            "description": "When.",
            "sample_values": ["2024", "[WARNING mixed date formats observed: A, B]"],
        },
    )

    assert entry.sample_values == ["2024"]
    assert entry.description == "When. Warning: mixed date formats observed: A, B."


def test_usage_adds_what_the_provider_charged_on_the_users_own_key() -> None:
    from langchain_core.outputs import ChatGeneration, LLMResult

    message = AIMessage(
        content="",
        usage_metadata={"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
        response_metadata={
            "token_usage": {
                "cost": 0,
                "is_byok": True,
                "cost_details": {"upstream_inference_cost": 0.25},
            }
        },
    )
    counter = episode.UsageCounter()
    for _ in range(2):
        counter.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]))

    assert counter.usage.model_dump() == {
        "llm_calls": 2,
        "input_tokens": 10,
        "output_tokens": 4,
        "cost_usd": 0.5,
    }


def test_strict_rules_change_only_the_joins_and_row_conditions() -> None:
    from auto_ontology.retrieval.fetch import prompts

    default = prompts.system_prompt("postgres", grep=False)
    token = prompts.RULES.set("strict")
    try:
        strict = prompts.system_prompt("postgres", grep=False)
    finally:
        prompts.RULES.reset(token)

    assert "Use LEFT JOIN only when the question asks for every item" in strict
    assert "belongs in WHERE too" in strict and "col IS NOT NULL" not in strict
    assert "a score over 80" in default and "a score over 80" not in strict
    assert prompts.system_prompt("postgres", grep=False) == default


def test_only_the_strict_rules_ask_what_is_left_to_the_analyst() -> None:
    from auto_ontology.retrieval.fetch import prompts

    assert "left_to_analyst" not in str(prompts.submit_fetch_tool())
    token = prompts.RULES.set("strict")
    try:
        tool = prompts.submit_fetch_tool()
    finally:
        prompts.RULES.reset(token)
    assert "left_to_analyst" in tool["function"]["parameters"]["required"]
    assert prompts.SUBMIT_FETCH_TOOL["function"]["parameters"]["required"] == [
        "sql",
        "filters",
    ]


def test_a_fetch_without_a_query_submits_the_last_one_that_ran() -> None:
    from types import SimpleNamespace

    from auto_ontology.retrieval.fetch.episode import _submit_last_query

    seen = []

    def submitter(ctx, sql="", assumptions=None):
        seen.append((sql, ctx.last_answer_attempt))
        return "Accepted: 3 rows.", object()

    trajectory = [
        {
            "role": "ai",
            "tool_calls": [{"name": "run_sql", "args": {"sql": "SELECT 1"}}],
        },
        {"role": "tool", "name": "run_sql", "content": "1 row"},
        {
            "role": "ai",
            "tool_calls": [{"name": "run_sql", "args": {"sql": "SELECT x"}}],
        },
        {"role": "tool", "name": "run_sql", "content": "Error: no column x"},
        {"role": "ai", "content": ""},
    ]
    ctx = SimpleNamespace(last_answer_attempt=False)

    assert _submit_last_query(ctx, submitter, trajectory) == "submitted"
    assert seen == [("SELECT 1", True)]
    assert _submit_last_query(ctx, submitter, trajectory[2:]) is None


def test_a_text_condition_no_row_has_is_raised(monkeypatch) -> None:
    import pandas as pd
    from sqlglot import parse_one

    from auto_ontology.retrieval.fetch import submit
    from auto_ontology.retrieval.fetch.structure import FetchStructure, Source

    probes = []

    def execute(connector, sql, kind=""):
        probes.append(sql)
        return pd.DataFrame() if "'recycling'" in sql else pd.DataFrame({"x": [1]})

    monkeypatch.setattr(submit, "execute_chat_sql", execute)
    structure = FetchStructure(
        statement=parse_one("SELECT 1"),
        sources=[Source("fm", "fm", "financial_management")],
        joins=[],
        conditions=[
            parse_one("fm.method = 'recycling'"),
            parse_one("fm.method = 'Recycle'"),
            parse_one("fm.cost > 5"),
        ],
    )

    issues = submit._unstored_values(None, structure, "postgres")

    assert len(probes) == 2 and '"financial_management" AS "fm"' in probes[0]
    assert len(issues) == 1 and "'recycling'" in issues[0]


def test_the_callers_instructions_have_their_own_section() -> None:
    order = "Divide discount by 100 before you use it."
    text = user_message("How many loaves?", instructions=[order])
    assert f"analyst calculates.\n- {order}\n</instructions>" in text
    assert "<instructions>" not in user_message("How many loaves?", instructions=[])
    assert FetchRequest(question="q", database="d").instructions == []

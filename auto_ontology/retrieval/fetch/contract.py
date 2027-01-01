# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bodies and responses of ``POST /api/fetch`` and ``POST /api/fetch/context``.

The caller is bi-agent, whose ``schemas/fetch_request.schema.json``,
``schemas/fetch_response.schema.json`` and ``schemas/context_request.schema.json``
are the source of these models. It
refuses unknown fields, so a field is added there first.

Columns are named ``table.column``, where ``table`` is :attr:`FetchTable.name`:
the physical name, or the SQL alias when the query reads a table twice. A value
inside a JSON column appends its keys.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class KnowledgeEntry(_Contract):
    """One external-knowledge entry; *children* are the ids it builds on."""

    id: int
    name: str
    description: str = ""
    definition: str = ""
    kind: str = ""
    children: list[int] = []


class ChecklistItem(_Contract):
    """One column the answer table has to show."""

    name: str = Field(min_length=1)
    kind: Literal["label", "measure"]
    how: str = ""
    knowledge_id: int | None = None


class Checklist(_Contract):
    """The question taken apart by the caller, before the first fetch."""

    outputs: list[ChecklistItem] = Field(min_length=1)
    level: Literal["one_row", "per_group"]
    one_row_per: str = ""
    filters: list[str] = []
    result_filters: list[str] = []
    order: str = ""
    limit: int | None = Field(default=None, ge=1)
    missing_values: str = ""
    ties: str = ""


class RefetchHint(_Contract):
    """Why the analysis could not answer from the previous fetch."""

    previous_sql: str
    answer_status: Literal["partial", "no_data", "not_answerable"]
    next_step: str
    warnings: list[str] = []


class FetchRequest(_Contract):
    question: str = Field(min_length=1)
    database: str = Field(min_length=1)
    external_knowledge: list[KnowledgeEntry] = []
    checklist: Checklist | None = None
    refetch: RefetchHint | None = None
    rules: Literal["default", "strict"] = "default"
    checks: list[
        Literal[
            "stored_values",
            "last_query",
            "search_formulas",
            "all_formulas",
            "other_tables",
            "value_notes",
        ]
    ] = []
    instructions: list[str] = []


class TableRef(_Contract):
    """A table the caller reads, under the name its columns get."""

    name: str
    table: str


class ContextRequest(_Contract):
    """Body of ``POST /api/fetch/context``."""

    database: str = Field(min_length=1)
    tables: list[TableRef] = Field(min_length=1)
    question: str = ""
    external_knowledge: list[KnowledgeEntry] = []


class Usage(_Contract):
    """LLM use of the episode; *cost_usd* is null when the provider names no price."""

    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None


class FetchTable(_Contract):
    name: str
    table: str
    db_schema: str = "public"
    grain: str
    row_key: list[str]


class JoinKey(_Contract):
    left: str
    right: str


class FetchJoin(_Contract):
    left: str
    right: str
    kind: Literal["inner", "left", "right", "full", "cross"] = "inner"
    on: list[JoinKey] = []
    condition: str | None = None
    cardinality: Literal["1:1", "1:N", "N:1", "N:M", "unknown"] = "unknown"
    verified: bool


class FetchFilter(_Contract):
    """One ANDed condition; what is not ``column op literal`` is an ``expr``."""

    column: str | None = None
    op: Literal[
        "=",
        "!=",
        "<",
        "<=",
        ">",
        ">=",
        "in",
        "not_in",
        "between",
        "like",
        "ilike",
        "is_null",
        "is_not_null",
        "expr",
    ]
    value: Any = None
    source: Literal["question", "kb", "assumption"]
    knowledge_id: int | None = None


class ToolCall(_Contract):
    name: str
    args: dict[str, Any] = {}


class TrajectoryStep(_Contract):
    role: Literal["system", "human", "ai", "tool", "error", "draft_submission"]
    content: str = ""
    name: str | None = None
    tool_calls: list[ToolCall] = []


class FetchResult(_Contract):
    status: Literal["submitted", "no_submission", "budget_exhausted", "model_error"]
    sql: str = ""
    tables: list[FetchTable] = []
    joins: list[FetchJoin] = []
    filters: list[FetchFilter] = []
    assumptions: list[str] = []
    left_to_analyst: list[str] = []
    warnings: list[str] = []
    trajectory: list[TrajectoryStep] = []
    model: str = ""
    usage: Usage = Usage()
    seconds: float = 0.0


class GlossaryTerm(_Contract):
    name: str
    description: str = ""
    synonyms: list[str] = []


class ContextColumn(_Contract):
    name: str
    type: str
    description: str = ""
    unit: str | None = None
    sample_values: list[Any] = []
    value_notes: list[str] = []


class ContextTable(_Contract):
    name: str
    table: str
    db_schema: str = "public"
    description: str = ""
    grain: str = ""
    row_key: list[str] = []
    terms: list[GlossaryTerm] = []
    columns: list[ContextColumn]


class SqlAttributeDefinition(_Contract):
    name: str
    term: str | None = None
    description: str = ""
    sql: str = ""


class ForeignKey(_Contract):
    left: str
    right: str
    verified: bool


class FormulaInput(_Contract):
    name: str
    column: str
    meaning: str = ""


class Formula(_Contract):
    """A formula or rule linked to the columns it reads.

    *given*: the request's external_knowledge has its text, under the same id.
    """

    id: int
    name: str
    kind: str = ""
    description: str = ""
    definition: str = ""
    inputs: list[FormulaInput] = []
    builds_on: list[str] = []
    given: bool = False


class ColumnValue(_Contract):
    """An agreed spelling; *also* holds tidied texts that mean the same."""

    value: str
    also: list[str] = []
    rows: int


class ValueDictionary(_Contract):
    """One text column's values; *untidy* when case or spaces vary."""

    column: str
    untidy: bool = False
    values: list[ColumnValue]


class BusinessLayer(_Contract):
    formulas: list[Formula] = []
    values: list[ValueDictionary] = []


class JoinStep(_Contract):
    """A key from *left* to *right*, and the share of their rows it matches."""

    left: str
    right: str
    on: list[JoinKey]
    left_matched: float = Field(ge=0, le=1)
    right_matched: float = Field(ge=0, le=1)


class JoinPath(_Contract):
    """The cheapest joins that connect *tables*, through *via* where needed."""

    tables: list[str]
    via: list[str] = []
    steps: list[JoinStep] = []
    unreachable: list[str] = []


class OtherTable(_Contract):
    """A table of the database that the fetch did not read."""

    table: str
    description: str = ""
    linked: bool = False
    columns: list[str] = []


class ContextBundle(_Contract):
    """What the catalog and the semantic layer say about the fetched tables."""

    database: str
    tables: list[ContextTable]
    foreign_keys: list[ForeignKey] = []
    definitions: list[SqlAttributeDefinition] = []
    external_knowledge: list[KnowledgeEntry] = []
    business_layer: BusinessLayer = BusinessLayer()
    join_path: JoinPath | None = None
    other_tables: list[OtherTable] = []


class FetchResponse(_Contract):
    """*context* is null when the episode submitted nothing."""

    fetch: FetchResult
    context: ContextBundle | None = None

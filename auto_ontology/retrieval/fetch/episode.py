# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run one fetch: the question in, the structured fetch and its context out."""

from __future__ import annotations

import os

import logging
import time
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import LLMResult

from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.retrieval.fetch.bundle import (
    build_bundle,
    fetch_tables,
    other_tables,
    represented_terms,
)
from auto_ontology.retrieval.fetch.business_layer import (
    StoredLayer,
    describe_formula,
    describe_values,
    layer_for,
    layer_tables,
)
from auto_ontology.retrieval.fetch.catalog import all_tables, load_catalog
from auto_ontology.retrieval.fetch.contract import (
    ContextBundle,
    ContextRequest,
    FetchRequest,
    FetchResponse,
    FetchResult,
    Formula,
    TrajectoryStep,
    Usage,
)
from auto_ontology.retrieval.fetch.join_graph import join_path
from auto_ontology.retrieval.fetch.prompts import CHECKS, RULES
from auto_ontology.retrieval.fetch.prompts import describe_path, user_message
from auto_ontology.retrieval.fetch.structure import Source
from auto_ontology.retrieval.fetch.submit import FetchSubmitter
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.loop import run_episode
from auto_ontology.retrieval.text_to_sql.react.mode import EpisodeMode

logger = logging.getLogger(__name__)

#: With the all_formulas check, a formula list up to this size is sent whole.
ALL_FORMULAS_TOKENS = int(os.environ.get("FETCH_ALL_FORMULAS_TOKENS", "10000"))


class UsageCounter(BaseCallbackHandler):
    """Adds up what the episode's model calls used."""

    def __init__(self) -> None:
        self.usage = Usage()

    def on_llm_end(self, response: LLMResult, **_: Any) -> None:
        self.usage.llm_calls += 1
        for generation in (g for batch in response.generations for g in batch):
            message = getattr(generation, "message", None)
            tokens = getattr(message, "usage_metadata", None) or {}
            self.usage.input_tokens += tokens.get("input_tokens", 0)
            self.usage.output_tokens += tokens.get("output_tokens", 0)
            reported = getattr(message, "response_metadata", None) or {}
            billed = reported.get("token_usage") or {}
            if (cost := billed.get("cost")) is not None:
                if billed.get("is_byok"):
                    # OpenRouter bills nothing on the user's own provider key,
                    # and reports what the provider charged beside it.
                    upstream = billed.get("cost_details") or {}
                    cost += upstream.get("upstream_inference_cost") or 0.0
                self.usage.cost_usd = (self.usage.cost_usd or 0.0) + cost


def run_fetch(
    request: FetchRequest, connector: SQLDatabase, llm: BaseChatModel
) -> FetchResponse:
    """Blocking: an episode takes as long as its model calls and queries."""
    token = RULES.set(request.rules)
    checks = CHECKS.set(frozenset(request.checks))
    try:
        return _run_fetch(request, connector, llm)
    finally:
        CHECKS.reset(checks)
        RULES.reset(token)


def _run_fetch(
    request: FetchRequest, connector: SQLDatabase, llm: BaseChatModel
) -> FetchResponse:
    started = time.monotonic()
    submitter = FetchSubmitter({e.id for e in request.external_knowledge})
    ctx = ToolContext(
        connectors=[connector],
        database_name=connector.database_name,
        question=request.question,
        submit_fetch=submitter,
        value_notes="value_notes" in request.checks,
    )
    tables = all_tables(ctx, connector)
    submitter.tables = tables
    counter = UsageCounter()
    formulas = _formulas(request)
    submitter.knowledge_ids |= {f.id for f in formulas}
    # bind_tools keeps the client's own callbacks; the client is this request's.
    llm.callbacks = [counter]
    result = run_episode(
        llm,
        ctx,
        question=user_message(
            request.question,
            request.external_knowledge,
            request.refetch,
            checklist=request.checklist,
            instructions=request.instructions,
            **_agreed(request, formulas, tables, connector),
        ),
        dialect=getattr(connector, "dialect", None),
        mode=EpisodeMode.FETCH,
    )
    logger.info("Fetch ended (%s) after %d calls", result.reason, result.tool_calls)
    status = result.reason
    if submitter.accepted is None and "last_query" in CHECKS.get():
        status = _submit_last_query(ctx, submitter, result.trajectory) or status
    fetch = FetchResult(
        status=status,
        trajectory=[TrajectoryStep(**step) for step in result.trajectory],
        model=str(getattr(llm, "model", None) or getattr(llm, "model_name", "")),
        usage=counter.usage,
    )
    context = None
    if (accepted := submitter.accepted) is not None:
        sources, catalog = accepted.structure.sources, accepted.catalog
        terms = represented_terms(sources, catalog)
        fetch.sql = accepted.sql
        fetch.tables = fetch_tables(sources, catalog, terms)
        fetch.joins = accepted.structure.joins
        fetch.filters = accepted.filters
        fetch.assumptions = accepted.assumptions
        fetch.left_to_analyst = accepted.left_to_analyst
        fetch.warnings = accepted.warnings
        context = build_bundle(
            request.database,
            catalog,
            fetch.tables,
            terms,
            request.external_knowledge,
            layer_for(
                request.database,
                request.question,
                request.external_knowledge,
                fetch.tables,
                **_lookup(request),
            ),
            accepted.path,
        )
        if "other_tables" in request.checks:
            context.other_tables = other_tables(sources, tables)
    fetch.seconds = round(time.monotonic() - started, 3)
    return FetchResponse(fetch=fetch, context=context)


_HARNESS_SUBMITTED = (
    "The fetch step ended without submitting; this is the last query it ran "
    "without an error, submitted for it."
)


def _submit_last_query(
    ctx: ToolContext, submitter: FetchSubmitter, trajectory: list[dict[str, Any]]
) -> str | None:
    """Submit the last query the episode ran cleanly, when it ended without one.

    "submitted" when that query is accepted. The checks that only advise are
    skipped, as on the model's own last call.
    """
    for i in range(len(trajectory) - 1, -1, -1):
        step = trajectory[i]
        calls = [c for c in step.get("tool_calls") or [] if c.get("name") == "run_sql"]
        reply = trajectory[i + 1] if i + 1 < len(trajectory) else {}
        if not calls or str(reply.get("content", "")).startswith(("Error", "Not ")):
            continue
        sql = str((calls[-1].get("args") or {}).get("sql") or "")
        if not sql.strip():
            continue
        ctx.last_answer_attempt = True
        _, submission = submitter(ctx, sql=sql, assumptions=[_HARNESS_SUBMITTED])
        return "submitted" if submission is not None else None
    return None


def _lookup(request: Any) -> dict[str, Any]:
    """How the formulas are looked up when the request brings none: its checks."""
    checks = getattr(request, "checks", [])
    return {
        "search": "search_formulas" in checks,
        "all_up_to": ALL_FORMULAS_TOKENS if "all_formulas" in checks else 0,
    }


def _formulas(request: FetchRequest) -> list[Formula]:
    """The business layer's formulas for the question, before any table is chosen."""
    return StoredLayer.load(request.database).formulas_for(
        request.question, request.external_knowledge, **_lookup(request)
    )


def _agreed(
    request: FetchRequest,
    formulas: list[Formula],
    tables: list[dict[str, Any]],
    connector: SQLDatabase,
) -> dict[str, list[str]]:
    """What the business layer and the join graph say before any table is chosen."""
    stored = StoredLayer.load(request.database)
    values = stored.values_for(request.question, formulas)
    path = join_path(
        request.database, sorted(layer_tables(formulas)), tables, connector
    )
    return {
        "formulas": [describe_formula(f) for f in formulas if f.inputs or not f.given],
        "values": [describe_values(v) for v in values],
        "joins": describe_path(path) if path else [],
    }


def describe_tables(request: ContextRequest, connector: SQLDatabase) -> ContextBundle:
    """The bundle for tables the caller chose itself. No model is asked.

    Raises ``KeyError`` with the name of a table the catalog does not have.
    """
    ctx = ToolContext(connectors=[connector], database_name=connector.database_name)
    catalog = load_catalog(ctx, connector, {t.table for t in request.tables})
    spelled = {name.lower(): name for name in catalog.tables}
    for table in request.tables:
        if table.table.lower() not in spelled:
            raise KeyError(table.table)
    sources = [Source(t.name, t.name, spelled[t.table.lower()]) for t in request.tables]
    terms = represented_terms(sources, catalog)
    tables = fetch_tables(sources, catalog, terms)
    return build_bundle(
        request.database,
        catalog,
        tables,
        terms,
        request.external_knowledge,
        layer_for(
            request.database,
            request.question,
            request.external_knowledge,
            tables,
            **_lookup(request),
        ),
        join_path(
            request.database,
            [t.table for t in tables],
            all_tables(ctx, connector),
            connector,
        ),
    )

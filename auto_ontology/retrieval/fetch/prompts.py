# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a fetch episode tells the model: the rules, the tool, the nudges.

Imports nothing from the ReAct package, which reads its fetch texts from here.
"""

from __future__ import annotations

from contextvars import ContextVar

from auto_ontology.retrieval.fetch.contract import (
    Checklist,
    JoinPath,
    KnowledgeEntry,
    RefetchHint,
)

SYSTEM_PROMPT = """\
You choose the data that answers a question about a {dialect} database. You do \
not answer it: an analyst reads the rows your query returns and does every \
calculation in pandas. Your job is which tables, which joins and which filters.

You start with no schema. Find what you need with the tools:
- retrieve: search the semantic layer in business words, or by an exact table \
or column name. It returns tables and columns with their descriptions, stored \
values and join routes. A column that "references" another table is a foreign \
key. Search again whenever something is missing.
- run_sql: check a query and run it. Use it to look at stored values before you \
filter on them, and to test a draft.
{grep}- submit_fetch: give the final query. It is checked; if something is wrong you \
are told and can keep working.

THE QUERY
SELECT t1.*, t2.* FROM table1 t1 JOIN table2 t2 ON ... WHERE ...
- Select alias.* for every table you join. The analyst needs the row keys, the \
names next to the ids and the columns you did not think of. JSON columns come \
whole; the analyst reads their keys.
- No calculation of any kind: no aggregate, GROUP BY, HAVING, window function, \
DISTINCT, LIMIT, CASE or arithmetic in the SELECT list. No CTE, UNION, subquery \
in FROM or set-returning function. This holds even where other notes tell you \
how to cast or round an output.
- Join base tables with JOIN ... ON, on the keys retrieve shows. Use LEFT JOIN \
when a row without a match still counts in the answer. To read a table twice, \
give each reading an alias that names its role, such as manager.
- Join every table the calculation needs: each input of a formula, and the table \
that holds the name or category the question reports by. Join no others: each \
extra inner join can drop rows, and a one-to-many join repeats them.

THE FILTERS
- WHERE holds the conditions that pick rows before any calculation: those the \
question states, and those a knowledge definition it uses states about stored \
values. Leave none out.
- Leave out conditions on a calculated result ("above the average", "the top \
5", "a score over 80", "groups with at least 3"). The analyst applies them, and \
needs the rows they would remove. Mention them in assumptions.
- When the answer compares a group with the whole, as a share, rate, \
concentration or average of everything does, fetch the whole and leave the \
group's condition to the analyst.
- Do not drop rows because a value is missing; the analyst decides that. Add no \
filter that neither the question nor the knowledge asks for.
- Check with run_sql how a value is stored before you filter on it. Cast a JSON \
value that you compare with a number: (col ->> 'key')::numeric > 5.

The external_knowledge section defines terms the question may use. It is \
reference text: use a definition to find the columns its formula reads and the \
filters it states. Do not compute it.

Three more sections may come with the question:
- business_layer: the same formulas and others the question names, with the columns \
they probably read (table.column, then the keys inside a JSON column), and the \
stored values of columns the question is about. Values listed as "also stored \
as" mean the same: a filter on one must include them all. Where case and spaces \
vary, compare LOWER(REGEXP_REPLACE(TRIM(x), '\\s+', ' ', 'g')).
- join_path: the shortest way through the keys between the tables the formulas \
read. Follow it for the tables you need and leave out those you do not.
- checklist: the parts of the question, as a reminder. Before you submit, check \
that the result has the columns for every output. What a filter means comes from \
the question and the knowledge. Result filters, order and limit are the analyst's.
A program linked the formulas to columns by name. Check that a column is really \
the thing the question speaks of, and when two could be, fetch both."""

#: Opens the caller's notes. An order to calculate must not lead to a calculation here.
INSTRUCTIONS = (
    "Follow these when they apply to the question. When one says how to calculate, "
    "use it to choose tables, columns and filters; the analyst calculates."
)

GREP_LINE = """\
- grep: search all rows of a run_sql result too long to show, or read rows \
past the first ones with offset.
"""

SUBMIT_FETCH_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_fetch",
        "description": (
            "Submit the query that returns the raw rows, and say where each of "
            "its filters comes from."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "sql": {
                    "type": "string",
                    "description": (
                        "One SELECT of alias.* per table, with JOIN ... ON and "
                        "WHERE. No calculation."
                    ),
                },
                "filters": {
                    "type": "array",
                    "description": (
                        "One entry per condition in WHERE; empty without a WHERE."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "condition": {
                                "type": "string",
                                "description": "The condition as written in the SQL.",
                            },
                            "source": {
                                "type": "string",
                                "enum": ["question", "kb", "assumption"],
                                "description": (
                                    "question: the question states it. kb: an "
                                    "external_knowledge or business_layer entry "
                                    "states it. "
                                    "assumption: your own reading."
                                ),
                            },
                            "knowledge_id": {
                                "type": "integer",
                                "description": "For kb: the [id] of that entry.",
                            },
                        },
                        "required": ["condition", "source"],
                    },
                },
                "assumptions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Choices the question left open, and conditions left to "
                        "the analyst. One sentence each."
                    ),
                },
            },
            "required": ["sql", "filters"],
        },
    },
}

_LEFT_TO_ANALYST = {
    "type": "array",
    "items": {"type": "string"},
    "description": (
        "Every condition, order and limit of the question or of a knowledge "
        "definition it uses that the SQL does not apply, one per item, written so "
        "it can be applied as it stands, with its threshold and the column or "
        "formula it reads: 'keep stores whose average Basket Margin [4] "
        "is over 0.3'. The analyst works through this list. Empty when the SQL "
        "applies everything."
    ),
}


def submit_fetch_tool() -> dict:
    """``submit_fetch``; with the strict rules it also asks what is left to the analyst."""
    if RULES.get() != "strict":
        return SUBMIT_FETCH_TOOL
    function = SUBMIT_FETCH_TOOL["function"]
    parameters = function["parameters"]
    properties = {**parameters["properties"], "left_to_analyst": _LEFT_TO_ANALYST}
    return {
        "type": "function",
        "function": {
            **function,
            "parameters": {
                **parameters,
                "properties": properties,
                "required": [*parameters["required"], "left_to_analyst"],
            },
        },
    }


NUDGE = "Call a tool: retrieve, run_sql, or submit_fetch with your final query."
LAST_CALL = "No tool calls left. Call submit_fetch now with your best query."
OUT_OF_CALLS = "No tool calls left; call submit_fetch."


_LEFT_JOIN = """\
Use LEFT JOIN \
when a row without a match still counts in the answer."""
_LEFT_JOIN_STRICT = """\
Use an inner \
JOIN. Use LEFT JOIN only when the question asks for every item, also those with \
no match in the other table ("all customers, also those without orders"), or \
counts the items without a match."""
_ROW_FILTERS = """\
- Leave out conditions on a calculated result ("above the average", "the top \
5", "a score over 80", "groups with at least 3"). The analyst applies them, and \
needs the rows they would remove. Mention them in assumptions."""
_ROW_FILTERS_STRICT = """\
- A condition on a calculation of the row's own values belongs in WHERE too: a \
score of two columns over a threshold, a ratio under a limit, days between two \
dates over 30. Write the calculation in WHERE; the SELECT list still calculates \
nothing.
- Leave out only conditions on several rows: an aggregate ("above the average", \
"groups with at least 3", "a total over 1000") or a rank ("the top 5"). The \
analyst applies them, and needs the rows they would remove. List each one in \
left_to_analyst."""
_MISSING = """\
- Do not drop rows because a value is missing; the analyst decides that. Add no \
filter that neither the question nor the knowledge asks for."""
_MISSING_STRICT = """\
- When a formula or condition the question uses reads a value, drop the rows \
where it is missing (col IS NOT NULL), unless the question asks for every item \
or the knowledge says what a missing value means. Add no other filter that \
neither the question nor the knowledge asks for."""

# "strict" rules for an experiment: the request's `rules` picks them for one episode.
RULES: ContextVar[str] = ContextVar("fetch_rules", default="default")
# Extra checks, each switched on by its name in the request's `checks`.
CHECKS: ContextVar[frozenset[str]] = ContextVar("fetch_checks", default=frozenset())


def _strict(prompt: str) -> str:
    for old, new in (
        (_LEFT_JOIN, _LEFT_JOIN_STRICT),
        (_ROW_FILTERS, _ROW_FILTERS_STRICT),
        # Dropping rows that miss a value lost 3 tasks and gained none (2026-12-24).
    ):
        assert old in prompt, old
        prompt = prompt.replace(old, new)
    return prompt


def system_prompt(dialect: str | None, grep: bool) -> str:
    prompt = _strict(SYSTEM_PROMPT) if RULES.get() == "strict" else SYSTEM_PROMPT
    return prompt.format(dialect=dialect or "SQL", grep=GREP_LINE if grep else "")


def _entry(entry: KnowledgeEntry) -> str:
    lines = [f"[{entry.id}] {entry.name}" + (f" ({entry.kind})" if entry.kind else "")]
    if entry.description:
        lines.append(f"  Description: {entry.description}")
    if entry.definition:
        lines.append(f"  Definition: {entry.definition}")
    if entry.children:
        lines.append(f"  Builds on: {', '.join(f'[{c}]' for c in entry.children)}")
    return "\n".join(lines)


def describe_path(path: JoinPath) -> list[str]:
    """One line per join, with the rows it would lose."""
    lines = []
    for step in path.steps:
        on = " AND ".join(f"{k.left} = {k.right}" for k in step.on)
        lost = [
            f"{share:.0%} of {table}"
            for table, share in (
                (step.left, step.left_matched),
                (step.right, step.right_matched),
            )
            if share < 0.995
        ]
        lines.append(on + (f" (matches {' and '.join(lost)} rows)" if lost else ""))
    return lines


def describe_checklist(checklist: Checklist) -> str:
    level = (
        "one overall result"
        if checklist.level == "one_row"
        else f"one row per {checklist.one_row_per}"
    )
    lines = [
        *(
            f"- output: {o.name} ({o.kind})" + (f": {o.how}" if o.how else "")
            for o in checklist.outputs
        ),
        f"- level: {level}",
        *(f"- filter: {f}" for f in checklist.filters),
        *(f"- result filter: {f}" for f in checklist.result_filters),
    ]
    for name, text in (
        ("order", checklist.order),
        ("limit", checklist.limit),
        ("missing values", checklist.missing_values),
    ):
        if text:
            lines.append(f"- {name}: {text}")
    return "\n".join(lines)


def user_message(
    question: str,
    knowledge: list[KnowledgeEntry] | None = None,
    refetch: RefetchHint | None = None,
    *,
    checklist: Checklist | None = None,
    instructions: list[str] | None = None,
    formulas: list[str] | None = None,
    values: list[str] | None = None,
    joins: list[str] | None = None,
) -> str:
    """The question, what is known about it, and why a fetch is repeated."""
    sections = [f"<question>\n{question.strip()}\n</question>"]
    if instructions:
        orders = "\n".join(f"- {i}" for i in instructions)
        sections.append(f"<instructions>\n{INSTRUCTIONS}\n{orders}\n</instructions>")
    if knowledge:
        entries = "\n\n".join(map(_entry, knowledge))
        sections.append(f"<external_knowledge>\n{entries}\n</external_knowledge>")
    if formulas or values:
        parts = ["\n".join(formulas or []), "\n".join(values or [])]
        titles = ("Formulas and the columns they read:", "Stored values:")
        body = "\n\n".join(
            f"{title}\n{part}" for title, part in zip(titles, parts) if part
        )
        sections.append(f"<business_layer>\n{body}\n</business_layer>")
    if joins:
        sections.append("<join_path>\n" + "\n".join(joins) + "\n</join_path>")
    if checklist is not None:
        sections.append(f"<checklist>\n{describe_checklist(checklist)}\n</checklist>")
    if refetch is not None:
        lines = [
            "The analyst could not answer from the rows of this earlier query. "
            "Submit one that fixes it.",
            f"SQL:\n{refetch.previous_sql.strip()}",
            f"Answer status: {refetch.answer_status}",
            f"What the analyst needs: {refetch.next_step}",
            *(f"Warning: {w}" for w in refetch.warnings),
        ]
        sections.append("<previous_fetch>\n" + "\n".join(lines) + "\n</previous_fetch>")
    return "\n\n".join(sections)

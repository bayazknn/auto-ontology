# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a fetch episode tells the model: the rules, the tool, the nudges.

Imports nothing from the ReAct package, which reads its fetch texts from here.
"""

from __future__ import annotations

from auto_ontology.retrieval.fetch.contract import KnowledgeEntry, RefetchHint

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
filters it states. Do not compute it."""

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
                                    "external_knowledge entry states it. "
                                    "assumption: your own reading."
                                ),
                            },
                            "knowledge_id": {
                                "type": "integer",
                                "description": "For kb: the id of that entry.",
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

NUDGE = "Call a tool: retrieve, run_sql, or submit_fetch with your final query."
LAST_CALL = "No tool calls left. Call submit_fetch now with your best query."
OUT_OF_CALLS = "No tool calls left; call submit_fetch."


def system_prompt(dialect: str | None, grep: bool) -> str:
    return SYSTEM_PROMPT.format(
        dialect=dialect or "SQL", grep=GREP_LINE if grep else ""
    )


def _entry(entry: KnowledgeEntry) -> str:
    lines = [f"[{entry.id}] {entry.name}" + (f" ({entry.kind})" if entry.kind else "")]
    if entry.description:
        lines.append(f"  Description: {entry.description}")
    if entry.definition:
        lines.append(f"  Definition: {entry.definition}")
    if entry.children:
        lines.append(f"  Builds on: {', '.join(f'[{c}]' for c in entry.children)}")
    return "\n".join(lines)


def user_message(
    question: str,
    knowledge: list[KnowledgeEntry] | None = None,
    refetch: RefetchHint | None = None,
) -> str:
    """The question, the knowledge it comes with, and why a fetch is repeated."""
    sections = [f"<question>\n{question.strip()}\n</question>"]
    if knowledge:
        entries = "\n\n".join(map(_entry, knowledge))
        sections.append(f"<external_knowledge>\n{entries}\n</external_knowledge>")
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

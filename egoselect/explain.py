"""Phase 8: deterministic, template-based explanations for each selected episode.

No LLM calls -- pure threshold-based templates over already-computed scores,
so explanations are reproducible and cheap to generate for the whole selection.
"""

from __future__ import annotations

import pandas as pd

RELEVANCE_HIGH = 0.5
RELEVANCE_MEDIUM = 0.2
REDUNDANCY_LOW = 0.3
REDUNDANCY_HIGH = 0.7


def _relevance_phrase(score: float) -> str:
    if score >= RELEVANCE_HIGH:
        return f"high task relevance ({score:.2f})"
    if score >= RELEVANCE_MEDIUM:
        return f"moderate task relevance ({score:.2f})"
    return f"low but nonzero task relevance ({score:.2f})"


def _coverage_phrase(row: pd.Series) -> str | None:
    parts = []
    if row.get("added_new_lab_embodiment_pair"):
        parts.append("a new lab/embodiment combination")
    elif row.get("added_new_lab"):
        parts.append("a new lab")
    elif row.get("added_new_embodiment"):
        parts.append("a new embodiment")
    if not parts:
        return None
    return f"adds {parts[0]} to the selection"


def _redundancy_phrase(score: float) -> str:
    if score <= REDUNDANCY_LOW:
        return f"belongs to a less over-represented metadata bucket (redundancy {score:.2f})"
    if score <= REDUNDANCY_HIGH:
        return f"belongs to a moderately common metadata bucket (redundancy {score:.2f})"
    return f"belongs to a highly over-represented metadata bucket (redundancy {score:.2f}), included primarily for task relevance"


def explain_row(row: pd.Series) -> str:
    clauses = [_relevance_phrase(row["relevance_score"])]
    coverage_clause = _coverage_phrase(row)
    if coverage_clause:
        clauses.append(coverage_clause)
    clauses.append(_redundancy_phrase(row["redundancy_score"]))
    if len(clauses) == 1:
        return f"Selected because of {clauses[0]}."
    return "Selected because of " + ", ".join(clauses[:-1]) + ", and " + clauses[-1] + "."


def add_explanations(selected: pd.DataFrame) -> pd.DataFrame:
    selected = selected.copy()
    selected["selection_reason"] = selected.apply(explain_row, axis=1)
    return selected

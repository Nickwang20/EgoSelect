"""Shared orchestration for the 4-strategy comparison experiment
(GLOBAL_RANDOM, RELEVANT_RANDOM, RELEVANCE_TOP_K, EGOSELECT) plus the derived
relevance-retention / redundancy-reduction / top-bucket-reduction numbers.

Used by BOTH scripts/run_baseline_comparison.py (CLI) and app.py (Streamlit)
so the two surfaces can never silently disagree on the same inputs. Pure
computation only -- no I/O, no printing, no file writes. The underlying
scoring/selection math itself is frozen in scoring.py/selection.py; this
module only sequences calls into it.
"""

from __future__ import annotations

import pandas as pd

from .selection import CoverageUniverse, Weights, greedy_select, random_baseline, subset_metrics

_EPS = 1e-9


def relevance_top_k(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Deterministic top-K by relevance_score, tie-broken by episode_hash."""
    ranked = df.sort_values(["relevance_score", "episode_hash"], ascending=[False, True], kind="mergesort")
    return ranked.head(k)


def run_comparison(
    eligible: pd.DataFrame,
    budget: int,
    weights: Weights,
    n_random_seeds: int = 50,
    chunk_size: int = 2000,
) -> dict:
    """`eligible` must already have relevance_score (for the target task in
    question) and redundancy_score columns set. Runs all four strategies at
    the given budget and returns their selections, metrics, and the derived
    comparison numbers (relevance retention / redundancy reduction / top-bucket
    reduction / pair-coverage ratio, all vs. RELEVANCE_TOP_K).
    """
    universe = CoverageUniverse.from_df(eligible)
    candidate_pool = eligible[eligible["relevance_score"] > 0]

    _, global_random_agg = random_baseline(eligible, budget, n_random_seeds, universe)
    _, relevant_random_agg = random_baseline(candidate_pool, budget, n_random_seeds, universe)

    top_k_selected = relevance_top_k(candidate_pool, budget)
    top_k_metrics = subset_metrics(top_k_selected, universe)

    egoselect_selected, egoselect_run_info = greedy_select(eligible, budget, weights, chunk_size=chunk_size)
    egoselect_metrics = subset_metrics(egoselect_selected, universe)

    relevance_retention = egoselect_metrics["avg_relevance_score"] / max(top_k_metrics["avg_relevance_score"], _EPS)
    redundancy_reduction = 1 - (egoselect_metrics["avg_redundancy_score"] / max(top_k_metrics["avg_redundancy_score"], _EPS))
    top_bucket_reduction = 1 - (egoselect_metrics["metadata_bucket_max_share"] / max(top_k_metrics["metadata_bucket_max_share"], _EPS))
    pair_coverage_ratio_vs_topk = egoselect_metrics["lab_embodiment_pair_coverage_count"] / max(
        top_k_metrics["lab_embodiment_pair_coverage_count"], _EPS
    )

    return {
        "universe": universe,
        "candidate_pool_size": len(candidate_pool),
        "global_random_agg": global_random_agg,
        "relevant_random_agg": relevant_random_agg,
        "top_k_selected": top_k_selected,
        "top_k_metrics": top_k_metrics,
        "egoselect_selected": egoselect_selected,
        "egoselect_metrics": egoselect_metrics,
        "egoselect_run_info": egoselect_run_info,
        "relevance_retention_vs_topk": relevance_retention,
        "redundancy_reduction_vs_topk": redundancy_reduction,
        "top_bucket_reduction_vs_topk": top_bucket_reduction,
        "pair_coverage_ratio_vs_topk": pair_coverage_ratio_vs_topk,
    }

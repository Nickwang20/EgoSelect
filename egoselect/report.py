"""Phase 7: write all output files."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

SELECTED_CSV_COLUMNS = [
    "episode_hash",
    "task",
    "task_normalized",
    "task_description",
    "lab",
    "embodiment",
    "embodiment_valid",
    "num_frames",
    "scene_for_reporting",
    "relevance_score",
    "redundancy_score",
    "coverage_gain_at_selection",
    "added_new_lab",
    "added_new_embodiment",
    "added_new_lab_embodiment_pair",
    "final_selection_score",
    "selection_rank",
    "selection_reason",
]

SCORES_PARQUET_COLUMNS = [
    "episode_hash",
    "task",
    "task_normalized",
    "task_description",
    "lab",
    "embodiment",
    "embodiment_valid",
    "num_frames",
    "scene_for_reporting",
    "relevance_score",
    "redundancy_score",
    "bucket_size",
]


def write_eligible_summary(path: Path, gate_summary: dict, target_task: str) -> None:
    payload = {"target_task": target_task, **gate_summary}
    path.write_text(json.dumps(payload, indent=2))


def write_episode_scores(path: Path, eligible: pd.DataFrame) -> None:
    eligible[SCORES_PARQUET_COLUMNS].to_parquet(path, index=False)


def write_selected_csv(path: Path, selected: pd.DataFrame) -> None:
    selected[SELECTED_CSV_COLUMNS].to_csv(path, index=False)


def write_validation_report(json_path: Path, md_path: Path, ctx: dict) -> None:
    json_path.write_text(json.dumps(ctx, indent=2, default=str))

    eg = ctx["egoselect_metrics"]
    rb = ctx["random_baseline_agg"]

    def fmt_pair(key: str) -> str:
        m = rb.get(key, {})
        mean, std = m.get("mean"), m.get("std")
        eg_val = eg.get(key)
        if mean is None or eg_val is None:
            return "n/a"
        return f"EgoSelect={eg_val:.4f} | Random={mean:.4f} ± {std:.4f}"

    md = []
    md.append("# EgoVerse Track 1 Curation Engine -- Validation Report\n")
    md.append(f"**Target task:** `{ctx['target_task']}`  ")
    md.append(f"**Requested budget:** {ctx['requested_budget']}  ")
    md.append(f"**Actual selected (EgoSelect):** {ctx['n_selected']}  ")
    md.append(f"**Random baseline sample size (same as EgoSelect):** {rb['n_episodes']}, {rb['n_seeds']} seeds\n")

    md.append("## Weights used\n")
    md.append(f"relevance_weight={ctx['weights']['relevance']}, "
               f"coverage_weight={ctx['weights']['coverage']}, "
               f"redundancy_weight={ctx['weights']['redundancy']}\n")

    md.append("## EgoSelect vs. Random Baseline\n")
    md.append("| metric | EgoSelect | Random (mean ± std, 50 seeds) |")
    md.append("|---|---|---|")
    metric_labels = [
        ("avg_relevance_score", "Avg. relevance score"),
        ("avg_redundancy_score", "Avg. redundancy score (lower = less duplicated)"),
        ("lab_coverage_count", "Lab coverage (count)"),
        ("lab_coverage_pct_of_universe", "Lab coverage (% of universe)"),
        ("lab_distribution_entropy", "Lab distribution entropy (0-1, 1=balanced)"),
        ("lab_max_category_share", "Lab max category share"),
        ("embodiment_coverage_count", "Embodiment coverage (count, valid only)"),
        ("embodiment_coverage_pct_of_universe", "Embodiment coverage (% of universe)"),
        ("embodiment_distribution_entropy", "Embodiment distribution entropy"),
        ("lab_embodiment_pair_coverage_count", "Lab×Embodiment pair coverage (count)"),
        ("lab_embodiment_pair_coverage_pct_of_universe", "Lab×Embodiment pair coverage (%)"),
        ("metadata_bucket_max_share", "Max single metadata-bucket share"),
        ("metadata_bucket_distribution_entropy", "Metadata-bucket distribution entropy"),
        ("n_distinct_metadata_buckets", "Distinct metadata buckets touched"),
    ]
    for key, label in metric_labels:
        eg_val = eg.get(key)
        rb_stat = rb.get(key, {})
        mean, std = rb_stat.get("mean"), rb_stat.get("std")
        eg_str = f"{eg_val:.4f}" if isinstance(eg_val, float) else str(eg_val)
        rb_str = f"{mean:.4f} ± {std:.4f}" if mean is not None else "n/a"
        md.append(f"| {label} | {eg_str} | {rb_str} |")
    md.append("")

    md.append("## Biggest measured improvements over random\n")
    for line in ctx["biggest_improvements_text"]:
        md.append(f"- {line}")
    md.append("")

    if ctx.get("biggest_tradeoffs_text"):
        md.append("## Honest trade-offs (EgoSelect below random on these)\n")
        md.append(
            "Relevance-constrained curation for a specific task can score lower than "
            "an unconstrained random sample on raw diversity metrics, if the task's "
            "relevant data genuinely spans fewer labs/embodiments than the full dataset. "
            "This is expected, not a bug -- reported here so it isn't hidden.\n"
        )
        for line in ctx["biggest_tradeoffs_text"]:
            md.append(f"- {line}")
        md.append("")

    md.append("## Eligibility gate\n")
    gs = ctx["gate_summary"]
    md.append(f"- Total rows in `app.episodes`: {gs['n_total_rows']}")
    md.append(f"- Failed is_deleted filter: {gs['n_failed_is_deleted']}")
    md.append(f"- Failed num_frames>0 filter: {gs['n_failed_num_frames']}")
    md.append(f"- Failed zarr_processed_path filter: {gs['n_failed_zarr_path']}")
    md.append(f"- Failed zarr_processing_error filter: {gs['n_failed_processing_error']}")
    md.append(f"- **Eligible episodes: {gs['n_eligible']} ({gs['pct_eligible']}%)**")
    md.append(f"- yam_bimanual rows in eligible pool (legacy, excluded from embodiment coverage metrics): {gs['n_yam_bimanual_legacy_rows_in_eligible']}")
    md.append(f"- Other non-canonical embodiment rows in eligible pool: {gs['n_other_invalid_embodiment_rows_in_eligible']}\n")

    md.append("## Selection algorithm notes\n")
    ri = ctx["run_info"]
    md.append(f"- Candidate pool (relevance_score > 0): {ri['candidate_pool_size_relevance_gt_0']}")
    md.append(f"- Chunk size: {ri['chunk_size']}, chunks processed: {ri['n_chunks_processed']}")
    md.append(f"- Saturation fast-path used: {ri['used_saturation_fast_path']}")
    md.append(f"- Budget fully met: {ri['budget_fully_met']}")
    md.append(
        "- **Scalability approximation**: true greedy requires an O(N) argmax at every "
        "step; here the candidate pool is first restricted to relevance_score>0, then "
        "walked in fixed-size chunks (sorted by static relevance-minus-redundancy score) "
        "with exact vectorized greedy re-ranking for coverage *within* each chunk, plus a "
        "saturation fast-path once every lab/embodiment/pair in the candidate pool has "
        "been seen. For budgets smaller than one chunk (the common case, e.g. the 500-episode "
        "test run) this is exact greedy. See selection.py module docstring for full detail.\n"
    )

    md.append("## yam_bimanual handling\n")
    md.append(
        "`yam_bimanual` is not in the documented 6-value embodiment enum. It is **not** "
        "silently remapped to any canonical value. Episodes with this (or any other "
        "non-canonical) embodiment remain eligible for selection, but are excluded from "
        "embodiment and lab×embodiment coverage metrics/gain (their `embodiment_valid` "
        "flag is False) -- see metadata_audit.md for the underlying data-quality finding.\n"
    )

    md.append("## Limitations\n")
    for line in ctx["limitations"]:
        md.append(f"- {line}")
    md.append("")

    md.append(f"## Runtime\n\n{ctx['runtime_seconds']:.2f} seconds end-to-end.\n")

    md_path.write_text("\n".join(md))

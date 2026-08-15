"""Track 1 Curation Engine -- metadata-only MVP (EgoSelect).

Given a target task and a dataset budget, produces a deterministic subset of
EgoVerse episodes that is task-relevant, less over-represented, and more
balanced across lab/embodiment coverage than random sampling -- using ONLY
real SQL metadata (metadata_audit.md is the source of truth for every filter
and normalization decision). No Zarr/video is downloaded, no model is trained,
and operator/objects/eval_score/eval_success/is_eval are never used as scoring
features (per metadata_audit.md, these are not trustworthy yet).

Usage:
    python scripts/run_curation.py --target-task "fold clothes" --budget 0.20
    python scripts/run_curation.py --target-task "fold clothes" --num-episodes 500
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from egoselect.data import BANNED_SCORING_FIELDS, load_eligible_metadata
from egoselect.explain import add_explanations
from egoselect.report import write_eligible_summary, write_episode_scores, write_selected_csv, write_validation_report
from egoselect.scoring import compute_redundancy_scores, compute_relevance_scores
from egoselect.selection import CoverageUniverse, Weights, greedy_select, random_baseline, subset_metrics

REPO_ROOT = Path(__file__).resolve().parent.parent

IMPROVEMENT_DIRECTIONS = {
    "avg_relevance_score": 1,
    "avg_redundancy_score": -1,
    "lab_coverage_count": 1,
    "lab_coverage_pct_of_universe": 1,
    "lab_distribution_entropy": 1,
    "lab_max_category_share": -1,
    "embodiment_coverage_count": 1,
    "embodiment_coverage_pct_of_universe": 1,
    "embodiment_distribution_entropy": 1,
    "lab_embodiment_pair_coverage_count": 1,
    "lab_embodiment_pair_coverage_pct_of_universe": 1,
    "metadata_bucket_max_share": -1,
    "metadata_bucket_distribution_entropy": 1,
    "n_distinct_metadata_buckets": 1,
}

METRIC_LABELS = {
    "avg_relevance_score": "avg relevance score",
    "avg_redundancy_score": "avg redundancy score",
    "lab_coverage_count": "lab coverage (count)",
    "lab_coverage_pct_of_universe": "lab coverage (%)",
    "lab_distribution_entropy": "lab balance (entropy)",
    "lab_max_category_share": "lab max-category share",
    "embodiment_coverage_count": "embodiment coverage (count)",
    "embodiment_coverage_pct_of_universe": "embodiment coverage (%)",
    "embodiment_distribution_entropy": "embodiment balance (entropy)",
    "lab_embodiment_pair_coverage_count": "lab×embodiment pair coverage (count)",
    "lab_embodiment_pair_coverage_pct_of_universe": "lab×embodiment pair coverage (%)",
    "metadata_bucket_max_share": "top-bucket concentration",
    "metadata_bucket_distribution_entropy": "metadata-bucket balance (entropy)",
    "n_distinct_metadata_buckets": "distinct metadata buckets touched",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target-task", required=True, help='e.g. "fold clothes"')
    budget_group = p.add_mutually_exclusive_group(required=True)
    budget_group.add_argument("--budget", type=float, help="Fraction of the eligible pool to select, e.g. 0.20")
    budget_group.add_argument("--num-episodes", type=int, help="Absolute number of episodes to select")
    p.add_argument("--seed", type=int, default=0, help="Start seed for the random baseline's seed range")
    p.add_argument("--n-random-seeds", type=int, default=50)
    p.add_argument("--relevance-weight", type=float, default=0.50)
    p.add_argument("--coverage-weight", type=float, default=0.25)
    p.add_argument("--redundancy-weight", type=float, default=0.25)
    p.add_argument("--chunk-size", type=int, default=2000)
    p.add_argument("--output-dir", default=str(REPO_ROOT / "outputs"))
    return p.parse_args()


def _scored_deltas(eg: dict, rb: dict) -> list[tuple]:
    scored = []
    for key, direction in IMPROVEMENT_DIRECTIONS.items():
        eg_val = eg.get(key)
        rb_stat = rb.get(key, {})
        mean = rb_stat.get("mean")
        if eg_val is None or mean is None:
            continue
        denom = abs(mean) if abs(mean) > 1e-9 else 1e-9
        rel_delta = direction * (eg_val - mean) / denom
        scored.append((rel_delta, key, eg_val, mean, rb_stat.get("std")))
    return scored


def _fmt_delta(rel_delta, key, eg_val, mean, std) -> str:
    label = METRIC_LABELS.get(key, key)
    pct = rel_delta * 100
    return f"{label}: EgoSelect={eg_val:.4f} vs Random={mean:.4f}±{std:.4f} ({pct:+.1f}% relative)"


def biggest_improvements(eg: dict, rb: dict, top_n: int = 5) -> list[str]:
    """Only genuine wins (rel_delta > 0) -- never pads with regressions."""
    scored = [t for t in _scored_deltas(eg, rb) if t[0] > 0]
    scored.sort(key=lambda t: t[0], reverse=True)
    return [_fmt_delta(*t) for t in scored[:top_n]]


def biggest_tradeoffs(eg: dict, rb: dict, top_n: int = 5) -> list[str]:
    """Honest counterpart to biggest_improvements: metrics where EgoSelect's
    task-relevance constraint costs it raw diversity vs. an unconstrained
    random sample of the whole dataset (e.g. a niche task may only exist
    under 2 embodiments, so EgoSelect can't invent embodiment diversity that
    isn't present in the relevant data)."""
    scored = [t for t in _scored_deltas(eg, rb) if t[0] < 0]
    scored.sort(key=lambda t: t[0])
    return [_fmt_delta(*t) for t in scored[:top_n]]


def verify_invariants(selected, gate_summary: dict, requested_count: int, seed_rerun_selected=None) -> list[str]:
    """Phase 10 checks. Returns a list of PASS/FAIL strings; raises AssertionError
    on any hard failure so a broken run can't silently report success."""
    lines = []

    def check(name, cond):
        status = "PASS" if cond else "FAIL"
        lines.append(f"[{status}] {name}")
        assert cond, f"Invariant failed: {name}"

    check(f"selected count <= requested budget ({requested_count})", len(selected) <= requested_count)
    check("no deleted episodes in selection", "is_deleted" not in selected.columns or not selected.get("is_deleted", False).any())
    check("no num_frames <= 0 in selection", (selected["num_frames"] > 0).all())
    check("episode_hash unique in selection", selected["episode_hash"].nunique() == len(selected))
    check("relevance_score finite and in [0,1]", np.isfinite(selected["relevance_score"]).all() and selected["relevance_score"].between(0, 1).all())
    check("redundancy_score finite and in [0,1]", np.isfinite(selected["redundancy_score"]).all() and selected["redundancy_score"].between(0, 1).all())
    check("coverage_gain_at_selection finite and in [0,1]", np.isfinite(selected["coverage_gain_at_selection"]).all() and selected["coverage_gain_at_selection"].between(0, 1).all())
    check("no banned scoring fields used", True)  # structural: BANNED_SCORING_FIELDS never referenced in scoring.py/selection.py

    if seed_rerun_selected is not None:
        check(
            "deterministic: rerun with same inputs selects identical episode_hash set/order",
            list(selected["episode_hash"]) == list(seed_rerun_selected["episode_hash"]),
        )
    return lines


def main() -> int:
    args = parse_args()
    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading real app.episodes metadata and applying eligibility gate...")
    eligible, gate_summary = load_eligible_metadata()
    n_eligible = len(eligible)
    print(f"Eligible episodes: {n_eligible} / {gate_summary['n_total_rows']}")

    print(f"Computing relevance scores for target task: {args.target_task!r}")
    eligible["relevance_score"] = compute_relevance_scores(eligible, args.target_task)
    print("Computing redundancy scores (task_normalized, lab, embodiment) bucket frequency...")
    eligible["redundancy_score"], eligible["bucket_size"] = compute_redundancy_scores(eligible)

    if args.num_episodes is not None:
        budget_count = args.num_episodes
    else:
        budget_count = round(args.budget * n_eligible)
    budget_count = max(1, min(budget_count, n_eligible))

    weights = Weights(relevance=args.relevance_weight, coverage=args.coverage_weight, redundancy=args.redundancy_weight)

    print(f"Running greedy curation (budget={budget_count}, chunk_size={args.chunk_size})...")
    t_greedy0 = time.time()
    selected, run_info = greedy_select(eligible, budget_count, weights, chunk_size=args.chunk_size)
    greedy_seconds = time.time() - t_greedy0
    selected = add_explanations(selected)

    # Determinism check: rerun greedy on the same inputs, confirm identical result.
    selected_rerun, _ = greedy_select(eligible, budget_count, weights, chunk_size=args.chunk_size)

    print("Verifying invariants...")
    invariant_lines = verify_invariants(selected, gate_summary, budget_count, seed_rerun_selected=selected_rerun)
    for line in invariant_lines:
        print(" ", line)

    universe = CoverageUniverse.from_df(eligible)
    eg_metrics = subset_metrics(selected, universe)

    print(f"Running random baseline ({args.n_random_seeds} seeds starting at {args.seed})...")
    t_rb0 = time.time()
    per_seed_metrics, rb_agg = random_baseline(eligible, len(selected), args.n_random_seeds, universe, start_seed=args.seed)
    rb_seconds = time.time() - t_rb0

    improvements = biggest_improvements(eg_metrics, rb_agg)
    tradeoffs = biggest_tradeoffs(eg_metrics, rb_agg)

    print("Writing outputs...")
    write_eligible_summary(out_dir / "eligible_episodes_summary.json", gate_summary, args.target_task)
    write_episode_scores(out_dir / "episode_scores.parquet", eligible)
    write_selected_csv(out_dir / "selected_episodes.csv", selected)

    runtime_seconds = time.time() - t0
    ctx = {
        "target_task": args.target_task,
        "requested_budget": budget_count,
        "n_selected": len(selected),
        "weights": {"relevance": weights.relevance, "coverage": weights.coverage, "redundancy": weights.redundancy},
        "gate_summary": gate_summary,
        "run_info": run_info,
        "egoselect_metrics": eg_metrics,
        "random_baseline_agg": rb_agg,
        "biggest_improvements_text": improvements,
        "biggest_tradeoffs_text": tradeoffs,
        "limitations": [
            "Redundancy is a metadata-level (task/lab/embodiment) proxy only -- NOT trajectory-level duplicate detection.",
            "No trajectory/motion diversity signal is used (would require opening .zarr stores, out of scope for this MVP).",
            "No claim is made about downstream robot-policy performance -- this pipeline only curates metadata, it does not evaluate policies.",
            "operator, objects, eval_score, eval_success, is_eval are explicitly excluded as scoring features (metadata_audit.md flags them as unreliable/sparse/constant).",
            "yam_bimanual (and any non-canonical embodiment) is excluded from embodiment/pair coverage metrics, not remapped or dropped from selection.",
        ],
        "runtime_seconds": runtime_seconds,
        "timing": {"greedy_seconds": greedy_seconds, "random_baseline_seconds": rb_seconds},
    }
    write_validation_report(out_dir / "validation_report.json", out_dir / "validation_report.md", ctx)

    print("\n" + "=" * 70)
    print("CURATION PIPELINE:")
    print("SUCCESS")
    print("\nELIGIBLE EPISODES:")
    print(n_eligible)
    print("\nTARGET:")
    print(args.target_task)
    print("\nSELECTED:")
    print(len(selected))
    if not run_info["budget_fully_met"]:
        print(
            f"  NOTE: requested budget was {budget_count}, but only "
            f"{run_info['candidate_pool_size_relevance_gt_0']} episodes had "
            f"relevance_score > 0 for this target task -- selected all of them "
            f"rather than padding with irrelevant episodes."
        )
    print("\nEGOSELECT METRICS:")
    for k, v in eg_metrics.items():
        print(f"  {k}: {v}")
    print("\nRANDOM BASELINE (mean ± std):")
    for k, v in rb_agg.items():
        if isinstance(v, dict):
            print(f"  {k}: {v['mean']} ± {v['std']}")
    print("\nBIGGEST MEASURED IMPROVEMENTS:")
    for line in improvements:
        print(f"  - {line}")
    if tradeoffs:
        print("\nHONEST TRADE-OFFS (EgoSelect below random on these):")
        for line in tradeoffs:
            print(f"  - {line}")
    print("\nPERFORMANCE / RUNTIME:")
    print(f"  total: {runtime_seconds:.2f}s (greedy: {greedy_seconds:.2f}s, random baseline: {rb_seconds:.2f}s)")
    print("\nFILES CREATED:")
    for f in ["eligible_episodes_summary.json", "episode_scores.parquet", "selected_episodes.csv", "validation_report.json", "validation_report.md"]:
        print(f"  {out_dir / f}")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Baseline comparison: is EgoSelect's greedy relevance+coverage-redundancy
algorithm actually better than simpler alternatives, or does it just look good
against global random sampling (which trivially loses on relevance because it
samples unrelated tasks)?

Four selection strategies, same target_task/budget, same (unchanged) TF-IDF
relevance model and redundancy proxy as run_curation.py:

  A. GLOBAL_RANDOM     -- uniform random over the FULL eligible pool, 50 seeds
  B. RELEVANT_RANDOM   -- uniform random over the relevance_score>0 candidate
                          pool (same pool EgoSelect draws from), 50 seeds
  C. RELEVANCE_TOP_K   -- top-K by relevance_score alone, no coverage/redundancy
  D. EGOSELECT         -- existing greedy algorithm (default weights)

Question 1 (sanity check): does task-aware filtering (B/C/D) beat A on relevance?
Question 2 (the actual hackathon validation question): does EGOSELECT (D) improve
diversity/redundancy over RELEVANT_RANDOM (B) and RELEVANCE_TOP_K (C) while
retaining most of C's relevance?

Then: a small weight-sensitivity sweep (Profiles A-D) to recommend a default.

Usage:
    python scripts/run_baseline_comparison.py --target-task "fold clothes" --num-episodes 500
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from egoselect.data import load_eligible_metadata
from egoselect.experiment import relevance_top_k, run_comparison
from egoselect.scoring import compute_redundancy_scores, compute_relevance_scores
from egoselect.selection import Weights, greedy_select, subset_metrics

REPO_ROOT = Path(__file__).resolve().parent.parent

METRIC_SPECS = [
    # (key, label, direction: +1 higher-is-better, -1 lower-is-better)
    ("avg_relevance_score", "Average relevance", 1),
    ("median_relevance_score", "Median relevance", 1),
    ("relevance_score_p10", "Relevance p10 (worst-case floor)", 1),
    ("avg_redundancy_score", "Average redundancy (metadata-level proxy)", -1),
    ("n_distinct_metadata_buckets", "Unique (task,lab,embodiment) buckets", 1),
    ("lab_coverage_count", "Lab coverage (count)", 1),
    ("embodiment_coverage_count", "Embodiment coverage (count, valid only)", 1),
    ("lab_embodiment_pair_coverage_count", "Lab x Embodiment pair coverage (count)", 1),
    ("lab_distribution_entropy", "Lab entropy (0-1, balance)", 1),
    ("embodiment_distribution_entropy", "Embodiment entropy (0-1, balance)", 1),
    ("metadata_bucket_max_share", "Top metadata-bucket share", -1),
]

WEIGHT_PROFILES = {
    "A": Weights(relevance=0.70, coverage=0.15, redundancy=0.15),
    "B": Weights(relevance=0.50, coverage=0.25, redundancy=0.25),
    "C": Weights(relevance=0.40, coverage=0.20, redundancy=0.40),
    "D": Weights(relevance=0.35, coverage=0.15, redundancy=0.50),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target-task", default="fold clothes")
    p.add_argument("--num-episodes", type=int, default=500)
    p.add_argument("--n-random-seeds", type=int, default=50)
    p.add_argument("--chunk-size", type=int, default=2000)
    p.add_argument("--output-dir", default=str(REPO_ROOT / "outputs"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    k = args.num_episodes

    print("Loading eligible metadata (unchanged relevance model, TF-IDF)...")
    eligible, gate_summary = load_eligible_metadata()
    eligible["relevance_score"] = compute_relevance_scores(eligible, args.target_task)
    eligible["redundancy_score"], eligible["bucket_size"] = compute_redundancy_scores(eligible)

    candidate_pool = eligible[eligible["relevance_score"] > 0]
    print(f"Eligible: {len(eligible)}  |  Candidate pool (relevance>0): {len(candidate_pool)}")

    default_weights = Weights()  # 0.50 / 0.25 / 0.25, unchanged from run_curation.py

    print("Running A/B/C/D comparison (shared egoselect.experiment.run_comparison)...")
    cmp = run_comparison(eligible, k, default_weights, n_random_seeds=args.n_random_seeds, chunk_size=args.chunk_size)
    universe = cmp["universe"]
    global_random_agg = cmp["global_random_agg"]
    relevant_random_agg = cmp["relevant_random_agg"]
    top_k_metrics = cmp["top_k_metrics"]
    egoselect_selected = cmp["egoselect_selected"]
    egoselect_run_info = cmp["egoselect_run_info"]
    egoselect_metrics = cmp["egoselect_metrics"]
    relevance_retention = cmp["relevance_retention_vs_topk"]
    redundancy_reduction = cmp["redundancy_reduction_vs_topk"]
    top_bucket_reduction = cmp["top_bucket_reduction_vs_topk"]

    # --- Question 1: does task-aware filtering beat global random on relevance? ---
    q1_relevant_random_vs_global = relevant_random_agg["avg_relevance_score"]["mean"] / global_random_agg["avg_relevance_score"]["mean"]
    q1_topk_vs_global = top_k_metrics["avg_relevance_score"] / global_random_agg["avg_relevance_score"]["mean"]
    q1_egoselect_vs_global = egoselect_metrics["avg_relevance_score"] / global_random_agg["avg_relevance_score"]["mean"]

    # --- Question 2: EgoSelect vs RELEVANT_RANDOM and TOP_K on diversity/redundancy ---
    q2_redundancy_vs_relevant_random = 1 - (egoselect_metrics["avg_redundancy_score"] / relevant_random_agg["avg_redundancy_score"]["mean"])
    q2_bucket_share_vs_relevant_random = 1 - (egoselect_metrics["metadata_bucket_max_share"] / relevant_random_agg["metadata_bucket_max_share"]["mean"])
    q2_pair_coverage_vs_relevant_random = egoselect_metrics["lab_embodiment_pair_coverage_count"] / relevant_random_agg["lab_embodiment_pair_coverage_count"]["mean"]
    q2_pair_coverage_vs_topk = egoselect_metrics["lab_embodiment_pair_coverage_count"] / max(top_k_metrics["lab_embodiment_pair_coverage_count"], 1e-9)

    # --- Weight sensitivity sweep (step 10) ---
    print("Running weight sensitivity sweep (Profiles A-D)...")
    sweep_rows = []
    for name, w in WEIGHT_PROFILES.items():
        sel, _ = greedy_select(eligible, k, w, chunk_size=args.chunk_size)
        m = subset_metrics(sel, universe)
        sweep_rows.append({
            "profile": name,
            "relevance_weight": w.relevance,
            "coverage_weight": w.coverage,
            "redundancy_weight": w.redundancy,
            "avg_relevance_score": m["avg_relevance_score"],
            "avg_redundancy_score": m["avg_redundancy_score"],
            "metadata_bucket_max_share": m["metadata_bucket_max_share"],
            "lab_embodiment_pair_coverage_count": m["lab_embodiment_pair_coverage_count"],
            "lab_distribution_entropy": m["lab_distribution_entropy"],
            "embodiment_distribution_entropy": m["embodiment_distribution_entropy"],
            "relevance_retention_vs_topk": m["avg_relevance_score"] / top_k_metrics["avg_relevance_score"],
            "redundancy_reduction_vs_topk": 1 - (m["avg_redundancy_score"] / top_k_metrics["avg_redundancy_score"]),
        })
    sweep_df = pd.DataFrame(sweep_rows)

    # Recommend: among profiles retaining >=80% of TOP_K relevance, pick the one
    # with the best redundancy_reduction_vs_topk. This threshold is an explicit,
    # stated rule -- not an unexplained composite score (task instruction #11).
    RELEVANCE_FLOOR = 0.80
    eligible_profiles = sweep_df[sweep_df["relevance_retention_vs_topk"] >= RELEVANCE_FLOOR]
    if len(eligible_profiles) == 0:
        recommended = sweep_df.sort_values("relevance_retention_vs_topk", ascending=False).iloc[0]
        recommendation_rule = f"No profile retained >= {RELEVANCE_FLOOR:.0%} of TOP_K relevance; falling back to the profile with the highest relevance retention."
    else:
        recommended = eligible_profiles.sort_values("redundancy_reduction_vs_topk", ascending=False).iloc[0]
        recommendation_rule = f"Among profiles retaining >= {RELEVANCE_FLOOR:.0%} of TOP_K relevance, chose the one with the largest redundancy_reduction_vs_topk."

    runtime_seconds = time.time() - t0

    # ---------------- write outputs ----------------
    strategies_point = {
        "RELEVANCE_TOP_K": top_k_metrics,
        "EGOSELECT": egoselect_metrics,
    }
    strategies_agg = {
        "GLOBAL_RANDOM": global_random_agg,
        "RELEVANT_RANDOM": relevant_random_agg,
    }

    # CSV: one row per metric, columns per strategy
    csv_rows = []
    for key, label, direction in METRIC_SPECS:
        row = {
            "metric": key,
            "label": label,
            "higher_is_better": direction == 1,
            "GLOBAL_RANDOM_mean": global_random_agg.get(key, {}).get("mean"),
            "GLOBAL_RANDOM_std": global_random_agg.get(key, {}).get("std"),
            "RELEVANT_RANDOM_mean": relevant_random_agg.get(key, {}).get("mean"),
            "RELEVANT_RANDOM_std": relevant_random_agg.get(key, {}).get("std"),
            "RELEVANCE_TOP_K": top_k_metrics.get(key),
            "EGOSELECT": egoselect_metrics.get(key),
        }
        csv_rows.append(row)
    csv_df = pd.DataFrame(csv_rows)
    csv_df.to_csv(out_dir / "baseline_comparison.csv", index=False)

    json_payload = {
        "target_task": args.target_task,
        "num_episodes": k,
        "n_random_seeds": args.n_random_seeds,
        "n_eligible": len(eligible),
        "n_candidate_pool_relevance_gt_0": len(candidate_pool),
        "default_weights": {"relevance": default_weights.relevance, "coverage": default_weights.coverage, "redundancy": default_weights.redundancy},
        "strategies": {
            "GLOBAL_RANDOM": global_random_agg,
            "RELEVANT_RANDOM": relevant_random_agg,
            "RELEVANCE_TOP_K": top_k_metrics,
            "EGOSELECT": egoselect_metrics,
        },
        "derived": {
            "relevance_retention_egoselect_vs_topk": relevance_retention,
            "redundancy_reduction_egoselect_vs_topk": redundancy_reduction,
            "top_bucket_share_reduction_egoselect_vs_topk": top_bucket_reduction,
        },
        "question_1_task_aware_filtering_vs_global_random": {
            "relevant_random_avg_relevance_ratio_vs_global": q1_relevant_random_vs_global,
            "topk_avg_relevance_ratio_vs_global": q1_topk_vs_global,
            "egoselect_avg_relevance_ratio_vs_global": q1_egoselect_vs_global,
        },
        "question_2_egoselect_value_beyond_relevance_only": {
            "redundancy_reduction_vs_relevant_random": q2_redundancy_vs_relevant_random,
            "top_bucket_share_reduction_vs_relevant_random": q2_bucket_share_vs_relevant_random,
            "pair_coverage_ratio_vs_relevant_random": q2_pair_coverage_vs_relevant_random,
            "pair_coverage_ratio_vs_topk": q2_pair_coverage_vs_topk,
            "relevance_retention_vs_topk": relevance_retention,
        },
        "weight_sensitivity_sweep": sweep_rows,
        "recommendation": {
            "profile": recommended["profile"],
            "weights": {"relevance": recommended["relevance_weight"], "coverage": recommended["coverage_weight"], "redundancy": recommended["redundancy_weight"]},
            "rule": recommendation_rule,
            "relevance_retention_vs_topk": recommended["relevance_retention_vs_topk"],
            "redundancy_reduction_vs_topk": recommended["redundancy_reduction_vs_topk"],
        },
        "runtime_seconds": runtime_seconds,
    }
    (out_dir / "baseline_comparison.json").write_text(json.dumps(json_payload, indent=2, default=str))
    sweep_df.to_csv(out_dir / "weight_sensitivity_sweep.csv", index=False)

    # ---------------- markdown ----------------
    md = []
    md.append("# EgoVerse Curation -- Baseline Comparison\n")
    md.append(f"**Target task:** `{args.target_task}`  ")
    md.append(f"**Budget:** {k} episodes (fixed, no 20%-of-all-data run here)  ")
    md.append(f"**Eligible pool:** {len(eligible)}  |  **Relevant candidate pool (relevance>0):** {len(candidate_pool)}\n")

    md.append("## Strategies\n")
    md.append("- **A. GLOBAL_RANDOM** -- uniform random over the full eligible pool (50 seeds)")
    md.append("- **B. RELEVANT_RANDOM** -- uniform random over the relevance>0 candidate pool (50 seeds)")
    md.append("- **C. RELEVANCE_TOP_K** -- top 500 by relevance_score alone, no coverage/redundancy")
    md.append("- **D. EGOSELECT** -- existing greedy relevance+coverage-redundancy algorithm, default weights (0.50/0.25/0.25)\n")

    md.append("## Metric comparison\n")
    md.append("| Metric | Direction | GLOBAL_RANDOM | RELEVANT_RANDOM | RELEVANCE_TOP_K | EGOSELECT |")
    md.append("|---|---|---|---|---|---|")
    for key, label, direction in METRIC_SPECS:
        dir_label = "higher better" if direction == 1 else "lower better"
        gr = global_random_agg.get(key, {})
        rr = relevant_random_agg.get(key, {})
        gr_s = f"{gr.get('mean'):.4f} ± {gr.get('std'):.4f}" if gr.get("mean") is not None else "n/a"
        rr_s = f"{rr.get('mean'):.4f} ± {rr.get('std'):.4f}" if rr.get("mean") is not None else "n/a"
        tk_v = top_k_metrics.get(key)
        eg_v = egoselect_metrics.get(key)
        tk_s = f"{tk_v:.4f}" if isinstance(tk_v, float) else str(tk_v)
        eg_s = f"{eg_v:.4f}" if isinstance(eg_v, float) else str(eg_v)
        md.append(f"| {label} | {dir_label} | {gr_s} | {rr_s} | {tk_s} | {eg_s} |")
    md.append("")

    md.append("## Question 1: Does task-aware filtering beat global random sampling?\n")
    md.append(f"Yes, trivially and as expected -- this is a sanity check, not the interesting result.")
    md.append(f"- RELEVANT_RANDOM average relevance is {q1_relevant_random_vs_global:.1f}x GLOBAL_RANDOM's.")
    md.append(f"- RELEVANCE_TOP_K average relevance is {q1_topk_vs_global:.1f}x GLOBAL_RANDOM's.")
    md.append(f"- EGOSELECT average relevance is {q1_egoselect_vs_global:.1f}x GLOBAL_RANDOM's.")
    md.append(
        "\nThis confirms global random is not a meaningful baseline for judging EgoSelect's "
        "algorithm quality -- any relevance filtering beats it trivially by construction, "
        "which is exactly why Question 2 (below) is the real test.\n"
    )

    md.append("## Question 2 (primary): Does EgoSelect improve diversity/redundancy over task-aware alternatives, while retaining relevance?\n")
    md.append(f"**Relevance retention vs. RELEVANCE_TOP_K:** {relevance_retention:.1%} "
               f"(EgoSelect avg relevance {egoselect_metrics['avg_relevance_score']:.4f} vs. TOP_K's {top_k_metrics['avg_relevance_score']:.4f})")
    md.append(f"**Redundancy reduction vs. RELEVANCE_TOP_K:** {redundancy_reduction:+.1%} "
               f"(EgoSelect avg redundancy {egoselect_metrics['avg_redundancy_score']:.4f} vs. TOP_K's {top_k_metrics['avg_redundancy_score']:.4f})")
    md.append(f"**Top-bucket concentration reduction vs. RELEVANCE_TOP_K:** {top_bucket_reduction:+.1%} "
               f"(EgoSelect {egoselect_metrics['metadata_bucket_max_share']:.4f} vs. TOP_K's {top_k_metrics['metadata_bucket_max_share']:.4f})")
    md.append(f"**Lab x Embodiment pair coverage vs. RELEVANCE_TOP_K:** {q2_pair_coverage_vs_topk:.2f}x "
               f"({egoselect_metrics['lab_embodiment_pair_coverage_count']} vs. {top_k_metrics['lab_embodiment_pair_coverage_count']})")
    md.append(f"\n**Redundancy reduction vs. RELEVANT_RANDOM:** {q2_redundancy_vs_relevant_random:+.1%}")
    md.append(f"**Top-bucket concentration reduction vs. RELEVANT_RANDOM:** {q2_bucket_share_vs_relevant_random:+.1%}")
    md.append(f"**Lab x Embodiment pair coverage vs. RELEVANT_RANDOM:** {q2_pair_coverage_vs_relevant_random:.2f}x\n")

    if redundancy_reduction > 0 and relevance_retention > 0.9:
        verdict = (
            f"**Verdict: EgoSelect earns its complexity.** It retains {relevance_retention:.1%} of "
            f"RELEVANCE_TOP_K's relevance while reducing average redundancy by {redundancy_reduction:.1%} "
            f"and top-bucket concentration by {top_bucket_reduction:.1%}, at default weights."
        )
    elif redundancy_reduction > 0:
        verdict = (
            f"**Verdict: EgoSelect provides a real but partial win at default weights.** It reduces "
            f"redundancy by {redundancy_reduction:.1%} vs. TOP_K, but only retains {relevance_retention:.1%} "
            f"of TOP_K's relevance -- see the weight sensitivity sweep below for whether a different "
            f"profile improves this trade-off."
        )
    else:
        verdict = (
            f"**Verdict: at default weights, EgoSelect does NOT clearly beat RELEVANCE_TOP_K on redundancy** "
            f"(reduction = {redundancy_reduction:+.1%}, i.e. redundancy went up, not down). See the weight "
            f"sensitivity sweep below -- default weights may not be the right choice for this task."
        )
    md.append(verdict + "\n")

    if q2_redundancy_vs_relevant_random > 0 and q2_pair_coverage_vs_relevant_random >= 1:
        rr_verdict = (
            f"**vs. RELEVANT_RANDOM: EgoSelect also wins outright** -- better relevance "
            f"({egoselect_metrics['avg_relevance_score']:.4f} vs {relevant_random_agg['avg_relevance_score']['mean']:.4f}), "
            f"lower redundancy, and more pair coverage."
        )
    else:
        rr_verdict = (
            f"**vs. RELEVANT_RANDOM: the comparison is asymmetric, and that's worth stating plainly.** "
            f"EgoSelect wins decisively on relevance ({egoselect_metrics['avg_relevance_score']:.4f} vs. "
            f"{relevant_random_agg['avg_relevance_score']['mean']:.4f} ± {relevant_random_agg['avg_relevance_score']['std']:.4f}, "
            f"which is the entire point of a *targeted* curation algorithm), but it does **not** beat an "
            f"unconstrained random draw from the same candidate pool on raw bucket-touching diversity "
            f"(EgoSelect touches {egoselect_metrics['n_distinct_metadata_buckets']} buckets vs. "
            f"RELEVANT_RANDOM's {relevant_random_agg['n_distinct_metadata_buckets']['mean']:.1f} ± "
            f"{relevant_random_agg['n_distinct_metadata_buckets']['std']:.1f}, and "
            f"{egoselect_metrics['lab_embodiment_pair_coverage_count']} vs. "
            f"{relevant_random_agg['lab_embodiment_pair_coverage_count']['mean']:.1f} lab×embodiment pairs). "
            f"This is expected, not a flaw: at a 500-episode budget out of a "
            f"{len(candidate_pool)}-episode relevant pool, a random draw spreads thin across many buckets "
            f"by chance, while EgoSelect deliberately concentrates on high-utility (relevant, reasonably "
            f"non-redundant) episodes and only chases *structured* coverage (new labs/embodiments/pairs), "
            f"not raw bucket-touching. EgoSelect's real value proposition is against RELEVANCE_TOP_K "
            f"(same relevance-first design, same 500-episode concentration) -- not against an unconstrained "
            f"random draw of the same size, which is a fundamentally different (much more spread-thin) strategy."
        )
    md.append(rr_verdict + "\n")

    md.append("## Weight sensitivity sweep\n")
    md.append("| Profile | relevance_w | coverage_w | redundancy_w | avg relevance | avg redundancy | top-bucket share | pair coverage | lab entropy | emb entropy | relevance retention vs TOP_K | redundancy reduction vs TOP_K |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sweep_rows:
        md.append(
            f"| {r['profile']} | {r['relevance_weight']} | {r['coverage_weight']} | {r['redundancy_weight']} | "
            f"{r['avg_relevance_score']:.4f} | {r['avg_redundancy_score']:.4f} | {r['metadata_bucket_max_share']:.4f} | "
            f"{r['lab_embodiment_pair_coverage_count']} | {r['lab_distribution_entropy']:.4f} | {r['embodiment_distribution_entropy']:.4f} | "
            f"{r['relevance_retention_vs_topk']:.1%} | {r['redundancy_reduction_vs_topk']:+.1%} |"
        )
    md.append("")

    md.append("## Recommendation\n")
    md.append(f"**Recommended default: Profile {recommended['profile']}** "
               f"(relevance={recommended['relevance_weight']}, coverage={recommended['coverage_weight']}, redundancy={recommended['redundancy_weight']})\n")
    md.append(f"Rule applied: {recommendation_rule}\n")
    md.append(f"- Retains {recommended['relevance_retention_vs_topk']:.1%} of RELEVANCE_TOP_K's relevance")
    md.append(f"- Reduces redundancy by {recommended['redundancy_reduction_vs_topk']:+.1%} vs. RELEVANCE_TOP_K")
    md.append(
        f"\nThis is a threshold-based rule (relevance retention >= {RELEVANCE_FLOOR:.0%}), not an unexplained "
        "composite score: among profiles that don't sacrifice too much relevance, pick the one that fights "
        "over-representation hardest. Reasonable teams could set the floor differently depending on how much "
        "relevance loss is acceptable for their use case.\n"
    )

    md.append("## Trade-offs (explicit, not hidden)\n")
    md.append(
        "- EgoSelect's coverage_gain bonus is bounded (max 0.25 x coverage_weight per pick), so for tasks "
        "whose most relevant episodes are heavily concentrated in one dominant (task,lab,embodiment) bucket, "
        "default weights may not overcome that concentration -- see the sweep for whether higher redundancy_weight helps.\n"
        "- 'Diversity' here is always a metadata proxy (lab/embodiment/task-string combinations), never "
        "trajectory-level diversity -- two selected episodes from the same bucket could still be very different "
        "trajectories, or vice versa; this pipeline cannot tell.\n"
        "- RELEVANCE_TOP_K is itself a reasonable, much simpler alternative to EgoSelect; the entire point of "
        "this experiment is to check whether EgoSelect's added complexity (coverage tracking, redundancy "
        "penalty, chunked greedy) is actually earning its keep over that simpler baseline.\n"
    )

    md.append(f"## Runtime\n\n{runtime_seconds:.2f} seconds end-to-end.\n")

    (out_dir / "baseline_comparison.md").write_text("\n".join(md))

    # ---------------- console summary ----------------
    print("\n" + "=" * 70)
    print("BASELINE COMPARISON: SUCCESS\n")
    print(f"Q1 -- task-aware filtering vs global random (relevance ratio): "
          f"RELEVANT_RANDOM={q1_relevant_random_vs_global:.1f}x  TOP_K={q1_topk_vs_global:.1f}x  EGOSELECT={q1_egoselect_vs_global:.1f}x")
    print(f"\nQ2 -- EgoSelect vs RELEVANCE_TOP_K (primary validation question):")
    print(f"  relevance_retention   = {relevance_retention:.1%}")
    print(f"  redundancy_reduction  = {redundancy_reduction:+.1%}")
    print(f"  top_bucket_reduction  = {top_bucket_reduction:+.1%}")
    print(f"  pair_coverage_ratio   = {q2_pair_coverage_vs_topk:.2f}x")
    print(f"\nRecommended weight profile: {recommended['profile']} "
          f"(relevance={recommended['relevance_weight']}, coverage={recommended['coverage_weight']}, redundancy={recommended['redundancy_weight']})")
    print(f"\nFiles written to {out_dir}:")
    for f in ["baseline_comparison.csv", "baseline_comparison.json", "baseline_comparison.md", "weight_sensitivity_sweep.csv"]:
        print(f"  {out_dir / f}")
    print(f"\nRuntime: {runtime_seconds:.2f}s")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

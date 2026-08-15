"""Phase 4 (coverage), Phase 5 (random baseline), Phase 6 (greedy curation).

SCALABILITY APPROXIMATION (documented per task instructions, phase 6 step 23):
True greedy selection requires, at every step, an argmax over ALL remaining
candidates (because coverage_gain depends on the mutable "seen" state). Doing
that naively is O(budget * N) over the full ~439k-row eligible pool, which is
too slow in pure Python/pandas for large budgets.

Two bounded approximations are used instead, both documented here and in
validation_report.md:

1. Candidate-pool restriction: only episodes with relevance_score > 0 (i.e.
   share at least one token with the target task query) are eligible for
   greedy selection at all. This is semantically justified (irrelevant
   episodes shouldn't be curated in for a specific target task) and shrinks
   the pool from ~439k to however many episodes are lexically related to the
   query.
2. Chunked greedy: the (already relevance-restricted) candidate pool is
   sorted once by a static per-episode score (relevance_weight * relevance -
   redundancy_weight * redundancy) and walked in fixed-size chunks
   (CHUNK_SIZE, default 2000). True vectorized greedy (accounting for
   coverage state carried over from all previous picks) runs INSIDE each
   chunk; once a chunk is exhausted the walk advances to the next chunk in
   static-score order. This bounds worst-case work to
   O(candidate_pool_size * CHUNK_SIZE) instead of O(candidate_pool_size * budget).
   Once coverage saturates (every lab / embodiment / lab-embodiment pair
   present anywhere in the candidate pool has been seen), remaining picks are
   taken directly off the pre-sorted static-score order with no further
   per-item looping (coverage_gain is provably 0 for everyone at that point).

   Trade-off: an item that narrowly misses being picked within its chunk is
   NOT reconsidered once the walk advances past that chunk, even if it would
   have won a later comparison. For the primary use case (budget well below
   the relevant candidate pool size, e.g. the 500-episode test run), the
   entire selection happens inside chunk 1 and this is exact, true greedy.
   The approximation only bites for very large budgets relative to CHUNK_SIZE.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CHUNK_SIZE_DEFAULT = 2000


@dataclass
class Weights:
    relevance: float = 0.50
    coverage: float = 0.25
    redundancy: float = 0.25


@dataclass
class CoverageUniverse:
    """The full set of labs / valid embodiments / valid lab-embodiment pairs
    present in a given pool -- used both as the greedy saturation check and as
    the denominator for coverage-percentage metrics."""

    labs: frozenset
    embodiments: frozenset
    pairs: frozenset

    @classmethod
    def from_df(cls, df: pd.DataFrame) -> "CoverageUniverse":
        labs = frozenset(df["lab"].unique())
        valid = df[df["embodiment_valid"]]
        embodiments = frozenset(valid["embodiment"].unique())
        pairs = frozenset(zip(valid["lab"], valid["embodiment"]))
        return cls(labs=labs, embodiments=embodiments, pairs=pairs)


def _coverage_gain(lab, emb, emb_valid, seen_labs, seen_embs, seen_pairs, ) -> tuple[float, bool, bool, bool]:
    new_lab = lab not in seen_labs
    new_emb = bool(emb_valid) and (emb not in seen_embs)
    new_pair = bool(emb_valid) and ((lab, emb) not in seen_pairs)
    gain = 0.25 * new_lab + 0.25 * new_emb + 0.50 * new_pair
    return gain, new_lab, new_emb, new_pair


def greedy_select(
    df: pd.DataFrame,
    budget: int,
    weights: Weights = Weights(),
    chunk_size: int = CHUNK_SIZE_DEFAULT,
) -> tuple[pd.DataFrame, dict]:
    """Phase 6: chunked greedy selection. `df` must already have relevance_score
    and redundancy_score columns (Phase 2/3). Returns (selected_df, run_info).

    selected_df preserves the columns needed for outputs/selected_episodes.csv
    plus coverage_gain_at_selection / final_selection_score / selection_rank.
    """
    candidates = df[df["relevance_score"] > 0].copy()
    n_candidates = len(candidates)

    candidates["static_score"] = (
        weights.relevance * candidates["relevance_score"]
        - weights.redundancy * candidates["redundancy_score"]
    )
    # Deterministic total order: static_score desc, episode_hash asc as tiebreak.
    candidates = candidates.sort_values(
        ["static_score", "episode_hash"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)

    universe = CoverageUniverse.from_df(candidates)

    labs = candidates["lab"].to_numpy()
    embs = candidates["embodiment"].to_numpy()
    emb_valid = candidates["embodiment_valid"].to_numpy()
    static = candidates["static_score"].to_numpy()

    seen_labs: set = set()
    seen_embs: set = set()
    seen_pairs: set = set()

    picked_positions: list[int] = []
    coverage_gains: list[float] = []
    final_scores: list[float] = []
    new_lab_flags: list[bool] = []
    new_emb_flags: list[bool] = []
    new_pair_flags: list[bool] = []

    n = len(candidates)
    pos = 0
    n_chunks_processed = 0
    used_fast_path = False
    target = min(budget, n_candidates)

    while len(picked_positions) < target and pos < n:
        saturated = (
            seen_labs >= universe.labs
            and seen_embs >= universe.embodiments
            and seen_pairs >= universe.pairs
        )
        if saturated:
            used_fast_path = True
            remaining = target - len(picked_positions)
            take = min(remaining, n - pos)
            take_positions = list(range(pos, pos + take))
            picked_positions.extend(take_positions)
            coverage_gains.extend([0.0] * take)
            final_scores.extend(static[take_positions].tolist())
            new_lab_flags.extend([False] * take)
            new_emb_flags.extend([False] * take)
            new_pair_flags.extend([False] * take)
            pos += take
            continue

        chunk_end = min(pos + chunk_size, n)
        active = set(range(pos, chunk_end))
        picks_needed = min(target - len(picked_positions), len(active))
        n_chunks_processed += 1

        for _ in range(picks_needed):
            if not active:
                break
            best_i, best_u, best_gain = None, -np.inf, 0.0
            best_flags = (False, False, False)
            for i in active:
                gain, new_lab, new_emb, new_pair = _coverage_gain(
                    labs[i], embs[i], emb_valid[i], seen_labs, seen_embs, seen_pairs
                )
                u = static[i] + weights.coverage * gain
                if u > best_u or (u == best_u and (best_i is None or i < best_i)):
                    best_u, best_i, best_gain = u, i, gain
                    best_flags = (new_lab, new_emb, new_pair)
            seen_labs.add(labs[best_i])
            if emb_valid[best_i]:
                seen_embs.add(embs[best_i])
                seen_pairs.add((labs[best_i], embs[best_i]))
            active.discard(best_i)
            picked_positions.append(best_i)
            coverage_gains.append(best_gain)
            final_scores.append(best_u)
            new_lab_flags.append(best_flags[0])
            new_emb_flags.append(best_flags[1])
            new_pair_flags.append(best_flags[2])

        pos = chunk_end

    selected = candidates.iloc[picked_positions].copy()
    selected["coverage_gain_at_selection"] = coverage_gains
    selected["final_selection_score"] = final_scores
    selected["selection_rank"] = range(1, len(selected) + 1)
    selected["added_new_lab"] = new_lab_flags
    selected["added_new_embodiment"] = new_emb_flags
    selected["added_new_lab_embodiment_pair"] = new_pair_flags

    run_info = {
        "requested_budget": budget,
        "candidate_pool_size_relevance_gt_0": n_candidates,
        "n_selected": len(selected),
        "budget_fully_met": len(selected) >= budget,
        "chunk_size": chunk_size,
        "n_chunks_processed": n_chunks_processed,
        "used_saturation_fast_path": used_fast_path,
        "coverage_universe": {
            "n_labs": len(universe.labs),
            "n_valid_embodiments": len(universe.embodiments),
            "n_valid_lab_embodiment_pairs": len(universe.pairs),
        },
    }
    return selected, run_info


def normalized_entropy(counts: pd.Series) -> float:
    """Shannon entropy of a category distribution, normalized to [0, 1] by
    log(n_categories) so it's comparable across metrics with different
    category counts (task instruction #27: report balance, not just raw %)."""
    counts = counts[counts > 0]
    if len(counts) <= 1:
        return 0.0
    probs = counts / counts.sum()
    ent = -(probs * np.log(probs)).sum()
    max_ent = np.log(len(counts))
    return float(ent / max_ent) if max_ent > 0 else 0.0


def subset_metrics(subset: pd.DataFrame, universe: CoverageUniverse) -> dict:
    """Metrics used to compare EgoSelect vs. random (Phase 6/validation report)."""
    valid = subset[subset["embodiment_valid"]]
    pairs_present = set(zip(valid["lab"], valid["embodiment"]))
    bucket_key = (
        subset["task_normalized"].astype(str)
        + "\x1f"
        + subset["lab"].astype(str)
        + "\x1f"
        + subset["embodiment"].astype(str)
    )
    bucket_counts = bucket_key.value_counts()

    return {
        "n_episodes": int(len(subset)),
        "avg_relevance_score": float(subset["relevance_score"].mean()) if len(subset) else None,
        "median_relevance_score": float(subset["relevance_score"].median()) if len(subset) else None,
        "relevance_score_p10": float(subset["relevance_score"].quantile(0.10)) if len(subset) else None,
        "avg_redundancy_score": float(subset["redundancy_score"].mean()) if len(subset) else None,
        "lab_coverage_count": int(subset["lab"].nunique()),
        "lab_coverage_pct_of_universe": round(100 * subset["lab"].nunique() / len(universe.labs), 2) if universe.labs else None,
        "lab_distribution_entropy": normalized_entropy(subset["lab"].value_counts()),
        "lab_max_category_share": float(subset["lab"].value_counts(normalize=True).max()) if len(subset) else None,
        "embodiment_coverage_count": int(valid["embodiment"].nunique()),
        "embodiment_coverage_pct_of_universe": round(100 * valid["embodiment"].nunique() / len(universe.embodiments), 2) if universe.embodiments else None,
        "embodiment_distribution_entropy": normalized_entropy(valid["embodiment"].value_counts()) if len(valid) else 0.0,
        "embodiment_max_category_share": float(valid["embodiment"].value_counts(normalize=True).max()) if len(valid) else None,
        "lab_embodiment_pair_coverage_count": len(pairs_present),
        "lab_embodiment_pair_coverage_pct_of_universe": round(100 * len(pairs_present) / len(universe.pairs), 2) if universe.pairs else None,
        "metadata_bucket_max_share": float(bucket_counts.iloc[0] / len(subset)) if len(subset) else None,
        "metadata_bucket_distribution_entropy": normalized_entropy(bucket_counts),
        "n_distinct_metadata_buckets": int(len(bucket_counts)),
    }


def random_baseline(
    eligible: pd.DataFrame,
    sample_size: int,
    n_seeds: int,
    universe: CoverageUniverse,
    start_seed: int = 0,
) -> tuple[list[dict], dict]:
    """Phase 5: uniform random sampling (no task-relevance filtering) of
    `sample_size` episodes from the FULL eligible pool, repeated for
    `n_seeds` deterministic seeds (start_seed..start_seed+n_seeds-1). This is
    the fair baseline: "what if we just grabbed a random slice of the whole
    dataset instead of curating for this task?"
    """
    sample_size = min(sample_size, len(eligible))
    n = len(eligible)
    per_seed_metrics = []
    for seed in range(start_seed, start_seed + n_seeds):
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=sample_size, replace=False)
        sample = eligible.iloc[idx]
        per_seed_metrics.append(subset_metrics(sample, universe))

    keys = [k for k in per_seed_metrics[0].keys() if k != "n_episodes"]
    agg = {}
    for k in keys:
        vals = np.array([m[k] for m in per_seed_metrics if m[k] is not None], dtype=float)
        if len(vals) == 0:
            agg[k] = {"mean": None, "std": None}
        else:
            agg[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0))}
    agg["n_episodes"] = sample_size
    agg["n_seeds"] = n_seeds
    return per_seed_metrics, agg

# EgoSelect Methodology

Concise, defensible walkthrough of every design decision in the pipeline. Full field-level findings are in `metadata_audit.md`; full comparison numbers are in `../results/baseline_comparison.md`.

## 1. Metadata audit

Before building any scoring logic, the real `app.episodes` PostgreSQL table (446,957 rows, 21 columns) was audited end-to-end: schema, per-column fill rates, distributions, duplicate/redundancy proxies, and suspicious values (inconsistent casing, placeholder scene values, non-canonical embodiment labels, sentinel-only eval fields). See `metadata_audit.md` for the full report. Every scoring/gating decision below traces back to a specific finding there — nothing is assumed from documentation alone.

## 2. Eligibility gate

Applied before any scoring:

```
is_deleted == False
num_frames > 0
zarr_processed_path is non-empty
zarr_processing_error is empty
```

446,957 → 438,874 eligible rows (98.2%). This is the mandatory quality floor: episodes failing any condition are never candidates, regardless of relevance.

## 3. Task normalization

`task_normalized = task.strip().lower()`, computed once at load time; the original `task` string is preserved alongside it, never overwritten. This matters: 28,050 raw distinct `task` strings collapse to 27,468 after normalization, and **32.7% of all rows** sit in a cluster where the same task appears under multiple castings (e.g. `Apply_body_filler_to_car` vs. `apply_body_filler_to_car`). Any grouping on `task` without this normalization silently fragments the data.

`embodiment` is handled differently: non-canonical values (e.g. `yam_bimanual`, which violates the documented 6-value enum) are **never silently remapped**. They stay in the data and remain selectable, but are excluded from embodiment/lab×embodiment coverage metrics and coverage-gain scoring (`embodiment_valid` flag).

## 4. TF-IDF relevance

`relevance_score ∈ [0, 1]` = cosine similarity between the episode's `task_normalized` (underscores replaced with spaces so `fold_clothes` matches a `fold clothes` query) + `task_description`, and the target task query — via a single `TfidfVectorizer` fit over the corpus + query together, using `linear_kernel` (equivalent to cosine similarity since TF-IDF vectors are L2-normalized). No randomness anywhere in this path: identical inputs always produce identical scores.

## 5. Metadata redundancy proxy

`redundancy_score = log1p(bucket_size) / log1p(max_bucket_size)`, where `bucket_size` is the row count of the episode's `(task_normalized, lab, embodiment)` bucket. This is explicitly a **metadata-level over-representation proxy** — it counts how common an episode's task/lab/embodiment combination is, not whether its actual trajectory resembles others. Two episodes in the same bucket could be very different trajectories, or vice versa; this pipeline has no way to tell without opening `.zarr` stores (see Limitations).

## 6. Coverage metric

`coverage_gain(episode | already_selected) = 0.25 × new_lab + 0.25 × new_embodiment + 0.50 × new_lab_embodiment_pair`, each term a 0/1 indicator against the labs/embodiments/pairs already picked in the current selection run. Bounded in `[0, 1]`; the lab×embodiment pair term is weighted highest because it's the most specific (and hardest-to-satisfy) coverage signal.

## 7. Greedy selection

True greedy selection requires an O(N) argmax over all remaining candidates at every step, which is too slow in pure Python/pandas at ~439K rows for large budgets. Two bounded, documented approximations are used instead:

1. **Candidate-pool restriction**: only `relevance_score > 0` episodes are ever selectable — irrelevant episodes shouldn't be curated in for a specific task anyway, and this alone shrinks the pool substantially for any specific query.
2. **Chunked greedy**: the (already-restricted) candidate pool is sorted once by a static score (`relevance_weight × relevance − redundancy_weight × redundancy`) and walked in fixed-size chunks (default 2,000). Exact vectorized greedy re-ranking for coverage runs *within* each chunk, with coverage state carried forward across chunks; a saturation fast-path skips further per-item comparison once every lab/embodiment/pair in the candidate pool has already been seen. For budgets smaller than one chunk (e.g. the 500-episode headline result), this is exact global greedy, not an approximation.

## 8. Baselines

`GLOBAL_RANDOM`, `RELEVANT_RANDOM`, `RELEVANCE_TOP_K`, `EGOSELECT` — see README.md "Baselines" for what each represents and why `RELEVANCE_TOP_K` (not `GLOBAL_RANDOM`) is the meaningful comparison. Random baselines run 50 fixed seeds (0–49), reported as mean ± std.

## 9. Weight sensitivity

Four weight profiles were swept (`relevance/coverage/redundancy` = `0.70/0.15/0.15`, `0.50/0.25/0.25`, `0.40/0.20/0.40`, `0.35/0.15/0.50`) at the same 500-episode budget. The recommendation rule is explicit and stated, not an unexplained composite score: among profiles retaining ≥80% of `RELEVANCE_TOP_K`'s relevance, pick the one with the largest redundancy reduction. Full table: `../results/weight_sensitivity_sweep.csv`.

## 10. Limitations

- Redundancy and coverage are both metadata-level proxies; neither inspects actual trajectory content.
- No motion/trajectory diversity signal (would require `.zarr` access).
- `operator`, `objects`, `eval_score`, `eval_success`, `is_eval` are explicitly excluded as scoring features — found unreliable in the audit (sparse, inconsistently encoded, or constant in the real data).
- No downstream policy-performance claim of any kind.
- The chunked-greedy approximation (§7) is exact only when the budget fits within one chunk; larger budgets trade a small amount of selection optimality for bounded runtime, and this trade-off is measured/reported, not hidden.

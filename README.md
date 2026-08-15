# EgoSelect

Deterministic, task-aware data curation for [EgoVerse](https://github.com/GaTech-RL2/EgoVerse).

## Problem

EgoVerse contains hundreds of thousands of robot/human demonstration episodes. Given a target task and a limited training budget, which episodes should you actually select?

Naively picking the episodes with the highest relevance score sounds right, but on the real data it collapses badly: for the target task `"fold clothes"`, the top 500 episodes by relevance alone come from just **2 metadata buckets, 1 embodiment, and 2 lab×embodiment pairs** — almost no diversity, because far more than 500 episodes tie at (near-)maximum relevance within a single dominant lab/embodiment.

## Solution

EgoSelect performs:

```
Eligibility Gate
      ↓
Task Relevance   (TF-IDF cosine similarity, deterministic)
  + Coverage      (bonus for a new lab / embodiment / lab×embodiment pair)
  - Redundancy    (penalty for over-represented task×lab×embodiment buckets)
      ↓
Greedy Selection  (chunked, deterministic, budget-bounded)
      ↓
KEEP list + per-episode explanation
```

## Key Result

For:

```
Target task: "fold clothes"
Budget:      500 episodes
```

EgoSelect retained:

**97.7% of RELEVANCE_TOP_K's relevance**

while achieving:

- **8.1% lower** metadata redundancy
- **23.9% lower** top-metadata-bucket concentration
- **3× lab × embodiment coverage** (6 pairs vs. 2)

These are **metadata proxy metrics** — they measure task relevance and metadata-level coverage/redundancy, not downstream robot-policy performance. No policy was trained or evaluated as part of this work.

## Why not just Top-K?

`RELEVANCE_TOP_K` (the 500 highest-relevance episodes, no coverage/redundancy awareness) is a strong, simple baseline — but on this data it degenerates: the 500 most relevant episodes for "fold clothes" collapse into 2 metadata buckets, 1 embodiment, and 2 lab×embodiment pairs, because thousands of episodes tie near the top relevance score within one dominant `(task, lab, embodiment)` combination.

EgoSelect explicitly optimizes **marginal subset value**, not per-episode rank in isolation: each candidate's utility depends on what's already been selected, so a second episode from an already-well-represented bucket is worth less than one that adds a genuinely new lab, embodiment, or lab×embodiment pair — even if it scores slightly lower on relevance alone.

## Method

```
utility(episode | selected_so_far) =
      relevance_weight   * relevance_score
    + coverage_weight    * marginal_coverage_gain(episode | selected_so_far)
    - redundancy_weight  * redundancy_score
```

- **relevance_score** — deterministic TF-IDF cosine similarity between the episode's `task` (normalized) + `task_description` and the target task query.
- **redundancy_score** — `log1p(bucket_size) / log1p(max_bucket_size)` over `(task_normalized, lab, embodiment)` bucket frequency. This is a **metadata-level over-representation proxy only** — not trajectory-level duplicate detection.
- **coverage_gain** — `0.25 × new_lab + 0.25 × new_embodiment + 0.50 × new_lab_embodiment_pair`, evaluated against the labs/embodiments/pairs already selected so far.
- **Selection** — deterministic greedy: candidates are restricted to `relevance_score > 0`, sorted by a static score, and walked in fixed-size chunks with exact vectorized re-ranking for coverage inside each chunk (a documented, bounded approximation of true global greedy — exact for budgets that fit within one chunk, e.g. the 500-episode case above). See `docs/methodology.md` for the full derivation and the scalability trade-off.

Default weights (`relevance=0.50, coverage=0.25, redundancy=0.25`) produced the headline result above. A weight-sensitivity sweep (see `results/weight_sensitivity_sweep.csv`) also found a more redundancy-aggressive profile (`relevance=0.40, coverage=0.20, redundancy=0.40`) that trades down to 91.9% relevance retention for a 19.7% redundancy reduction — both profiles are selectable in the demo.

## Dataset / Metadata

The metadata audit accessed the **real** EgoVerse `app.episodes` PostgreSQL table (read-only public credentials) — no synthetic or fixture data was used anywhere in this project.

- **446,957** total episodes in `app.episodes`
- **438,874** eligible episodes after the quality gate (`is_deleted=False`, `num_frames>0`, processed `.zarr` exists, no processing error) used for the curation experiment

Full schema/fill-rate/usability findings are in `docs/metadata_audit.md`. No private DB credentials, connection strings, or AWS keys are included anywhere in this repository.

## Baselines

Four strategies were compared, same target task and budget, same (unchanged) relevance model:

| Strategy | What it does |
|---|---|
| `GLOBAL_RANDOM` | Uniform random over the full eligible pool (50 seeds) — sanity-check baseline, trivially loses on relevance since it samples unrelated tasks |
| `RELEVANT_RANDOM` | Uniform random over the `relevance_score > 0` candidate pool (50 seeds) |
| **`RELEVANCE_TOP_K`** | **Primary baseline.** The 500 highest-relevance episodes, no coverage/redundancy optimization |
| `EGOSELECT` | This project's greedy relevance + coverage − redundancy algorithm |

`RELEVANCE_TOP_K` is the meaningful comparison — `GLOBAL_RANDOM` loses on relevance by construction and isn't informative about whether EgoSelect's added complexity (coverage tracking, redundancy penalty, chunked greedy) is actually earning its keep. Full numbers: `results/baseline_comparison.md`.

## Demo

```bash
streamlit run app.py
```

or the CLI:

```bash
python scripts/run_curation.py --target-task "fold clothes" --num-episodes 500
python scripts/run_baseline_comparison.py --target-task "fold clothes" --num-episodes 500
```

## Setup

### 1. EgoSelect installation

```bash
python -m venv .venv && source .venv/bin/activate   # or uv venv
pip install -r requirements.txt
```

### 2. EgoVerse / AWS access setup (prerequisite)

EgoSelect does **not** vendor EgoVerse's source code. It imports exactly two modules from the upstream package (`egomimic.utils.aws.aws_data_utils`, `egomimic.utils.aws.aws_sql`) for the official, read-only SQL/AWS access path. You need a working EgoVerse environment for the live-data commands above to run.

Follow **EgoVerse's own README** for the authoritative instructions — do not duplicate secrets or internal configuration here. In short:

```bash
git clone https://github.com/GaTech-RL2/EgoVerse.git
cd EgoVerse
# follow EgoVerse's own AWS/credentials setup, then:
uv pip install -r requirements.txt
uv pip install -e .
```

Then, in the **same environment**, install and run EgoSelect. Because `egomimic` is now `pip install -e`'d, `import egomimic...` just works from EgoSelect without any path tricks.

If you'd rather not install EgoVerse as a package, point EgoSelect at an existing clone instead:

```bash
export EGOVERSE_REPO_PATH=/path/to/EgoVerse
```

EgoSelect looks for `egomimic` on the Python path first, and falls back to `EGOVERSE_REPO_PATH` if set; if neither works it raises a clear error explaining both options rather than failing with a bare `ImportError`.

## Reproducibility

- **Deterministic TF-IDF** relevance scoring — no randomness anywhere in the relevance path.
- **Episode rows are sorted by `episode_hash`** immediately after loading, before any position-based sampling. *(This fixes a real bug found during development: `SELECT * FROM app.episodes` has no `ORDER BY`, so Postgres could return rows in a different order between separate script invocations — silently breaking reproducibility of the random baselines despite fixed seeds, since they sample by row position. Verified fix: two independent runs now produce byte-identical output.)*
- **Fixed random seeds** (0–49) for all random-baseline comparisons, explicit and reproducible.
- **Explicit, configurable weights** — no hidden tuning; every reported number states its weight profile.
- All baseline comparisons in `results/` are reproducible by re-running `scripts/run_baseline_comparison.py` with the same arguments.

## Limitations

- Redundancy is a **metadata-level** proxy (task/lab/embodiment bucket frequency) only — not trajectory-level duplicate detection.
- No trajectory/motion diversity signal is used (would require opening individual `.zarr` stores — out of scope here).
- No success/failure model: EgoVerse's `is_eval`/`eval_score`/`eval_success` fields are not used as scoring features (found to be unreliable — `is_eval` is `False` for 100% of the real table, and `eval_score`/`eval_success` are the default sentinel for 95.8% of rows; see `docs/metadata_audit.md`).
- **No claim is made about downstream robot-policy performance.** This tool curates metadata; it does not train or evaluate a policy.
- Quality of selection is validated using the proxy metrics above, against `RELEVANCE_TOP_K` and random baselines — not against any trained model's accuracy.

## Future Work

- Trajectory-aware features from `.zarr` stores (EE path length, motion smoothness, per-frame missingness, hand-tracking completeness).
- Semantic (embedding-based) relevance instead of TF-IDF, if it meaningfully changes ranking on ambiguous task queries.
- Downstream policy evaluation: does an EgoSelect-curated training set actually produce a better policy than a Top-K or random one?
- Submodular optimization or a learned data-valuation model in place of the hand-specified greedy utility.

## Attribution

Built on top of the **EgoVerse** dataset and infrastructure:

**EgoVerse** — Georgia Tech RL2 — https://github.com/GaTech-RL2/EgoVerse

EgoSelect was built for a hackathon on top of EgoVerse's dataset and official SQL/AWS access utilities. It is an independent project, **not** the official EgoVerse repository, and is not endorsed by or affiliated with the EgoVerse/RL2 team beyond using their published, public tooling and data access path.

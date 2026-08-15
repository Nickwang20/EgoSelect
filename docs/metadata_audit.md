# EgoVerse Metadata Audit

Access completed and full audit run against the **real** `app.episodes` table
(no synthetic/fixture data, no training started, no Zarr/video downloaded).
Raw numbers backing every claim below are in `outputs/metadata_raw_stats.json`.

## Access Status

**SUCCESS**, via the read-only public credential path:

```
aws sts get-caller-identity   → arn:aws:iam::<redacted-account-id>:user/egoverse-public
./egomimic/utils/aws/setup_secret.sh
  → Downloading Public EgoVerse read only credentials
  → DB secret: rds/appdb/appuser-readonly
  → R2 secret: r2/rldb/public/credentials
  → Wrote ~/.egoverse_env (chmod 600)
```

Access path used, unchanged from the repo's official tutorial
(`egomimic/scripts/tutorials/sql_tutorial.ipynb`):

```python
from egomimic.utils.aws.aws_sql import create_default_engine, episode_table_to_df
engine = create_default_engine()
df = episode_table_to_df(engine)   # SELECT * FROM app.episodes
```

Two local-only fixes were required to get here (no credentials hardcoded, no
auth bypassed):
1. `aws configure`'s `output` field had been accidentally set to a shell
   command string from a copy-paste mistake — fixed with
   `aws configure set output json` (config-only, didn't touch credentials).
2. Homebrew's `awscli`/`python@3.14` bottle has a broken `pyexpat`↔`libexpat`
   linkage on this machine (upstream Homebrew bug, unrelated to this project)
   — fixed by installing Amazon's official self-contained AWS CLI v2 `.pkg`
   and unlinking the Homebrew one.

`scripts/inspect_metadata.py` (the original script) connects and loads data
correctly, but its `nunique()` call crashes on the `segments` column, which
holds Python lists (unhashable) — a script bug, not an access problem. A new
script, `scripts/full_metadata_audit.py`, reuses the same
`create_default_engine()` / `episode_table_to_df()` access path and adds the
handling needed for list-typed columns plus the full Track 1 field audit
below.

## Dataset Shape

| | |
|---|---|
| Total rows | **446,957** |
| Columns | **21** |
| Active rows (`is_deleted=False`) | **439,053** (98.23%) |
| Deleted rows (`is_deleted=True`) | **7,904** (1.77%) |

## Schema

Real runtime schema (`app.episodes`, via `episode_table_to_df`) — **21
columns**, more than the 17-field `TableRow` dataclass previously documented
in `aws_sql.py`. Four extra columns exist in the live table that aren't in
`TableRow`: `operator`, `license`, `segments`, `created_at`, `updated_at`
(five, correcting count: `operator` *is* in `TableRow`, so the net-new ones
are `license`, `segments`, `created_at`, `updated_at`).

| column | dtype |
|---|---|
| episode_hash | str |
| operator | str |
| lab | str |
| num_frames | float64 |
| task | str |
| task_description | str |
| scene | str |
| objects | str |
| is_deleted | bool |
| embodiment | str |
| is_eval | bool |
| eval_score | float64 |
| eval_success | object (bool/None) |
| zarr_processed_path | str |
| zarr_processing_error | str |
| zarr_mp4_path | str |
| license | str |
| segments | object (list/None — JSON array column) |
| created_at | datetime64[us, UTC] |
| updated_at | datetime64[us, UTC] |
| rig_name | str |

Full per-column detail (dtype, non-null count, fill rate, unique count,
example values, recommended use, reliability tier) is in
`outputs/metadata_column_audit.csv`.

## Missingness

Missing = null/NaN **or** empty-after-strip string (many fields default to
`""` rather than `NULL`). Computed on the full table:

| column | missing % |
|---|---|
| zarr_processing_error | 99.99% |
| segments | 94.79% |
| objects | 89.31% |
| license | 86.37% |
| scene | 85.10% |
| rig_name | 79.67% |
| operator | 79.63% |
| zarr_mp4_path | 4.25% |
| eval_score | 4.17% |
| eval_success | 4.17% |
| task_description | 1.58% |
| zarr_processed_path | 0.08% |
| task, embodiment, lab, num_frames, episode_hash, is_deleted, is_eval, created_at, updated_at | 0.00% |

Caveat on `eval_score`/`eval_success` "fill rate": being non-null does **not**
mean it's a real evaluation. See Data Quality Issues below — 95.8% of the
"filled" values are the default sentinel, not a real judgment.

## Key Field Distributions

(computed on the 439,053 **active** rows, matching intended curation scope)

**Top tasks by episode count** (raw string, before case normalization):

| task | count |
|---|---|
| wash_dishes | 41,800 |
| fold_clothes | 12,617 |
| fold_laundry | 9,044 |
| cup_on_saucer | 6,673 |
| prepare_vegetables | 5,110 |
| pack_green_peppers | 4,752 |
| ironing_clothes | 3,800 |
| prepare_food | 3,638 |
| prepare_meal | 2,486 |
| iron_clothes | 2,353 |
| prepare_salad | 2,247 |
| prepare_potatoes | 2,127 |
| sort the stationery into containers | 2,066 |
| freeform_folding_clothes | 2,066 |
| prepare_ingredients | 1,959 |
| flagship_folding_clothes | 1,933 |
| clean_kitchen | 1,868 |
| prepare_dough | 1,816 |
| prepare_sauce | 1,771 |
| prepare_onion | 1,688 |

(28,050 raw unique task strings collapse to 27,468 after case+whitespace
normalization — see Data Quality Issues. `iron_clothes` vs `ironing_clothes`
and `sort the stationery into containers` vs snake_case tasks also show the
field has no enforced canonical vocabulary.)

**Labs by episode count:**

| lab | count |
|---|---|
| microagi | 355,926 |
| mecka | 41,617 |
| abc | 18,456 |
| scale | 17,090 |
| rl2 | 4,811 |
| eth | 543 |
| song | 281 |
| yam | 182 |
| wang | 147 |

Heavily skewed: `microagi` alone is 81.1% of active rows.

**Embodiment distribution:**

| embodiment | count |
|---|---|
| human_bimanual | 414,511 |
| eva_bimanual | 21,594 |
| human_right_arm | 2,053 |
| human_left_arm | 612 |
| yam_bimanual | 182 |
| eva_right_arm | 101 |

`yam_bimanual` is **not** in the documented 6-value enum
(`human_right_arm`/`human_left_arm`/`human_bimanual`/`eva_right_arm`/
`eva_left_arm`/`eva_bimanual`) — see Data Quality Issues.

**Scene distribution (top values):** dominated by non-informative values —
`<null/empty>` (5,774), `unknown` (17,090, all from `lab=scale`), plus a
literal `"1"` (1,856 rows, looks like a data-entry defect) — before any real
scene names appear (`repair_bench` 3,121, `kitchen` 2,993, `stockroom`
2,647, ...). Only 402 distinct real scene values in active rows, 13.4% fill
rate.

**rig_name distribution:** only 6 distinct values, 18.9% active fill rate.
Mostly redundant with `lab` (`mecka`→41,617 rows in both `lab` and
`rig_name`; `scale`→17,090 in both; `abc_yam`→18,456 matches `lab=abc`
exactly), except `eva` (3,239) and `aria_gen1` (2,543), which span multiple
labs and are the only cases where `rig_name` adds information beyond `lab`.

**`task_description` fill rate (active):** 98.39% — high, reliable free-text
field.

**`objects` fill rate (active):** 10.84% — too sparse for MVP use, and the
non-null values are inconsistently formatted: some are bare words (`"cup"`,
`"clothes"`), others are stringified JSON arrays
(`'["white plastic pot", "rice husks"]'`). Would need parsing + a fill-rate
improvement before use.

**`num_frames` statistics (active, positive values only):**

| stat | value |
|---|---|
| min | 7 |
| p25 | 237 |
| median | 408 |
| p75 | 1,013 |
| p95 | 3,476 |
| max | 47,605 |

146 rows (full table) have `num_frames <= 0` (sentinel/bad values) and must
be filtered before use.

**`eval_success` / `eval_score` prevalence (full table):**

| eval_score | count |
|---|---|
| -1.0 (default sentinel) | 428,310 (95.83%) |
| NaN | 18,641 (4.17%) |
| 0.0 (real value) | 6 (0.001%) |

| eval_success | count |
|---|---|
| True (default) | 428,310 (95.83%) |
| None | 18,641 (4.17%) |
| False (real value) | 6 (0.001%) |

`is_eval` is **`False` for all 446,957 rows** — 1 unique value across the
entire table. Currently a dead/constant field.

## Track 1 Feature Assessment

**A. Task relevance** — `task` (100% filled, but needs case/whitespace
normalization: 32.7% of rows sit in a casing-inconsistent cluster) +
`task_description` (98.4% filled, good free-text signal, e.g. for embedding
similarity) are usable now. `objects` is too sparse (10.8%) and
inconsistently formatted to rely on for MVP.

**B. Coverage** — `lab` (100% filled, clean, 9 active values, heavily
skewed toward `microagi`) and `embodiment` (100% filled, 6 valid values in
active rows once `yam_bimanual`/empty-string rows are excluded/fixed) are
solid coverage axes now. `scene` (13.4% filled, contains placeholder junk)
and `rig_name` (18.9% filled, mostly redundant with `lab`) are usable only
as weak secondary signals, not primary coverage axes.

**C. Basic data quality** — `num_frames` (100% filled, filter `<=0`),
`is_deleted` (100% filled, clean bool, must be the first filter applied),
`zarr_processed_path`/`zarr_mp4_path` (99.9%/95.75% filled — confirms
processed artifacts exist) and `zarr_processing_error` (usually empty by
design; non-empty flags a real processing failure) are all usable now.
`is_eval`/`eval_score`/`eval_success` are **not** usable as a quality signal
today — real (non-sentinel) values exist for only 6 of 446,957 rows.

**D. Redundancy/diversity** — `task`+`lab`+`embodiment` combination counts
are computable now (see below) and identify heavy duplication concentrated
in a few `(task, lab)` pairs (e.g. `wash_dishes`+`microagi`+`human_bimanual`
alone = 41,800 rows, 9.5% of active data). `episode_hash` gives a clean,
collision-free dedup/uniqueness key and encodes capture timestamp for free.
There is no reliable per-demonstrator field — `operator` is only 20.4%
filled and inconsistently encoded (see Data Quality Issues), so
demonstrator-level diversity cannot be measured yet.

## Metadata Redundancy

(computed on active rows; these are **metadata-level redundancy proxies**,
not trajectory duplicates)

- Duplicate `episode_hash` values: **0** (clean primary key)
- Exact duplicate rows (all columns): **0**
- `task + lab + embodiment` combinations: 28,134 distinct; 18,860 of them
  have >1 row, covering 429,779 rows (97.9% of active data sits in a
  combination that repeats)
- `task + lab + scene + embodiment` combinations: 32,162 distinct; 20,204
  repeat, covering 427,095 rows
- `task + scene` combinations: 32,016 distinct; 20,067 repeat, covering
  427,104 rows
- Top single combination: `wash_dishes` + `microagi` + `human_bimanual` =
  **41,800 rows** (9.5% of all active data in one bucket)

Full top-10 breakdowns per combination type are in
`outputs/metadata_raw_stats.json` → `duplicates.metadata_redundancy_proxies`.

## Data Quality Issues

1. **`task` casing/formatting is not canonical.** 28,050 raw unique
   strings collapse to 27,468 after `.strip().lower()`; **145,975 rows
   (32.7% of the full table)** fall into a cluster where the same task
   appears under multiple castings (e.g. `Apply_body_filler_to_car` vs
   `apply_body_filler_to_car`). **Any curation logic keying on `task` must
   normalize case/whitespace first**, or it will silently split what should
   be one task into two.
2. **`yam_bimanual` violates the embodiment enum.** The documented valid
   set is `human_right_arm`/`human_left_arm`/`human_bimanual`/
   `eva_right_arm`/`eva_left_arm`/`eva_bimanual`. 182 rows (all `lab=yam`)
   use `yam_bimanual` instead — exactly the vendor-identity-leaking-into-
   embodiment pattern the current README warns against (vendor/source
   identity belongs in `lab`, not `embodiment`). No `aria_*`/`scale_*`/
   `mecka_*` legacy labels were found, but this is the same class of issue
   under a different prefix.
3. **`is_eval`/`eval_score`/`eval_success` carry no real signal today.**
   `is_eval` is `False` for 100% of rows; `eval_score`/`eval_success` are
   the default sentinel (`-1.0`/`True`) for 95.83% of rows, `NaN`/`None`
   for 4.17%, and a real judgment (`0.0`/`False`) for only 6 rows total.
   Don't build quality scoring on these fields yet.
4. **`operator` is inconsistently encoded and may leak PII.** Per prior
   docs it should always be a SHA-256 hash. In practice it holds: hash-like
   IDs (`6903686e0e94ce070afd1f24`, ...), literal lab-name placeholders
   (`"scale"` for 24,814 rows, `"ABC"` for 18,456 rows), and what appear to
   be **raw human first names** (`"Baoyu"` 638 rows, `"Xinchen"` 436 rows,
   `"Elmo"` 353 rows). This contradicts the "never raw PII" documentation
   and should be flagged to the data team — not something to fix in this
   audit.
5. **`scene` contains placeholder junk mixed with real values**: literal
   `"unknown"` (17,090 rows, entirely `lab=scale`) and literal `"1"` (1,856
   rows, looks like a data-entry defect) are not real scene labels and
   should be treated as missing, not as distinct categories.
6. **`objects` has inconsistent formatting**: bare words vs. stringified
   JSON arrays in the same column, on top of being only 10.8% filled.
7. **`license` is effectively lab-level, not episode-level**, and only
   13.6% filled overall — e.g. `abc`→always `apache-2.0`,
   `microagi`/`yam`→always null, `mecka`/`scale`/`rl2`→a mix of
   `CC BY-SA 4.0` and null within the same lab. Treat as informational
   provenance, not a per-episode diversity signal.
8. **146 rows have `num_frames <= 0`** (full table) — must be filtered
   before using `num_frames` for length-based quality checks.
9. `segments` is a JSON-array-typed column, unhashable by pandas'
   default `nunique()`/`duplicated()` (this is what crashed the original
   `inspect_metadata.py`); only 5.2% filled and its semantics aren't
   documented in the schema — out of scope for Track 1 MVP.

## SQL vs Zarr Signal Boundary

**Available now, from SQL metadata alone** (everything audited above):
task relevance, coverage (lab/embodiment/scene/rig_name), basic completeness
(num_frames, is_deleted, zarr path existence), and metadata-level
redundancy (task/lab/scene/embodiment combination counts).

**Requires opening individual `.zarr` stores** (not done in this audit —
would mean downloading episode data, out of scope):
- Trajectory smoothness
- End-effector (EE) path length
- Per-frame missingness / dropped-frame detection
- Hand-tracking completeness (for human/egocentric episodes)
- Camera intrinsics/extrinsics validation
- Motion diversity (beyond what task/scene/embodiment coverage proxies for)

These live in `zarr.attrs` and the per-frame arrays inside each episode's
`.zarr` store, not in the `app.episodes` SQL row.

## Recommended MVP Feature Set

Implementable **today**, metadata-only, no Zarr access needed:

- **Task relevance**: normalized `task` (lowercase+strip first) +
  `task_description` text signal
- **Coverage**: `lab` × `embodiment` cross-tab (both clean, 100% filled)
  as the primary coverage grid; `scene`/`rig_name` as weak secondary
  signals only where populated
- **Basic quality gate**: `is_deleted=False` AND `num_frames > 0` AND
  `zarr_processing_error` empty AND `zarr_processed_path` non-empty
- **Redundancy/diversity**: `(normalized_task, lab, embodiment)` combination
  frequency as an over-representation proxy; `episode_hash` for exact-dedup
  and temporal spread

Explicitly **not** ready for MVP: any eval/quality-score-based filtering
(`is_eval`/`eval_score`/`eval_success`), `objects`-based signals, and
`operator`-based demonstrator diversity — all blocked on the data-quality
issues above, not on missing access.

## Recommended Next Step

Implement the metadata-only quality gate + normalized `(task, lab,
embodiment)` coverage/redundancy scorer described above, operating strictly
on `is_deleted=False` rows, with `task` case/whitespace-normalized at load
time. This uses only fields already confirmed clean/well-filled in this
audit (`task`, `task_description`, `lab`, `embodiment`, `num_frames`,
`is_deleted`, `zarr_processed_path`, `zarr_processing_error`), and defers
`scene`/`objects`/`operator`/eval-based signals until their data-quality
issues are resolved upstream.

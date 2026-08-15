"""Full schema/fill-rate/usability audit of app.episodes for the Track 1 Curation Engine.

Reuses egoselect.data's real SQL access path (egomimic.utils.aws.aws_sql),
loads the REAL episode metadata table, and computes everything needed to decide
which SQL fields are trustworthy for curation -- no fabricated/synthetic data.

Writes:
  outputs/metadata_column_audit.csv   -- per-column machine-readable audit
  outputs/metadata_summary.json       -- high-level facts
  outputs/metadata_raw_stats.json     -- full computed stats backing metadata_audit.md
                                          (so the report is written FROM these numbers,
                                          not re-derived/guessed)

Usage:
    source emimic/bin/activate
    python scripts/full_metadata_audit.py
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from egoselect.data import load_raw_metadata

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# Columns whose cell values can be unhashable (lists/dicts from JSON columns).
UNHASHABLE_COLS = {"segments"}

VALID_EMBODIMENTS = {
    "human_right_arm",
    "human_left_arm",
    "human_bimanual",
    "eva_right_arm",
    "eva_left_arm",
    "eva_bimanual",
}
STALE_VENDOR_PREFIXES = ("aria_", "scale_", "mecka_")


def hashable_view(series: pd.Series) -> pd.Series:
    """Return a version of a column safe for nunique/duplicated/value_counts."""
    if series.name in UNHASHABLE_COLS or series.map(lambda v: isinstance(v, (list, dict))).any():
        return series.map(lambda v: json.dumps(v, sort_keys=True, default=str) if isinstance(v, (list, dict)) else v)
    return series


def is_missing(series: pd.Series) -> pd.Series:
    """NaN/None OR empty-after-strip string counts as missing."""
    return series.isna() | series.astype(str).str.strip().isin(["", "nan", "None", "NaT"])


def fill_rate(series: pd.Series) -> float:
    return round(100 * (1 - is_missing(series).mean()), 2)


def load_metadata() -> pd.DataFrame:
    return load_raw_metadata()


def main() -> int:
    stats: dict = {}

    try:
        df = load_metadata()
    except RuntimeError as e:
        stats["access_status"] = "FAILED"
        stats["access_error"] = str(e)
        (OUT_DIR / "metadata_raw_stats.json").write_text(json.dumps(stats, indent=2))
        print(f"BLOCKED: {e}", file=sys.stderr)
        return 2

    stats["access_status"] = "SUCCESS"
    n = len(df)
    stats["shape"] = list(df.shape)
    stats["n_rows"] = n
    stats["n_cols"] = df.shape[1]
    stats["columns"] = list(df.columns)
    stats["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}
    stats["head_5"] = json.loads(df.head(5).to_json(orient="records", date_format="iso"))

    # ---- missingness / uniqueness per column ----
    col_audit = []
    per_col_missing = {}
    per_col_unique = {}
    for col in df.columns:
        s = df[col]
        hv = hashable_view(s)
        miss_pct = round(100 * is_missing(s).mean(), 2)
        try:
            uniq = int(hv.nunique(dropna=False))
        except TypeError:
            uniq = None
        per_col_missing[col] = miss_pct
        per_col_unique[col] = uniq
        try:
            examples = [str(v)[:80] for v in hv.dropna().unique()[:5]]
        except TypeError:
            examples = [str(v)[:80] for v in s.dropna().astype(str).unique()[:5]]
        col_audit.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "non_null_count": int(s.notna().sum()),
                "fill_rate": round(100 - miss_pct, 2),
                "unique_count": uniq,
                "example_values": " | ".join(examples),
            }
        )
    stats["missing_pct_by_col"] = per_col_missing
    stats["unique_count_by_col"] = per_col_unique

    # ---- active vs deleted ----
    if "is_deleted" in df.columns:
        n_deleted = int(df["is_deleted"].sum())
        n_active = n - n_deleted
        stats["active_deleted"] = {
            "total_rows": n,
            "active_rows": n_active,
            "deleted_rows": n_deleted,
            "pct_deleted": round(100 * n_deleted / n, 2) if n else None,
        }
        df_active = df[~df["is_deleted"]]
    else:
        stats["active_deleted"] = None
        df_active = df

    # ---- distributions (computed on ACTIVE rows, matching intended curation scope) ----
    def value_counts_dict(series: pd.Series, top: int = 20) -> dict:
        hv = hashable_view(series)
        vc = hv.value_counts(dropna=False).head(top)
        return {("<null/empty>" if pd.isna(k) or k == "" else str(k)): int(v) for k, v in vc.items()}

    dist = {}
    for col, top in [
        ("task", 20),
        ("lab", 50),
        ("embodiment", 10),
        ("scene", 30),
        ("rig_name", 30),
        ("operator", 10),
        ("license", 10),
    ]:
        if col in df_active.columns:
            dist[col] = value_counts_dict(df_active[col], top)
    stats["distributions_active"] = dist

    stats["task_description_fill_rate_active"] = fill_rate(df_active["task_description"]) if "task_description" in df_active else None
    stats["objects_fill_rate_active"] = fill_rate(df_active["objects"]) if "objects" in df_active else None

    if "num_frames" in df_active.columns:
        nf = pd.to_numeric(df_active["num_frames"], errors="coerce")
        nf_valid = nf[nf > 0]
        stats["num_frames_stats_active"] = {
            "n_total": int(nf.notna().sum()),
            "n_positive": int(nf_valid.notna().sum()),
            "n_zero_or_negative": int((nf <= 0).sum()),
            "min": float(nf_valid.min()) if len(nf_valid) else None,
            "p25": float(nf_valid.quantile(0.25)) if len(nf_valid) else None,
            "median": float(nf_valid.median()) if len(nf_valid) else None,
            "p75": float(nf_valid.quantile(0.75)) if len(nf_valid) else None,
            "p95": float(nf_valid.quantile(0.95)) if len(nf_valid) else None,
            "max": float(nf_valid.max()) if len(nf_valid) else None,
        }

    if "is_eval" in df_active.columns:
        n_eval = int(df_active["is_eval"].sum())
        stats["eval_fields_active"] = {
            "n_is_eval_true": n_eval,
            "pct_is_eval_true": round(100 * n_eval / len(df_active), 2) if len(df_active) else None,
            "eval_score_fill_rate_overall": fill_rate(df_active["eval_score"]) if "eval_score" in df_active else None,
            "eval_success_fill_rate_overall": fill_rate(df_active["eval_success"]) if "eval_success" in df_active else None,
        }
        if n_eval:
            eval_rows = df_active[df_active["is_eval"]]
            stats["eval_fields_active"]["eval_score_fill_rate_within_is_eval"] = fill_rate(eval_rows["eval_score"])
            stats["eval_fields_active"]["eval_success_fill_rate_within_is_eval"] = fill_rate(eval_rows["eval_success"])
            stats["eval_fields_active"]["eval_success_value_counts_within_is_eval"] = value_counts_dict(eval_rows["eval_success"])

    # ---- duplicates / redundancy proxies (active rows) ----
    dup = {}
    if "episode_hash" in df_active.columns:
        dup["duplicate_episode_hash_count"] = int(df_active["episode_hash"].duplicated().sum())

    dedupe_view = df_active.copy()
    for c in UNHASHABLE_COLS:
        if c in dedupe_view.columns:
            dedupe_view[c] = hashable_view(dedupe_view[c])
    dup["exact_duplicate_row_count"] = int(dedupe_view.duplicated().sum())

    combo_specs = {
        "task+lab+embodiment": ["task", "lab", "embodiment"],
        "task+lab+scene+embodiment": ["task", "lab", "scene", "embodiment"],
        "task+scene": ["task", "scene"],
    }
    combo_stats = {}
    for name, cols in combo_specs.items():
        cols = [c for c in cols if c in df_active.columns]
        if not cols:
            continue
        grp = df_active.groupby(cols, dropna=False).size().sort_values(ascending=False)
        combo_stats[name] = {
            "n_distinct_combinations": int(len(grp)),
            "n_combinations_with_gt1_rows": int((grp > 1).sum()),
            "rows_in_combinations_with_gt1_rows": int(grp[grp > 1].sum()),
            "top_10_combinations": [
                {"combo": {c: ("<null/empty>" if pd.isna(v) or v == "" else str(v)) for c, v in zip(cols, (idx if isinstance(idx, tuple) else (idx,)))}, "count": int(cnt)}
                for idx, cnt in grp.head(10).items()
            ],
        }
    dup["metadata_redundancy_proxies"] = combo_stats
    stats["duplicates"] = dup

    # ---- suspicious values ----
    susp = {}
    if "task" in df.columns:
        susp["null_or_empty_task_rows"] = int(is_missing(df["task"]).sum())
    if "num_frames" in df.columns:
        nf = pd.to_numeric(df["num_frames"], errors="coerce")
        susp["zero_or_negative_num_frames_rows"] = int((nf <= 0).sum())
        susp["num_frames_lt_10_rows"] = int(((nf > 0) & (nf < 10)).sum())
        p99 = nf[nf > 0].quantile(0.99) if (nf > 0).any() else None
        susp["num_frames_p99_threshold"] = float(p99) if p99 is not None else None
        susp["num_frames_above_p99_rows"] = int((nf > p99).sum()) if p99 is not None else None
    if "embodiment" in df.columns:
        emb_vals = set(df["embodiment"].dropna().unique())
        susp["unexpected_embodiment_values"] = sorted(v for v in emb_vals if v not in VALID_EMBODIMENTS)
        susp["stale_vendor_style_embodiment_values"] = sorted(
            v for v in emb_vals if isinstance(v, str) and v.startswith(STALE_VENDOR_PREFIXES)
        )
    for col in ("task", "lab", "scene"):
        if col not in df.columns:
            continue
        s = df[col].dropna().astype(str)
        has_leading_trailing_ws = s.map(lambda x: x != x.strip())
        # inconsistent capitalization: same normalized (lower+strip) value appears with >1 distinct raw casing
        norm = s.str.strip().str.lower()
        raw_counts_per_norm = s.groupby(norm).nunique()
        inconsistent_norms = raw_counts_per_norm[raw_counts_per_norm > 1]
        susp[f"{col}_rows_with_leading_or_trailing_whitespace"] = int(has_leading_trailing_ws.sum())
        susp[f"{col}_normalized_values_with_multiple_castings"] = int(len(inconsistent_norms))
        susp[f"{col}_example_inconsistent_casing"] = {
            k: sorted(s[norm == k].unique().tolist())[:5] for k in list(inconsistent_norms.index[:5])
        }
    stats["suspicious_values"] = susp

    # ---- write outputs ----
    pd.DataFrame(col_audit).to_csv(OUT_DIR / "metadata_column_audit.csv", index=False)

    summary = {
        "total_episodes": n,
        "active_episodes": stats["active_deleted"]["active_rows"] if stats["active_deleted"] else None,
        "deleted_episodes": stats["active_deleted"]["deleted_rows"] if stats["active_deleted"] else None,
        "task_count_active": int(df_active["task"].nunique()) if "task" in df_active else None,
        "lab_count_active": int(df_active["lab"].nunique()) if "lab" in df_active else None,
        "embodiment_count_active": int(df_active["embodiment"].nunique()) if "embodiment" in df_active else None,
        "scene_count_active": int(df_active["scene"].nunique(dropna=True)) if "scene" in df_active else None,
        "key_fill_rates_active": {
            c: fill_rate(df_active[c]) for c in ["task", "lab", "embodiment", "scene", "objects", "task_description", "rig_name", "num_frames"] if c in df_active
        },
    }
    (OUT_DIR / "metadata_summary.json").write_text(json.dumps(summary, indent=2))
    (OUT_DIR / "metadata_raw_stats.json").write_text(json.dumps(stats, indent=2, default=str))

    print(json.dumps({"shape": stats["shape"], "active_deleted": stats["active_deleted"]}, indent=2))
    print("\nWrote outputs/metadata_column_audit.csv, outputs/metadata_summary.json, outputs/metadata_raw_stats.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

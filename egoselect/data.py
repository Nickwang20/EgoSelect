"""Phase 1: load real app.episodes metadata and apply the eligibility gate.

Source of truth for every filter/normalization choice here is metadata_audit.md.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd


def _ensure_egomimic_importable() -> None:
    """EgoSelect deliberately does not vendor the upstream EgoVerse package --
    it depends on `egomimic` being installed (preferred: `uv pip install -e .`
    inside a local EgoVerse clone, per EgoVerse's own README) in the active
    environment. As a fallback for users who haven't installed it as a package,
    EGOVERSE_REPO_PATH can point at an existing clone instead.
    """
    try:
        import egomimic  # noqa: F401
        return
    except ImportError:
        pass

    repo_path = os.environ.get("EGOVERSE_REPO_PATH")
    if repo_path:
        resolved = str(Path(repo_path).expanduser().resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)
        try:
            import egomimic  # noqa: F401
            return
        except ImportError:
            pass

    raise ImportError(
        "Could not import `egomimic`. EgoSelect is a metadata curation layer on top of "
        "EgoVerse (https://github.com/GaTech-RL2/EgoVerse) and needs its SQL/AWS access "
        "utilities. Either:\n"
        "  1. Install EgoVerse into this same environment -- clone it, then from inside "
        "that clone run `uv pip install -r requirements.txt && uv pip install -e .` "
        "(see EgoVerse's own README), or\n"
        "  2. Set EGOVERSE_REPO_PATH=/path/to/EgoVerse to point at an existing clone "
        "without installing it."
    )


_ensure_egomimic_importable()

from egomimic.utils.aws.aws_data_utils import load_env
from egomimic.utils.aws.aws_sql import create_default_engine, episode_table_to_df

# The 6 embodiment values documented as valid (metadata_audit.md, Data Quality
# Issues #2). Anything else (e.g. "yam_bimanual", "") is legacy/invalid and is
# NEVER silently remapped -- it's kept in the data but excluded from embodiment
# coverage metrics (see selection.py).
VALID_EMBODIMENTS = {
    "human_right_arm",
    "human_left_arm",
    "human_bimanual",
    "eva_right_arm",
    "eva_left_arm",
    "eva_bimanual",
}

# Scene values that are placeholders, not real scene labels (metadata_audit.md,
# Data Quality Issues #5): literal "unknown" (all from lab=scale) and literal
# "1" (data-entry defect). Scene is reporting-only, never a scoring feature.
SCENE_PLACEHOLDER_VALUES = {"unknown", "1", "", None}

# Fields explicitly banned as scoring features per this task's constraints.
BANNED_SCORING_FIELDS = {"operator", "objects", "eval_score", "eval_success", "is_eval"}


def load_raw_metadata() -> pd.DataFrame:
    """Load the full, unfiltered app.episodes table via the repo's official access path."""
    load_env()
    engine = create_default_engine()
    return episode_table_to_df(engine)


def apply_eligibility_gate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Strict eligibility gate (metadata_audit.md 'Recommended MVP Feature Set'):

        is_deleted == False
        num_frames > 0
        zarr_processed_path is non-empty
        zarr_processing_error is empty

    Returns (eligible_df, gate_summary) where gate_summary records how many
    rows each individual condition removed, for outputs/eligible_episodes_summary.json.
    """
    n_total = len(df)

    is_not_deleted = ~df["is_deleted"].astype(bool)
    has_positive_frames = pd.to_numeric(df["num_frames"], errors="coerce") > 0
    has_zarr_path = df["zarr_processed_path"].notna() & (
        df["zarr_processed_path"].astype(str).str.strip() != ""
    )
    no_processing_error = df["zarr_processing_error"].isna() | (
        df["zarr_processing_error"].astype(str).str.strip() == ""
    )

    mask = is_not_deleted & has_positive_frames & has_zarr_path & no_processing_error
    eligible = df.loc[mask].copy()

    summary = {
        "n_total_rows": n_total,
        "n_failed_is_deleted": int((~is_not_deleted).sum()),
        "n_failed_num_frames": int((~has_positive_frames).sum()),
        "n_failed_zarr_path": int((~has_zarr_path).sum()),
        "n_failed_processing_error": int((~no_processing_error).sum()),
        "n_eligible": int(mask.sum()),
        "pct_eligible": round(100 * mask.sum() / n_total, 2) if n_total else None,
    }
    return eligible, summary


def normalize_and_annotate(df: pd.DataFrame) -> pd.DataFrame:
    """Phase 1 steps 3-6: normalize task, preserve original, flag legacy embodiment,
    and attach a cleaned scene-for-reporting column (never used in scoring).
    """
    df = df.copy()

    # task_normalized is the ONLY form used for grouping/scoring; `task` (original)
    # is preserved unchanged alongside it.
    df["task_normalized"] = df["task"].astype(str).str.strip().str.lower()

    # yam_bimanual (and any other non-canonical value, e.g. stray "") is NOT
    # remapped. embodiment_valid gates whether a row counts toward embodiment /
    # lab-embodiment-pair coverage metrics and coverage_gain during selection.
    df["embodiment_valid"] = df["embodiment"].isin(VALID_EMBODIMENTS)

    # scene_for_reporting: populated real scene name, or None if placeholder/missing.
    # Never fed into relevance/redundancy/coverage scoring (task constraint).
    scene_stripped = df["scene"].astype(str).str.strip()
    is_placeholder = df["scene"].isna() | scene_stripped.isin(SCENE_PLACEHOLDER_VALUES)
    df["scene_for_reporting"] = scene_stripped.where(~is_placeholder, None)

    return df


def load_eligible_metadata() -> tuple[pd.DataFrame, dict]:
    """Full Phase 1 pipeline: load -> eligibility gate -> normalize/annotate.

    Row order from `SELECT * FROM app.episodes` is NOT guaranteed stable across
    calls (no ORDER BY in episode_table_to_df) -- Postgres can return rows in a
    different physical order run to run. Anything that samples by integer
    position (random_baseline's rng.choice over DataFrame positions) would
    silently lose reproducibility if row order shifted between invocations, even
    with fixed seeds. Sorting to a stable key (episode_hash) immediately after
    load fixes this: identical underlying data -> byte-identical DataFrame row
    order -> truly reproducible position-based sampling across separate runs.
    """
    raw = load_raw_metadata()
    eligible, gate_summary = apply_eligibility_gate(raw)
    eligible = normalize_and_annotate(eligible)
    eligible = eligible.sort_values("episode_hash", kind="mergesort").reset_index(drop=True)
    gate_summary["n_yam_bimanual_legacy_rows_in_eligible"] = int(
        (eligible["embodiment"] == "yam_bimanual").sum()
    )
    gate_summary["n_other_invalid_embodiment_rows_in_eligible"] = int(
        (~eligible["embodiment_valid"] & (eligible["embodiment"] != "yam_bimanual")).sum()
    )
    return eligible, gate_summary

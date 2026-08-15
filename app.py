"""EgoSelect -- Streamlit demo.

Thin UI over the frozen egoselect pipeline (data/scoring/selection/experiment).
No scoring or selection logic lives in this file -- everything here is
input widgets, caching, and display of results computed by egoselect.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st

from egoselect.data import BANNED_SCORING_FIELDS, load_eligible_metadata
from egoselect.experiment import run_comparison
from egoselect.explain import add_explanations
from egoselect.scoring import compute_redundancy_scores, compute_relevance_scores
from egoselect.selection import Weights

st.set_page_config(page_title="EgoSelect -- EgoVerse Curation Engine", layout="wide")

DEFAULT_TASK = "fold clothes"
DEFAULT_BUDGET = 500
N_RANDOM_SEEDS = 50
CHUNK_SIZE = 2000

PROFILES = {
    "A. Relevance-preserving  (relevance=0.50, coverage=0.25, redundancy=0.25)": Weights(relevance=0.50, coverage=0.25, redundancy=0.25),
    "B. Balanced  (relevance=0.40, coverage=0.20, redundancy=0.40)": Weights(relevance=0.40, coverage=0.20, redundancy=0.40),
}
DEFAULT_PROFILE_LABEL = "A. Relevance-preserving  (relevance=0.50, coverage=0.25, redundancy=0.25)"

# The exact, pre-validated finding for target_task="fold clothes", budget=500,
# Profile A (0.50/0.25/0.25) -- from outputs/baseline_comparison.md. Shown
# verbatim ONLY when live inputs+numbers match this case; otherwise a
# dynamically-generated equivalent (using live numbers) is shown instead, so
# the app never claims this exact sentence for a task it doesn't apply to.
VALIDATED_CALLOUT = {
    "task": "fold clothes",
    "budget": 500,
    "weights": (0.50, 0.25, 0.25),
    "text": (
        "EgoSelect retains 97.7% of Top-K relevance while reducing metadata redundancy "
        "by 8.1%, reducing top-bucket concentration by 23.9%, and increasing "
        "lab×embodiment coverage from 2 to 6 pairs."
    ),
    "relevance_retention": 0.977,
    "redundancy_reduction": 0.081,
    "top_bucket_reduction": 0.239,
    "topk_pairs": 2,
    "egoselect_pairs": 6,
}


@st.cache_resource(show_spinner="Loading real EgoVerse metadata from SQL and applying the eligibility gate (one-time)...")
def _load_eligible_cached():
    eligible, gate_summary = load_eligible_metadata()
    eligible["redundancy_score"], eligible["bucket_size"] = compute_redundancy_scores(eligible)
    return eligible, gate_summary


@st.cache_data(show_spinner="Scoring task relevance (TF-IDF, deterministic)...")
def _relevance_scores_cached(target_task: str) -> "pd.Series":
    eligible, _ = _load_eligible_cached()
    scores = compute_relevance_scores(eligible, target_task)
    return pd.Series(scores, index=eligible.index)


@st.cache_data(show_spinner="Running EGOSELECT, RELEVANCE_TOP_K, and 50-seed random baselines...")
def _run_comparison_cached(target_task: str, budget: int, weights_tuple: tuple[float, float, float]):
    eligible, _ = _load_eligible_cached()
    eligible = eligible.copy()
    eligible["relevance_score"] = _relevance_scores_cached(target_task).values
    weights = Weights(*weights_tuple)
    result = run_comparison(eligible, budget, weights, n_random_seeds=N_RANDOM_SEEDS, chunk_size=CHUNK_SIZE)
    result["egoselect_selected"] = add_explanations(result["egoselect_selected"])
    return result


def pct(x: float) -> str:
    return f"{x:.1%}"


st.title("EgoSelect")
st.caption("A deterministic data curation engine for EgoVerse.")
st.caption(
    "Metadata-only curation: given a target task and an episode budget, EgoSelect (greedy "
    "relevance + coverage - redundancy) beats relevance-only Top-K on diversity while giving "
    "up almost none of its relevance."
)

with st.form("controls"):
    c1, c2, c3 = st.columns([2, 1, 2])
    with c1:
        target_task = st.text_input("Target task", value=DEFAULT_TASK)
    with c2:
        budget = st.number_input("Episodes to select", min_value=10, max_value=20000, value=DEFAULT_BUDGET, step=10)
    with c3:
        profile_label = st.selectbox("Weight profile", options=list(PROFILES.keys()), index=list(PROFILES.keys()).index(DEFAULT_PROFILE_LABEL))
    submitted = st.form_submit_button("Run curation", type="primary")

if "has_run" not in st.session_state:
    st.session_state.has_run = False
if submitted:
    st.session_state.has_run = True

if not st.session_state.has_run:
    st.info("Set your inputs above and click **Run curation** (defaults: `fold clothes`, 500 episodes, Profile A).")
    st.stop()

weights = PROFILES[profile_label]
budget = int(budget)

result = _run_comparison_cached(target_task.strip(), budget, (weights.relevance, weights.coverage, weights.redundancy))

eg = result["egoselect_metrics"]
tk = result["top_k_metrics"]
gr = result["global_random_agg"]
rr = result["relevant_random_agg"]

# ---------------- callout ----------------
is_default_inputs = (
    target_task.strip().lower() == VALIDATED_CALLOUT["task"]
    and budget == VALIDATED_CALLOUT["budget"]
    and (weights.relevance, weights.coverage, weights.redundancy) == VALIDATED_CALLOUT["weights"]
)
live_matches_validated = (
    is_default_inputs
    and abs(result["relevance_retention_vs_topk"] - VALIDATED_CALLOUT["relevance_retention"]) < 0.01
    and abs(result["redundancy_reduction_vs_topk"] - VALIDATED_CALLOUT["redundancy_reduction"]) < 0.01
    and abs(result["top_bucket_reduction_vs_topk"] - VALIDATED_CALLOUT["top_bucket_reduction"]) < 0.01
)
if live_matches_validated:
    st.success(f"**Main finding:** {VALIDATED_CALLOUT['text']}")
else:
    st.success(
        f"**Result for this input:** EgoSelect retains {pct(result['relevance_retention_vs_topk'])} of "
        f"Top-K relevance while reducing metadata redundancy by {pct(result['redundancy_reduction_vs_topk'])}, "
        f"reducing top-bucket concentration by {pct(result['top_bucket_reduction_vs_topk'])}, and changing "
        f"lab×embodiment coverage from {tk['lab_embodiment_pair_coverage_count']} to "
        f"{eg['lab_embodiment_pair_coverage_count']} pairs."
    )

# ---------------- result summary ----------------
st.subheader("Result summary")
s1, s2, s3, s4, s5, s6 = st.columns(6)
s1.metric("Selected episodes", eg["n_episodes"])
s2.metric("Avg relevance", f"{eg['avg_relevance_score']:.3f}")
s3.metric("Relevance retention vs Top-K", pct(result["relevance_retention_vs_topk"]))
s4.metric("Redundancy reduction vs Top-K", pct(result["redundancy_reduction_vs_topk"]))
s5.metric("Top-bucket reduction vs Top-K", pct(result["top_bucket_reduction_vs_topk"]))
s6.metric("Lab×Embodiment pairs vs Top-K", f"{eg['lab_embodiment_pair_coverage_count']} vs {tk['lab_embodiment_pair_coverage_count']}")

# ---------------- comparison table ----------------
st.subheader("Strategy comparison")
st.caption("RELEVANCE_TOP_K is the primary baseline -- EgoSelect's whole value proposition is measured against it, not global random.")

rows = [
    ("Avg relevance", "higher better", gr["avg_relevance_score"], rr["avg_relevance_score"], tk["avg_relevance_score"], eg["avg_relevance_score"]),
    ("Avg redundancy", "lower better", gr["avg_redundancy_score"], rr["avg_redundancy_score"], tk["avg_redundancy_score"], eg["avg_redundancy_score"]),
    ("Top-bucket share", "lower better", gr["metadata_bucket_max_share"], rr["metadata_bucket_max_share"], tk["metadata_bucket_max_share"], eg["metadata_bucket_max_share"]),
    ("Lab coverage (count)", "higher better", gr["lab_coverage_count"], rr["lab_coverage_count"], tk["lab_coverage_count"], eg["lab_coverage_count"]),
    ("Embodiment coverage (count)", "higher better", gr["embodiment_coverage_count"], rr["embodiment_coverage_count"], tk["embodiment_coverage_count"], eg["embodiment_coverage_count"]),
    ("Lab×Embodiment pair coverage", "higher better", gr["lab_embodiment_pair_coverage_count"], rr["lab_embodiment_pair_coverage_count"], tk["lab_embodiment_pair_coverage_count"], eg["lab_embodiment_pair_coverage_count"]),
]


def fmt(strategy_dict, key, is_random):
    v = strategy_dict[key]["mean"] if is_random else strategy_dict[key]
    if isinstance(v, float):
        s = f"{v:.3f}"
        if is_random:
            s += f" ± {strategy_dict[key]['std']:.3f}"
        return s
    return str(v)


table_rows = []
for label, direction, *_ in rows:
    key = {
        "Avg relevance": "avg_relevance_score",
        "Avg redundancy": "avg_redundancy_score",
        "Top-bucket share": "metadata_bucket_max_share",
        "Lab coverage (count)": "lab_coverage_count",
        "Embodiment coverage (count)": "embodiment_coverage_count",
        "Lab×Embodiment pair coverage": "lab_embodiment_pair_coverage_count",
    }[label]
    table_rows.append(
        {
            "Metric": label,
            "Direction": direction,
            "GLOBAL_RANDOM": fmt(gr, key, True),
            "RELEVANT_RANDOM": fmt(rr, key, True),
            "RELEVANCE_TOP_K (baseline)": fmt(tk, key, False),
            "EGOSELECT": fmt(eg, key, False),
        }
    )
st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

# ---------------- selected episodes ----------------
st.subheader(f"Selected episodes ({len(result['egoselect_selected'])})")
display_cols = {
    "episode_hash": "episode_hash",
    "task": "task",
    "lab": "lab",
    "embodiment": "embodiment",
    "relevance_score": "relevance_score",
    "redundancy_score": "redundancy_score",
    "final_selection_score": "selection_score",
    "selection_reason": "selection_reason",
}
episodes_view = result["egoselect_selected"][list(display_cols.keys())].rename(columns=display_cols)
st.dataframe(episodes_view, width="stretch", hide_index=True, height=320)

# ---------------- method ----------------
st.subheader("Method")
st.markdown(
    """
```
Quality gate  (is_deleted=False, num_frames>0, zarr processed & error-free)
      ↓
Relevance  (TF-IDF cosine vs. target task)
  + Coverage  (bonus for new lab / embodiment / lab×embodiment pair)
  - Redundancy  (penalty for over-represented task×lab×embodiment buckets)
      ↓
Greedy selection  (chunked, deterministic, budget-bounded)
```
"""
)
st.caption(
    f"Never used as scoring features: {', '.join(sorted(BANNED_SCORING_FIELDS))} "
    "(per metadata_audit.md: unreliable, sparse, or constant in the real data)."
)

# ---------------- limitations ----------------
st.subheader("Limitations")
st.markdown(
    "- Redundancy is a **metadata-level** (task/lab/embodiment) proxy only -- **not** trajectory-level duplicate detection.\n"
    "- No trajectory/motion diversity signal is used (would require opening `.zarr` stores).\n"
    "- No claim is made about downstream **robot-policy performance** -- this tool curates metadata, it does not evaluate policies."
)

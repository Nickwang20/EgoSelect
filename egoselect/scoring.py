"""Phase 2 (relevance) and Phase 3 (redundancy) scoring.

Both scores are deterministic and computed once, vectorized, over the entire
eligible pool -- they do not depend on selection order (unlike coverage_gain,
which does and lives in selection.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


def _relevance_text(task_normalized: pd.Series, task_description: pd.Series) -> pd.Series:
    """snake_case -> space-separated tokens so 'fold_clothes' matches a 'fold clothes' query."""
    task_words = task_normalized.astype(str).str.replace("_", " ", regex=False)
    desc_words = task_description.fillna("").astype(str).str.lower()
    return (task_words + " " + desc_words).str.strip()


def compute_relevance_scores(df: pd.DataFrame, target_task: str) -> np.ndarray:
    """Deterministic TF-IDF cosine similarity between each episode's
    (task_normalized + task_description) text and the target task query.

    TF-IDF vectors are L2-normalized by default in scikit-learn, so the dot
    product (linear_kernel) IS the cosine similarity, already in [0, 1] for
    non-negative TF-IDF weights. No randomness anywhere in this path -> Phase
    2 step 9 (determinism) holds by construction.
    """
    corpus = _relevance_text(df["task_normalized"], df["task_description"])
    query_text = str(target_task).strip().lower().replace("_", " ")

    vectorizer = TfidfVectorizer(lowercase=True)
    # Fit on corpus + query together so query tokens absent from the corpus
    # don't silently vanish from the vocabulary.
    tfidf_matrix = vectorizer.fit_transform(pd.concat([corpus, pd.Series([query_text])], ignore_index=True))
    doc_vectors = tfidf_matrix[:-1]
    query_vector = tfidf_matrix[-1]

    scores = linear_kernel(doc_vectors, query_vector).ravel()
    # Numerical safety: clip tiny float noise outside [0, 1].
    return np.clip(scores, 0.0, 1.0)


def compute_redundancy_scores(df: pd.DataFrame) -> tuple[np.ndarray, pd.Series]:
    """Phase 3: bucket frequency over (task_normalized, lab, embodiment) as an
    over-representation proxy, converted to a normalized [0, 1] score via
    log1p(bucket_size) / log1p(max_bucket_size).

    This is a METADATA-LEVEL redundancy proxy only (repeated task/lab/embodiment
    combinations), NOT trajectory duplication -- no episode content is inspected.

    Returns (redundancy_score array, bucket_size Series) -- bucket_size is
    also useful for the 'concentration in top metadata buckets' validation metric.
    """
    bucket_key = df["task_normalized"].astype(str) + "\x1f" + df["lab"].astype(str) + "\x1f" + df["embodiment"].astype(str)
    bucket_size = bucket_key.map(bucket_key.value_counts())
    max_bucket_size = bucket_size.max()
    redundancy = np.log1p(bucket_size.values) / np.log1p(max_bucket_size)
    return redundancy, bucket_size

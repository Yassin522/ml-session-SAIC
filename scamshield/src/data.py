"""Load the dataset and make THE train/test split.

Every notebook and script calls `load_split()`, so every experiment is trained
and scored on exactly the same rows. Otherwise comparing experiments is unfair.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .features import TARGET, build_features

DATA = Path(__file__).resolve().parents[1] / "data" / "job_posts.csv"
LEAKY = ["flagged_by_moderator_later"]  # known only AFTER a post is reported: never a feature


def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATA)


def load_split(test_size: float = 0.2, seed: int = 42):
    """Return X_train, X_test, y_train, y_test (features already built, leaky column removed)."""
    df = load_raw().drop(columns=LEAKY, errors="ignore")
    X, y = build_features(df), df[TARGET].to_numpy()
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)

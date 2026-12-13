"""Model building blocks for ScamShield: pipelines, threshold tuning, explanations."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .features import CATEGORICAL, NUMERIC


def make_preprocessor(max_words: int = 20000) -> ColumnTransformer:
    """Text -> TF-IDF, categories -> one-hot, numbers -> scaled.

    Everything is learned inside .fit(), so when this sits in a Pipeline it only
    ever sees training data. That is how a Pipeline protects you from leakage.
    """
    return ColumnTransformer(
        [
            ("text", TfidfVectorizer(max_features=max_words, ngram_range=(1, 2),
                                     min_df=2, sublinear_tf=True, stop_words="english"), "text"),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), CATEGORICAL),
            ("num", StandardScaler(), NUMERIC),
        ]
    )


def make_model(name: str, pos_weight: float = 20.0, **params) -> Pipeline:
    """pos_weight ~= (#real / #fake): tells the model a missed scam matters more.

    Extra keyword arguments override the classifier's settings, e.g. make_model("logreg", C=1.0).
    """
    if name == "logreg":
        clf = LogisticRegression(C=4.0, class_weight="balanced", max_iter=3000)
    elif name == "random_forest":
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                     class_weight="balanced_subsample", n_jobs=-1, random_state=42)
    elif name == "xgboost":
        clf = XGBClassifier(n_estimators=200, learning_rate=0.15, max_depth=6,
                            subsample=0.9, colsample_bytree=0.5, scale_pos_weight=pos_weight,
                            eval_metric="aucpr", n_jobs=-1, random_state=42)
    else:
        raise ValueError(f"Unknown model: {name}")
    if params:
        clf.set_params(**params)
    return Pipeline([("prep", make_preprocessor()), ("clf", clf)])


def best_threshold(y_true, proba) -> tuple[float, float]:
    """Pick the probability cut-off with the best F1 (on validation data only!)."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(thresholds[i]), float(f1[i])


def top_words(logreg_pipeline: Pipeline, features: pd.DataFrame, k: int = 8) -> list[tuple[str, float]]:
    """Words in THIS post that push the logistic-regression score towards 'scam'.

    contribution = tf-idf value of the word in the post * the model's weight for it.
    """
    prep: ColumnTransformer = logreg_pipeline.named_steps["prep"]
    clf: LogisticRegression = logreg_pipeline.named_steps["clf"]
    tfidf: TfidfVectorizer = prep.named_transformers_["text"]
    vec = tfidf.transform(features["text"])
    n_words = len(tfidf.vocabulary_)
    weights = clf.coef_[0][:n_words]
    row = vec[0]
    contrib = {tfidf.get_feature_names_out()[j]: row[0, j] * weights[j] for j in row.indices}
    ranked = sorted(contrib.items(), key=lambda kv: kv[1], reverse=True)
    return [(w, float(c)) for w, c in ranked[:k] if c > 0]

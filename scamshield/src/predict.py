"""One place that turns a raw job post into a ScamShield verdict.

Both the Streamlit app and the FastAPI service call `analyze()`, so they can
never disagree about how inputs are prepared.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from .features import build_features, risk_level, rule_flags
from .model import top_words

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "scamshield.joblib"


@lru_cache(maxsize=1)
def load_bundle(path: str = str(MODEL_PATH)) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"No trained model at {path}. Train one first: python -m src.train")
    return joblib.load(path)


def analyze(post: dict, threshold: float | None = None) -> dict:
    bundle = load_bundle()
    thr = bundle["threshold"] if threshold is None else threshold
    feats = build_features(pd.DataFrame([post]))
    prob = float(bundle["model"].predict_proba(feats)[0, 1])
    return {
        "probability": prob,
        "risk": risk_level(prob, thr),
        "threshold": thr,
        "flags": rule_flags(feats.iloc[0]),
        "suspicious_words": [w for w, _ in top_words(bundle["explainer"], feats)],
        "model": bundle["model_name"],
    }


def analyze_many(df: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    bundle = load_bundle()
    thr = bundle["threshold"] if threshold is None else threshold
    probs = bundle["model"].predict_proba(build_features(df))[:, 1]
    out = df.copy()
    out.insert(0, "scam_probability", probs.round(3))
    out.insert(1, "risk", [risk_level(p, thr) for p in probs])
    return out.sort_values("scam_probability", ascending=False)

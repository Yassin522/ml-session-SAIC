"""Shared feature engineering for ScamShield.

The SAME functions are used in training, in the Streamlit app and in the API.
That is the whole point: if the app prepared inputs differently from training,
the model would silently give wrong answers (training/serving skew).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

TEXT_FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]
CATEGORICAL = ["employment_type", "required_experience", "required_education", "function"]
BINARY = ["telecommuting", "has_company_logo", "has_questions"]
ENGINEERED = [
    "salary_given",
    "profile_missing",
    "requirements_missing",
    "text_length_log",
    "exclamations",
    "has_contact_app",
    "mentions_money",
]
NUMERIC = BINARY + ENGINEERED
TARGET = "fraudulent"

# Words that often show up in scam posts. Used for the "red flags" the app shows.
CONTACT_APPS = re.compile(r"\b(?:whats\s?app|telegram|skype|signal|wechat|viber)\b", re.I)
MONEY_WORDS = re.compile(
    r"(?:\$\s?\d|\bearn\b|\bfee\b|\bfees\b|\bpayment\b|\binvest|\bcash\b|\bweekly pay|\bper week\b|\bbonus)",
    re.I,
)

RULES = [
    # (check, message) pairs. Each check receives the one-row engineered frame.
    (lambda r: r["has_company_logo"] == 0, "No company logo: real companies almost always have one."),
    (lambda r: r["profile_missing"] == 1, "Empty company profile: who is actually hiring?"),
    (lambda r: r["requirements_missing"] == 1, "No requirements listed: 'anyone can do it' is a classic lure."),
    (lambda r: r["has_contact_app"] == 1, "Asks you to move to WhatsApp / Telegram / Skype."),
    (lambda r: r["mentions_money"] == 1, "Talks about money, fees, or fast earnings."),
    (lambda r: r["exclamations"] >= 3, "Lots of exclamation marks: urgency is a pressure tactic."),
]


def split_glued(text: pd.Series) -> pd.Series:
    """The raw ads lost their line breaks, gluing words: 'teamOur' -> 'team Our'."""
    return text.str.replace(r"([a-z])([A-Z])", r"\1 \2", regex=True)


def _blank(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip().eq("")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw job-post columns into model-ready columns.

    Works for a full dataset or a single post typed in the app.
    Missing columns are created empty, so a user only needs to paste text.
    """
    out = df.copy()
    for col in TEXT_FIELDS + CATEGORICAL + ["salary_range"]:
        if col not in out:
            out[col] = ""
    for col in BINARY:
        if col not in out:
            out[col] = 0

    text_cols = out[TEXT_FIELDS].fillna("").astype(str)
    out["text"] = split_glued(text_cols.agg(" ".join, axis=1)).str.replace(r"\s+", " ", regex=True).str.strip()

    out["salary_given"] = (~_blank(out["salary_range"])).astype(int)
    out["profile_missing"] = _blank(out["company_profile"]).astype(int)
    out["requirements_missing"] = _blank(out["requirements"]).astype(int)
    out["text_length_log"] = np.log1p(out["text"].str.len())
    out["exclamations"] = out["text"].str.count("!").clip(upper=20)
    out["has_contact_app"] = out["text"].str.contains(CONTACT_APPS).astype(int)
    out["mentions_money"] = out["text"].str.contains(MONEY_WORDS).astype(int)

    for col in CATEGORICAL:
        out[col] = out[col].fillna("Unknown").replace("", "Unknown").astype(str)
    for col in BINARY:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(int)

    return out[["text"] + CATEGORICAL + NUMERIC]


def rule_flags(features_row: pd.Series) -> list[str]:
    """Human-readable warning signs for one post (already passed through build_features)."""
    return [msg for check, msg in RULES if check(features_row)]


def risk_level(prob: float, threshold: float) -> str:
    """Map a probability to a badge. 'High' starts at the tuned threshold."""
    if prob >= threshold:
        return "High"
    if prob >= threshold / 2:
        return "Medium"
    return "Low"

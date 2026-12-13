"""Prepare the ScamShield dataset.

Input : data/fake_job_postings.csv   (the public EMSCAD / Kaggle file, see data/README.md)
Output: data/job_posts.csv           (the file students use in class)

What this script does:
1. Keeps the columns we use and drops the internal id.
2. Removes exact duplicate posts (duplicates leak between train and test).
3. Adds ONE deliberately "cheating" column for the Data Leakage game:
   `flagged_by_moderator_later`. In real life this flag only exists AFTER a post
   was reported, so it can never be used at prediction time.

Run:  python scripts/prepare_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "fake_job_postings.csv"
OUT = ROOT / "data" / "job_posts.csv"

KEEP = [
    "title", "location", "department", "salary_range", "company_profile",
    "description", "requirements", "benefits", "telecommuting",
    "has_company_logo", "has_questions", "employment_type",
    "required_experience", "required_education", "industry", "function",
    "fraudulent",
]


def main() -> None:
    if not RAW.exists():
        raise SystemExit(f"Missing {RAW}. Download it first (see data/README.md).")

    df = pd.read_csv(RAW)
    df = df[KEEP]
    before = len(df)
    df = df.drop_duplicates(subset=["title", "company_profile", "description", "requirements"])
    print(f"Rows: {before} -> {len(df)} after removing duplicates")

    # The leakage trap: moderators flag ~97% of the scams AFTER they are reported,
    # plus a few false alarms on real posts.
    rng = np.random.default_rng(42)
    fraud = df["fraudulent"].to_numpy() == 1
    flag = np.where(fraud, rng.random(len(df)) < 0.97, rng.random(len(df)) < 0.01)
    df["flagged_by_moderator_later"] = flag.astype(int)

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv(OUT, index=False)
    rate = df["fraudulent"].mean()
    print(f"Saved {OUT.name}: {len(df)} posts, {rate:.1%} fraudulent")


if __name__ == "__main__":
    main()

"""ScamShield prediction API.

Run from the project root:  uvicorn api.main:app --reload
Docs (try it in the browser): http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.predict import analyze, load_bundle  # noqa: E402

app = FastAPI(title="ScamShield API", version="1.0",
              description="Scores how likely a job post is to be fraudulent.")


class JobPost(BaseModel):
    title: str = Field("", examples=["Remote Data Entry Assistant - Start Today!!!"])
    description: str = Field("", examples=["Earn $450 per week from home! Contact us on Telegram."])
    company_profile: str = ""
    requirements: str = ""
    benefits: str = ""
    salary_range: str = ""
    has_company_logo: bool = False
    telecommuting: bool = False
    has_questions: bool = False


class Verdict(BaseModel):
    probability: float
    risk: str
    threshold: float
    flags: list[str]
    suspicious_words: list[str]
    model: str


@app.get("/health")
def health() -> dict:
    try:
        b = load_bundle()
    except FileNotFoundError:
        return {"status": "no_model"}
    return {"status": "ok", "model": b["model_name"]}


@app.post("/predict", response_model=Verdict)
def predict(post: JobPost, threshold: float | None = None) -> Verdict:
    """Optional ?threshold= overrides the tuned cut-off (used by the app's sensitivity setting)."""
    if not (post.title.strip() or post.description.strip()):
        raise HTTPException(422, "Send at least a title or a description.")
    data = post.model_dump()
    for k in ("has_company_logo", "telecommuting", "has_questions"):
        data[k] = int(data[k])
    return Verdict(**analyze(data, threshold))

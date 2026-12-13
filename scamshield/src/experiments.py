"""Experiments: run a model recipe with cross-validation, save its results, pick the best.

An experiment = a recipe (model name + settings) + its cross-validation results.
Each one is saved to experiments/<name>.json. Nothing here looks at the test set
except `select_best()`, which does it exactly once, for the winner only.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .model import best_threshold, make_model

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
MODELS = ROOT / "models"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def pos_weight(y) -> float:
    return float((y == 0).sum() / max((y == 1).sum(), 1))


def scores(y, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "pr_auc": float(average_precision_score(y, proba)),
        "threshold": float(threshold),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }


def run_experiment(name: str, model: str, X_train, y_train, description: str = "", **params) -> dict:
    """Cross-validate one recipe on the training set, tune its threshold, save the results."""
    t0 = time.time()
    if model == "baseline":  # always says "real": the score every real model must beat
        proba, threshold = np.zeros(len(y_train)), 0.5
    else:
        pipe = make_model(model, pos_weight(y_train), **params)
        proba = cross_val_predict(pipe, X_train, y_train, cv=CV, method="predict_proba")[:, 1]
        threshold, _ = best_threshold(y_train, proba)
    result = {
        "name": name, "model": model, "params": params, "description": description,
        "cv": scores(y_train, proba, threshold),
        "seconds": round(time.time() - t0, 1),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    EXPERIMENTS.mkdir(exist_ok=True)
    (EXPERIMENTS / f"{name}.json").write_text(json.dumps(result, indent=2))
    np.save(EXPERIMENTS / f"{name}.npy", proba)  # the CV predictions, for the comparison charts
    cv = result["cv"]
    print(f"[{name}] CV F1 {cv['f1']:.3f} | precision {cv['precision']:.3f} | recall {cv['recall']:.3f} "
          f"| PR-AUC {cv['pr_auc']:.3f} | threshold {threshold:.2f} | {result['seconds']}s")
    return result


def leaderboard() -> pd.DataFrame:
    """All saved experiments, best cross-validation F1 first."""
    rows = []
    for f in sorted(EXPERIMENTS.glob("*.json")):
        e = json.loads(f.read_text())
        rows.append({"experiment": e["name"], "model": e["model"], **{k: e["cv"][k] for k in
                     ["f1", "precision", "recall", "pr_auc", "threshold"]}, "seconds": e["seconds"],
                     "description": e["description"]})
    if not rows:
        raise FileNotFoundError("No experiments yet. Run notebooks 02 to 05 first.")
    return pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)


def load_predictions(names=None) -> dict:
    """Cross-validation predictions saved by each experiment: {name: probabilities}."""
    files = sorted(EXPERIMENTS.glob("*.npy"))
    return {f.stem: np.load(f) for f in files if names is None or f.stem in names}


def select_best(X_train, X_test, y_train, y_test) -> dict:
    """Pick the experiment with the best CV F1, test it ONCE, save the product model."""
    board = leaderboard()
    best = json.loads((EXPERIMENTS / f"{board.iloc[0]['experiment']}.json").read_text())
    if best["model"] == "baseline":
        raise ValueError("The baseline is still winning: run at least one real experiment.")
    w = pos_weight(y_train)

    model = make_model(best["model"], w, **best["params"]).fit(X_train, y_train)
    test = scores(y_test, model.predict_proba(X_test)[:, 1], best["cv"]["threshold"])

    # The logistic-regression recipe also explains WHICH words look suspicious in the app.
    explainer = model if best["model"] == "logreg" else make_model("logreg", w).fit(X_train, y_train)

    MODELS.mkdir(exist_ok=True)
    joblib.dump({"model": model, "explainer": explainer, "threshold": best["cv"]["threshold"],
                 "model_name": best["model"], "experiment": best["name"], "test_metrics": test},
                MODELS / "scamshield.joblib", compress=3)
    (MODELS / "metrics.json").write_text(json.dumps(
        {"experiment": best["name"], "model": best["model"], "params": best["params"],
         "cv": best["cv"], "test": test, "leaderboard": board.to_dict("records")}, indent=2))
    print(f"Winner: {best['name']} ({best['model']}). TEST F1 {test['f1']:.3f} | "
          f"precision {test['precision']:.3f} | recall {test['recall']:.3f}")
    print("Saved models/scamshield.joblib: the app now uses this experiment.")
    return {"experiment": best["name"], "test": test}

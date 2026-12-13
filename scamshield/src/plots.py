"""Charts for the ScamShield lab. Each function draws one figure that answers one question.

Colours: violet = real posts, magenta = scams (checked for colour-blind safety).
Every chart also labels its series in words, so colour is never the only cue.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve

from .features import split_glued

REAL, SCAM = "#7e22ce", "#e11d6a"
INK, MUTED, GRID = "#1e1b2e", "#564e6b", "#e5def3"

plt.rcParams.update({
    "figure.dpi": 110, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
})


def _bar_labels(ax, fmt="{:.0%}", horizontal=False):
    for c in ax.containers:
        ax.bar_label(c, labels=[fmt.format(v) for v in c.datavalues], padding=3, color=INK, fontsize=10)


# ------------------------------------------------------------------ Step 1: the data
def class_balance(df, target="fraudulent"):
    """How rare are scams? (the reason accuracy will lie to us)"""
    counts = df[target].value_counts().reindex([0, 1])
    fig, ax = plt.subplots(figsize=(7, 2.2))
    ax.barh(["Real", "Scam"], counts.values, color=[REAL, SCAM], height=0.6)
    for i, v in enumerate(counts.values):
        ax.text(v, i, f"  {v:,} ({v / counts.sum():.1%})", va="center", color=INK)
    ax.set_title("Only about 1 post in 20 is a scam")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, counts.max() * 1.3)
    plt.show()


def scam_rate_by(df, cols=("has_company_logo", "telecommuting", "has_questions"), target="fraudulent"):
    """Which simple yes/no signals change the scam rate?"""
    names = {"has_company_logo": "Has a company logo", "telecommuting": "Remote job",
             "has_questions": "Has screening questions"}
    fig, axes = plt.subplots(1, len(cols), figsize=(4.2 * len(cols), 3.2), sharey=True)
    overall = df[target].mean()
    for ax, col in zip(np.atleast_1d(axes), cols):
        rate = df.groupby(col)[target].mean().reindex([0, 1])
        ax.bar(["No", "Yes"], rate.values, color=[SCAM if r > overall else REAL for r in rate.values], width=0.6)
        ax.axhline(overall, color=MUTED, linestyle="--", linewidth=1)
        ax.text(1.45, overall, " average", va="bottom", ha="right", color=MUTED, fontsize=9)
        _bar_labels(ax, "{:.1%}")
        ax.set_title(names.get(col, col), fontsize=12)
        ax.grid(axis="x", visible=False)
    np.atleast_1d(axes)[0].set_ylabel("Share of posts that are scams")
    fig.suptitle("Scam rate by simple signals (magenta = above average)", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    plt.tight_layout()
    plt.show()


def missing_profile(df, target="fraudulent"):
    """Is an EMPTY field a warning sign by itself?"""
    fields = ["company_profile", "requirements", "benefits", "salary_range"]
    rows = []
    for f in fields:
        empty = df[f].isna() | df[f].astype(str).str.strip().eq("")
        rows.append((f.replace("_", " "), df.loc[empty, target].mean(), df.loc[~empty, target].mean()))
    t = pd.DataFrame(rows, columns=["field", "empty", "filled"]).set_index("field")
    ax = t.plot.barh(color=[SCAM, REAL], figsize=(8, 3.4), width=0.75)
    ax.set_xlabel("Share of posts that are scams")
    ax.set_ylabel("")
    ax.legend(["Field is empty", "Field is filled"], loc="lower right")
    ax.set_title("Empty company profiles are a strong scam signal")
    ax.grid(axis="y", visible=False)
    _bar_labels(ax, "{:.1%}")
    plt.show()


def text_length(df, target="fraudulent"):
    """Do scam posts write less?"""
    text = df[["company_profile", "description", "requirements"]].fillna("").agg(" ".join, axis=1)
    words = text.str.split().str.len()
    bins = np.linspace(0, 1200, 41)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.hist(words[df[target] == 0], bins=bins, density=True, alpha=0.55, color=REAL, label="Real posts")
    ax.hist(words[df[target] == 1], bins=bins, density=True, alpha=0.65, color=SCAM, label="Scams")
    for cls, color, name, h in [(0, REAL, "real", 0.80), (1, SCAM, "scam", 0.92)]:
        med = words[df[target] == cls].median()
        ax.axvline(med, color=color, linewidth=2)
        ax.text(med, ax.get_ylim()[1] * h, f" median {name}: {med:.0f} words", color=INK, fontsize=9)
    ax.set_xlabel("Words in profile + description + requirements")
    ax.set_yticks([])
    ax.legend(loc="upper right")
    ax.set_title("Scam posts are shorter: less real detail to give")
    plt.show()


def telling_words(df, target="fraudulent", n=12):
    """Which words appear far more often in scams than in real posts, and the other way round?"""
    text = split_glued(df["title"].fillna("") + " " + df["description"].fillna("")).str.lower()
    vec = CountVectorizer(stop_words="english", min_df=40, binary=True, token_pattern=r"(?u)\b[a-z]{3,}\b")
    m = vec.fit_transform(text)
    words = vec.get_feature_names_out()
    scam_share = np.asarray(m[df[target].values == 1].mean(axis=0)).ravel() + 1e-3
    real_share = np.asarray(m[df[target].values == 0].mean(axis=0)).ravel() + 1e-3
    ratio = pd.Series(np.log2(scam_share / real_share), index=words)
    top = pd.concat([ratio.nsmallest(n), ratio.nlargest(n).iloc[::-1]]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(top.index, top.values, color=[SCAM if v > 0 else REAL for v in top.values], height=0.7)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_xlabel("How much more often the word appears (log2: +1 = twice as often in scams)")
    ax.set_title("Words that give scams away (magenta) vs words of real jobs (violet)")
    ax.grid(axis="y", visible=False)
    plt.tight_layout()
    plt.show()


def leakage(score_with, score_without, column="flagged_by_moderator_later"):
    """Before / after removing the cheating column."""
    fig, ax = plt.subplots(figsize=(7, 2.4))
    ax.barh([f"Without {column}", f"With {column}"], [score_without, score_with], color=[REAL, SCAM], height=0.6)
    for i, v in enumerate([score_without, score_with]):
        ax.text(v, i, f"  F1 {v:.2f}", va="center", color=INK)
    ax.set_xlim(0, 1.15)
    ax.set_title("One leaky column fakes most of the score")
    ax.grid(axis="y", visible=False)
    plt.show()


# ------------------------------------------------------------------ Steps 2-5: experiments
def experiment_report(result, proba, y):
    """Three views of one experiment's cross-validation predictions."""
    thr = result["cv"]["threshold"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    # 1. Score distributions: how well are the two groups separated?
    ax = axes[0]
    bins = np.linspace(0, 1, 41)
    ax.hist(proba[y == 0], bins=bins, color=REAL, alpha=0.6, label="Real posts")
    ax.hist(proba[y == 1], bins=bins, color=SCAM, alpha=0.75, label="Scams")
    ax.axvline(thr, color=INK, linestyle="--")
    ax.text(thr, ax.get_ylim()[1] * 0.9, f" threshold {thr:.2f}", color=INK, fontsize=9)
    ax.set_yscale("log")
    ax.set_xlabel("Predicted scam probability")
    ax.set_ylabel("Posts (log scale)")
    ax.set_title("1. Are scams pushed to the right?")
    ax.legend(loc="upper center")

    # 2. Precision and recall as the threshold moves
    ax = axes[1]
    p, r, t = precision_recall_curve(y, proba)
    f1 = 2 * p * r / np.clip(p + r, 1e-9, None)
    ax.plot(t, p[:-1], color=REAL, linewidth=2)
    ax.plot(t, r[:-1], color=SCAM, linewidth=2)
    ax.plot(t, f1[:-1], color=INK, linewidth=2, linestyle=":")
    ax.text(0.02, p[:-1][len(t) // 8], "precision", color=REAL, fontsize=10, fontweight="bold")
    ax.text(0.02, r[:-1][len(t) // 8] - 0.08, "recall", color=SCAM, fontsize=10, fontweight="bold")
    ax.axvline(thr, color=INK, linestyle="--")
    ax.text(thr, 0.03, f" F1 {result['cv']['f1']:.2f}", color=INK, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Threshold")
    ax.set_title("2. Moving the threshold trades one for the other")

    # 3. Confusion matrix at the chosen threshold
    ConfusionMatrixDisplay(np.array(result["cv"]["confusion_matrix"]),
                           display_labels=["real", "scam"]).plot(ax=axes[2], cmap="Purples", colorbar=False)
    axes[2].grid(False)
    axes[2].set_title("3. Mistakes at the chosen threshold")
    fig.suptitle(f"Experiment {result['name']}  ·  cross-validation on the training set", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    plt.tight_layout()
    plt.show()


def top_features(pipeline, n=15):
    """What did the fitted model rely on most? Coefficients for logreg, importances for trees."""
    prep, clf = pipeline.named_steps["prep"], pipeline.named_steps["clf"]
    names = np.array([n_.split("__", 1)[1] for n_ in prep.get_feature_names_out()])
    if hasattr(clf, "coef_"):
        w = pd.Series(clf.coef_[0], index=names)
        top = pd.concat([w.nsmallest(n // 2), w.nlargest(n)]).sort_values()
        colors = [SCAM if v > 0 else REAL for v in top.values]
        title, xlabel = "Words and signals the model learned", "Weight (magenta pushes towards scam, violet towards real)"
    else:
        top = pd.Series(clf.feature_importances_, index=names).nlargest(n).sort_values()
        colors = [REAL] * len(top)
        title, xlabel = "Features the trees used most", "Importance (direction not shown)"
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(top) + 1.2))
    ax.barh(top.index, top.values, color=colors, height=0.7)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------------ Step 6: selection
def compare_experiments(board):
    """F1 and training time side by side: is the best model worth its cost?"""
    b = board.sort_values("f1")
    best = b["f1"].idxmax()
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.45 * len(b) + 1.6), sharey=True)
    axes[0].barh(b["experiment"], b["f1"], color=[SCAM if i == best else REAL for i in b.index], height=0.65)
    for y_, v in enumerate(b["f1"]):
        axes[0].text(v, y_, f"  {v:.3f}", va="center", color=INK, fontsize=10)
    axes[0].set_xlim(0, 1.1)
    axes[0].set_title("Cross-validation F1 on scams (magenta = winner)")
    axes[1].barh(b["experiment"], b["seconds"], color=MUTED, height=0.65)
    for y_, v in enumerate(b["seconds"]):
        axes[1].text(v, y_, f"  {v:.0f}s", va="center", color=INK, fontsize=10)
    axes[1].set_xlim(0, b["seconds"].max() * 1.2 + 1)
    axes[1].set_title("Time to cross-validate (seconds)")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    plt.tight_layout()
    plt.show()


def pr_curves(probas: dict, y):
    """Precision-recall curves of every experiment on one chart: higher and further right is better."""
    palette = [SCAM, REAL, "#d97706", "#0d9488", "#2563eb", "#65a30d"]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for (name, proba), color in zip(probas.items(), palette):
        p, r, _ = precision_recall_curve(y, proba)
        ax.plot(r, p, color=color, linewidth=2, label=name)
    ax.axhline(y.mean(), color=MUTED, linestyle="--", linewidth=1)
    ax.text(0.99, y.mean() + 0.02, "guessing at random", color=MUTED, fontsize=9, ha="right")
    ax.set_xlabel("Recall: share of scams caught")
    ax.set_ylabel("Precision: share of alarms that are right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.1))
    ax.set_title("Every experiment, every threshold")
    plt.show()


def test_confusion(test):
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ConfusionMatrixDisplay(np.array(test["confusion_matrix"]), display_labels=["real", "scam"]).plot(
        ax=ax, cmap="Purples", colorbar=False)
    ax.grid(False)
    ax.set_title(f"Test set, seen once: F1 {test['f1']:.2f}")
    plt.show()

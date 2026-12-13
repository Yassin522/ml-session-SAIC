"""Run every experiment and select the best, in one command (same as notebooks 02 to 06).

Run from the project root:  python -m src.train
"""
from .data import load_split
from .experiments import leaderboard, run_experiment, select_best

EXPERIMENTS = [
    ("02_baseline", "baseline", "Always says 'real'. The score to beat.", {}),
    ("03_logreg", "logreg", "TF-IDF + logistic regression with balanced class weights.", {}),
    ("04_random_forest", "random_forest", "300 trees, balanced class weights.", {}),
    ("05_xgboost", "xgboost", "200 boosted trees, scale_pos_weight for the imbalance.", {}),
]


def main() -> None:
    X_train, X_test, y_train, y_test = load_split()
    for name, model, desc, params in EXPERIMENTS:
        run_experiment(name, model, X_train, y_train, desc, **params)
    print(leaderboard()[["experiment", "f1", "precision", "recall", "pr_auc", "seconds"]].round(3))
    select_best(X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    main()

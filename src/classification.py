from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier

from src.config import SEED


SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": "f1",
    "roc_auc": "roc_auc",
}
PRIMARY = "f1"


def models():
    forest = RandomForestClassifier(
        n_estimators=40, max_depth=16, n_jobs=6, random_state=SEED
    )
    return {
        "logistic": (
            LogisticRegression(solver="liblinear", max_iter=300, random_state=SEED),
            {"C": [0.1, 1.0, 10.0]},
        ),
        "decision_tree": (
            DecisionTreeClassifier(random_state=SEED),
            {"max_depth": [10, 20], "min_samples_leaf": [2, 10]},
        ),
        "random_forest": (
            forest,
            {"max_depth": [12, 24], "max_features": [0.25]},
        ),
    }


def metrics_from_counts(tn, fp, fn, tp):
    total = tn + fp + fn + tp

    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

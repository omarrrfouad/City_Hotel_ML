import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix, get_scorer

from src.config import ARTIFACTS, OUTPUTS
from src.tuning import TASKS


def evaluate(X_test, y_test, task):
    """Score frozen candidates on the held-out set without fitting any models."""
    candidates = joblib.load(ARTIFACTS / f"{task}_candidates.joblib")
    rows = []
    for cv_row in candidates["cv"]:
        row = dict(cv_row)
        pipeline = candidates["pipelines"][row["candidate"]]
        for metric, scoring in TASKS[task].SCORING.items():
            scorer = get_scorer(scoring) if isinstance(scoring, str) else scoring
            value = scorer(pipeline, X_test, y_test)
            row[f"test_{metric}"] = -value if str(scoring).startswith("neg_") else value
        if task == "classification":
            tn, fp, fn, tp = confusion_matrix(y_test, pipeline.predict(X_test), labels=[0, 1]).ravel()
            row.update({"tn": tn, "fp": fp, "fn": fn, "tp": tp})
        rows.append(row)

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUTS / f"{task}_test.csv", index=False)
    columns = ["candidate", "selected", *[f"test_{key}" for key in TASKS[task].SCORING]]
    if task == "classification":
        columns += ["tn", "fp", "fn", "tp"]
    print(results[columns].round(4).to_string(index=False))
    selected = results.loc[results["selected"], "candidate"].item()
    print(f"Selected during validation: {selected}.")
    return results

import joblib
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from sklearn.metrics import (
    confusion_matrix, get_scorer, mean_absolute_error, r2_score, root_mean_squared_error,
)

from src.config import ARTIFACTS, OUTPUTS
from src.data import adr_inliers
from src.tuning import TASKS


def plot_confusion_matrices(results):
    """Compare pairs on one count scale. Negative color values mark errors."""
    counts = results.set_index("candidate")[["tn", "fp", "fn", "tp"]]
    maximum = counts.to_numpy().max()
    palette = LinearSegmentedColormap.from_list(
        "outcomes", ["#842c12", "#ee8850", "#fffaf2", "#32968c", "#064b52"]
    )
    pairs = {
        "logistic": "Logistic regression",
        "decision_tree": "Decision tree",
        "random_forest": "Random forest",
        "reduction": "Logistic regression with dimensionality reduction",
    }
    for key, title in pairs.items():
        models = {"Baseline": f"{key}_baseline", "Tuned": f"{key}_tuned"}
        if key == "reduction":
            models = {"PCA": "logistic_pca", "LDA": "logistic_lda"}
        fig = Figure(figsize=(9, 4.4), layout="constrained")
        fig.suptitle(title, fontsize=16, weight="bold", color="#173249")
        for ax, (label, candidate) in zip(fig.subplots(1, 2), models.items()):
            tn, fp, fn, tp = counts.loc[candidate]
            ax.imshow([[tn, -fp], [-fn, tp]], cmap=palette, vmin=-maximum, vmax=maximum)
            for i, (code, value) in enumerate(counts.loc[candidate].items()):
                color = "white" if value > maximum * 0.55 else "#102638"
                ax.text(i % 2, i // 2, f"{code.upper()}\n{value:,}", ha="center",
                        va="center", fontsize=14, weight="bold", color=color)
            ax.set_title(label, pad=9)
            ax.set_xticks([0, 1], ["Kept", "Canceled"])
            ax.set_yticks([0, 1], ["Kept", "Canceled"])
            ax.set(xlabel="Predicted", ylabel="Actual")
            ax.tick_params(length=0, pad=6)
            ax.spines[:].set_visible(False)
        fig.savefig(OUTPUTS / f"confusion_{key}.png", dpi=160)


def adr_comparison(name, actual, predicted):
    """Use the same predictions for the complete and filtered test sets."""
    keep = adr_inliers(actual)
    row = {"candidate": name}
    if (~keep).sum() == 1:
        row["prediction_5400"] = predicted[~keep].item()
    for key, metric in [("mae", mean_absolute_error), ("rmse", root_mean_squared_error),
                        ("r2", r2_score)]:
        row[f"{key}_with"] = metric(actual, predicted)
        row[f"{key}_without"] = metric(actual[keep], predicted[keep])
    return row


def evaluate(X_test, y_test, task):
    """Score frozen candidates on the held-out set without fitting any models."""
    candidates = joblib.load(ARTIFACTS / f"{task}_candidates.joblib")
    rows = []
    comparisons = []
    for cv_row in candidates["cv"]:
        row = dict(cv_row)
        pipeline = candidates["pipelines"][row["candidate"]]
        if task == "regression":
            comparison = adr_comparison(row["candidate"], y_test, pipeline.predict(X_test))
            comparisons.append(comparison)
            for metric in TASKS[task].SCORING:
                row[f"test_{metric}"] = comparison[f"{metric}_with"]
        else:
            for metric, scoring in TASKS[task].SCORING.items():
                scorer = get_scorer(scoring) if isinstance(scoring, str) else scoring
                row[f"test_{metric}"] = scorer(pipeline, X_test, y_test)
            tn, fp, fn, tp = confusion_matrix(y_test, pipeline.predict(X_test), labels=[0, 1]).ravel()
            row.update({"tn": tn, "fp": fp, "fn": fn, "tp": tp})
        rows.append(row)

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUTS / f"{task}_test.csv", index=False)
    columns = ["candidate", "selected", *[f"test_{key}" for key in TASKS[task].SCORING]]
    if task == "classification":
        plot_confusion_matrices(results)
        plot_classification_comparison(results, candidates['pipelines'], X_test, y_test)
        columns += ["tn", "fp", "fn", "tp"]
    print(results[columns].round(4).to_string(index=False))
    if comparisons:
        table = pd.DataFrame(comparisons)
        table.to_csv(OUTPUTS / "adr_sensitivity_5400.csv", index=False)
        print("Sensitivity check excluding ADR 5,400 (same fitted models)")
        print(table[["candidate", "mae_without", "rmse_without", "r2_without"]]
              .round(4).to_string(index=False))
    selected = results.loc[results["selected"], "candidate"].item()
    print(f"Selected during validation: {selected}.")
    return results


def plot_classification_comparison(results, pipelines, X_test, y_test):
    from sklearn.metrics import roc_curve

    families = ["logistic", "decision_tree", "random_forest"]
    names = ["Logistic Regression", "Decision Tree", "Random Forest"]
    scores = results.set_index("candidate")

    fig = Figure(figsize=(8, 6), layout="constrained")
    ax = fig.subplots()

    for family, name in zip(families, names):
        candidate = family + "_tuned"
        pipeline = pipelines[candidate]
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        auc = scores.loc[candidate, "test_roc_auc"]
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})")

    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title="ROC Curve Comparison - Tuned Models")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.savefig(OUTPUTS / "classification_roc_curves.png", dpi=160)

    pipeline = pipelines["random_forest_tuned"]
    features = pipeline.named_steps["prepare"].get_feature_names_out()
    importance = pipeline.named_steps["model"].feature_importances_
    ranking = pd.Series(importance, index=features).nlargest(12)

    fig = Figure(figsize=(10, 6), layout="constrained")
    ax = fig.subplots()
    ranking.sort_values().plot.barh(ax=ax, color="#32968c")
    ax.set(title="Random Forest - Top 12 Features",
           xlabel="Feature Importance")
    fig.savefig(OUTPUTS / "classification_feature_importance.png", dpi=160)

    comparison = pd.DataFrame({
        "Baseline": [scores.loc[f + "_baseline", "cv_f1_mean"] for f in families],
        "Tuned": [scores.loc[f + "_tuned", "cv_f1_mean"] for f in families],
    }, index=names)

    fig = Figure(figsize=(9, 5), layout="constrained")
    ax = fig.subplots()
    comparison.plot.bar(ax=ax, color=["#ee8850", "#32968c"], rot=0)
    ax.set(title="Baseline vs Tuned Classification",
           ylabel="Mean Cross-validation F1 Score", ylim=(0, 1))
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.4f", padding=3)
    fig.savefig(OUTPUTS / "classification_performance.png", dpi=160)

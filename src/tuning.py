import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV

from src import classification, regression
from src.config import ARTIFACTS, OUTPUTS
from src.dim_reduction import pca_variance, reducers, reduction_details
from src.preprocessing import build_pipeline


TASKS = {"regression": regression, "classification": classification}


def _cv_metrics(result, scoring):
    metrics = {}
    for metric, scorer in scoring.items():
        direction = -1 if isinstance(scorer, str) and scorer.startswith("neg_") else 1
        metrics[f"cv_{metric}_mean"] = direction * result[f"mean_test_{metric}"]
        metrics[f"cv_{metric}_std"] = result[f"std_test_{metric}"]
    return {**metrics, "mean_fit_seconds": result["mean_fit_time"]}


def _experiment(name, model, X, y, cv, spec, *, grid=None, representation="original", reducer=None, refit=True):
    search = GridSearchCV(
        build_pipeline(model, reducer),
        {f"model__{key}": value for key, value in (grid or {}).items()},
        scoring=spec.SCORING,
        refit=spec.PRIMARY if refit else False,
        cv=cv,
        error_score="raise",
    )
    variant = "tuned" if grid else "baseline"
    candidate = f"{name}_{variant if representation == 'original' else representation}"
    print(f"Running {candidate}", flush=True)
    start = perf_counter()
    search.fit(X, y)
    elapsed = perf_counter() - start
    scores = pd.DataFrame(search.cv_results_).iloc[search.best_index_ if refit else 0]
    fitted_model = search.best_estimator_.named_steps["model"] if refit else model
    row = {
        "candidate": candidate,
        "model": name,
        "variant": variant,
        "representation": representation,
        "parameters": json.dumps(fitted_model.get_params(deep=False), sort_keys=True),
        **_cv_metrics(scores, spec.SCORING),
        "cv_seconds": elapsed - getattr(search, "refit_time_", 0),
    }
    if refit:
        row["refit_seconds"] = search.refit_time_
        row.update(reduction_details(search.best_estimator_))
    return row, search


def _search_rows(name, search, spec):
    rows = []
    for index, result in pd.DataFrame(search.cv_results_).iterrows():
        parameters = {key.removeprefix("model__"): value for key, value in result["params"].items()}
        rows.append({
            "model": name,
            "grid_parameters": json.dumps(parameters, sort_keys=True),
            "best_in_family": index == search.best_index_,
            "rank_in_family": int(result[f"rank_test_{spec.PRIMARY}"]),
            **_cv_metrics(result, spec.SCORING),
        })
    return rows


def _dump(data, destination):
    # Finish writing before replacing any trained artifact already on disk.
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        joblib.dump(data, path, compress=3)
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)


def _print_scores(table, spec):
    columns = ["candidate", *[f"cv_{key}_mean" for key in spec.SCORING]]
    print(table[columns].round(4).to_string(index=False))


def train(X, y, cv, task, *, milestone=False):
    """Run untuned CV, using only the linear model for Milestone 1."""
    spec = TASKS[task]
    models = list(spec.models().items())
    rows = [
        _experiment(name, model, X, y, cv, spec, refit=False)[0]
        for name, (model, _) in (models[:1] if milestone else models)
    ]
    table = pd.DataFrame(rows)
    filename = f"m1_{task}.csv" if milestone else f"{task}_baselines.csv"
    table.to_csv(OUTPUTS / filename, index=False)
    _print_scores(table, spec)
    return table


def tune(X, y, cv, task):
    """Compare baselines, tuned models, and linear models with PCA/LDA."""
    spec = TASKS[task]
    models = spec.models()
    rows, candidates, search_rows = [], {}, []
    for name, (model, grid) in models.items():
        for options in ({}, grid):
            row, search = _experiment(name, model, X, y, cv, spec, grid=options)
            rows.append(row)
            candidates[row["candidate"]] = search.best_estimator_
            if options:
                search_rows.extend(_search_rows(name, search, spec))

    name = next(iter(models))
    for representation, reducer in reducers(task).items():
        row, search = _experiment(
            name, models[name][0], X, y, cv, spec, representation=representation, reducer=reducer
        )
        rows.append(row)
        candidates[row["candidate"]] = search.best_estimator_
        if representation == "pca":
            variance = pca_variance(search.best_estimator_)
            pd.DataFrame(variance).to_csv(OUTPUTS / f"{task}_pca_variance.csv", index=False)

    score = f"cv_{spec.PRIMARY}_mean"
    table = pd.DataFrame(rows).sort_values(score, ascending=task == "regression", kind="stable")
    selected = table.iloc[0]["candidate"]
    table["selected"] = table["candidate"].eq(selected)
    _dump({"pipelines": candidates, "cv": table.to_dict("records")}, ARTIFACTS / f"{task}_candidates.joblib")
    _dump(candidates[selected], ARTIFACTS / f"{task}.joblib")
    pd.DataFrame(search_rows).to_csv(OUTPUTS / f"{task}_search.csv", index=False)
    table.to_csv(OUTPUTS / f"{task}_cv.csv", index=False)
    _print_scores(table, spec)
    print(f"Selected {selected} by mean validation {spec.PRIMARY.upper()}.")
    return table

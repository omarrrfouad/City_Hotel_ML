"""Run City Hotel experiments from the command line."""

import argparse
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import ARTIFACTS, OUTPUTS, TARGETS
from src.data import load_h2, split_bookings
from src.features import FEATURES
from src.inference import predict, read_booking


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("analyze", help="Verify H2 and save EDA and split summaries")
    commands.add_parser("milestone1", help="Run EDA and three initial baselines without test scores")
    commands.add_parser("cluster", help="Compare K-Means, Gaussian mixtures and Ward")
    show = commands.add_parser("show", help="List or view saved CSV results without training")
    show.add_argument("table", nargs="?", help="Table name, e.g. classification_cv")
    for command, help_text in [
        ("train", "Compare original, untuned models by CV"),
        ("tune", "Run baseline, grid and reduction comparisons and save winners"),
        ("evaluate", "Score frozen candidates on the final holdout"),
        ("predict", "Predict using saved models and a JSON booking"),
    ]:
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("--task", choices=[*TARGETS, "both"], default="both")
        if command == "predict":
            sub.add_argument("--input", type=Path, required=True)
    return parser.parse_args()


def show(table):
    tables = {path.stem: path for path in sorted(OUTPUTS.glob("*.csv"))}
    if table is None:
        print("Available tables", *tables, sep="\n")
        return
    if table not in tables:
        raise ValueError("Unknown table. Run python main.py show to list saved results.")
    data = pd.read_csv(tables[table])
    # Leave full parameter dictionaries and fold spreads in the CSV for the report.
    if "candidate" in data and "mae_without" not in data:
        scores = [key for key in data if key.endswith("_mean")]
        if table.endswith("_test"):
            scores = [key for key in data if key.startswith("test_")]
            scores.extend(key for key in ["tn", "fp", "fn", "tp"] if key in data)
        columns = ["candidate", "selected", *scores, "mean_fit_seconds"]
        data = data[[key for key in columns if key in data]]
    elif "grid_parameters" in data:
        primary = "cv_mae_mean" if table.startswith("regression") else "cv_f1_mean"
        data = data[["model", "grid_parameters", primary, "best_in_family"]]
    else:
        data = data.drop(columns="parameters", errors="ignore")
    print(data.round(4).to_string(index=False))


def run(args):
    OUTPUTS.mkdir(exist_ok=True)
    ARTIFACTS.mkdir(exist_ok=True)
    if args.command == "show":
        return show(args.table)
    task_name = getattr(args, "task", "both")
    tasks = list(TARGETS) if task_name == "both" else [task_name]
    if args.command == "predict":
        booking = read_booking(args.input)
        for task in tasks:
            predict(booking, task)
        return

    from src.clustering import run_clustering
    from src.eda import analyze
    from src.evaluation import evaluate
    from src.tuning import train, tune

    df = load_h2()
    if args.command == "cluster":
        return run_clustering(df)
    train_df, test_df, cv = split_bookings(df)
    milestone = args.command == "milestone1"
    if milestone or args.command == "analyze":
        analyze(df, train_df, cv)
        if not milestone:
            return
    for task in tasks:
        target = TARGETS[task]
        if args.command == "evaluate":
            evaluate(test_df[FEATURES], test_df[target], task)
        elif args.command == "tune":
            tune(train_df[FEATURES], train_df[target], cv, task)
        else:
            train(train_df[FEATURES], train_df[target], cv, task, milestone=milestone)
    if milestone:
        run_clustering(df, milestone=True)


if __name__ == "__main__":
    args = arguments()
    try:
        with threadpool_limits(limits=2):
            run(args)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error

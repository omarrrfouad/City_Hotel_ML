"""Score one booking without reading H2 or fitting anything."""

import calendar
from datetime import date
import json
from pathlib import Path

import joblib
import pandas as pd

from .config import ARTIFACTS
from .features import CATEGORICAL, FEATURES, NUMERIC


def read_booking(path):
    values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return prepare_booking(values)


def prepare_booking(values):
    """Validate the same fields for the desktop form and the JSON command."""
    if not isinstance(values, dict) or set(values) != set(FEATURES):
        raise ValueError("Provide exactly the fields in examples/booking.json. Omit outcomes.")
    values = values.copy()
    for key in NUMERIC:
        if key == "Children" and values[key] is None:
            values[key] = float("nan")
        elif type(values[key]) is not int or values[key] < 0:
            raise ValueError(f"{key} must be a non-negative integer.")
    for key in CATEGORICAL:
        if key == "Country" and values[key] is None:
            values[key] = float("nan")
        elif not isinstance(values[key], str) or not values[key].strip():
            raise ValueError(f"Provide a non-empty string for {key}.")
        else:
            values[key] = values[key].strip()

    months = list(calendar.month_name)
    if values["ArrivalDateMonth"] not in months:
        raise ValueError("Use a full English month name, such as May.")
    date(values["ArrivalDateYear"], months.index(values["ArrivalDateMonth"]),
         values["ArrivalDateDayOfMonth"])
    return pd.DataFrame([values], columns=FEATURES)


def load_model(task):
    path = ARTIFACTS / f"{task}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Run python main.py tune --task {task} first.")
    return joblib.load(path)


def predict(booking, task):
    pipeline = load_model(task)
    name = type(pipeline.named_steps["model"]).__name__
    prediction = pipeline.predict(booking)[0]
    if task == "regression":
        print(f"{name} | ADR = {prediction:.2f}")
    else:
        probability = pipeline.predict_proba(booking)[0, 1]
        print(f"{name} | IsCanceled = {prediction} | P(canceled) = {probability:.1%}")
    return prediction

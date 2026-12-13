"""Every fold learns its own medians, scales, and category vocabulary."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CATEGORICAL, NUMERIC


def build_pipeline(model, reducer=None):
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="Missing"),
        OneHotEncoder(handle_unknown="ignore", min_frequency=0.005, sparse_output=False),
    )
    prepare = ColumnTransformer([
        ("numbers", numeric, NUMERIC),
        ("categories", categorical, CATEGORICAL),
    ])
    steps = [("prepare", prepare)]
    if reducer is not None:
        steps.append(("reduce", reducer))
    return Pipeline(steps + [("model", model)])

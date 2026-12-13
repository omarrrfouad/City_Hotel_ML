"""Separate full-file quality checks from training-only distribution analysis."""

import pandas as pd
from matplotlib.figure import Figure

from .config import OUTPUTS
from .features import FEATURES


def quality_checks(df):
    schema = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "unique": df.nunique(),
        "undefined": df.eq("Undefined").sum(),
    })
    schema.to_csv(OUTPUTS / "schema.csv", index_label="field")
    checks = {
        "rows": len(df),
        "columns": len(df.columns),
        "duplicates_after_first": df.duplicated().sum(),
        "unique_input_profiles": len(df[FEATURES].drop_duplicates()),
        "zero_nights": (df.StaysInWeekNights + df.StaysInWeekendNights == 0).sum(),
        "zero_guests": (df.Adults + df.Children + df.Babies == 0).sum(),
        "zero_ADR": df.ADR.eq(0).sum(),
    }
    print(pd.Series(checks).to_string())
    print(schema.to_string())
    pd.DataFrame([checks]).to_csv(OUTPUTS / "quality.csv", index=False)


def numeric_summary(train):
    values = train.select_dtypes("number")
    summary = values.describe().T
    summary["skew"] = values.skew()
    # Flag unusual values for discussion. Never drop or clip observations here.
    q1, q3 = summary["25%"], summary["75%"]
    margin = 1.5 * (q3 - q1)
    summary["outside_iqr_fences"] = ((values < q1 - margin) | (values > q3 + margin)).sum()
    summary.to_csv(OUTPUTS / "train_numeric.csv", index_label="field")


def plot_distributions(train):
    fig = Figure(figsize=(10, 6.5), layout="constrained")
    axes = fig.subplots(2, 2).flatten()
    for axis, field, title in zip(axes, ["ADR", "LeadTime"], ["Daily rate", "Days before arrival"]):
        axis.hist(train[field], bins=45, color="#157f79")
        axis.set_xlabel(title)
        axis.set_ylabel("Bookings")
    counts = train.IsCanceled.value_counts().sort_index()
    axes[2].bar(["Kept", "Canceled"], counts, color=["#294966", "#c56139"], width=0.55)
    axes[2].set_ylabel("Bookings")
    segments = train.MarketSegment.value_counts().sort_values()
    axes[3].barh(segments.index, segments, color="#294966")
    axes[3].set_xlabel("Bookings by market segment")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"City Hotel  |  {len(train):,} training bookings", fontsize=15)
    fig.savefig(OUTPUTS / "distributions.png", dpi=145)


def analyze(df, train, cv):
    quality_checks(df)
    numeric_summary(train)
    plot_distributions(train)
    rows = []
    for fold, (fit, valid) in enumerate(cv, start=1):
        rows.append({
            "fold": fold, "train_rows": len(train), "test_rows": len(df) - len(train),
            "fit_rows": len(fit), "validation_rows": len(valid),
            "validation_canceled_fraction": train.IsCanceled.iloc[valid].mean(),
        })
    folds = pd.DataFrame(rows)
    folds.to_csv(OUTPUTS / "folds.csv", index=False)
    print(folds.round(4).to_string(index=False))

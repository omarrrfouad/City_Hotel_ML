"""Find City Hotel booking segments and compare their internal quality scores."""

import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.cluster.hierarchy import dendrogram
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from src.config import ARTIFACTS, OUTPUTS, SEED

SKEWED_FEATURES = ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights"]
PARTY_FEATURES = ["Adults", "Children"]
NUMERIC_FEATURES = SKEWED_FEATURES + PARTY_FEATURES
SEGMENT = "MarketSegment"
CLUSTER_FEATURES = NUMERIC_FEATURES + [SEGMENT]

BASELINE_COUNT = 3
CLUSTER_COUNTS = range(2, 7)
SAMPLE_SIZE = 2_000
WARD = "Agglomerative Ward"

ALGORITHMS = {
    "K-Means": (KMeans, "n_clusters", {"n_init": 10, "random_state": SEED}),
    "Gaussian mixture": (
        GaussianMixture,
        "n_components",
        {"covariance_type": "diag", "reg_covar": 1e-4, "max_iter": 200, "random_state": SEED},
    ),
    WARD: (
        AgglomerativeClustering,
        "n_clusters",
        {"linkage": "ward", "metric": "euclidean", "compute_distances": True},
    ),
}


def _preprocessor():
    return ColumnTransformer(
        [
            (
                "log_counts",
                make_pipeline(
                    SimpleImputer(strategy="median"),
                    FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                    StandardScaler(),
                ),
                SKEWED_FEATURES,
            ),
            (
                "party_size",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                PARTY_FEATURES,
            ),
            (
                "market_segment",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                [SEGMENT],
            ),
        ]
    )


def _fit_candidate(algorithm, count, matrix, sample_positions):
    model_type, count_parameter, fixed_parameters = ALGORITHMS[algorithm]
    parameters = {count_parameter: count, **fixed_parameters}
    model = model_type(**parameters)
    fit_matrix = matrix[sample_positions] if algorithm == WARD else matrix
    start = perf_counter()
    labels = model.fit_predict(fit_matrix)
    fit_seconds = perf_counter() - start

    scoring_matrix = matrix[sample_positions]
    scoring_labels = labels if algorithm == WARD else labels[sample_positions]
    distinct_labels = np.unique(scoring_labels).size
    scores = {
        "algorithm": algorithm,
        "clusters": count,
        "parameters": json.dumps(parameters),
        "fit_rows": len(fit_matrix),
        "score_rows": len(scoring_matrix),
        "fit_seconds": fit_seconds,
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
    }
    if 1 < distinct_labels < len(scoring_labels):
        scores["silhouette"] = silhouette_score(scoring_matrix, scoring_labels)
        scores["davies_bouldin"] = davies_bouldin_score(scoring_matrix, scoring_labels)
    return model, labels, scores


def _profile(algorithm, bookings, labels):
    records = []
    for label, group in bookings.assign(cluster=labels).groupby("cluster"):
        segment_counts = group[SEGMENT].value_counts(dropna=False)
        dominant = segment_counts.index[0]
        averages = group[NUMERIC_FEATURES].mean().add_prefix("mean_").to_dict()
        records.append(
            {
                "algorithm": algorithm,
                "cluster": label,
                "bookings": len(group),
                "share_pct": 100 * len(group) / len(bookings),
                **averages,
                "top_market_segment": "Missing" if pd.isna(dominant) else dominant,
                "top_market_segment_pct": 100 * segment_counts.iloc[0] / len(group),
            }
        )
    return records


def _plot_pca(projection, pca, labels_by_algorithm):
    figure = Figure(figsize=(13, 4.5), layout="constrained")
    axes = figure.subplots(1, len(labels_by_algorithm), sharex=True, sharey=True)
    explained = pca.explained_variance_ratio_
    for axis, (algorithm, labels) in zip(axes, labels_by_algorithm.items()):
        for label in np.unique(labels):
            points = projection[labels == label]
            axis.scatter(points[:, 0], points[:, 1], s=12, alpha=0.55, label=str(label))
        axis.set_title(algorithm)
        axis.set_xlabel(f"PC1 ({explained[0]:.1%})")
        axis.legend(title="Cluster", loc="best", fontsize="small")
    axes[0].set_ylabel(f"PC2 ({explained[1]:.1%})")
    figure.suptitle(f"Optimized clusters on the same {len(projection):,} bookings")
    figure.savefig(OUTPUTS / "cluster_pca.png", dpi=150)


def _plot_dendrogram(model):
    # SciPy's linkage format includes the size of each merged group.
    group_sizes = np.zeros(len(model.children_), dtype=int)
    sample_size = model.n_leaves_
    for index, children in enumerate(model.children_):
        group_sizes[index] = sum(
            1 if child < sample_size else group_sizes[child - sample_size]
            for child in children
        )
    linkage = np.column_stack((model.children_, model.distances_, group_sizes))
    figure = Figure(figsize=(11, 4.5), layout="constrained")
    axis = figure.subplots()
    dendrogram(linkage, truncate_mode="lastp", p=25, leaf_rotation=90, ax=axis)
    axis.set_title(f"Ward hierarchical clustering of {sample_size:,} sampled bookings")
    axis.set_xlabel("Booking or merged group (group size in parentheses)")
    axis.set_ylabel("Ward merge distance")
    figure.savefig(OUTPUTS / "cluster_dendrogram.png", dpi=150)

def _plot_additional_figures():
    """MS2: Silhouette vs K, Davies-Bouldin vs K, and cluster size chart."""
    import pandas as pd
    import matplotlib.pyplot as plt

    search = pd.read_csv(OUTPUTS / "clustering_search.csv")
    profiles = pd.read_csv(OUTPUTS / "cluster_profiles.csv")

    for metric, title, filename in [
        ("silhouette",
         "Silhouette Score vs Number of Clusters (higher is better)",
         "cluster_silhouette_vs_k.png"),
        ("davies_bouldin",
         "Davies-Bouldin Index vs Number of Clusters (lower is better)",
         "cluster_davies_bouldin_vs_k.png"),
    ]:
        figure, axis = plt.subplots(figsize=(7, 4.5))
        for name, group in search.groupby("algorithm"):
            group = group.sort_values("clusters")
            axis.plot(group["clusters"], group[metric], marker="o", label=name)
        axis.set_xlabel("Number of clusters (K)")
        axis.set_ylabel(metric.replace("_", " ").title())
        axis.set_title(title)
        axis.set_xticks(sorted(search["clusters"].unique()))
        axis.grid(alpha=0.3)
        axis.legend()
        figure.tight_layout()
        figure.savefig(OUTPUTS / filename, dpi=150)
        plt.close(figure)

    kmeans = profiles[profiles["algorithm"] == "K-Means"].sort_values("cluster")
    figure, axis = plt.subplots(figsize=(7, 4.5))
    bars = axis.bar(kmeans["cluster"].astype(str), kmeans["bookings"])
    axis.bar_label(bars, fmt="{:,.0f}")
    axis.set_xlabel("K-Means cluster")
    axis.set_ylabel("Bookings")
    axis.set_title("K-Means Cluster Size Distribution")
    figure.tight_layout()
    figure.savefig(OUTPUTS / "cluster_size_distribution.png", dpi=150)
    plt.close(figure)


def _compare(bookings, matrix, sample_positions, milestone):
    cluster_counts = (BASELINE_COUNT,) if milestone else CLUSTER_COUNTS
    comparisons = []
    search_results = []
    profiles = []
    chosen_models = {}
    sample_labels = {}
    algorithms = ["K-Means"] if milestone else ALGORITHMS
    for algorithm in algorithms:
        print(f"Fitting {algorithm} on H2 bookings", flush=True)
        fits = {
            count: _fit_candidate(algorithm, count, matrix, sample_positions)
            for count in cluster_counts
        }
        comparisons.append({"stage": "baseline", **fits[BASELINE_COUNT][2]})
        if milestone:
            continue

        valid_fits = [fit for fit in fits.values() if np.isfinite(fit[2]["silhouette"])]
        if not valid_fits:
            raise ValueError(f"{algorithm} produced no partition with a valid silhouette score.")
        model, labels, scores = max(
            valid_fits, key=lambda fit: (fit[2]["silhouette"], -fit[2]["davies_bouldin"])
        )
        comparisons.append({"stage": "optimized", **scores})
        for count, (_, _, result) in fits.items():
            search_results.append({**result, "selected": count == scores["clusters"]})
        fit_bookings = bookings.iloc[sample_positions] if algorithm == WARD else bookings
        profiles.extend(_profile(algorithm, fit_bookings, labels))
        chosen_models[algorithm] = model
        sample_labels[algorithm] = labels if algorithm == WARD else labels[sample_positions]

    if not milestone:
        pd.DataFrame(search_results).to_csv(OUTPUTS / "clustering_search.csv", index=False)
        profiles_table = pd.DataFrame(profiles)
        profiles_table.to_csv(OUTPUTS / "cluster_profiles.csv", index=False)
        print("\nOptimized cluster profiles in original booking units")
        print(profiles_table.round(2).to_string(index=False))
    return pd.DataFrame(comparisons), chosen_models, sample_labels


@threadpool_limits.wrap(limits=2)
def run_clustering(df, *, milestone=False):
    """Fit and compare models using a shared sample for internal scoring."""
    bookings = df[CLUSTER_FEATURES]
    preprocessor = _preprocessor()
    matrix = preprocessor.fit_transform(bookings)
    rng = np.random.default_rng(SEED)
    sample_size = min(SAMPLE_SIZE, len(bookings))
    sample_positions = np.sort(rng.choice(len(bookings), sample_size, replace=False))
    comparison, chosen_models, sample_labels = _compare(bookings, matrix, sample_positions, milestone)
    output_name = "m1_clustering.csv" if milestone else "clustering.csv"
    comparison.to_csv(OUTPUTS / output_name, index=False)
    print(comparison.drop(columns="parameters").round(3).to_string(index=False))
    if milestone:
        return comparison

    # Project the shared scoring sample using PCA fitted on the full prepared data.
    pca = PCA(n_components=2, svd_solver="full").fit(matrix)
    projection = pca.transform(matrix[sample_positions])
    _plot_pca(projection, pca, sample_labels)
    _plot_dendrogram(chosen_models[WARD])
    _plot_additional_figures()
    joblib.dump(
        {
            "preprocessor": preprocessor,
            "pca": pca,
            "models": chosen_models,
            "sample_positions": sample_positions,
        },
        ARTIFACTS / "clustering.joblib",
    )
    return comparison

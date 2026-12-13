from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def reducers(task):
    # Retain at least 95% of the variance in the training representation.
    result = {"pca": PCA(n_components=0.95, svd_solver="full")}
    if task == "classification":
        # Two classes define at most one discriminant axis.
        result["lda"] = LinearDiscriminantAnalysis(n_components=1)
    return result


def reduction_details(pipeline):
    reducer = pipeline.named_steps.get("reduce")
    if reducer is None:
        return {}
    if isinstance(reducer, PCA):
        return {
            "components": reducer.n_components_,
            "pca_variance_retained": float(reducer.explained_variance_ratio_.sum()),
        }
    return {"components": reducer.n_components}


def pca_variance(pipeline):
    pca = pipeline.named_steps["reduce"]
    return {
        "component": range(1, pca.n_components_ + 1),
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_variance_ratio": pca.explained_variance_ratio_.cumsum(),
    }

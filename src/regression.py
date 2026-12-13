from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor

from src.config import SEED


SCORING = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
PRIMARY = "mae"


def models():
    forest = RandomForestRegressor(
        n_estimators=40, max_depth=16, max_features=0.5, n_jobs=6, random_state=SEED
    )
    return {
        "ridge": (Ridge(), {"alpha": [0.1, 10.0, 100.0]}),
        "decision_tree": (
            DecisionTreeRegressor(random_state=SEED),
            {"max_depth": [10, 20], "min_samples_leaf": [2, 10]},
        ),
        "random_forest": (
            forest,
            {"max_depth": [18], "max_features": [0.3, 0.6]},
        ),
    }

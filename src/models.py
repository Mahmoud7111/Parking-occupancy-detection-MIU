"""Classifiers: edge-density threshold baseline (E1) and SVM (E2-E5)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import config


def _validate_class_labels(y: Any, name: str) -> None:
    """Validate that labels use the project's 0/1 convention."""
    import numpy as np

    y_array = np.asarray(y)
    if y_array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional label array")
    if y_array.size == 0:
        raise ValueError(f"{name} is empty")
    if not set(np.unique(y_array).tolist()).issubset({0, 1}):
        raise ValueError(f"{name} must contain only labels 0 and 1")


def _edge_density_from_crops(df: Any) -> Any:
    """Read edge density from a column or compute it from crop_path files."""
    import cv2
    import numpy as np

    from .features import features

    if "crop_path" not in df.columns:
        raise ValueError("DataFrame is missing both 'edge_density' and 'crop_path'")

    values = []
    for crop_path in df["crop_path"].astype(str):
        path = Path(crop_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent.parent / path
        crop = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if crop is None:
            raise FileNotFoundError(f"cannot read crop image: {path}")
        vector = features(crop)
        values.append(float(vector[0]))
    return np.asarray(values, dtype=np.float64)


def threshold_baseline(
    train_df: Any,
    test_df: Any,
    feature: str = "edge_density",
) -> tuple[Any, float]:
    """Pick the F1-optimal training threshold and apply it to test data."""
    import numpy as np
    from sklearn.metrics import f1_score

    if train_df is None or test_df is None:
        raise ValueError("train_df and test_df are required")
    if not hasattr(train_df, "columns") or not hasattr(test_df, "columns"):
        raise TypeError("train_df and test_df must be pandas DataFrames")
    if "label" not in train_df.columns:
        raise ValueError("train_df is missing the 'label' column")
    if "label" not in test_df.columns:
        raise ValueError("test_df is missing the 'label' column")

    train_y = np.asarray(train_df["label"])
    test_y = np.asarray(test_df["label"])
    _validate_class_labels(train_y, "train_df labels")
    _validate_class_labels(test_y, "test_df labels")

    if feature in train_df.columns and feature in test_df.columns:
        train_values = np.asarray(train_df[feature], dtype=np.float64)
        test_values = np.asarray(test_df[feature], dtype=np.float64)
    elif feature == "edge_density":
        train_values = _edge_density_from_crops(train_df)
        test_values = _edge_density_from_crops(test_df)
    else:
        raise ValueError(
            f"feature {feature!r} is missing from train_df and test_df"
        )

    if train_values.shape != train_y.shape or test_values.shape != test_y.shape:
        raise ValueError("feature and label lengths must match within each DataFrame")
    if train_values.size == 0 or test_values.size == 0:
        raise ValueError("train_df and test_df must contain at least one row")
    if not np.all(np.isfinite(train_values)) or not np.all(np.isfinite(test_values)):
        raise ValueError("feature values must be finite")

    unique_values = np.unique(train_values)
    candidates = np.concatenate(
        (
            [np.nextafter(unique_values[0], -np.inf)],
            (unique_values[:-1] + unique_values[1:]) / 2.0,
            [np.nextafter(unique_values[-1], np.inf)],
        )
    )

    best_threshold = float(candidates[0])
    best_f1 = -1.0
    for threshold in candidates:
        predictions = (train_values >= threshold).astype(np.int8)
        score = float(f1_score(train_y, predictions, pos_label=1, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    test_predictions = (test_values >= best_threshold).astype(np.int8)
    return test_predictions, best_threshold


def train_svm(
    X_train: Any,
    y_train: Any,
    groups: Any,
    n_jobs: int | None = None,
) -> Any:
    """Tune an RBF SVM with scaling and date groups, then return the fitted search."""
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    X = np.asarray(X_train)
    y = np.asarray(y_train)
    group_array = np.asarray(groups)

    if X.ndim != 2:
        raise ValueError("X_train must be a two-dimensional feature matrix")
    if X.shape[0] == 0:
        raise ValueError("X_train is empty")
    if X.shape[1] == 0:
        raise ValueError("X_train has no feature columns")
    if not np.issubdtype(X.dtype, np.number):
        raise ValueError("X_train must contain numeric feature values")
    if not np.all(np.isfinite(X)):
        raise ValueError("X_train contains NaN or infinite values")

    _validate_class_labels(y, "y_train")
    y = y.reshape(-1)
    if y.shape[0] != X.shape[0]:
        raise ValueError("X_train and y_train must have the same number of rows")
    if group_array.ndim != 1:
        raise ValueError("groups must be a one-dimensional array")
    if group_array.shape[0] != X.shape[0]:
        raise ValueError("groups must have one value per training row")
    if np.asarray(pd.isna(group_array)).any():
        raise ValueError("groups contains missing values")

    unique_classes = np.unique(y)
    if unique_classes.size != 2:
        raise ValueError("y_train must contain both classes 0 and 1")

    unique_group_count = np.unique(group_array).size
    if unique_group_count < 5:
        raise ValueError(
            "train_svm requires at least 5 distinct date groups for "
            "5-fold GroupKFold"
        )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svc",
                SVC(kernel="rbf", class_weight="balanced"),
            ),
        ]
    )
    parameter_grid = {
        "svc__C": [0.1, 1.0, 10.0, 100.0],
        "svc__gamma": ["scale", 0.01, 0.001],
    }

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring="f1",
        cv=GroupKFold(n_splits=5),
        refit=True,
        error_score="raise",
        n_jobs=n_jobs,
    )
    search.fit(X, y, groups=group_array)
    return search


def train_random_forest(
    X_train: Any,
    y_train: Any,
    groups: Any,
    n_jobs: int | None = None,
) -> Any:
    """Tune a class-weighted Random Forest with five date-grouped folds."""
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GridSearchCV, GroupKFold

    X = np.asarray(X_train)
    y = np.asarray(y_train)
    group_array = np.asarray(groups)

    if X.ndim != 2:
        raise ValueError("X_train must be a two-dimensional feature matrix")
    if X.shape[0] == 0:
        raise ValueError("X_train is empty")
    if X.shape[1] == 0:
        raise ValueError("X_train has no feature columns")
    if not np.issubdtype(X.dtype, np.number):
        raise ValueError("X_train must contain numeric feature values")
    if not np.all(np.isfinite(X)):
        raise ValueError("X_train contains NaN or infinite values")

    _validate_class_labels(y, "y_train")
    y = y.reshape(-1)
    if y.shape[0] != X.shape[0]:
        raise ValueError("X_train and y_train must have the same number of rows")
    if group_array.ndim != 1:
        raise ValueError("groups must be a one-dimensional array")
    if group_array.shape[0] != X.shape[0]:
        raise ValueError("groups must have one value per training row")
    if np.asarray(pd.isna(group_array)).any():
        raise ValueError("groups contains missing values")
    if np.unique(y).size != 2:
        raise ValueError("y_train must contain both classes 0 and 1")
    if np.unique(group_array).size < 5:
        raise ValueError(
            "train_random_forest requires at least 5 distinct date groups "
            "for 5-fold GroupKFold"
        )

    estimator = RandomForestClassifier(
        class_weight="balanced",
        random_state=config.SEED,
        n_jobs=1,
    )
    parameter_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    }
    search = GridSearchCV(
        estimator=estimator,
        param_grid=parameter_grid,
        scoring="f1",
        cv=GroupKFold(n_splits=5),
        refit=True,
        error_score="raise",
        n_jobs=n_jobs,
    )
    search.fit(X, y, groups=group_array)
    return search


def feature_importance(model: Any, feature_names: Sequence[str]) -> Any:
    """Return validated feature importances sorted from highest to lowest."""
    import numpy as np
    import pandas as pd

    if isinstance(feature_names, str):
        raise TypeError("feature_names must be a sequence of unique names")
    names = list(feature_names)
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("feature_names must contain non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError("feature_names must be unique")

    values = getattr(model, "feature_importances_", None)
    if values is None:
        raise TypeError("model must expose feature_importances_")
    importances = np.asarray(values, dtype=np.float64)
    if importances.ndim != 1:
        raise ValueError("feature_importances_ must be one-dimensional")
    if importances.shape[0] != len(names):
        raise ValueError(
            "feature_importances_ and feature_names must have the same length"
        )
    if not np.all(np.isfinite(importances)) or np.any(importances < 0):
        raise ValueError("feature_importances_ must contain finite non-negative values")

    return (
        pd.DataFrame({"feature": names, "importance": importances})
        .sort_values("importance", ascending=False, kind="stable")
        .reset_index(drop=True)
    )


def save_model(model: Any, path: str | Path | None = None) -> Path:
    """Save a fitted model where ``demo.load_model`` expects it by default."""
    import joblib

    if not callable(getattr(model, "predict", None)):
        raise TypeError("model must provide a callable predict()")

    target = Path(path) if path is not None else config.MODEL_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, target)
    return target

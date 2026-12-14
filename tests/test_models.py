"""Tests for the classifiers; scikit-learn is optional in CI."""

import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

from src import models


def test_threshold_baseline_picks_the_threshold_on_train_only():
    pytest.importorskip("sklearn")

    train = pd.DataFrame(
        {
            "edge_density": [0.02, 0.04, 0.06, 0.80, 0.85, 0.90],
            "label": [0, 0, 0, 1, 1, 1],
        }
    )
    test = pd.DataFrame({"edge_density": [0.03, 0.70, 0.95], "label": [0, 0, 1]})

    predictions, threshold = models.threshold_baseline(train, test)

    assert predictions.tolist() == [0, 1, 1]
    assert 0.06 < threshold < 0.80

    # Relabelling the test rows must not move the threshold chosen on train.
    relabelled = test.assign(label=[1, 1, 0])
    _, same_threshold = models.threshold_baseline(train, relabelled)
    assert same_threshold == threshold


def test_threshold_baseline_rejects_rows_it_cannot_compare():
    pytest.importorskip("sklearn")

    train = pd.DataFrame({"edge_density": [0.1, 0.2], "label": [0, 1]})
    test = pd.DataFrame({"edge_density": [0.15], "label": [0]})

    with pytest.raises(ValueError, match="label"):
        models.threshold_baseline(train.drop(columns="label"), test)
    with pytest.raises(ValueError, match="only labels 0 and 1"):
        models.threshold_baseline(train.assign(label=[0, 2]), test)
    with pytest.raises(ValueError, match="must be finite"):
        models.threshold_baseline(train, test.assign(edge_density=None))


def test_train_svm_tunes_with_date_groups_and_returns_a_fitted_search():
    pytest.importorskip("sklearn")

    rng = np.random.default_rng(7)
    groups = np.repeat([f"2012-10-{day:02d}" for day in range(1, 7)], 12)
    X = rng.normal(size=(len(groups), 3)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int8)

    search = models.train_svm(X, y, groups=groups)

    assert set(search.best_params_) == {"svc__C", "svc__gamma"}
    assert search.best_estimator_.n_features_in_ == 3
    assert search.predict(X).shape == y.shape


def test_train_svm_rejects_inputs_it_cannot_group():
    pytest.importorskip("sklearn")

    X = np.zeros((4, 2), np.float32)
    y = np.array([0, 1, 0, 1], np.int8)

    with pytest.raises(ValueError, match="5 distinct date groups"):
        models.train_svm(X, y, groups=["2012-10-01"] * 4)
    with pytest.raises(ValueError, match="both classes"):
        models.train_svm(X, np.zeros(4, np.int8), groups=["a", "b", "c", "d", "e"][:4])
    with pytest.raises(ValueError, match="one value per training row"):
        models.train_svm(X, y, groups=["a", "b", "c"])
    with pytest.raises(ValueError, match="NaN or infinite"):
        models.train_svm(np.full((4, 2), np.nan, np.float32), y, groups=list("abcd"))


def test_train_random_forest_uses_grouped_cv_and_returns_a_fitted_search():
    pytest.importorskip("sklearn")

    rng = np.random.default_rng(11)
    groups = np.repeat([f"2012-10-{day:02d}" for day in range(1, 6)], 8)
    X = rng.normal(size=(len(groups), 3)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int8)

    search = models.train_random_forest(X, y, groups=groups, n_jobs=1)

    assert set(search.best_params_) == {
        "max_depth",
        "min_samples_leaf",
        "min_samples_split",
        "n_estimators",
    }
    assert search.best_estimator_.n_features_in_ == 3
    assert search.best_estimator_.class_weight == "balanced"
    assert search.best_estimator_.random_state == models.config.SEED
    assert search.predict(X).shape == y.shape
    for train_indices, validation_indices in search.cv.split(X, y, groups):
        assert set(groups[train_indices]).isdisjoint(groups[validation_indices])


def test_train_random_forest_rejects_inputs_it_cannot_group():
    pytest.importorskip("sklearn")

    X = np.zeros((6, 2), np.float32)
    y = np.array([0, 1, 0, 1, 0, 1], np.int8)

    with pytest.raises(ValueError, match="5 distinct date groups"):
        models.train_random_forest(X, y, groups=["one"] * 6)
    with pytest.raises(ValueError, match="both classes"):
        models.train_random_forest(X, np.zeros(6, np.int8), groups=list("abcdef"))
    with pytest.raises(ValueError, match="one value per training row"):
        models.train_random_forest(X, y, groups=list("abc"))
    with pytest.raises(ValueError, match="missing values"):
        models.train_random_forest(X, y, groups=["a", "b", "c", "d", "e", None])
    with pytest.raises(ValueError, match="NaN or infinite"):
        models.train_random_forest(np.full((6, 2), np.nan), y, groups=list("abcdef"))


def test_feature_importance_maps_names_and_sorts_stably():
    model = SimpleNamespace(feature_importances_=np.array([0.2, 0.5, 0.5]))

    result = models.feature_importance(model, ("edge_density", "gray_mean", "gray_std"))

    assert result["feature"].tolist() == ["gray_mean", "gray_std", "edge_density"]
    assert result["importance"].tolist() == [0.5, 0.5, 0.2]

    with pytest.raises(ValueError, match="same length"):
        models.feature_importance(model, ("edge_density",))
    with pytest.raises(ValueError, match="unique"):
        models.feature_importance(model, ("same", "same", "different"))
    with pytest.raises(TypeError, match="feature_importances_"):
        models.feature_importance(object(), ("feature",))


def test_save_model_writes_a_loadable_artifact(tmp_path):
    pytest.importorskip("sklearn")
    pytest.importorskip("joblib")
    from sklearn.dummy import DummyClassifier

    model = DummyClassifier(strategy="most_frequent").fit([[0], [1]], [0, 1])
    path = models.save_model(model, tmp_path / "models" / "svm.joblib")

    assert path.is_file()
    assert path.name == "svm.joblib"


def test_save_model_rejects_objects_without_predict(tmp_path):
    pytest.importorskip("joblib")

    with pytest.raises(TypeError, match="predict"):
        models.save_model(object(), tmp_path / "svm.joblib")

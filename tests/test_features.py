"""Tests for the feature extractor; OpenCV and scikit-image are optional in CI."""

import numpy as np
import pandas as pd
import pytest

from src import features


def _crop(seed=0):
    """Return a reproducible 64x64 BGR test crop."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)


def test_features_returns_a_fixed_length_finite_vector():
    pytest.importorskip("cv2")
    pytest.importorskip("skimage")

    vector = features.features(_crop())

    assert features.FEATURE_COUNT == 341
    assert len(features.FEATURE_NAMES) == features.FEATURE_COUNT
    assert len(set(features.FEATURE_NAMES)) == features.FEATURE_COUNT
    assert features.FEATURE_NAMES[:3] == ("edge_density", "gray_mean", "gray_std")
    assert features.FEATURE_NAMES[-1] == "blob_area_ratio"
    assert vector.shape == (features.FEATURE_COUNT,)
    assert vector.dtype == np.float32
    assert np.all(np.isfinite(vector))


def test_features_accepts_grayscale_and_rejects_bad_images():
    pytest.importorskip("cv2")
    pytest.importorskip("skimage")

    gray = _crop()[:, :, 0]
    assert features.features(gray).shape == (features.FEATURE_COUNT,)

    with pytest.raises(ValueError, match="empty crop"):
        features.features(None)
    with pytest.raises(TypeError, match="NumPy"):
        features.features([[0]])
    with pytest.raises(ValueError, match="empty crop"):
        features.features(np.zeros((0, 0, 3), np.uint8))
    with pytest.raises(ValueError, match="64x64"):
        features.features(np.zeros((32, 32, 3), np.uint8))
    with pytest.raises(ValueError, match="grayscale or BGR"):
        features.features(np.zeros((64, 64, 1), np.uint8))


def test_feature_matrix_aligns_rows_and_reuses_a_current_cache(tmp_path):
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("skimage")

    rows = []
    for index, label in enumerate((0, 1, 0)):
        file = tmp_path / f"crop_{index}.png"
        assert cv2.imwrite(str(file), _crop(index))
        rows.append({"crop_path": str(file), "label": label})
    csv_path = tmp_path / "crops.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    X, y = features.feature_matrix(csv_path)
    assert X.shape == (3, features.FEATURE_COUNT)
    assert X.dtype == np.float32
    assert y.tolist() == [0, 1, 0]

    cache = tmp_path / "features.npz"
    first_X, first_y = features.feature_matrix(csv_path, cache=cache)
    assert cache.is_file()
    second_X, second_y = features.feature_matrix(csv_path, cache=cache)
    np.testing.assert_array_equal(first_X, second_X)
    np.testing.assert_array_equal(first_y, second_y)

    # A changed crop table invalidates the cache instead of returning stale rows.
    pd.DataFrame(rows + [{"crop_path": rows[0]["crop_path"], "label": 1}]).to_csv(
        csv_path, index=False
    )
    rebuilt_X, rebuilt_y = features.feature_matrix(csv_path, cache=cache)
    assert rebuilt_X.shape == (4, features.FEATURE_COUNT)
    assert rebuilt_y.tolist() == [0, 1, 0, 1]

    # A corrupted cache is rebuilt, not raised.
    cache.write_text("not an npz", encoding="utf-8")
    recovered_X, recovered_y = features.feature_matrix(csv_path, cache=cache)
    assert recovered_X.shape == (4, features.FEATURE_COUNT)
    assert recovered_y.tolist() == [0, 1, 0, 1]


def test_feature_matrix_rejects_unusable_crop_tables(tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("skimage")

    with pytest.raises(FileNotFoundError, match="crop table not found"):
        features.feature_matrix(tmp_path / "missing.csv")

    csv_path = tmp_path / "crops.csv"
    pd.DataFrame({"crop_path": ["a.png"]}).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="missing columns: label"):
        features.feature_matrix(csv_path)

    csv_path.write_text("crop_path,label\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no rows"):
        features.feature_matrix(csv_path)

    pd.DataFrame({"crop_path": [None], "label": [0]}).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="missing crop_path"):
        features.feature_matrix(csv_path)

    pd.DataFrame({"crop_path": ["a.png"], "label": [None]}).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="missing label"):
        features.feature_matrix(csv_path)

    pd.DataFrame({"crop_path": ["a.png"], "label": [2]}).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="labels other than 0 or 1"):
        features.feature_matrix(csv_path)

    pd.DataFrame({"crop_path": ["a.png"], "label": [0]}).to_csv(csv_path, index=False)
    with pytest.raises(FileNotFoundError, match="cannot read crop image"):
        features.feature_matrix(csv_path)

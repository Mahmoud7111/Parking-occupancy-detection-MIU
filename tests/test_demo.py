"""Tests for the demo helpers; OpenCV and joblib are optional in CI."""

import numpy as np
import pytest

from src import demo

QUAD = [[4, 4], [28, 4], [28, 28], [4, 28]]
QUAD_2 = [[34, 34], [78, 34], [78, 78], [34, 78]]


def test_polygon_points_accepts_a_quad_or_a_labelled_pair():
    np.testing.assert_array_equal(demo._polygon_points(QUAD), np.asarray(QUAD, np.float32))
    np.testing.assert_array_equal(
        demo._polygon_points((QUAD, "spot-1")), np.asarray(QUAD, np.float32)
    )

    with pytest.raises(ValueError, match="4 finite"):
        demo._polygon_points([[0, 0], [1, 1]])
    with pytest.raises(ValueError, match="4 finite"):
        demo._polygon_points([[0, 0], [1, 1], [2, 2], [np.nan, 4]])


def test_validate_predictions_needs_one_binary_label_per_spot():
    assert demo._validate_predictions([0, 1, 0], 3).tolist() == [0, 1, 0]

    with pytest.raises(ValueError, match="expected 2"):
        demo._validate_predictions([0], 2)
    with pytest.raises(ValueError, match="1 = occupied"):
        demo._validate_predictions([0, 2], 2)
    with pytest.raises(ValueError, match="one-dimensional"):
        demo._validate_predictions([[0, 1]], 2)


def test_draw_results_colours_both_classes_and_counts_free_spots():
    pytest.importorskip("cv2")

    image = np.full((90, 90, 3), 255, np.uint8)
    drawn = demo.draw_results(image, [QUAD, QUAD_2], [0, 1])

    assert drawn.shape == image.shape
    green = ((drawn[:, :, 0] < 50) & (drawn[:, :, 1] > 200) & (drawn[:, :, 2] < 50)).sum()
    red = ((drawn[:, :, 2] > 200) & (drawn[:, :, 1] < 50) & (drawn[:, :, 0] < 50)).sum()
    assert green > 0 and red > 0
    assert not np.array_equal(drawn, image)

    with pytest.raises(ValueError, match="at least one parking-space polygon"):
        demo.draw_results(image, [], [])
    with pytest.raises(ValueError, match="prediction"):
        demo.draw_results(image, [QUAD], [0, 1])


def test_predict_spots_featurizes_every_polygon():
    pytest.importorskip("cv2")
    pytest.importorskip("skimage")

    class Model:
        def __init__(self):
            self.seen = None

        def predict(self, X):
            self.seen = X
            return np.zeros(len(X), dtype=np.int8)

    image = np.full((90, 90, 3), 255, np.uint8)
    model = Model()

    predictions = demo.predict_spots(image, [QUAD, QUAD_2], model)

    assert predictions.tolist() == [0, 0]
    assert model.seen.shape == (2, 341)
    assert np.all(np.isfinite(model.seen))

    with pytest.raises(TypeError, match="predict"):
        demo.predict_spots(image, [QUAD], object())
    with pytest.raises(ValueError, match="at least one parking-space polygon"):
        demo.predict_spots(image, [], model)


def test_load_model_needs_a_saved_artifact(tmp_path):
    pytest.importorskip("joblib")

    with pytest.raises(FileNotFoundError, match="trained model not found"):
        demo.load_model(tmp_path / "missing.joblib")

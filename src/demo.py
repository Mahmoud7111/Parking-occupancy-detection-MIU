"""Full-image demo: classify parking-space polygons and draw the predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import config


def _polygon_points(polygon: Any) -> Any:
    """Get polygon points from ``data.spot_polygons()`` output or a point list."""
    import numpy as np

    if (
        isinstance(polygon, (tuple, list))
        and len(polygon) == 2
        and isinstance(polygon[1], str)
    ):
        points = polygon[0]
    else:
        points = polygon

    array = np.asarray(points, dtype=np.float32)
    if array.shape != (4, 2) or not np.all(np.isfinite(array)):
        raise ValueError("each parking polygon must contain 4 finite (x, y) points")
    return array


def _validate_predictions(predictions: Any, expected_count: int) -> Any:
    """Validate prediction labels and return a flat integer array."""
    import numpy as np

    values = np.asarray(predictions)
    if values.ndim != 1 or values.size != expected_count:
        raise ValueError(
            f"expected {expected_count} one-dimensional predictions, got shape {values.shape}"
        )
    if not np.isin(values, (0, 1)).all():
        raise ValueError("predictions must use 1 = occupied and 0 = empty")
    return values.astype(np.int8, copy=False)


def load_model(model_path: str | Path | None = None) -> Any:
    """Load a fitted model artifact that implements ``predict``."""
    import joblib

    path = Path(model_path) if model_path is not None else config.MODEL_PATH
    if not path.is_file():
        raise FileNotFoundError(f"trained model not found: {path}")

    model = joblib.load(path)
    if not callable(getattr(model, "predict", None)):
        raise TypeError(f"loaded model does not provide a callable predict(): {path}")
    return model


def predict_spots(
    img: Any,
    polygons: Any,
    model: Any,
    apply_enhance: bool = True,
) -> Any:
    """Crop, preprocess, featurize, and predict each parking-space polygon."""
    import numpy as np

    from .crops import crop_spot
    from .features import features
    from .preprocess import enhance

    if not isinstance(img, np.ndarray):
        raise TypeError("img must be a NumPy BGR image")
    if img.size == 0 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"img must be a non-empty HxWx3 BGR image, got {img.shape}")
    if img.dtype != np.uint8:
        raise ValueError(f"img must have uint8 pixels, got {img.dtype}")
    if not callable(getattr(model, "predict", None)):
        raise TypeError("model must provide a callable predict()")

    polygon_list = list(polygons)
    if not polygon_list:
        raise ValueError("at least one parking-space polygon is required")

    feature_rows = []
    for polygon in polygon_list:
        points = _polygon_points(polygon)
        crop = crop_spot(img, points)
        if apply_enhance:
            crop = enhance(crop)
        feature_rows.append(features(crop))

    matrix = np.vstack(feature_rows)
    predictions = model.predict(matrix)
    return _validate_predictions(predictions, len(polygon_list))


def draw_results(img: Any, polygons: Any, predictions: Any) -> Any:
    """Draw predicted empty/occupied spots and the free-space count on a copy."""
    import cv2
    import numpy as np

    if img is None or not isinstance(img, np.ndarray):
        raise ValueError("img must be a NumPy BGR image")
    if img.size == 0 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"img must be a non-empty HxWx3 BGR image, got {img.shape}")

    polygon_list = list(polygons)
    if not polygon_list:
        raise ValueError("at least one parking-space polygon is required")
    prediction_array = _validate_predictions(predictions, len(polygon_list))
    result = img.copy()
    free_count = 0

    for polygon, prediction in zip(polygon_list, prediction_array):
        points = _polygon_points(polygon).astype(np.int32)
        occupied = int(prediction) == 1
        colour = (0, 0, 255) if occupied else (0, 255, 0)
        label = "Occupied" if occupied else "Empty"
        if not occupied:
            free_count += 1

        cv2.polylines(result, [points], True, colour, 2, cv2.LINE_AA)
        center = tuple(np.mean(points, axis=0).astype(int))
        cv2.putText(
            result,
            label,
            center,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            colour,
            1,
            cv2.LINE_AA,
        )

    cv2.rectangle(result, (8, 8), (230, 42), (0, 0, 0), thickness=-1)
    cv2.putText(
        result,
        f"Free: {free_count} / Total: {len(polygon_list)}",
        (14, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return result


def run_demo(
    image_path: str | Path,
    polygons: Any,
    model_path: str | Path | None = None,
    apply_enhance: bool = True,
) -> tuple[Any, Any]:
    """Run inference for one image; return its annotated image and predictions.

    ``polygons`` may be the output of ``data.spot_polygons(sample, width, height)``.
    The image is returned as a BGR array for display or saving by the caller.
    """
    import cv2

    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"input image not found: {path}")
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"could not read input image: {path}")

    polygon_list = list(polygons)
    model = load_model(model_path)
    predictions = predict_spots(img, polygon_list, model, apply_enhance=apply_enhance)
    return draw_results(img, polygon_list, predictions), predictions

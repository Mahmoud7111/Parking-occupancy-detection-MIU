"""Per-crop features: edge density, intensity, LBP, HSV, HOG, blob ratio."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import config

FEATURE_NAMES = (
    ("edge_density", "gray_mean", "gray_std")
    + tuple(f"lbp_{index:02d}" for index in range(10))
    + ("hsv_saturation_mean", "hsv_saturation_std", "hsv_value_std")
    + tuple(f"hog_{index:03d}" for index in range(324))
    + ("blob_area_ratio",)
)
FEATURE_COUNT = len(FEATURE_NAMES)


def features(crop_bgr: Any) -> Any:
    """Return a 341-value float feature vector for one 64x64 BGR crop."""
    import cv2
    import numpy as np
    from skimage.feature import hog, local_binary_pattern

    if crop_bgr is None:
        raise ValueError("features got an empty crop")
    if not isinstance(crop_bgr, np.ndarray):
        raise TypeError("features expects a NumPy image array")
    if crop_bgr.size == 0:
        raise ValueError("features got an empty crop")
    if crop_bgr.ndim == 2:
        gray = crop_bgr
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif crop_bgr.ndim == 3 and crop_bgr.shape[2] in (3, 4):
        bgr = crop_bgr[:, :, :3]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(
            f"features expects a grayscale or BGR crop, got shape {crop_bgr.shape}"
        )

    if gray.shape != (config.CROP_SIZE, config.CROP_SIZE):
        raise ValueError(
            f"features expects a {config.CROP_SIZE}x{config.CROP_SIZE} crop, "
            f"got {gray.shape}"
        )

    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    border = 6
    edge_density = float(edges[border:-border, border:-border].mean() / 255.0)

    gray_mean = float(gray.mean())
    gray_std = float(gray.std())

    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_hist = np.histogram(lbp, bins=10, range=(0, 10), density=True)[0]

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    hsv_stats = np.array(
        [saturation.mean(), saturation.std(), value.std()],
        dtype=np.float32,
    )

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        feature_vector=True,
    )

    component_count, _, stats, _ = cv2.connectedComponentsWithStats(edges)
    if component_count > 1:
        largest_component_area = float(stats[1:, cv2.CC_STAT_AREA].max())
    else:
        largest_component_area = 0.0
    blob_ratio = np.float32(largest_component_area / float(edges.size))

    vector = np.concatenate(
        [
            np.array([edge_density, gray_mean, gray_std], dtype=np.float32),
            lbp_hist.astype(np.float32),
            hsv_stats,
            hog_features.astype(np.float32),
            np.array([blob_ratio], dtype=np.float32),
        ]
    )
    if vector.shape != (FEATURE_COUNT,) or not np.all(np.isfinite(vector)):
        raise RuntimeError(
            f"feature extraction produced shape {vector.shape} with invalid values"
        )
    return vector


def _resolve_crop_path(crop_path: str, csv_path: Path) -> Path:
    """Resolve one CSV crop path against the project root or CSV location."""
    path = Path(crop_path)
    if path.is_absolute():
        return path

    project_path = (config.ROOT / path).resolve()
    if project_path.exists():
        return project_path

    return (csv_path.parent / path).resolve()


def _csv_signature(csv_path: Path, with_clahe: bool) -> dict[str, Any]:
    """Return the identity that decides whether a cached matrix is current."""
    stat = csv_path.stat()
    return {
        "csv_path": str(csv_path.resolve()),
        "csv_size": int(stat.st_size),
        "csv_mtime_ns": int(stat.st_mtime_ns),
        "with_clahe": bool(with_clahe),
    }


def _load_cache(cache_path: Path, signature: dict[str, Any]) -> tuple[Any, Any] | None:
    """Load a cached feature matrix for an unchanged crop table, else None."""
    import numpy as np

    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path) as cached:
            for key, value in signature.items():
                if str(cached[key]) != str(value):
                    return None
            X = cached["X"].astype(np.float32, copy=False)
            y = cached["y"].astype(np.int8, copy=False)
    except (KeyError, OSError, ValueError):
        return None
    if X.ndim != 2 or X.shape[1] != FEATURE_COUNT or X.shape[0] != y.shape[0]:
        return None
    return X, y


def _save_cache(
    cache_path: Path, X: Any, y: Any, signature: dict[str, Any]
) -> None:
    """Write the feature matrix and the crop-table signature for reuse."""
    import numpy as np

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, X=X, y=y, **signature)


def feature_matrix(
    crops_csv: str | Path,
    with_clahe: bool = True,
    *,
    cache: str | Path | None = None,
) -> tuple[Any, Any]:
    """Build float32 features and int8 labels from a crop-table CSV.

    Pass ``cache`` to reuse the matrix saved for the same CSV; it is rebuilt
    when the crop table's path, size or modification time changes.
    """
    import cv2
    import numpy as np
    import pandas as pd

    csv_path = Path(crops_csv)
    if not with_clahe and csv_path.resolve() == config.CROPS_CSV.resolve():
        csv_path = config.CROPS_NO_CLAHE_CSV

    if not csv_path.exists():
        raise FileNotFoundError(f"crop table not found: {csv_path}")

    signature = _csv_signature(csv_path, with_clahe)
    if cache is not None:
        cached = _load_cache(Path(cache), signature)
        if cached is not None:
            return cached

    df = pd.read_csv(csv_path)
    required = {"crop_path", "label"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"crop table {csv_path} is missing columns: {', '.join(sorted(missing))}"
        )
    if df.empty:
        raise ValueError(f"crop table has no rows: {csv_path}")
    if df["crop_path"].isna().any():
        raise ValueError(f"crop table contains a missing crop_path: {csv_path}")
    if df["label"].isna().any():
        raise ValueError(f"crop table contains a missing label: {csv_path}")

    labels = df["label"].to_numpy(dtype=np.int8)
    if not set(labels.tolist()).issubset({0, 1}):
        raise ValueError(f"crop table contains labels other than 0 or 1: {csv_path}")

    rows: list[Any] = []
    for crop_path in df["crop_path"].astype(str):
        resolved = _resolve_crop_path(crop_path, csv_path)
        crop = cv2.imread(str(resolved), cv2.IMREAD_COLOR)
        if crop is None:
            raise FileNotFoundError(f"cannot read crop image: {resolved}")
        rows.append(features(crop))

    X = np.vstack(rows).astype(np.float32, copy=False)
    y = labels.astype(np.int8, copy=False)
    if X.shape[0] != y.shape[0]:
        raise RuntimeError(
            f"feature/label row mismatch: {X.shape[0]} features, {y.shape[0]} labels"
        )
    if X.shape[1] != FEATURE_COUNT:
        raise RuntimeError(f"unexpected feature count: {X.shape[1]}")
    if not np.all(np.isfinite(X)):
        raise RuntimeError("feature matrix contains NaN or infinite values")

    if cache is not None:
        _save_cache(Path(cache), X, y, signature)
    return X, y

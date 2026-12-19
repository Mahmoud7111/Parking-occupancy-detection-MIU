"""Thin local/cloud inference helpers calling src/ for the Try Yourself page."""

from __future__ import annotations

import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src import config


def _model_url() -> str | None:
    """Return MODEL_URL from env or Streamlit secrets if configured."""
    env_url = os.environ.get("MODEL_URL", "").strip()
    if env_url:
        return env_url
    try:
        secret_url = str(st.secrets.get("MODEL_URL", "")).strip()
        return secret_url or None
    except Exception:
        return None


def _resolve_model_path() -> Path | None:
    """Return local svm.joblib path, or download it once from MODEL_URL."""
    if config.MODEL_PATH.is_file():
        return config.MODEL_PATH

    url = _model_url()
    if not url:
        return None

    cache_path = Path(tempfile.gettempdir()) / "parking_cv_svm.joblib"
    if not cache_path.is_file():
        urllib.request.urlretrieve(url, cache_path)
    return cache_path


def has_local_model() -> bool:
    """Return True when svm.joblib exists locally or MODEL_URL is configured."""
    return config.MODEL_PATH.is_file() or bool(_model_url())


def has_local_crops() -> bool:
    """Return True when data/crops.csv exists locally."""
    return config.CROPS_CSV.is_file()


@st.cache_resource(show_spinner="Loading SVM model…")
def get_model() -> Any:
    """Load and cache the model artifact via src.demo.load_model()."""
    from src.demo import load_model

    path = _resolve_model_path()
    if path is None:
        raise FileNotFoundError(
            f"No local model at {config.MODEL_PATH} and no MODEL_URL configured."
        )
    return load_model(path)


@st.cache_data(show_spinner=False)
def load_local_crop_table() -> pd.DataFrame | None:
    """Load data/crops.csv if present on this machine."""
    if not config.CROPS_CSV.is_file():
        return None
    return pd.read_csv(config.CROPS_CSV)


def classify_crop_image(
    crop_bgr: Any,
    apply_enhance: bool = True,
) -> dict[str, Any]:
    """Resize to 64x64, optionally enhance, extract 341 features, and predict."""
    import cv2
    import numpy as np

    from src.features import FEATURE_NAMES, features
    from src.preprocess import enhance

    resized = cv2.resize(
        crop_bgr, (config.CROP_SIZE, config.CROP_SIZE), interpolation=cv2.INTER_LINEAR
    )
    processed = enhance(resized) if apply_enhance else resized.copy()
    gray = cv2.GaussianBlur(cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    vec = np.asarray(features(processed), dtype=np.float32)
    model = get_model()
    pred = int(model.predict(vec.reshape(1, -1))[0])

    by_name = dict(zip(FEATURE_NAMES, vec.tolist()))
    return {
        "pred": pred,
        "label": "Occupied" if pred == 1 else "Empty",
        "resized_rgb": cv2.cvtColor(resized, cv2.COLOR_BGR2RGB),
        "processed_rgb": cv2.cvtColor(processed, cv2.COLOR_BGR2RGB),
        "edges": edges,
        "scalars": {
            "edge_density": by_name["edge_density"],
            "gray_mean": by_name["gray_mean"],
            "gray_std": by_name["gray_std"],
            "hsv_saturation_mean": by_name["hsv_saturation_mean"],
            "hsv_saturation_std": by_name["hsv_saturation_std"],
            "hsv_value_std": by_name["hsv_value_std"],
            "blob_area_ratio": by_name["blob_area_ratio"],
        },
    }


def decode_uploaded_image(uploaded_bytes: bytes) -> Any:
    """Decode uploaded PNG/JPG bytes into a BGR uint8 NumPy array."""
    import cv2
    import numpy as np

    arr = np.frombuffer(uploaded_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode the uploaded image. Try a PNG or JPG file.")
    return img


def read_local_crop(relative_path: str) -> Any:
    """Read a crop PNG referenced by data/crops.csv as a BGR image."""
    import cv2

    path = Path(relative_path)
    if not path.is_absolute():
        path = config.ROOT / path
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Crop image not found: {path}")
    return img

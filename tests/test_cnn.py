"""Tests for the optional CNN; PyTorch and OpenCV are skipped when absent."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import cnn, config


def _frames(rows: int = 12) -> pd.DataFrame:
    """A small crop table with alternating labels and grouped dates."""
    return pd.DataFrame(
        {
            "crop_path": [f"data/crops/crop_{index}.png" for index in range(rows)],
            "label": [index % 2 for index in range(rows)],
            "date": [f"2012-10-{index // 2 + 1:02d}" for index in range(rows)],
            "image_id": [f"image_{index // 2}" for index in range(rows)],
            "lot": ["pucpr"] * rows,
            "weather": ["sunny"] * rows,
        }
    )


def _write_crops(directory: Path, frame: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Write random PNG crops and point the frame at them."""
    import cv2

    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    frame = frame.copy()
    for index in frame.index:
        image = rng.integers(0, 256, (config.CROP_SIZE, config.CROP_SIZE, 3), np.uint8)
        path = directory / f"crop_{index}.png"
        cv2.imwrite(str(path), image)
        frame.at[index, "crop_path"] = str(path)
    return frame


def test_balanced_sample_caps_rows_and_keeps_classes_equal():
    frame = _frames(16).assign(label=[0] * 12 + [1] * 4)

    sample = cnn.balanced_sample(frame, max_rows=6)

    assert len(sample) == 6
    assert sample["label"].value_counts().to_dict() == {0: 3, 1: 3}


def test_balanced_sample_rejects_unusable_frames():
    frame = _frames(6)

    with pytest.raises(ValueError, match="crop_path"):
        cnn.balanced_sample(frame.drop(columns="crop_path"), max_rows=4)
    with pytest.raises(ValueError, match="only 0 and 1"):
        cnn.balanced_sample(frame.assign(label=2), max_rows=4)
    with pytest.raises(ValueError, match="room for both classes"):
        cnn.balanced_sample(frame, max_rows=1)
    with pytest.raises(ValueError, match="empty"):
        cnn.balanced_sample(frame.iloc[0:0], max_rows=4)


def test_split_train_validation_keeps_days_and_images_apart():
    pytest.importorskip("sklearn")
    frame = _frames(40)

    fit_df, validation_df = cnn.split_train_validation(frame)

    assert set(fit_df["date"]).isdisjoint(validation_df["date"])
    assert set(fit_df["image_id"]).isdisjoint(validation_df["image_id"])
    assert set(fit_df["label"]) == {0, 1}
    assert set(validation_df["label"]) == {0, 1}


def test_split_train_validation_needs_enough_dates():
    pytest.importorskip("sklearn")

    with pytest.raises(ValueError, match="distinct dates"):
        cnn.split_train_validation(_frames(4))


def test_build_model_maps_a_batch_to_one_logit_per_crop():
    torch = pytest.importorskip("torch")

    model = cnn.build_model()

    output = model(torch.zeros(4, 3, config.CROP_SIZE, config.CROP_SIZE))

    assert tuple(output.shape) == (4, 1)


def test_predict_cnn_returns_one_probability_per_row(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("cv2")

    frame = _write_crops(tmp_path, _frames(6))
    model = cnn.build_model()

    probabilities = cnn.predict_cnn(model, frame, batch_size=4)

    assert probabilities.shape == (6,)
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_load_crop_rejects_a_wrong_size(tmp_path):
    cv2 = pytest.importorskip("cv2")

    path = tmp_path / "small.png"
    cv2.imwrite(str(path), np.zeros((16, 16, 3), np.uint8))

    with pytest.raises(ValueError, match="expected crop shape"):
        cnn.load_crop({"crop_path": str(path)})


def test_train_cnn_runs_and_saves_loadable_weights(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("cv2")

    frame = _write_crops(tmp_path, _frames(16))
    train_df = frame.iloc[:12]
    validation_df = frame.iloc[12:]

    model, history = cnn.train_cnn(
        train_df,
        validation_df,
        epochs=1,
        batch_size=4,
        max_train_rows=8,
        patience=1,
        device="cpu",
        verbose=False,
    )

    assert list(history.columns) == [
        "epoch",
        "training_loss",
        "validation_loss",
        "training_accuracy",
        "validation_accuracy",
    ]
    assert len(history) == 1

    target = cnn.save_cnn(model, tmp_path / "cnn.pt")
    loaded = cnn.load_cnn(target, device="cpu")
    probabilities = cnn.predict_cnn(loaded, validation_df, batch_size=4, device="cpu")

    assert probabilities.shape == (len(validation_df),)


def test_load_cnn_fails_loudly_without_weights(tmp_path):
    pytest.importorskip("torch")

    with pytest.raises(FileNotFoundError, match="run notebook 07"):
        cnn.load_cnn(tmp_path / "missing.pt")

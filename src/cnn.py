"""Optional small CNN external test: raw 64x64 crops through the same R1-R4 splits.

PyTorch is not part of the classical pipeline, so it is imported lazily and the
module itself stays importable in CI. Install it with ``requirements-cnn.txt``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config

REQUIRED_COLUMNS = ("crop_path", "label")
CHANNELS = 3
POOL_FACTOR = 8  # three 2x2 max-pooling layers


def _torch() -> Any:
    """Import PyTorch lazily and explain the optional dependency when missing."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is not installed; install the optional CNN extra with "
            "`pip install -r requirements-cnn.txt`"
        ) from exc
    return torch


def _crop_path(value: Any) -> Path:
    """Resolve a crop path against the repo root when it is relative."""
    path = Path(str(value))
    return path if path.is_absolute() else config.ROOT / path


def validate_crop_frame(df: Any, name: str = "df") -> None:
    """Fail loudly if a crop table cannot be used for CNN training or scoring."""
    if not hasattr(df, "columns"):
        raise TypeError(f"{name} must be a pandas DataFrame")
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing column(s): {', '.join(missing)}")
    if df.empty:
        raise ValueError(f"{name} is empty")
    labels = np.asarray(df["label"])
    if not set(np.unique(labels).tolist()).issubset({0, 1}):
        raise ValueError(f"{name} labels must contain only 0 and 1")


def load_crop(row: Any) -> np.ndarray:
    """Read one PKLot crop as an RGB float32 array scaled to 0-1."""
    import cv2

    path = _crop_path(row["crop_path"])
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read crop image: {path}")
    expected = (config.CROP_SIZE, config.CROP_SIZE, CHANNELS)
    if image.shape != expected:
        raise ValueError(f"expected crop shape {expected}, got {image.shape}: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def balanced_sample(df: Any, max_rows: int, seed: int = config.SEED) -> Any:
    """Take an equal number of rows per class, capped at ``max_rows``.

    Use it on the training fold only; validation and test keep their natural
    class balance.
    """
    validate_crop_frame(df)
    if max_rows < 2:
        raise ValueError("max_rows must leave room for both classes")

    counts = df["label"].value_counts()
    per_class = min(max_rows // 2, int(counts.min()))
    rows = [
        df[df["label"] == label].sample(n=per_class, random_state=seed)
        for label in (0, 1)
    ]
    return pd.concat(rows).sort_index()


def split_train_validation(
    df: Any,
    *,
    n_splits: int = 5,
    seed: int = config.SEED,
) -> tuple[Any, Any]:
    """Split one training lot by date, keeping whole days on one side."""
    from sklearn.model_selection import StratifiedGroupKFold

    validate_crop_frame(df)
    if "date" not in df.columns:
        raise ValueError("df is missing the 'date' column needed for grouping")
    if "image_id" not in df.columns:
        raise ValueError("df is missing the 'image_id' column needed for leak checks")
    if df["date"].nunique() < n_splits:
        raise ValueError(f"need at least {n_splits} distinct dates for grouped validation")

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fit_indices, validation_indices = next(
        splitter.split(df, df["label"], groups=df["date"])
    )
    fit_df = df.iloc[fit_indices].copy()
    validation_df = df.iloc[validation_indices].copy()

    if set(fit_df["date"]) & set(validation_df["date"]):
        raise RuntimeError("date leakage between CNN training and validation")
    if set(fit_df["image_id"]) & set(validation_df["image_id"]):
        raise RuntimeError("source-image leakage between CNN training and validation")
    validate_crop_frame(fit_df, "fit_df")
    validate_crop_frame(validation_df, "validation_df")
    return fit_df, validation_df


def build_model(hidden_units: int = 64, dropout: float = 0.25) -> Any:
    """Build the three-block CNN; one logit per crop, trained with BCE loss."""
    _torch()
    from torch import nn

    if config.CROP_SIZE % POOL_FACTOR:
        raise ValueError(
            f"CROP_SIZE={config.CROP_SIZE} must be divisible by {POOL_FACTOR}"
        )
    if hidden_units < 1:
        raise ValueError("hidden_units must be positive")
    if not 0 <= dropout < 1:
        raise ValueError("dropout must be in [0, 1)")

    side = config.CROP_SIZE // POOL_FACTOR
    return nn.Sequential(
        nn.Conv2d(CHANNELS, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * side * side, hidden_units),
        nn.ReLU(),
        nn.Dropout(p=dropout),
        nn.Linear(hidden_units, 1),
    )


def _loader(
    rows: Any,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> Any:
    """Wrap crop rows in a DataLoader that decodes PNGs lazily."""
    torch = _torch()
    from torch.utils.data import DataLoader, Dataset

    frame = rows.reset_index(drop=True)

    class CropDataset(Dataset):
        def __len__(self) -> int:
            return len(frame)

        def __getitem__(self, index: int) -> tuple[Any, Any]:
            row = frame.iloc[index]
            image = load_crop(row)
            tensor = torch.from_numpy(image).permute(2, 0, 1)
            label = torch.tensor(float(row["label"]), dtype=torch.float32)
            return tensor, label

    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        CropDataset(),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
    )


def _device(name: str | None) -> Any:
    """Resolve the training device, defaulting to CUDA when it is available."""
    torch = _torch()
    if name is not None:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_cnn(
    train_df: Any,
    validation_df: Any,
    *,
    epochs: int = 8,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    max_train_rows: int = 12_000,
    patience: int = 3,
    device: str | None = None,
    seed: int = config.SEED,
    verbose: bool = True,
) -> tuple[Any, Any]:
    """Train the CNN on a balanced training fold and return ``(model, history)``."""
    torch = _torch()
    from torch import nn

    validate_crop_frame(train_df, "train_df")
    validate_crop_frame(validation_df, "validation_df")
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if patience < 1:
        raise ValueError("patience must be at least 1")
    for name, frame in (("train_df", train_df), ("validation_df", validation_df)):
        if set(frame["label"].unique()) != {0, 1}:
            raise ValueError(f"{name} must contain both classes 0 and 1")

    torch.manual_seed(seed)
    target_device = _device(device)
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    sample = balanced_sample(train_df, max_train_rows, seed=seed)
    train_loader = _loader(sample, batch_size=batch_size, shuffle=True, seed=seed)
    validation_loader = _loader(
        validation_df, batch_size=batch_size, shuffle=False, seed=seed
    )

    model = build_model().to(target_device)
    loss_function = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    def run_epoch(loader: Any, training: bool) -> tuple[float, float]:
        model.train(training)
        total_loss = 0.0
        total_correct = 0
        total_rows = 0
        for images, labels in loader:
            images, labels = images.to(target_device), labels.to(target_device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                logits = model(images).squeeze(1)
                loss = loss_function(logits, labels)
                if training:
                    loss.backward()
                    optimizer.step()
            predictions = (torch.sigmoid(logits) >= 0.5).to(labels.dtype)
            total_loss += float(loss.item()) * len(labels)
            total_correct += int((predictions == labels).sum().item())
            total_rows += len(labels)
        return total_loss / total_rows, total_correct / total_rows

    history = []
    best_loss = float("inf")
    best_state = None
    stale_epochs = 0
    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = run_epoch(train_loader, training=True)
        validation_loss, validation_accuracy = run_epoch(
            validation_loader, training=False
        )
        history.append(
            {
                "epoch": epoch,
                "training_loss": train_loss,
                "validation_loss": validation_loss,
                "training_accuracy": train_accuracy,
                "validation_accuracy": validation_accuracy,
            }
        )
        if verbose:
            print(
                f"epoch {epoch:02d}: train loss={train_loss:.4f}, "
                f"validation loss={validation_loss:.4f}, "
                f"train acc={train_accuracy:.4f}, validation acc={validation_accuracy:.4f}"
            )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                if verbose:
                    print(f"early stopping after epoch {epoch}")
                break

    if best_state is None:
        raise RuntimeError("training finished without a validation checkpoint")
    model.load_state_dict(best_state)
    model.to(target_device)
    return model, pd.DataFrame(history)


def predict_cnn(
    model: Any,
    df: Any,
    *,
    batch_size: int = 256,
    device: str | None = None,
) -> np.ndarray:
    """Return the occupied-class probability for every row of ``df``."""
    torch = _torch()

    validate_crop_frame(df)
    target_device = _device(device)
    loader = _loader(df, batch_size=batch_size, shuffle=False, seed=config.SEED)

    model.to(target_device)
    model.eval()
    probabilities = []
    with torch.no_grad():
        for images, _ in loader:
            logits = model(images.to(target_device)).squeeze(1)
            probabilities.extend(torch.sigmoid(logits).cpu().numpy().tolist())

    result = np.asarray(probabilities, dtype=np.float64)
    if result.shape != (len(df),):
        raise RuntimeError(f"expected {len(df)} predictions, got {result.size}")
    return result


def save_cnn(model: Any, path: str | Path | None = None) -> Path:
    """Save the CNN weights where ``load_cnn`` expects them by default."""
    torch = _torch()

    target = Path(path) if path is not None else config.CNN_MODEL_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), target)
    return target


def load_cnn(path: str | Path | None = None, device: str | None = None) -> Any:
    """Load saved CNN weights into a fresh model in evaluation mode."""
    torch = _torch()

    source = Path(path) if path is not None else config.CNN_MODEL_PATH
    if not source.is_file():
        raise FileNotFoundError(f"no CNN weights at {source}; run notebook 07 first")
    target_device = _device(device)
    model = build_model().to(target_device)
    model.load_state_dict(torch.load(source, map_location=target_device))
    model.eval()
    return model

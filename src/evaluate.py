"""Metrics, confusion matrix, per-lot/per-weather breakdown, count error."""

from __future__ import annotations

import csv
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import config

# Run names end up in filenames, so keep them boring.
NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
LABELS = (0, 1)
METRIC_FIELDS = ("group", "value", "n", "accuracy", "precision", "recall", "f1")
COUNT_FIELDS = ("image_id", "lot", "weather", "true_free", "pred_free", "abs_error")


def slug(text: str) -> str:
    """Turn a readable run label into a name that ``report()`` accepts."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip()).strip("_.")
    if not name:
        raise ValueError("text must contain at least one letter or digit")
    return name


def report(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    name: str,
    *,
    df: Any = None,
    out_dir: str | Path | None = None,
    save_figure: bool = True,
) -> dict:
    """Score predictions and save the confusion matrix and breakdown tables.

    Both arrays are per crop, aligned, with ``1 = occupied``. Pass the test crop
    table as ``df`` to add per-lot/per-weather scores and the per-image free-spot
    count error; its rows must be in the same order as the predictions. Outputs
    go under ``results/`` unless ``out_dir`` says otherwise.
    """
    true, pred = _check(y_true, y_pred, name)
    if df is not None:
        if len(df) != true.size:
            raise ValueError(f"df has {len(df)} rows but there are {true.size} predictions")
        missing = [column for column in ("image_id", "lot", "weather") if column not in df.columns]
        if missing:
            raise ValueError(f"df is missing column(s): {', '.join(missing)}")

    result = _metrics(true, pred)
    result["name"] = name
    result["figure"] = None

    base = Path(out_dir) if out_dir is not None else config.RESULTS
    if save_figure:
        figures = base / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        figure = figures / f"confusion_{name}.png"
        _save_confusion(result["confusion"], name, figure)
        result["figure"] = str(figure)

    if df is not None:
        result["by_lot"] = _breakdown(df, true, pred, "lot")
        result["by_weather"] = _breakdown(df, true, pred, "weather")
        mae, per_image = _count_error(df, true, pred)
        result["count"] = {"mae": float(mae), "images": len(per_image)}

        tables = base / "tables"
        tables.mkdir(parents=True, exist_ok=True)
        metrics_table = tables / f"metrics_{name}.csv"
        count_table = tables / f"count_error_{name}.csv"
        _write_metrics(metrics_table, result)
        _write_counts(count_table, per_image)
        result["metrics_table"] = str(metrics_table)
        result["count_table"] = str(count_table)

    return result


def _check(y_true: Any, y_pred: Any, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Validate the predictions and return them as 1-D integer arrays."""
    if not isinstance(name, str) or not NAME.match(name):
        raise ValueError(f"name must match {NAME.pattern}, got {name!r}")

    true = np.asarray(y_true)
    pred = np.asarray(y_pred)
    if true.ndim != 1 or pred.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional")
    if true.shape != pred.shape:
        raise ValueError(f"y_true and y_pred differ in length: {true.size} vs {pred.size}")
    if true.size == 0:
        raise ValueError("cannot score an empty prediction")

    for label, values in (("y_true", true), ("y_pred", pred)):
        if not np.isin(values, LABELS).all():
            found = sorted({str(value) for value in values.tolist()})
            raise ValueError(f"{label} must contain only 0/1, got {', '.join(found)}")
    return true.astype(int), pred.astype(int)


def _metrics(true: np.ndarray, pred: np.ndarray) -> dict:
    """Accuracy, precision, recall, F1 and the 2x2 confusion matrix."""
    tp = int(((true == 1) & (pred == 1)).sum())
    tn = int(((true == 0) & (pred == 0)).sum())
    fp = int(((true == 0) & (pred == 1)).sum())
    fn = int(((true == 1) & (pred == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "n": int(true.size),
        "accuracy": (tp + tn) / true.size,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        # rows are true not-occupied / occupied, columns are predicted.
        "confusion": [[tn, fp], [fn, tp]],
    }


def _breakdown(df: Any, true: np.ndarray, pred: np.ndarray, column: str) -> dict:
    """Score each value of ``column`` (a lot or a weather condition)."""
    values = np.asarray(df[column])
    scores = {}
    for value in sorted({str(item) for item in values.tolist()}):
        mask = np.asarray([str(item) == value for item in values.tolist()])
        scores[value] = _metrics(true[mask], pred[mask])
    return scores


def _count_error(df: Any, true: np.ndarray, pred: np.ndarray) -> tuple[float, list[dict]]:
    """Per-image free-spot counts and their mean absolute error."""
    grouped: dict[Any, dict] = {}
    for image, lot, weather, want, got in zip(
        df["image_id"], df["lot"], df["weather"], true, pred
    ):
        row = grouped.setdefault(
            image,
            {
                "image_id": image,
                "lot": lot,
                "weather": weather,
                "true_free": 0,
                "pred_free": 0,
            },
        )
        row["true_free"] += int(want == 0)
        row["pred_free"] += int(got == 0)

    rows = [grouped[key] for key in sorted(grouped, key=str)]
    for row in rows:
        row["abs_error"] = abs(row["pred_free"] - row["true_free"])
    mae = sum(row["abs_error"] for row in rows) / len(rows)
    return mae, rows


def _row(group: str, value: str, scores: dict) -> dict:
    """One CSV row, rounded for reading."""
    return {
        "group": group,
        "value": value,
        "n": scores["n"],
        "accuracy": round(scores["accuracy"], 4),
        "precision": round(scores["precision"], 4),
        "recall": round(scores["recall"], 4),
        "f1": round(scores["f1"], 4),
    }


def _write_metrics(path: Path, result: dict) -> None:
    """Write overall, per-lot and per-weather scores as one tidy table."""
    rows = [_row("overall", "all", result)]
    for label, key in (("lot", "by_lot"), ("weather", "by_weather")):
        for value, scores in result[key].items():
            rows.append(_row(label, value, scores))

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _write_counts(path: Path, rows: list[dict]) -> None:
    """Write the per-image free-spot comparison."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COUNT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _save_confusion(confusion: list[list[int]], name: str, path: Path) -> None:
    """Draw the 2x2 matrix with counts and shares, and save it as a PNG."""
    import matplotlib.pyplot as plt

    matrix = np.asarray(confusion)
    total = int(matrix.sum())
    peak = max(1, int(matrix.max()))

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=peak)
    for (row, column), value in np.ndenumerate(matrix):
        share = value / total if total else 0.0
        colour = "white" if value > peak / 2 else "black"
        ax.text(
            column,
            row,
            f"{value}\n{share:.1%}",
            ha="center",
            va="center",
            color=colour,
            fontsize=12,
        )

    ax.set_xticks([0, 1], ["not occupied", "occupied"])
    ax.set_yticks([0, 1], ["not occupied", "occupied"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(name)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

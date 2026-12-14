"""Tests for the metrics in src/evaluate.py.

The score, breakdown and count-error maths use numpy only, so CI runs them
without matplotlib. Only the figure test needs it, and skips where missing.
"""

import csv
from pathlib import Path

import pandas as pd
import pytest

from src import evaluate


def test_report_scores_a_mixed_dummy_predictor(tmp_path):
    result = evaluate.report(
        [0, 0, 1, 1, 0, 1],
        [0, 1, 1, 0, 0, 1],
        "mixed",
        out_dir=tmp_path,
        save_figure=False,
    )

    assert result["n"] == 6
    assert result["confusion"] == [[2, 1], [1, 2]]
    assert result["accuracy"] == pytest.approx(4 / 6)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["figure"] is None


def test_report_scores_a_perfect_predictor(tmp_path):
    result = evaluate.report(
        [0, 0, 1, 1], [0, 0, 1, 1], "perfect", out_dir=tmp_path, save_figure=False
    )

    assert result["confusion"] == [[2, 0], [0, 2]]
    assert result["accuracy"] == result["precision"] == result["recall"] == result["f1"] == 1.0


def test_report_scores_an_all_empty_predictor(tmp_path):
    result = evaluate.report(
        [0, 0, 1, 1], [0, 0, 0, 0], "empty", out_dir=tmp_path, save_figure=False
    )

    assert result["accuracy"] == 0.5
    assert result["precision"] == result["recall"] == result["f1"] == 0.0
    assert result["confusion"] == [[2, 0], [2, 0]]


def test_report_breaks_down_by_lot_and_weather_and_counts_free_spots(tmp_path):
    df = pd.DataFrame(
        {
            "image_id": ["a", "a", "b", "b"],
            "lot": ["pucpr", "pucpr", "ufpr04", "ufpr04"],
            "weather": ["sunny", "rainy", "sunny", "sunny"],
        }
    )

    result = evaluate.report(
        [0, 1, 0, 0], [0, 1, 1, 0], "breakdown", df=df, out_dir=tmp_path, save_figure=False
    )

    assert result["accuracy"] == 0.75
    assert result["precision"] == 0.5
    assert result["recall"] == 1.0
    assert result["by_lot"]["pucpr"]["f1"] == 1.0
    assert result["by_lot"]["ufpr04"]["accuracy"] == 0.5
    assert result["by_weather"]["sunny"]["n"] == 3
    assert result["by_weather"]["sunny"]["precision"] == 0.0
    assert result["count"] == {"mae": 0.5, "images": 2}

    metrics = _rows(result["metrics_table"])
    assert [(row["group"], row["value"]) for row in metrics] == [
        ("overall", "all"),
        ("lot", "pucpr"),
        ("lot", "ufpr04"),
        ("weather", "rainy"),
        ("weather", "sunny"),
    ]
    counts = _rows(result["count_table"])
    assert [(row["image_id"], row["true_free"], row["pred_free"]) for row in counts] == [
        ("a", "1", "1"),
        ("b", "2", "1"),
    ]
    assert [row["abs_error"] for row in counts] == ["0", "1"]


def test_report_rejects_unusable_input(tmp_path):
    with pytest.raises(ValueError, match="differ in length"):
        evaluate.report([0, 1], [0], "unit", out_dir=tmp_path, save_figure=False)
    with pytest.raises(ValueError, match="only 0/1"):
        evaluate.report([0, 2], [0, 1], "unit", out_dir=tmp_path, save_figure=False)
    with pytest.raises(ValueError, match="empty"):
        evaluate.report([], [], "unit", out_dir=tmp_path, save_figure=False)
    with pytest.raises(ValueError, match="one-dimensional"):
        evaluate.report([[0, 1]], [[0, 1]], "unit", out_dir=tmp_path, save_figure=False)
    with pytest.raises(ValueError, match="name must match"):
        evaluate.report([0, 1], [0, 1], "not a filename", out_dir=tmp_path, save_figure=False)


def test_report_rejects_a_mismatched_or_incomplete_frame(tmp_path):
    short = pd.DataFrame({"image_id": ["a"], "lot": ["pucpr"], "weather": ["sunny"]})
    with pytest.raises(ValueError, match="1 rows but there are 2 predictions"):
        evaluate.report([0, 1], [0, 1], "unit", df=short, out_dir=tmp_path, save_figure=False)

    incomplete = pd.DataFrame({"image_id": ["a", "b"], "lot": ["pucpr", "pucpr"]})
    with pytest.raises(ValueError, match="weather"):
        evaluate.report([0, 1], [0, 1], "unit", df=incomplete, out_dir=tmp_path, save_figure=False)


def test_report_saves_the_confusion_matrix(tmp_path):
    pytest.importorskip("matplotlib")

    result = evaluate.report([0, 0, 1, 1], [0, 1, 1, 1], "figure", out_dir=tmp_path)

    path = Path(result["figure"])
    assert path == tmp_path / "figures" / "confusion_figure.png"
    assert path.exists() and path.stat().st_size > 0


def _rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_slug_turns_readable_labels_into_report_names():
    assert evaluate.slug("E1 R1 edge-density threshold") == "E1_R1_edge-density_threshold"
    assert evaluate.slug("R1 RBF SVC (tuned)") == "R1_RBF_SVC_tuned"
    assert evaluate.slug("  already_safe-1.0  ") == "already_safe-1.0"

    with pytest.raises(ValueError, match="letter or digit"):
        evaluate.slug("  ()  ")
    with pytest.raises(TypeError, match="string"):
        evaluate.slug(None)

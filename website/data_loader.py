"""Read-only data loaders for committed tables and figures in results/."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

DEMO_IMAGES: dict[str, dict[str, str]] = {
    "PUCPR": {
        "lot": "pucpr",
        "image_id": "2012-09-21_14_45_32.jpg",
        "figure": "demo_pucpr_2012-09-21_14_45_32.png",
        "note": "Sunny afternoon frame from PUCPR (overhead angle).",
    },
    "UFPR04": {
        "lot": "ufpr04",
        "image_id": "2013-01-22_08_10_03.jpg",
        "figure": "demo_ufpr04_2013-01-22_08_10_03.png",
        "note": "Morning frame from UFPR04 (steep angled lot view).",
    },
    "UFPR05": {
        "lot": "ufpr05",
        "image_id": "2013-03-11_06_40_00.jpg",
        "figure": "demo_ufpr05_2013-03-11_06_40_00.png",
        "note": "Early morning frame from UFPR05 (long low-angle shadows).",
    },
}

CONFUSION_MAP: dict[tuple[str, str], str] = {
    ("E1", "R1"): "confusion_R1_E1_edge_threshold.png",
    ("E1", "R2"): "confusion_R2_E1_edge_threshold.png",
    ("E1", "R3"): "confusion_R3_E1_edge_threshold.png",
    ("E1", "R4"): "confusion_R4_E1_edge_threshold.png",
    ("E1", "R5"): "confusion_E1_R5_threshold_baseline.png",
    ("E2", "R1"): "confusion_R1_E2_LBP_SVM.png",
    ("E3", "R1"): "confusion_R1_E3_HOG_SVM.png",
    ("E4", "R1"): "confusion_R1_cross-lot_RBF_SVM.png",
    ("E4", "R2"): "confusion_R2_cross-lot_RBF_SVM.png",
    ("E4", "R3"): "confusion_R3_cross-lot_RBF_SVM.png",
    ("E4", "R4"): "confusion_R4_cross-lot_RBF_SVM.png",
    ("E4", "R5"): "confusion_E4_R5_in-lot_RBF_SVM.png",
    ("E6", "R1"): "confusion_E6_R1_random_forest.png",
    ("E6", "R2"): "confusion_E6_R2_random_forest.png",
    ("E6", "R3"): "confusion_E6_R3_random_forest.png",
    ("E6", "R4"): "confusion_E6_R4_random_forest.png",
    ("E6", "R5"): "confusion_E6_R5_in-lot_random_forest.png",
}


def figure_path(filename: str) -> Path | None:
    """Return the path to a committed figure if it exists."""
    path = FIGURES / filename
    return path if path.is_file() else None


@st.cache_data(show_spinner=False)
def load_csv(filename: str) -> pd.DataFrame | None:
    """Load a CSV table from results/tables/ if present."""
    path = TABLES / filename
    if not path.is_file():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def build_summary_table() -> pd.DataFrame:
    """Assemble the E1-E6 x R1-R5 occupied-class F1 matrix from CSVs."""
    columns = ["ID", "Features", "Classifier", "CLAHE", "R1", "R2", "R3", "R4", "R5"]
    rows: list[dict[str, Any]] = [
        {"ID": "E1", "Features": "Edge density (1)", "Classifier": "Threshold", "CLAHE": "Yes"},
        {"ID": "E2", "Features": "LBP (10)", "Classifier": "SVM", "CLAHE": "Yes"},
        {"ID": "E3", "Features": "HOG (324)", "Classifier": "SVM", "CLAHE": "Yes"},
        {"ID": "E4", "Features": "All features (341)", "Classifier": "RBF SVM", "CLAHE": "Yes"},
        {"ID": "E5", "Features": "All features (341)", "Classifier": "RBF SVM", "CLAHE": "No"},
        {"ID": "E6", "Features": "All features (341)", "Classifier": "Random Forest", "CLAHE": "Yes"},
    ]
    by_id = {row["ID"]: row for row in rows}

    # E1 from error_analysis_metrics.csv or metrics_E1_*
    ea = load_csv("error_analysis_metrics.csv")
    if ea is not None and {"model", "run", "f1_occupied"}.issubset(ea.columns):
        for _, r in ea[ea["model"].str.contains("E1", na=False)].iterrows():
            by_id["E1"][r["run"]] = float(r["f1_occupied"])
    else:
        m_e1_r1 = load_csv("metrics_E1_R1_edge-density_threshold.csv")
        if m_e1_r1 is not None and "f1_occupied" in m_e1_r1.columns:
            by_id["E1"]["R1"] = float(m_e1_r1["f1_occupied"].iloc[0])

    # E2, E3 (R1 only)
    fs = load_csv("r1_feature_sets.csv")
    if fs is not None:
        for _, r in fs.iterrows():
            exp = str(r["experiment"])
            if exp.startswith("E2"):
                by_id["E2"]["R1"] = float(r["f1_occupied"])
            elif exp.startswith("E3"):
                by_id["E3"]["R1"] = float(r["f1_occupied"])

    # E4 cross-lot
    svm = load_csv("svm_cross_lot.csv")
    if svm is not None:
        for _, r in svm.iterrows():
            by_id["E4"][str(r["run"])] = float(r["f1_occupied"])

    # E5 no-CLAHE ablation
    e5 = load_csv("e5_clahe_ablation.csv")
    if e5 is not None:
        for _, r in e5.iterrows():
            by_id["E5"][str(r["run"])] = float(r["no_clahe_f1_occupied"])

    # E6 Random Forest cross-lot
    e6 = load_csv("e6_random_forest_cross_lot.csv")
    if e6 is not None:
        for _, r in e6.iterrows():
            by_id["E6"][str(r["run"])] = float(r["f1_occupied"])

    # R5 in-lot check (E1, E4, E6)
    r5 = load_csv("r5_in_lot.csv")
    if r5 is not None:
        for _, r in r5.iterrows():
            exp = str(r["experiment"])
            if exp.startswith("E1"):
                by_id["E1"]["R5"] = float(r["f1_occupied"])
            elif exp.startswith("E4"):
                by_id["E4"]["R5"] = float(r["f1_occupied"])
            elif exp.startswith("E6"):
                by_id["E6"]["R5"] = float(r["f1_occupied"])

    return pd.DataFrame(rows, columns=columns)


@st.cache_data(show_spinner=False)
def headline_metrics() -> dict[str, float | int]:
    """Compute hero KPI values directly from committed CSVs."""
    summary = build_summary_table()
    class_bal = load_csv("crops_full_class_balance.csv")
    e5 = load_csv("e5_clahe_ablation.csv")

    def _mean(exp_id: str) -> float:
        row = summary.loc[summary["ID"] == exp_id, ["R1", "R2", "R3", "R4"]]
        return float(row.iloc[0].dropna().mean()) if not row.empty else 0.0

    def _val(exp_id: str, run: str) -> float:
        row = summary.loc[summary["ID"] == exp_id, run]
        return float(row.iloc[0]) if not row.empty and pd.notna(row.iloc[0]) else 0.0

    total_crops = int(class_bal["count"].sum()) if class_bal is not None else 0
    clahe_delta = (
        float(e5["f1_change_no_clahe_minus_clahe"].mean()) if e5 is not None else 0.0
    )

    return {
        "e4_mean_f1": _mean("E4"),
        "e4_r4_f1": _val("E4", "R4"),
        "e5_mean_f1": _mean("E5"),
        "e5_delta": clahe_delta,
        "e4_r5_f1": _val("E4", "R5"),
        "e6_r5_f1": _val("E6", "R5"),
        "e1_r5_f1": _val("E1", "R5"),
        "total_crops": total_crops,
    }


@st.cache_data(show_spinner=False)
def load_demo_counts(image_id: str) -> pd.DataFrame:
    """Collect measured true_free / pred_free / abs_error rows for one demo image."""
    records: list[dict[str, Any]] = []
    sources = [
        ("E1 Threshold (R1)", "count_error_E1_R1_edge-density_threshold.csv"),
        ("E4 / E5 CLAHE SVM (R1)", "count_error_E5_R1_CLAHE_reference.csv"),
        ("E5 No-CLAHE SVM (R1)", "count_error_E5_R1_no_CLAHE.csv"),
        ("E4 / E5 CLAHE SVM (R2)", "count_error_E5_R2_CLAHE_reference.csv"),
        ("E5 No-CLAHE SVM (R2)", "count_error_E5_R2_no_CLAHE.csv"),
        ("E4 / E5 CLAHE SVM (R3)", "count_error_E5_R3_CLAHE_reference.csv"),
        ("E5 No-CLAHE SVM (R3)", "count_error_E5_R3_no_CLAHE.csv"),
        ("E4 / E5 CLAHE SVM (R4)", "count_error_E5_R4_CLAHE_reference.csv"),
        ("E5 No-CLAHE SVM (R4)", "count_error_E5_R4_no_CLAHE.csv"),
        ("E6 Random Forest (R1)", "count_error_E6_R1_random_forest.csv"),
        ("E6 Random Forest (R2)", "count_error_E6_R2_random_forest.csv"),
        ("E6 Random Forest (R3)", "count_error_E6_R3_random_forest.csv"),
        ("E6 Random Forest (R4)", "count_error_E6_R4_random_forest.csv"),
    ]
    for label, filename in sources:
        df = load_csv(filename)
        if df is None or "image_id" not in df.columns:
            continue
        match = df[df["image_id"] == image_id]
        if not match.empty:
            r = match.iloc[0]
            records.append(
                {
                    "Run / Model": label,
                    "Lot": str(r["lot"]),
                    "Weather": str(r["weather"]),
                    "True Free": int(r["true_free"]),
                    "Pred Free": int(r["pred_free"]),
                    "Abs Error": int(r["abs_error"]),
                }
            )
    return pd.DataFrame(records)


def load_run_metrics(experiment: str, run: str) -> dict[str, Any] | None:
    """Return a metric dictionary for a single (experiment, run) pair."""
    if experiment == "E4" and run in {"R1", "R2", "R3", "R4"}:
        df = load_csv("svm_cross_lot.csv")
        if df is not None:
            m = df[df["run"] == run]
            if not m.empty:
                return m.iloc[0].to_dict()
    if experiment == "E5" and run in {"R1", "R2", "R3", "R4"}:
        df = load_csv("e5_clahe_ablation.csv")
        if df is not None:
            m = df[df["run"] == run]
            if not m.empty:
                r = m.iloc[0]
                return {
                    "accuracy": r["no_clahe_accuracy"],
                    "precision_occupied": r["no_clahe_precision_occupied"],
                    "recall_occupied": r["no_clahe_recall_occupied"],
                    "f1_occupied": r["no_clahe_f1_occupied"],
                    "free_count_mae": r["no_clahe_free_count_mae"],
                }
    if experiment == "E6" and run in {"R1", "R2", "R3", "R4"}:
        df = load_csv("e6_random_forest_cross_lot.csv")
        if df is not None:
            m = df[df["run"] == run]
            if not m.empty:
                return m.iloc[0].to_dict()
    if experiment in {"E2", "E3"} and run == "R1":
        df = load_csv("r1_feature_sets.csv")
        if df is not None:
            m = df[df["experiment"].str.startswith(experiment)]
            if not m.empty:
                return m.iloc[0].to_dict()
    if experiment == "E1" and run in {"R1", "R2", "R3", "R4"}:
        df = load_csv("error_analysis_metrics.csv")
        if df is not None:
            m = df[df["model"].str.contains("E1", na=False) & (df["run"] == run)]
            if not m.empty:
                return m.iloc[0].to_dict()
    if run == "R5" and experiment in {"E1", "E4", "E6"}:
        df = load_csv("r5_in_lot.csv")
        if df is not None:
            m = df[df["experiment"].str.startswith(experiment)]
            if not m.empty:
                return m.iloc[0].to_dict()
    return None

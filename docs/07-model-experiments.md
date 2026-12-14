# B7: CLAHE ablation and Random Forest

This page records the E5/E6 implementation in [`notebooks/04_svm_and_cross_lot.ipynb`](../notebooks/04_svm_and_cross_lot.ipynb). The experiments use the project's existing crop features, R1-R4 cross-lot splits and `src.evaluate.report()` metrics. They do not change E1-E4.

## E5: CLAHE ablation

E5 compares the A5 CLAHE crops (`data/crops.csv`) with their unenhanced twins (`data/crops_no_clahe.csv`). Before extracting features, the notebook checks that both tables have the same columns and row order after excluding `crop_path`, and that labels and feature-matrix rows align. Thus every pair uses the same source frame, spot, label, train/test assignment and feature definitions; only crop enhancement differs.

For each R1-R4 run:

1. Split using `data.get_run()`; no image crosses the training/test boundary.
2. Select the same deterministic, class-balanced training sample (up to 15,000 rows) as the SVM experiment.
3. Tune the SVM's `C` and `gamma` using only the CLAHE training sample, five-fold `GroupKFold` grouped by date, and F1.
4. Fit both conditions using those same selected hyperparameters. Each condition's `StandardScaler` is fit on its training features only.
5. Score the untouched test lot with accuracy, occupied-class precision/recall/F1, confusion matrix, lot/weather breakdown and per-image free-space count MAE.

The existing SVM search grid is `C = [0.1, 1, 10, 100]`, `gamma = ["scale", 0.01, 0.001]`, with an RBF kernel and `class_weight="balanced"`. The paired hyperparameters keep the classifier configuration constant; no test rows are used for tuning or preprocessing.

When run successfully, E5 writes:

- `results/tables/e5_clahe_ablation.csv`: one row per run, both conditions' metrics, selected SVM parameters and signed differences (`no CLAHE - CLAHE`).
- `results/tables/metrics_E5_*.csv` and `count_error_E5_*.csv`: detailed metrics for each paired condition.
- `results/figures/e5_clahe_ablation.png`: held-out occupied-class F1 comparison by run.

## E6: Random Forest

E6 uses the same CLAHE feature matrix and R1-R4 splits. It selects the deterministic balanced training-only sample used by E4 and tunes a `RandomForestClassifier` with five-fold `GroupKFold` grouped by training date. The test lot is not passed to fitting or tuning. The classifier uses `class_weight="balanced"` and `random_state=config.SEED`; its search grid is:

| Parameter | Values |
|---|---|
| `n_estimators` | 100, 200 |
| `max_depth` | `None`, 20 |
| `min_samples_split` | 2, 5 |
| `min_samples_leaf` | 1, 2 |

E6 evaluates the best grouped-CV estimator using the same metrics as E4, and compares each run's F1 with the saved E4 cross-lot results. Feature importance values are checked against the canonical 341 names in `src.features.FEATURE_NAMES`, ranked per run, and written to CSV. The figure plots the top 20 mean importances across R1-R4 with run-to-run standard deviations. Impurity-based importance describes how the fitted forest uses splits; it is not causal evidence.

When run successfully, E6 writes:

- `results/tables/e6_random_forest_cross_lot.csv`: RF metrics, grouped-CV configuration/results and per-run E4 SVM F1 comparisons.
- `results/tables/e6_feature_importance.csv`: every feature's exact name, rank and importance for each run.
- `results/tables/metrics_E6_*.csv`, `count_error_E6_*.csv` and `confusion_E6_*.png`: detailed test-set evaluation.
- `results/figures/e6_feature_importance.png`: readable top-feature comparison across the run models.

## Measured status and limitations

The existing E4 cross-lot SVM F1 values in `results/tables/svm_cross_lot.csv` are R1 **0.8529**, R2 **0.7568**, R3 **0.5832**, and R4 **0.9398**. They are the reference values only; they do not establish an E5 or E6 result.

In the current checkout, `data/crops.csv`, `data/crops_no_clahe.csv`, and their referenced PNG files are absent. The hand-off counts in [`HANDOFF.md`](HANDOFF.md) are historical metadata, not crop pixels that can be used to fit or evaluate models. Therefore E5/E6 have not been executed here, no new metrics or feature ranking are reported, and the README result cells remain blank. Restore the exact A5 crop sets and rerun notebook 04 from the beginning before drawing conclusions. Do not copy estimates into the result tables.

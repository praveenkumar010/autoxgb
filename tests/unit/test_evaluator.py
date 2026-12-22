"""Unit tests for ModelEvaluator."""

import numpy as np
import pandas as pd
import pytest

from autoxgb.validation.evaluator import ModelEvaluator, calibration_report, gains_table


def test_evaluator_classification_metrics():
    """Test classification metrics calculation."""
    y_true = np.array([0, 1, 1, 0, 1, 0, 1, 0])
    y_pred = np.array([0, 1, 1, 0, 0, 0, 1, 1])
    y_pred_proba = np.array(
        [
            [0.9, 0.1],
            [0.2, 0.8],
            [0.3, 0.7],
            [0.8, 0.2],
            [0.6, 0.4],
            [0.7, 0.3],
            [0.1, 0.9],
            [0.4, 0.6],
        ]
    )

    evaluator = ModelEvaluator(task="classification")
    metrics = evaluator.evaluate(y_true, y_pred, y_pred_proba)

    # Check all expected metrics exist
    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1_score" in metrics
    assert "roc_auc" in metrics

    # Check values are in valid range
    for metric_name, value in metrics.items():
        if metric_name in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
            assert 0.0 <= value <= 1.0


@pytest.mark.parametrize("task", ["classification", "auto"])
@pytest.mark.parametrize("labels", [[0, 1], ["no", "yes"]])
def test_binary_class_labels(task, labels):
    classes = np.array(labels)
    y_true = classes[[0, 1, 0, 1]]
    y_pred = classes[[0, 1, 1, 1]]
    scores = np.array([0.1, 0.9, 0.6, 0.8])

    metrics = ModelEvaluator(task).evaluate(y_true, y_pred, scores)

    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == pytest.approx(0.8)
    assert metrics["roc_auc"] == 1.0
    assert metrics["ks_statistic"] == 1.0


def test_evaluator_regression_metrics():
    """Test regression metrics calculation."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.1, 2.2, 2.8, 4.3, 4.9])

    evaluator = ModelEvaluator(task="regression")
    metrics = evaluator.evaluate(y_true, y_pred)

    # Check all expected metrics exist
    assert "mae" in metrics
    assert "mse" in metrics
    assert "rmse" in metrics
    assert "r2" in metrics
    assert metrics["r2_score"] == metrics["r2"]

    # Check MAE is positive
    assert metrics["mae"] > 0.0

    # Check RMSE >= MAE
    assert metrics["rmse"] >= metrics["mae"]

    # Check R² is reasonable
    assert -1.0 <= metrics["r2"] <= 1.0


def test_evaluator_regression_mape_omitted_when_actual_is_zero():
    """MAPE is undefined when an actual value is 0, so it is left out."""
    evaluator = ModelEvaluator(task="regression")
    metrics = evaluator.evaluate(np.array([0.0, 10.0, 20.0]), np.array([1.0, 10.0, 20.0]))

    assert "mape" not in metrics
    assert "MAPE" not in evaluator.generate_report()


def test_evaluator_regression_mape_present_without_zero_actuals():
    """Without zero actuals, MAPE is reported and finite."""
    evaluator = ModelEvaluator(task="regression")
    metrics = evaluator.evaluate(np.array([10.0, 20.0, 30.0]), np.array([11.0, 19.0, 30.0]))

    assert "mape" in metrics
    assert np.isfinite(metrics["mape"])


def test_evaluator_auto_task_detection():
    """Test automatic task type detection."""
    # Classification data (integers, limited unique values)
    y_class = np.array([0, 1, 0, 1, 1, 0])
    y_pred_class = np.array([0, 1, 1, 1, 1, 0])

    evaluator_auto = ModelEvaluator(task="auto")
    metrics_class = evaluator_auto.evaluate(y_class, y_pred_class)

    # Should detect classification
    assert "accuracy" in metrics_class

    # Regression data (continuous values)
    y_reg = np.array([1.5, 2.3, 3.7, 4.1, 5.9])
    y_pred_reg = np.array([1.6, 2.1, 3.9, 4.0, 5.8])

    evaluator_auto2 = ModelEvaluator(task="auto")
    metrics_reg = evaluator_auto2.evaluate(y_reg, y_pred_reg)

    # Should detect regression
    assert "mae" in metrics_reg
    assert "accuracy" not in metrics_reg


def test_evaluator_perfect_predictions():
    """Test metrics with perfect predictions."""
    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 0, 1])

    evaluator = ModelEvaluator(task="classification")
    metrics = evaluator.evaluate(y_true, y_pred)

    # Perfect predictions should give 1.0 for all metrics
    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == 1.0


def test_evaluator_generate_report():
    """Test report generation."""
    y_true = np.array([0, 1, 1, 0, 1, 0])
    y_pred = np.array([0, 1, 1, 0, 0, 0])

    evaluator = ModelEvaluator(task="classification")
    evaluator.evaluate(y_true, y_pred)

    report = evaluator.generate_report()

    # Check report content
    assert "Classification" in report
    assert "Accuracy" in report
    assert "Precision" in report
    assert "F1 Score" in report


def test_evaluator_multiclass_classification():
    """Test multiclass classification metrics."""
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 0, 2, 2, 0, 1, 1])
    y_pred_proba = np.random.rand(9, 3)
    y_pred_proba = y_pred_proba / y_pred_proba.sum(axis=1, keepdims=True)

    evaluator = ModelEvaluator(task="classification")
    metrics = evaluator.evaluate(y_true, y_pred, y_pred_proba)

    # Should work for multiclass
    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1_score" in metrics


def test_evaluator_report_before_evaluate_raises_error():
    """Test that generating report before evaluation raises error."""
    evaluator = ModelEvaluator()

    with pytest.raises(ValueError, match="No metrics calculated"):
        evaluator.generate_report()


@pytest.mark.parametrize(
    ("y_true", "scores", "expected_auc", "expected_gini", "expected_ks"),
    [
        # Siddiqi, Credit Risk Scorecards (Wiley, 2006); Thomas et al., Credit Scoring (SIAM, 2002):
        # Gini = 2 * AUC - 1; KS = max_t |TPR(t) - FPR(t)| = ks_2samp(scores[y==1], scores[y==0]).statistic
        ([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], 0.75, 0.50, 0.50),
        (
            [0, 0, 0, 0, 1, 0, 1, 1, 1, 1],
            [0.05, 0.1, 0.2, 0.3, 0.35, 0.4, 0.6, 0.7, 0.8, 0.9],
            0.96,
            0.92,
            0.80,
        ),
    ],
)
def test_evaluator_binary_gini_and_ks_reference_cases(
    y_true, scores, expected_auc, expected_gini, expected_ks
):
    from scipy.stats import ks_2samp

    y_arr = np.array(y_true)
    score_arr = np.array(scores)
    y_pred = (score_arr >= 0.5).astype(int)

    evaluator = ModelEvaluator(task="classification")
    metrics = evaluator.evaluate(y_arr, y_pred, score_arr)

    assert metrics["roc_auc"] == pytest.approx(expected_auc, abs=1e-9)
    assert metrics["gini_coefficient"] == pytest.approx(expected_gini, abs=1e-9)
    assert metrics["ks_statistic"] == pytest.approx(expected_ks, abs=1e-9)
    assert metrics["ks_statistic"] == pytest.approx(
        ks_2samp(score_arr[y_arr == 1], score_arr[y_arr == 0]).statistic, abs=1e-9
    )


def test_evaluator_multiclass_omits_gini_and_ks():
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 0, 1, 2])
    proba = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
        ]
    )
    metrics = ModelEvaluator(task="classification").evaluate(y_true, y_pred, proba)
    assert "gini_coefficient" not in metrics
    assert "ks_statistic" not in metrics


def test_gains_table_at_holdout_cutoffs():
    # At the maximum separation, 8/10 positives and 2/10 negatives are
    # captured by the first band. The input order must not determine the bands.
    y = np.array([0, 0] + [1] * 8 + [0] * 8 + [1, 1])
    scores = np.linspace(0.95, 0.05, 20)
    table = gains_table(y[::-1], scores[::-1])
    assert table["band"].tolist() == [1, 2]
    assert table["count"].tolist() == [10, 10]
    assert table["bads"].tolist() == [8, 2]
    assert table["mean_score"].tolist() == pytest.approx(
        [np.sort(scores)[-10:].mean(), np.sort(scores)[:10].mean()]
    )
    assert table["bad_rate"].tolist() == pytest.approx([0.8, 0.2])
    assert table["cum_bads_pct"].tolist() == pytest.approx([80, 100])
    assert table["cum_goods_pct"].tolist() == pytest.approx([20, 100])
    assert table["ks"].tolist() == pytest.approx([0.6, 0])
    metrics = ModelEvaluator().evaluate(y, scores >= 0.5, scores)
    assert table["ks"].max() == pytest.approx(metrics["ks_statistic"])

    # The peak may fall inside a band rather than at its boundary.
    alternating = np.tile([1, 0], 10)
    metrics = ModelEvaluator().evaluate(alternating, scores >= 0.5, scores)
    assert metrics["ks_statistic"] == pytest.approx(0.1)
    assert gains_table(alternating, scores)["ks"].max() == 0


def test_gains_table_keeps_ties_together_and_merges_sparse_bands():
    scores = np.repeat([0.9, 0.5, 0.1], [13, 4, 13])
    y = np.arange(30) % 2
    table = gains_table(y, scores)
    assert table["count"].sum() == 30
    assert table["count"].min() >= 10
    assert table["bads"].sum() == 15
    assert table["min_score"].iloc[0] > table["max_score"].iloc[1]
    assert table.equals(gains_table(y[::-1], scores[::-1]))
    assert gains_table(y, np.ones(30))["count"].tolist() == [30]
    assert gains_table(y[:7], scores[:7])["count"].tolist() == [7]
    assert len(gains_table(y, np.linspace(0, 1, 30), n_bands=2)) == 2


@pytest.mark.parametrize("label", [0, 1])
def test_gains_table_single_class_preserves_counts_without_inventing_ks(label):
    table = gains_table(np.full(20, label), np.linspace(0, 1, 20))
    assert table["bads"].sum() == label * 20
    assert table["ks"].isna().all()
    missing = "cum_goods_pct" if label else "cum_bads_pct"
    assert table[missing].isna().all()


def test_gains_table_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="equally sized"):
        gains_table(np.array([0, 1]), np.array([0.2]))
    with pytest.raises(ValueError, match="finite scores"):
        gains_table(np.array([0, 1]), np.array([0.2, np.nan]))
    with pytest.raises(ValueError, match="binary labels"):
        gains_table(np.array([0, 2]), np.array([0.2, 0.8]))
    with pytest.raises(ValueError, match="positive integer"):
        gains_table(np.array([0, 1]), np.array([0.2, 0.8]), n_bands=0)


def test_alert_budgets_use_highest_scores_and_keep_ties():
    from autoxgb.validation.evaluator import alert_budget_metrics

    scores = np.linspace(0.01, 0.4, 100)
    labels = np.zeros(100, dtype=int)
    labels[[-1, -3, -10, -35]] = 1
    metrics = alert_budget_metrics(labels, scores)
    assert metrics["precision_at_1pct"] == 1
    assert metrics["recall_at_1pct"] == 0.25
    assert metrics["precision_at_2pct"] == 0.5
    assert metrics["recall_at_2pct"] == 0.25
    assert metrics["precision_at_5pct"] == 0.4
    assert metrics["recall_at_5pct"] == 0.5
    assert metrics == alert_budget_metrics(labels[::-1], scores[::-1])

    scores[-3:] = 0.4
    tied = alert_budget_metrics(labels, scores)
    assert tied["precision_at_2pct"] == pytest.approx(2 / 3)
    assert tied["recall_at_2pct"] == 0.5
    assert tied["alert_rate_at_2pct"] == 0.03


def test_alert_budgets_on_small_holdouts_without_positives():
    from autoxgb.validation.evaluator import alert_budget_metrics

    metrics = alert_budget_metrics(np.zeros(3), np.array([0.4, 0.2, 0.1]))
    assert metrics["precision_at_1pct"] == 0
    assert metrics["recall_at_1pct"] == 0
    assert metrics["alert_rate_at_1pct"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="finite"):
        alert_budget_metrics(np.array([1, 0]), np.array([0.1, np.nan]))


def _bands(rows):
    return pd.DataFrame(rows, columns=["count", "mean_score", "bad_rate"])


def test_calibration_report_gives_expected_and_maximum_calibration_error():
    # #379: two bands of 50 rows, each 0.1 off, so ECE and MCE are both 0.1
    bands = _bands([(50, 0.2, 0.3), (50, 0.8, 0.7)])
    report = calibration_report(np.array([0, 1]), np.array([0.2, 0.8]), bands)
    assert report["ece"] == pytest.approx(0.1)
    assert report["mce"] == pytest.approx(0.1)
    assert isinstance(report["ece"], float) and isinstance(report["mce"], float)


def test_calibration_report_accepts_lists_like_arrays():
    y = np.array([0, 1])
    scores = np.array([0.25, 0.75])
    bands = gains_table(y, scores)

    report = calibration_report(y.tolist(), scores.tolist(), bands)
    assert report == calibration_report(y, scores, bands)
    assert report["brier_score"] == pytest.approx(0.0625)


@pytest.mark.parametrize(
    "y, scores, message",
    [
        ([0, 1], [[0.25], [0.75]], "equally sized"),
        ([0, 1], [0.25], "equally sized"),
        ([], [], "non-empty"),
        ([0, 2], [0.25, 0.75], "binary labels"),
        ([0, 1], [0.25, np.nan], "finite scores"),
    ],
)
def test_calibration_report_rejects_invalid_inputs(y, scores, message):
    bands = gains_table(np.array([0, 1]), np.array([0.25, 0.75]))
    with pytest.raises(ValueError, match=message):
        calibration_report(np.asarray(y), np.asarray(scores), bands)


def test_ece_weights_the_gaps_by_band_count_and_mce_takes_the_largest():
    bands = _bands([(30, 0.5, 0.4), (10, 0.9, 0.5)])
    report = calibration_report(np.array([0, 1]), np.array([0.5, 0.9]), bands)
    assert report["ece"] == pytest.approx((30 * 0.1 + 10 * 0.4) / 40)
    assert report["mce"] == pytest.approx(0.4)


def test_empty_bands_are_left_out_of_ece_and_mce():
    bands = _bands([(0, 0.9, np.nan), (40, 0.3, 0.25)])
    report = calibration_report(np.array([0, 1]), np.array([0.3, 0.3]), bands)
    assert report["ece"] == pytest.approx(0.05)
    assert report["mce"] == pytest.approx(0.05)


@pytest.mark.parametrize("task", ["clasification", "Classification", "binary", "", None])
def test_evaluator_rejects_an_unknown_task(task):
    with pytest.raises(ValueError, match="task must be one of"):
        ModelEvaluator(task=task)


@pytest.mark.parametrize("task", ["classification", "regression", "auto"])
def test_evaluator_accepts_the_three_tasks(task):
    assert ModelEvaluator(task=task).task == task


def test_evaluate_accepts_list_inputs_for_auto_classification():
    # #410: plain Python lists should not fail in _detect_task()
    y_true = [0, 1, 1, 0]
    y_pred = [0, 1, 0, 0]
    auto_metrics = ModelEvaluator().evaluate(y_true, y_pred)
    explicit_metrics = ModelEvaluator(task="classification").evaluate(y_true, y_pred)
    assert auto_metrics["accuracy"] == pytest.approx(0.75)
    assert auto_metrics == explicit_metrics


def test_evaluate_accepts_list_inputs_for_auto_regression():
    # #410: float lists with many distinct values should be detected as regression
    y_true = [0.5 + i * 0.3 for i in range(25)]
    y_pred = [0.5 + i * 0.3 for i in range(25)]
    auto_metrics = ModelEvaluator().evaluate(y_true, y_pred)
    explicit_metrics = ModelEvaluator(task="regression").evaluate(y_true, y_pred)
    assert auto_metrics == explicit_metrics

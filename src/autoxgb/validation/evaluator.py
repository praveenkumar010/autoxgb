"""Model evaluation and metrics calculation."""

from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _binary_inputs(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not scores.size or scores.shape != y.shape:
        raise ValueError("Expected non-empty, equally sized vectors of labels and scores")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Expected binary labels (0 or 1) and finite scores")
    return y, scores


def alert_budget_metrics(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    """Rank binary holdout scores with 1 as the positive label.

    A budget is a target. Flag all ties at the quantile and return the actual
    fraction flagged. Recall is zero if the holdout has no positives.
    """
    y, scores = _binary_inputs(y_true, scores)
    positive = y == 1
    total = int(positive.sum())
    metrics = {}
    for pct in (1, 2, 5):
        cutoff = np.quantile(scores, 1 - pct / 100)
        flagged = scores >= cutoff
        hits = int((flagged & positive).sum())
        metrics[f"precision_at_{pct}pct"] = hits / int(flagged.sum())
        metrics[f"recall_at_{pct}pct"] = hits / total if total else 0.0
        metrics[f"alert_rate_at_{pct}pct"] = float(flagged.mean())
    return metrics


def gains_table(y_true: np.ndarray, scores: np.ndarray, n_bands: int = 10) -> pd.DataFrame:
    """Group binary outcomes by descending positive-class score, keeping ties together.

    Bads are encoded as 1. Cumulative shares are percentages. Band KS is the
    true positive rate minus false positive rate at each cut. The maximum over
    all thresholds can be higher. If a class is absent, its cumulative share
    and KS are undefined.
    """
    y, scores = _binary_inputs(y_true, scores)
    if not isinstance(n_bands, (int, np.integer)) or isinstance(n_bands, bool) or n_bands < 1:
        raise ValueError("n_bands must be a positive integer")

    order = np.argsort(-scores)
    scores, y = scores[order], y[order]
    total_bads = int(y.sum())
    total_goods = len(y) - total_bads

    # Move each quantile cut past ties, then skip cuts leaving a sparse band or tail.
    n_bands = min(n_bands, max(1, len(y) // 10))
    cuts = np.arange(1, n_bands + 1) * len(y) // n_bands
    ends = np.searchsorted(-scores, -scores[cuts - 1], side="right")
    rows: list[dict[str, float]] = []
    start = cum_bads = 0
    for end in np.unique(ends).tolist():
        if end < len(y) and min(end - start, len(y) - end) < 10:
            continue
        count = end - start
        bads = int(y[start:end].sum())
        cum_bads += bads
        tpr = cum_bads / total_bads if total_bads else np.nan
        fpr = (end - cum_bads) / total_goods if total_goods else np.nan
        rows.append(
            {
                "band": len(rows) + 1,
                "min_score": scores[end - 1],
                "max_score": scores[start],
                "count": count,
                "bads": bads,
                "bad_rate": bads / count,
                "mean_score": float(scores[start:end].mean()),
                "cum_bads_pct": 100 * tpr,
                "cum_goods_pct": 100 * fpr,
                "ks": tpr - fpr,
            }
        )
        start = end
    return pd.DataFrame(rows)


def calibration_report(y_true: np.ndarray, scores: np.ndarray, bands: pd.DataFrame) -> dict:
    """Use the same tie-preserving deciles as the holdout gains table.

    ``ece`` is the count-weighted mean of ``|expected - observed|`` over the bands and
    ``mce`` the largest gap. Empty bands are skipped; with none left both are nan.
    """
    y_true, scores = _binary_inputs(y_true, scores)
    rows = [
        {"count": row.count, "expected": row.mean_score, "observed": row.bad_rate}
        for row in bands.itertuples()
    ]
    counts = bands["count"].to_numpy(dtype=float)
    gaps = np.abs(
        bands["mean_score"].to_numpy(dtype=float) - bands["bad_rate"].to_numpy(dtype=float)
    )
    filled = counts > 0
    return {
        "brier_score": float(np.mean((scores - y_true) ** 2)),
        "ece": (
            float(np.sum(counts[filled] * gaps[filled]) / np.sum(counts[filled]))
            if filled.any()
            else float("nan")
        ),
        "mce": float(np.max(gaps[filled])) if filled.any() else float("nan"),
        "bands": rows,
    }


_TASKS = ("classification", "regression", "auto")


class ModelEvaluator:
    """
    Comprehensive model evaluation with task-specific metrics.

    Provides:
    - Classification metrics (accuracy, precision, recall, F1, AUC)
    - Regression metrics (MAE, MSE, RMSE, R²)
    - Custom metric support
    - Evaluation reports
    """

    def __init__(self, task: str = "auto") -> None:
        """
        Initialize evaluator.

        Args:
            task: Task type ('classification', 'regression', or 'auto')

        Raises:
            ValueError: If ``task`` is not one of those three values. Anything
                else used to be scored silently as regression.
        """
        if task not in _TASKS:
            raise ValueError(f"task must be one of {', '.join(map(repr, _TASKS))}; got {task!r}")
        self.task = task
        self.metrics: Optional[Dict[str, float]] = None

    def _detect_task(self, y_true: np.ndarray) -> str:
        """Detect whether task is classification or regression."""
        y_true = np.asarray(y_true)
        unique_values = np.unique(y_true)
        if unique_values.size and isinstance(unique_values[0], str):
            return "classification"
        # Keep the low-cardinality integer heuristic for numeric targets.
        if len(unique_values) <= 20 and np.all(y_true == y_true.astype(int)):
            return "classification"
        return "regression"

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        Evaluate model predictions.

        Args:
            y_true: True labels/values
            y_pred: Predicted labels/values
            y_pred_proba: Predicted probabilities (classification only)

        Returns:
            metrics: Dictionary of metric names and values
        """
        # Detect task type if auto
        task = self.task
        if task == "auto":
            task = self._detect_task(y_true)

        # Calculate appropriate metrics
        if task == "classification":
            self.metrics = self.evaluate_classification(y_true, y_pred, y_pred_proba)
        else:
            self.metrics = self.evaluate_regression(y_true, y_pred)

        return self.metrics

    def evaluate_classification(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        Calculate classification metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities

        Returns:
            metrics: Classification metrics
        """
        metrics: Dict[str, float] = {}

        # Basic metrics
        metrics["accuracy"] = float(accuracy_score(y_true, y_pred))

        # Check if binary or multiclass
        classes = np.unique(y_true)
        n_classes = len(classes)
        # Match the second probability column and the confusion matrix ordering.
        pos_label = classes[1] if n_classes == 2 else 1
        average = "binary" if n_classes == 2 else "weighted"

        metrics["precision"] = float(
            precision_score(y_true, y_pred, average=average, pos_label=pos_label, zero_division=0)
        )
        metrics["recall"] = float(
            recall_score(y_true, y_pred, average=average, pos_label=pos_label, zero_division=0)
        )
        metrics["f1_score"] = float(
            f1_score(y_true, y_pred, average=average, pos_label=pos_label, zero_division=0)
        )

        # AUC-ROC (only for binary or if probabilities provided)
        if y_pred_proba is not None:
            try:
                if n_classes == 2:
                    # Binary classification - use positive class probability
                    pos_proba = y_pred_proba[:, 1] if y_pred_proba.ndim == 2 else y_pred_proba
                    metrics["roc_auc"] = float(roc_auc_score(y_true, pos_proba))
                    metrics["gini_coefficient"] = float(2.0 * metrics["roc_auc"] - 1.0)
                    fpr, tpr, _ = roc_curve(y_true, pos_proba, pos_label=pos_label)
                    metrics["ks_statistic"] = float(np.max(tpr - fpr))
                else:
                    # Multiclass - use one-vs-rest
                    metrics["roc_auc"] = float(
                        roc_auc_score(y_true, y_pred_proba, multi_class="ovr", average="weighted")
                    )
            except (ValueError, IndexError):
                # Skip AUC if calculation fails
                pass

        # Confusion matrix stats
        cm = confusion_matrix(y_true, y_pred)
        if n_classes == 2:
            tn, fp, fn, tp = cm.ravel()
            metrics["true_negatives"] = float(tn)
            metrics["false_positives"] = float(fp)
            metrics["false_negatives"] = float(fn)
            metrics["true_positives"] = float(tp)

        return metrics

    def evaluate_regression(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate regression metrics.

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            metrics: Regression metrics
        """
        metrics: Dict[str, float] = {}

        # Basic regression metrics
        metrics["mae"] = float(mean_absolute_error(y_true, y_pred))
        metrics["mse"] = float(mean_squared_error(y_true, y_pred))
        metrics["rmse"] = float(np.sqrt(metrics["mse"]))
        # "r2_score" is the name the trainer and CLI use, "r2" stays for
        # callers that already read it.
        metrics["r2"] = metrics["r2_score"] = float(r2_score(y_true, y_pred))

        # MAPE is undefined when y_true contains zeros. sklearn does not
        # raise there: it divides by a tiny epsilon and returns a huge
        # number, so check for zeros first and omit the metric.
        if not np.any(np.asarray(y_true) == 0):
            metrics["mape"] = float(mean_absolute_percentage_error(y_true, y_pred))

        return metrics

    def generate_report(self, output_path: Optional[str] = None) -> str:
        """
        Generate evaluation report.

        Args:
            output_path: Optional path to save report

        Returns:
            report: Formatted evaluation report
        """
        if self.metrics is None:
            raise ValueError("No metrics calculated. Call evaluate() first.")

        # Generate formatted report
        lines = ["=" * 60, "Model Evaluation Report", "=" * 60, ""]

        # Determine task type from metrics
        if "accuracy" in self.metrics:
            lines.append("Task: Classification")
            lines.append("-" * 60)
            if "classification_threshold" in self.metrics:
                lines.append("Classification threshold: 0.5 (accuracy, precision, recall and F1)")
            lines.append(f"Accuracy:  {self.metrics['accuracy']:.4f}")
            lines.append(f"Precision: {self.metrics['precision']:.4f}")
            lines.append(f"Recall:    {self.metrics['recall']:.4f}")
            lines.append(f"F1 Score:  {self.metrics['f1_score']:.4f}")

            if "classification_threshold" in self.metrics:
                for pct in (1, 2, 5):
                    lines.append(
                        f"Top {pct}%: precision {self.metrics[f'precision_at_{pct}pct']:.4f}, "
                        f"recall {self.metrics[f'recall_at_{pct}pct']:.4f}, "
                        f"flagged {self.metrics[f'alert_rate_at_{pct}pct']:.2%}"
                    )

            if "roc_auc" in self.metrics:
                lines.append(f"ROC AUC:   {self.metrics['roc_auc']:.4f}")
            if "gini_coefficient" in self.metrics:
                lines.append(f"Gini:      {self.metrics['gini_coefficient']:.4f}")
            if "ks_statistic" in self.metrics:
                lines.append(f"KS Stat:   {self.metrics['ks_statistic']:.4f}")

            if "true_positives" in self.metrics:
                lines.append("")
                lines.append("Confusion Matrix:")
                lines.append(f"  True Positives:  {self.metrics['true_positives']:.0f}")
                lines.append(f"  True Negatives:  {self.metrics['true_negatives']:.0f}")
                lines.append(f"  False Positives: {self.metrics['false_positives']:.0f}")
                lines.append(f"  False Negatives: {self.metrics['false_negatives']:.0f}")
        else:
            lines.append("Task: Regression")
            lines.append("-" * 60)
            lines.append(f"MAE:  {self.metrics['mae']:.4f}")
            lines.append(f"MSE:  {self.metrics['mse']:.4f}")
            lines.append(f"RMSE: {self.metrics['rmse']:.4f}")
            lines.append(f"R²:   {self.metrics['r2']:.4f}")

            if "mape" in self.metrics:
                lines.append(f"MAPE: {self.metrics['mape']:.4f}")

        lines.append("=" * 60)

        report = "\n".join(lines)

        # Save to file if requested
        if output_path:
            with open(output_path, "w") as f:
                f.write(report)

        return report

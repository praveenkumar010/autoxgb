"""Performance monitoring for deployed models.

This module tracks model performance over time and detects degradation:
- Performance metrics tracking
- Baseline comparison
- Degradation detection
- Performance trends
"""

from datetime import datetime
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

# Metrics where a lower value means better performance.
LOWER_IS_BETTER_METRICS = frozenset({"mae", "mse", "rmse", "mape", "log_loss"})


def _is_finite_number(value: Any) -> bool:
    """Return True for real, finite metric values."""
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


class PerformanceMonitor:
    """Monitor model performance over time.

    Tracks performance metrics and detects degradation by comparing
    against baseline performance.

    Args:
        task_type: "classification" or "regression"
        baseline_metrics: Reference performance metrics
        degradation_threshold: Percentage drop to trigger alert (default: 0.05 = 5%)

    Example:
        >>> monitor = PerformanceMonitor(
        ...     task_type="classification",
        ...     baseline_metrics={"accuracy": 0.92, "f1_score": 0.90}
        ... )
        >>> monitor.log_performance(y_true, y_pred)
        >>> if monitor.is_degraded():
        ...     print("Performance degradation detected!")
    """

    def __init__(
        self,
        task_type: str,
        baseline_metrics: Optional[Dict[str, float]] = None,
        degradation_threshold: float = 0.05,
    ):
        if task_type not in ("classification", "regression"):
            raise ValueError(
                f"Unknown task_type: {task_type!r}. Expected 'classification' or 'regression'."
            )
        if not _is_finite_number(degradation_threshold) or degradation_threshold < 0:
            raise ValueError(
                f"Invalid degradation_threshold: {degradation_threshold!r}. "
                "Expected a finite number greater than or equal to 0."
            )

        self.task_type = task_type
        self.baseline_metrics = baseline_metrics or {}
        self.degradation_threshold = degradation_threshold

        self.performance_history: List[Dict[str, Any]] = []
        self.degradation_alerts: List[Dict[str, Any]] = []

    def log_performance(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None,
        timestamp: Optional[datetime] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Log performance metrics for a batch of predictions.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Prediction probabilities (for classification)
            timestamp: Timestamp for this batch
            metadata: Additional metadata (e.g., data source, model version)

        Returns:
            Dictionary of calculated metrics. MAPE is a fraction (0.1 means 10%),
            consistent with scikit-learn; convert to percent only when displaying it.
        """
        if timestamp is None:
            timestamp = datetime.now()

        # Calculate metrics
        if self.task_type == "classification":
            metrics = self._calculate_classification_metrics(y_true, y_pred, y_pred_proba)
        else:
            metrics = self._calculate_regression_metrics(y_true, y_pred)

        # Create performance record
        record = {
            "timestamp": timestamp,
            "metrics": metrics,
            "n_samples": len(y_true),
            "metadata": metadata or {},
        }

        # A batch whose metrics could not be computed is degraded even without a baseline.
        degraded_metrics: List[Dict[str, Any]] = []
        if "error" in metrics:
            degraded_metrics.append({"metric": "error", "message": metrics["error"]})
        if self.baseline_metrics:
            degraded_metrics.extend(self._check_degradation(metrics))

        if degraded_metrics or self.baseline_metrics:
            record["degraded_metrics"] = degraded_metrics
            record["is_degraded"] = len(degraded_metrics) > 0

            if record["is_degraded"]:
                self.degradation_alerts.append(
                    {
                        "timestamp": timestamp,
                        "degraded_metrics": degraded_metrics,
                        "current_metrics": metrics,
                    }
                )

        # Add to history
        self.performance_history.append(record)

        return metrics

    def _calculate_classification_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Calculate classification metrics (an "error" entry holds the message on failure)."""
        metrics: Dict[str, Any] = {}

        try:
            metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
            metrics["precision"] = float(
                precision_score(y_true, y_pred, average="weighted", zero_division=0)
            )
            metrics["recall"] = float(
                recall_score(y_true, y_pred, average="weighted", zero_division=0)
            )
            metrics["f1_score"] = float(
                f1_score(y_true, y_pred, average="weighted", zero_division=0)
            )
        except Exception as e:
            # Log error but continue
            metrics["error"] = str(e)

        # Ranking and calibration need at least two classes in the batch: roc_auc is
        # undefined for one class, and log_loss cannot infer the missing label.
        if y_pred_proba is not None and np.unique(y_true).size > 1:
            proba = np.asarray(y_pred_proba)
            try:
                if proba.ndim == 1 or (proba.ndim == 2 and proba.shape[1] == 2):
                    positive = proba if proba.ndim == 1 else proba[:, 1]
                    metrics["roc_auc"] = float(roc_auc_score(y_true, positive))
                else:
                    metrics["roc_auc"] = float(
                        roc_auc_score(y_true, proba, multi_class="ovr", average="weighted")
                    )
            except ValueError:
                pass  # a subset of the classes is not enough to rank
            try:
                metrics["log_loss"] = float(log_loss(y_true, proba))
            except ValueError:
                pass  # the labels and the probability columns do not agree

        return metrics

    def _calculate_regression_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> Dict[str, Any]:
        """Calculate regression metrics (an "error" entry holds the message on failure)."""
        metrics: Dict[str, Any] = {}

        try:
            metrics["mae"] = float(mean_absolute_error(y_true, y_pred))
            metrics["mse"] = float(mean_squared_error(y_true, y_pred))
            metrics["rmse"] = float(np.sqrt(metrics["mse"]))
            metrics["r2"] = float(r2_score(y_true, y_pred))

            # MAPE is stored as a fraction (0.1 means 10%), matching sklearn.
            if not np.any(y_true == 0):
                metrics["mape"] = float(np.mean(np.abs((y_true - y_pred) / y_true)))
        except Exception as e:
            metrics["error"] = str(e)

        return metrics

    def _check_degradation(self, current_metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Check if performance has degraded compared to baseline.

        The comparison is scaled by ``abs(baseline_value)`` so a negative
        baseline does not flip the verdict; ``r2`` is allowed to be negative.
        When the baseline is exactly zero there is no meaningful percentage
        change, so ``change`` and ``change_pct`` are ``None`` and any move in
        the worse direction counts as degraded.
        """
        degraded = []

        for metric_name, baseline_value in self.baseline_metrics.items():
            if metric_name not in current_metrics:
                continue

            current_value = current_metrics[metric_name]

            # Metric helpers put an "error" string in the record on failure.
            if not _is_finite_number(current_value) or not _is_finite_number(baseline_value):
                continue

            lower_is_better = metric_name in LOWER_IS_BETTER_METRICS

            if baseline_value == 0:
                is_degraded = current_value > 0 if lower_is_better else current_value < 0
                relative_change = None
            else:
                # For lower-is-better metrics a positive change means worse;
                # for higher-is-better metrics a negative change means worse.
                if lower_is_better:
                    relative_change = (current_value - baseline_value) / abs(baseline_value)
                else:
                    relative_change = (baseline_value - current_value) / abs(baseline_value)
                is_degraded = relative_change > self.degradation_threshold

            if is_degraded:
                degraded.append(
                    {
                        "metric": metric_name,
                        "baseline": baseline_value,
                        "current": current_value,
                        "change": relative_change,
                        "change_pct": None if relative_change is None else relative_change * 100,
                    }
                )

        return degraded

    def is_degraded(self, lookback_periods: int = 1) -> bool:
        """Check if model performance has degraded.

        Args:
            lookback_periods: Number of recent periods to check

        Returns:
            True if degradation detected in recent periods
        """
        if not self.performance_history:
            return False

        recent_history = self.performance_history[-lookback_periods:]
        return any(record.get("is_degraded", False) for record in recent_history)

    def get_performance_summary(self) -> pd.DataFrame:
        """Get summary of performance history.

        Returns:
            DataFrame with performance metrics over time
        """
        if not self.performance_history:
            return pd.DataFrame()

        summary_data = []
        for record in self.performance_history:
            row = {
                "timestamp": record["timestamp"],
                "n_samples": record["n_samples"],
                "is_degraded": record.get("is_degraded", False),
            }
            # Add metrics
            row.update(record["metrics"])
            summary_data.append(row)

        return pd.DataFrame(summary_data)

    def get_degradation_alerts(self) -> pd.DataFrame:
        """Get all degradation alerts.

        Returns:
            DataFrame with degradation alerts
        """
        if not self.degradation_alerts:
            return pd.DataFrame()

        alert_data = []
        for alert in self.degradation_alerts:
            for degraded_metric in alert["degraded_metrics"]:
                alert_data.append(
                    {
                        "timestamp": alert["timestamp"],
                        "metric": degraded_metric["metric"],
                        "baseline": degraded_metric.get("baseline"),
                        "current": degraded_metric.get("current"),
                        "change_pct": degraded_metric.get("change_pct"),
                        "message": degraded_metric.get("message"),
                    }
                )

        return pd.DataFrame(alert_data)

    def set_baseline(self, metrics: Dict[str, float]) -> None:
        """Update baseline metrics.

        Args:
            metrics: New baseline performance metrics
        """
        self.baseline_metrics = metrics.copy()

    def calculate_trend(self, metric_name: str, window: int = 5) -> Optional[float]:
        """Calculate the trend in performance over the most recent periods.

        Positive slopes indicate improvement. For MAE, MSE, RMSE and MAPE,
        the sign is reversed because lower values are better.

        Args:
            metric_name: Name of metric to analyze
            window: Number of periods for trend calculation

        Returns:
            The signed slope per period, or None if there is insufficient history
            or any metric value in the window is missing, non-numeric or non-finite.

        Raises:
            ValueError: If window is less than 2.
        """
        if window < 2:
            raise ValueError("window must be at least 2")

        if len(self.performance_history) < window:
            return None

        recent_history = self.performance_history[-window:]
        values = [record["metrics"].get(metric_name) for record in recent_history]

        if not all(_is_finite_number(value) for value in values):
            return None

        # Simple linear regression
        x = np.arange(len(values))
        slope, _ = np.polyfit(x, values, 1)

        return float(-slope if metric_name in LOWER_IS_BETTER_METRICS else slope)

    def generate_report(self) -> str:
        """Generate performance monitoring report.

        Returns:
            Formatted report text
        """
        sections = []

        sections.append("# Performance Monitoring Report\n")

        # Overall status
        sections.append("## Overall Status\n")
        sections.append(f"**Task Type:** {self.task_type}")
        sections.append(f"**Total Monitoring Periods:** {len(self.performance_history)}")
        sections.append(f"**Degradation Alerts:** {len(self.degradation_alerts)}\n")

        if self.is_degraded():
            sections.append("⚠️ **Performance Degradation Detected!**\n")
        else:
            sections.append("✅ **No Performance Degradation Detected**\n")

        # Baseline metrics
        if self.baseline_metrics:
            sections.append("## Baseline Metrics\n")
            for metric, value in self.baseline_metrics.items():
                sections.append(
                    f"- **{metric}:** {value * 100:.2f}%"
                    if metric == "mape"
                    else f"- **{metric}:** {value:.4f}"
                )
            sections.append("")

        # Recent performance
        if self.performance_history:
            sections.append("## Recent Performance\n")
            recent = self.performance_history[-1]
            sections.append(f"**Timestamp:** {recent['timestamp']}")
            sections.append(f"**Samples:** {recent['n_samples']}\n")

            sections.append("### Metrics\n")
            for metric, value in recent["metrics"].items():
                if _is_finite_number(value):
                    sections.append(
                        f"- **{metric}:** {value * 100:.2f}%"
                        if metric == "mape"
                        else f"- **{metric}:** {value:.4f}"
                    )
                else:
                    sections.append(f"- **{metric}:** {value}")
            sections.append("")

        # Degradation alerts
        if self.degradation_alerts:
            sections.append("## Degradation Alerts\n")
            for alert in self.degradation_alerts[-5:]:  # Last 5 alerts
                sections.append(f"### Alert at {alert['timestamp']}\n")
                for degraded in alert["degraded_metrics"]:
                    sections.append(f"- **{degraded['metric']}**")
                    if "message" in degraded:
                        sections.append(f"  - {degraded['message']}")
                        continue
                    sections.append(
                        f"  - Baseline: {degraded['baseline'] * 100:.2f}%"
                        if degraded["metric"] == "mape"
                        else f"  - Baseline: {degraded['baseline']:.4f}"
                    )
                    sections.append(
                        f"  - Current: {degraded['current'] * 100:.2f}%"
                        if degraded["metric"] == "mape"
                        else f"  - Current: {degraded['current']:.4f}"
                    )
                    change_pct = degraded["change_pct"]
                    if change_pct is None:
                        sections.append("  - Change: n/a (zero baseline)")
                    else:
                        sections.append(f"  - Change: {change_pct:.2f}%")
                sections.append("")

        # Trends
        sections.append("## Performance Trends\n")
        if len(self.performance_history) >= 5 and self.baseline_metrics:
            for metric in self.baseline_metrics.keys():
                trend = self.calculate_trend(metric, window=5)
                if trend is not None:
                    direction = "📈 Improving" if trend > 0 else "📉 Degrading"
                    sections.append(f"- **{metric}:** {direction} (slope: {trend:.6f})")
        else:
            sections.append("Not enough data for trend analysis (need at least 5 periods)\n")

        return "\n".join(sections)

    def save_report(self, output_path: Union[str, Path]) -> Path:
        """Save performance report to file.

        Args:
            output_path: Path to save report

        Returns:
            Path to saved file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        report = self.generate_report()
        with open(output_path, "w") as f:
            f.write(report)

        return output_path

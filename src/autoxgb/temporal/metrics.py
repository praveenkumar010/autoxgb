"""Specialized metrics for time-series forecasting."""

import warnings
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

MetricInput = Union[np.ndarray, pd.Series, List[float]]


def _as_array(values: MetricInput) -> np.ndarray:
    """Convert a metric input to a float array."""
    return np.asarray(values, dtype=float)


def _as_pair(y_true: MetricInput, y_pred: MetricInput) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a true/predicted pair, requiring matching, non-zero lengths."""
    true_array = _as_array(y_true)
    pred_array = _as_array(y_pred)
    if len(true_array) != len(pred_array):
        raise ValueError(
            f"y_true and y_pred have different lengths: " f"{len(true_array)} != {len(pred_array)}"
        )
    if len(true_array) == 0:
        raise ValueError("need at least one value")
    return true_array, pred_array


def _seasonal_pair(y_train: MetricInput, seasonal_period: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return actual and lagged values for the seasonal naive forecast."""
    if (
        isinstance(seasonal_period, bool)
        or not isinstance(seasonal_period, (int, np.integer))
        or seasonal_period < 1
    ):
        raise ValueError("seasonal_period must be an integer >= 1")
    period = int(seasonal_period)
    train = _as_array(y_train)
    if len(train) <= period:
        raise ValueError(
            f"y_train length ({len(train)}) must be greater than seasonal_period ({period})"
        )
    return train[period:], train[:-period]


class TemporalMetrics:
    """Calculate specialized metrics for time-series forecasting.

    Includes scale-independent metrics like MASE and SMAPE. MAPE values are fractions
    (0.1 means 10%); SMAPE remains expressed as a percentage.

    Example:
        >>> metrics = TemporalMetrics()
        >>> scores = metrics.calculate_all(y_true, y_pred, y_train)
        >>> print(f"MASE: {scores['mase']:.3f}")
        >>> print(f"SMAPE: {scores['smape']:.3f}")
    """

    @staticmethod
    def mase(
        y_true: MetricInput,
        y_pred: MetricInput,
        y_train: MetricInput,
        seasonal_period: int = 1,
    ) -> float:
        """Calculate Mean Absolute Scaled Error (MASE).

        MASE is scale-independent and measures error relative to naive forecast.

        Args:
            y_true: True values
            y_pred: Predicted values
            y_train: Training values (for scaling)
            seasonal_period: Seasonal period for naive forecast

        Returns:
            MASE score (lower is better, < 1 means better than naive)
        """
        y_true, y_pred = _as_pair(y_true, y_pred)
        naive_actual, naive_forecast = _seasonal_pair(y_train, seasonal_period)

        # Calculate MAE of forecast
        mae_forecast = np.mean(np.abs(y_true - y_pred))

        # Calculate MAE of naive forecast on training data
        mae_naive = np.mean(np.abs(naive_actual - naive_forecast))

        # Avoid division by zero
        if mae_naive == 0:
            return float("inf") if mae_forecast > 0 else 0.0

        return float(mae_forecast / mae_naive)

    @staticmethod
    def smape(
        y_true: MetricInput,
        y_pred: MetricInput,
    ) -> float:
        """Calculate Symmetric Mean Absolute Percentage Error (SMAPE).

        SMAPE is bounded between 0 and 200%.

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            SMAPE score (0-200%, lower is better)
        """
        y_true, y_pred = _as_pair(y_true, y_pred)

        numerator = np.abs(y_true - y_pred)
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2

        # Handle zero denominator
        mask = denominator != 0
        if not np.any(mask):
            return 0.0

        smape_values = numerator[mask] / denominator[mask]
        return float(100 * np.mean(smape_values))

    @staticmethod
    def mape(
        y_true: MetricInput,
        y_pred: MetricInput,
    ) -> float:
        """Calculate Mean Absolute Percentage Error (MAPE).

        Rows where ``y_true == 0`` are excluded, because the percentage error
        is undefined there. A ``UserWarning`` reports how many rows were
        skipped; consider SMAPE or MASE for data with zero actuals.

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            MAPE score (fraction, lower is better; multiply by 100 for display)
        """
        y_true, y_pred = _as_pair(y_true, y_pred)

        # Avoid division by zero
        mask = y_true != 0
        skipped = int((~mask).sum())
        if skipped > 0:
            warnings.warn(
                f"MAPE ignored {skipped} of {len(y_true)} rows where y_true == 0; "
                "consider smape or mase",
                UserWarning,
                stacklevel=2,
            )
        if not np.any(mask):
            return float("inf")

        mape_values = np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])
        return float(np.mean(mape_values))

    @staticmethod
    def rmsse(
        y_true: MetricInput,
        y_pred: MetricInput,
        y_train: MetricInput,
        seasonal_period: int = 1,
    ) -> float:
        """Calculate Root Mean Squared Scaled Error (RMSSE).

        Similar to MASE but uses RMSE instead of MAE.

        Args:
            y_true: True values
            y_pred: Predicted values
            y_train: Training values (for scaling)
            seasonal_period: Seasonal period

        Returns:
            RMSSE score (lower is better, < 1 means better than naive)
        """
        y_true, y_pred = _as_pair(y_true, y_pred)
        naive_actual, naive_forecast = _seasonal_pair(y_train, seasonal_period)

        # Calculate RMSE of forecast
        mse_forecast = np.mean((y_true - y_pred) ** 2)
        rmse_forecast = np.sqrt(mse_forecast)

        # Calculate RMSE of naive forecast on training data
        mse_naive = np.mean((naive_actual - naive_forecast) ** 2)
        rmse_naive = np.sqrt(mse_naive)

        # Avoid division by zero
        if rmse_naive == 0:
            return float("inf") if rmse_forecast > 0 else 0.0

        return float(rmse_forecast / rmse_naive)

    @staticmethod
    def forecast_bias(
        y_true: MetricInput,
        y_pred: MetricInput,
    ) -> float:
        """Calculate forecast bias (mean error).

        Positive bias = over-forecasting
        Negative bias = under-forecasting

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            Forecast bias
        """
        y_true, y_pred = _as_pair(y_true, y_pred)

        return float(np.mean(y_pred - y_true))

    @staticmethod
    def prediction_interval_coverage(
        y_true: MetricInput,
        lower_bound: MetricInput,
        upper_bound: MetricInput,
    ) -> float:
        """Calculate prediction interval coverage.

        Percentage of actual values within the prediction interval.

        Args:
            y_true: True values
            lower_bound: Lower bound of prediction interval
            upper_bound: Upper bound of prediction interval

        Returns:
            Coverage percentage (0-100%)
        """
        y_true = _as_array(y_true)
        lower_bound = _as_array(lower_bound)
        upper_bound = _as_array(upper_bound)
        if not (len(y_true) == len(lower_bound) == len(upper_bound)):
            raise ValueError(
                "y_true, lower_bound and upper_bound have different lengths: "
                f"{len(y_true)}, {len(lower_bound)}, {len(upper_bound)}"
            )
        if len(y_true) == 0:
            raise ValueError("need at least one value")

        crossed = np.flatnonzero(lower_bound > upper_bound)
        if len(crossed) > 0:
            idx = int(crossed[0])
            raise ValueError(
                f"lower_bound exceeds upper_bound at index {idx}: "
                f"{lower_bound[idx]} > {upper_bound[idx]}"
            )

        within_interval = (y_true >= lower_bound) & (y_true <= upper_bound)
        coverage = np.mean(within_interval)

        return float(100 * coverage)

    def calculate_all(
        self,
        y_true: MetricInput,
        y_pred: MetricInput,
        y_train: Optional[MetricInput] = None,
        seasonal_period: int = 1,
        lower_bound: Optional[MetricInput] = None,
        upper_bound: Optional[MetricInput] = None,
    ) -> Dict[str, float]:
        """Calculate all available metrics.

        Args:
            y_true: True values
            y_pred: Predicted values
            y_train: Training values (for scale-independent metrics)
            seasonal_period: Seasonal period
            lower_bound: Lower bound of prediction interval (optional)
            upper_bound: Upper bound of prediction interval (optional)

        Returns:
            Dictionary of all metrics
        """
        y_true, y_pred = _as_pair(y_true, y_pred)
        metrics = {}

        # Standard metrics
        metrics["mae"] = float(mean_absolute_error(y_true, y_pred))
        metrics["mse"] = float(mean_squared_error(y_true, y_pred))
        metrics["rmse"] = float(np.sqrt(metrics["mse"]))
        metrics["r2"] = float(r2_score(y_true, y_pred))

        # Percentage errors
        metrics["mape"] = self.mape(y_true, y_pred)
        metrics["smape"] = self.smape(y_true, y_pred)

        # Scale-independent metrics (if training data provided)
        if y_train is not None:
            metrics["mase"] = self.mase(y_true, y_pred, y_train, seasonal_period)
            metrics["rmsse"] = self.rmsse(y_true, y_pred, y_train, seasonal_period)

        # Forecast bias
        metrics["bias"] = self.forecast_bias(y_true, y_pred)

        # Prediction interval coverage (if bounds provided)
        if lower_bound is not None and upper_bound is not None:
            metrics["interval_coverage"] = self.prediction_interval_coverage(
                y_true, lower_bound, upper_bound
            )

        return metrics

    def get_best_metric_for_task(self, has_training_data: bool = False) -> str:
        """Get recommended metric for forecasting task.

        Args:
            has_training_data: Whether training data is available

        Returns:
            Name of recommended metric
        """
        if has_training_data:
            return "mase"  # MASE is preferred when training data available
        else:
            return "smape"  # SMAPE is good when no training data

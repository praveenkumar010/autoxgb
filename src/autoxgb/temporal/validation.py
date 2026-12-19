"""Walk-forward validation for time-series models."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from autoxgb.temporal.metrics import TemporalMetrics


class WalkForwardValidator:
    """Walk-forward (rolling) validation for time-series models.

    Performs time-aware cross-validation with expanding or sliding windows.

    Args:
        initial_train_size: Initial training set size
        horizon: Forecast horizon (number of steps ahead)
        step_size: Number of steps to move forward each iteration
        window_type: 'expanding' or 'sliding'
        max_folds: Maximum number of validation folds
        keep: Keep the 'first' (default) or 'last' folds when limited by max_folds

    Example:
        >>> validator = WalkForwardValidator(
        ...     initial_train_size=365,
        ...     horizon=30,
        ...     step_size=7
        ... )
        >>> results = validator.validate(data, model=forecaster)
    """

    def __init__(
        self,
        initial_train_size: int,
        horizon: int = 1,
        step_size: int = 1,
        window_type: str = "expanding",
        max_folds: Optional[int] = None,
        keep: str = "first",
    ):
        for name, value in (
            ("initial_train_size", initial_train_size),
            ("horizon", horizon),
            ("step_size", step_size),
            ("max_folds", max_folds),
        ):
            if name == "max_folds" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1")

        self.initial_train_size = int(initial_train_size)
        self.horizon = int(horizon)
        self.step_size = int(step_size)
        self.window_type = window_type
        self.max_folds = int(max_folds) if max_folds is not None else None
        self.keep = keep

        if window_type not in ["expanding", "sliding"]:
            raise ValueError("window_type must be 'expanding' or 'sliding'")
        if keep not in ["first", "last"]:
            raise ValueError("keep must be 'first' or 'last'")

    def split(
        self,
        data: pd.DataFrame,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generate train/test splits for walk-forward validation.

        Args:
            data: DataFrame with time-series data

        Returns:
            List of (train_indices, test_indices) tuples
        """
        n = len(data)
        splits = []

        train_end = self.initial_train_size
        if self.keep == "last" and self.max_folds is not None:
            total_folds = (n - train_end - self.horizon) // self.step_size + 1
            skipped_folds = max(0, total_folds - self.max_folds)
            train_end += skipped_folds * self.step_size

        fold_count = 0

        while train_end + self.horizon <= n:
            # Train indices
            if self.window_type == "expanding":
                train_start = 0
            else:  # sliding
                train_start = max(0, train_end - self.initial_train_size)

            train_indices = np.arange(train_start, train_end)

            # Test indices
            test_start = train_end
            test_end = min(train_end + self.horizon, n)
            test_indices = np.arange(test_start, test_end)

            splits.append((train_indices, test_indices))

            # Move forward
            train_end += self.step_size
            fold_count += 1

            # Check max folds
            if self.max_folds and fold_count >= self.max_folds:
                break

        return splits

    def validate(
        self,
        data: pd.DataFrame,
        target_col: str,
        model: Any,
        feature_cols: Optional[List[str]] = None,
        fit_params: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Perform walk-forward validation.

        Args:
            data: DataFrame with time-series data
            target_col: Name of target column
            model: Model with fit() and predict() methods
            feature_cols: List of feature columns (all except target if None)
            fit_params: Additional parameters for model.fit()

        Returns:
            Dictionary with validation results:
                - fold_metrics: Metrics for each fold
                - overall_metrics: Aggregated metrics
                - predictions: All predictions
                - actuals: All actual values
        """
        if feature_cols is None:
            # Exclude target and datetime columns
            feature_cols = [
                col
                for col in data.columns
                if col != target_col and not pd.api.types.is_datetime64_any_dtype(data[col])
            ]

        fit_params = fit_params or {}

        # Get splits
        splits = self.split(data)

        # Storage for results
        fold_metrics = []
        all_predictions = []
        all_actuals: List[Any] = []

        metrics_calculator = TemporalMetrics()

        # Perform validation
        for fold_idx, (train_idx, test_idx) in enumerate(splits):
            # Split data
            X_train = data.iloc[train_idx][feature_cols]
            y_train = data.iloc[train_idx][target_col]

            X_test = data.iloc[test_idx][feature_cols]
            y_test = data.iloc[test_idx][target_col]

            # Fit model
            model.fit(X_train, y_train, **fit_params)

            # Predict
            y_pred = model.predict(X_test)

            # Calculate metrics
            fold_result = metrics_calculator.calculate_all(
                y_true=y_test,
                y_pred=y_pred,
                y_train=y_train,
            )
            fold_result["fold"] = fold_idx
            fold_result["train_size"] = len(train_idx)
            fold_result["test_size"] = len(test_idx)

            fold_metrics.append(fold_result)

            # Store predictions
            all_predictions.extend(y_pred)
            all_actuals.extend(y_test.values)

        # Calculate overall metrics
        overall_metrics = metrics_calculator.calculate_all(
            y_true=np.array(all_actuals),
            y_pred=np.array(all_predictions),
        )

        # Add summary statistics for each metric
        metrics_df = pd.DataFrame(fold_metrics)
        for metric in ["mae", "mse", "rmse", "mape", "smape", "mase"]:
            if metric in metrics_df.columns:
                overall_metrics[f"{metric}_mean"] = float(metrics_df[metric].mean())
                overall_metrics[f"{metric}_std"] = float(metrics_df[metric].std())

        return {
            "fold_metrics": pd.DataFrame(fold_metrics),
            "overall_metrics": overall_metrics,
            "predictions": np.array(all_predictions),
            "actuals": np.array(all_actuals),
            "n_folds": len(splits),
        }

    def cross_val_score(
        self,
        data: pd.DataFrame,
        target_col: str,
        model: Any,
        feature_cols: Optional[List[str]] = None,
        scoring: str = "mase",
        fit_params: Optional[Dict] = None,
    ) -> np.ndarray:
        """Get cross-validation scores (similar to sklearn).

        Args:
            data: DataFrame with time-series data
            target_col: Name of target column
            model: Model with fit() and predict() methods
            feature_cols: List of feature columns
            scoring: Metric to use for scoring
            fit_params: Additional parameters for model.fit()

        Returns:
            Array of scores for each fold
        """
        results = self.validate(data, target_col, model, feature_cols, fit_params)

        fold_metrics = results["fold_metrics"]

        if scoring not in fold_metrics.columns:
            raise ValueError(
                f"Metric '{scoring}' not available. Available: {fold_metrics.columns.tolist()}"
            )

        return fold_metrics[scoring].values

    def get_train_test_split_info(self, data: pd.DataFrame) -> pd.DataFrame:
        """Get information about train/test splits.

        Args:
            data: DataFrame with time-series data

        Returns:
            DataFrame with split information
        """
        splits = self.split(data)

        split_info = []
        for fold_idx, (train_idx, test_idx) in enumerate(splits):
            split_info.append(
                {
                    "fold": fold_idx,
                    "train_start": train_idx[0],
                    "train_end": train_idx[-1],
                    "train_size": len(train_idx),
                    "test_start": test_idx[0],
                    "test_end": test_idx[-1],
                    "test_size": len(test_idx),
                }
            )

        return pd.DataFrame(split_info)

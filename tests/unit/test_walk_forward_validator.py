"""Tests for WalkForwardValidator."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from autoxgb.temporal.validation import WalkForwardValidator


@pytest.fixture
def simple_timeseries_data():
    """Create simple time-series data for testing."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    df = pd.DataFrame(
        {
            "date": dates,
            "value": np.arange(n) + np.random.randn(n) * 2,
            "feature1": np.random.randn(n),
            "feature2": np.random.randn(n),
        }
    )
    return df


@pytest.fixture
def seasonal_timeseries_data():
    """Create seasonal time-series data."""
    np.random.seed(42)
    n = 200
    t = np.arange(n)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")

    seasonal = 10 * np.sin(2 * np.pi * t / 7)
    trend = 0.5 * t
    noise = np.random.randn(n) * 2

    df = pd.DataFrame(
        {
            "date": dates,
            "target": trend + seasonal + noise,
            "feature1": np.random.randn(n),
            "feature2": np.random.randn(n),
        }
    )
    return df


class TestWalkForwardValidator:
    """Test WalkForwardValidator functionality."""

    def test_initialization_default(self):
        """Test default initialization."""
        validator = WalkForwardValidator(initial_train_size=50)

        assert validator.initial_train_size == 50
        assert validator.horizon == 1
        assert validator.step_size == 1
        assert validator.window_type == "expanding"
        assert validator.max_folds is None

    def test_initialization_custom(self):
        """Test custom initialization."""
        validator = WalkForwardValidator(
            initial_train_size=60, horizon=7, step_size=7, window_type="sliding", max_folds=5
        )

        assert validator.initial_train_size == 60
        assert validator.horizon == 7
        assert validator.step_size == 7
        assert validator.window_type == "sliding"
        assert validator.max_folds == 5

    @pytest.mark.parametrize("name", ["initial_train_size", "horizon", "step_size", "max_folds"])
    @pytest.mark.parametrize(
        "value", [0, -1, 1.5, "2", True, False, np.bool_(True), np.float64(2.0)]
    )
    def test_invalid_numeric_argument_raises_error(self, name, value):
        kwargs = {"initial_train_size": 10, "horizon": 2, "step_size": 2, "max_folds": 3}
        kwargs[name] = value

        with pytest.raises(ValueError, match=f"{name} must be an integer >= 1"):
            WalkForwardValidator(**kwargs)

    @pytest.mark.parametrize("name", ["initial_train_size", "horizon", "step_size"])
    def test_required_numeric_argument_rejects_none(self, name):
        kwargs = {"initial_train_size": 10, "horizon": 2, "step_size": 2}
        kwargs[name] = None

        with pytest.raises(ValueError, match=f"{name} must be an integer >= 1"):
            WalkForwardValidator(**kwargs)

    @pytest.mark.parametrize("window_type", ["expanding", "sliding"])
    @pytest.mark.parametrize("keep", ["first", "last"])
    @pytest.mark.parametrize("integer", [int, np.int64])
    def test_valid_numeric_arguments_keep_chronological_folds(self, window_type, keep, integer):
        data = pd.DataFrame({"y": range(20)})
        validator = WalkForwardValidator(
            initial_train_size=integer(10),
            horizon=integer(2),
            step_size=integer(2),
            max_folds=integer(3),
            window_type=window_type,
            keep=keep,
        )

        splits = validator.split(data)
        ends = [10, 12, 14] if keep == "first" else [14, 16, 18]

        assert len(splits) == 3
        for (train, test), end in zip(splits, ends):
            start = 0 if window_type == "expanding" else end - 10
            np.testing.assert_array_equal(train, np.arange(start, end))
            np.testing.assert_array_equal(test, np.arange(end, end + 2))
            assert train[-1] < test[0]

    def test_none_max_folds_allows_all_folds(self):
        data = pd.DataFrame({"y": range(20)})
        validator = WalkForwardValidator(
            initial_train_size=10, horizon=2, step_size=2, max_folds=None
        )
        assert len(validator.split(data)) == 5

    def test_invalid_window_type_raises_error(self):
        """Test invalid window type raises error."""
        with pytest.raises(ValueError, match="window_type must be"):
            WalkForwardValidator(initial_train_size=50, window_type="invalid")

    def test_split_expanding_window(self, simple_timeseries_data):
        """Test split with expanding window."""
        validator = WalkForwardValidator(
            initial_train_size=30, horizon=5, step_size=5, window_type="expanding"
        )

        splits = validator.split(simple_timeseries_data)

        assert isinstance(splits, list)
        assert len(splits) > 0

        # Check first split
        train_idx, test_idx = splits[0]
        assert len(train_idx) == 30  # Initial train size
        assert train_idx[0] == 0  # Starts from beginning
        assert len(test_idx) <= 5  # Horizon

        # Check that train size increases (expanding)
        if len(splits) > 1:
            train_idx_2, _ = splits[1]
            assert len(train_idx_2) > len(train_idx)

    def test_split_sliding_window(self, simple_timeseries_data):
        """Test split with sliding window."""
        validator = WalkForwardValidator(
            initial_train_size=30, horizon=5, step_size=5, window_type="sliding"
        )

        splits = validator.split(simple_timeseries_data)

        # Check that train size stays constant (sliding)
        train_sizes = [len(train_idx) for train_idx, _ in splits]

        # Most should be initial_train_size (except maybe last)
        assert most_common_value(train_sizes) == 30

    def test_split_respects_max_folds(self, simple_timeseries_data):
        """Test that split respects max_folds."""
        validator = WalkForwardValidator(initial_train_size=20, horizon=5, step_size=5, max_folds=3)

        splits = validator.split(simple_timeseries_data)

        assert [test[0] for _, test in splits] == [20, 25, 30]

    def test_split_keeps_last_folds(self, simple_timeseries_data):
        validator = WalkForwardValidator(
            initial_train_size=20, horizon=5, step_size=5, max_folds=3, keep="last"
        )

        splits = validator.split(simple_timeseries_data)

        assert [test[0] for _, test in splits] == [85, 90, 95]
        assert splits[-1][1][-1] == len(simple_timeseries_data) - 1

    def test_invalid_keep_raises_error(self):
        with pytest.raises(ValueError, match="keep must be"):
            WalkForwardValidator(initial_train_size=50, keep="invalid")

    def test_split_indices_are_sequential(self, simple_timeseries_data):
        """Test that split indices are sequential (no gaps)."""
        validator = WalkForwardValidator(initial_train_size=30, horizon=5, step_size=5)

        splits = validator.split(simple_timeseries_data)

        for train_idx, test_idx in splits:
            # Train indices should be sequential
            assert np.all(np.diff(train_idx) == 1)
            # Test indices should be sequential
            assert np.all(np.diff(test_idx) == 1)
            # Test should start right after train
            assert test_idx[0] == train_idx[-1] + 1

    def test_split_no_overlap_between_train_test(self, simple_timeseries_data):
        """Test no overlap between train and test sets."""
        validator = WalkForwardValidator(initial_train_size=30, horizon=5, step_size=5)

        splits = validator.split(simple_timeseries_data)

        for train_idx, test_idx in splits:
            # No overlap
            assert len(set(train_idx) & set(test_idx)) == 0
            # Test comes after train
            assert train_idx[-1] < test_idx[0]

    def test_validate_basic(self, simple_timeseries_data):
        """Test basic validation."""
        validator = WalkForwardValidator(initial_train_size=30, horizon=5, step_size=10)

        model = LinearRegression()

        results = validator.validate(
            data=simple_timeseries_data,
            target_col="value",
            model=model,
            feature_cols=["feature1", "feature2"],
        )

        assert isinstance(results, dict)
        assert "fold_metrics" in results
        assert "overall_metrics" in results
        assert "predictions" in results
        assert "actuals" in results
        assert "n_folds" in results

        # Check fold_metrics is DataFrame
        assert isinstance(results["fold_metrics"], pd.DataFrame)
        assert len(results["fold_metrics"]) == results["n_folds"]

    def test_validate_metrics_calculated(self, simple_timeseries_data):
        """Test that metrics are calculated correctly."""
        validator = WalkForwardValidator(initial_train_size=40, horizon=5, step_size=10)

        model = LinearRegression()

        results = validator.validate(
            data=simple_timeseries_data,
            target_col="value",
            model=model,
            feature_cols=["feature1", "feature2"],
        )

        fold_metrics = results["fold_metrics"]

        # Check metrics columns exist
        assert "mae" in fold_metrics.columns
        assert "mse" in fold_metrics.columns
        assert "rmse" in fold_metrics.columns
        assert "fold" in fold_metrics.columns
        assert "train_size" in fold_metrics.columns
        assert "test_size" in fold_metrics.columns

    def test_validate_overall_metrics(self, simple_timeseries_data):
        """Test overall metrics calculation."""
        validator = WalkForwardValidator(initial_train_size=40, horizon=5, step_size=10)

        model = LinearRegression()

        results = validator.validate(data=simple_timeseries_data, target_col="value", model=model)

        overall_metrics = results["overall_metrics"]

        # Check overall metrics
        assert "mae" in overall_metrics
        assert "mae_mean" in overall_metrics
        assert "mae_std" in overall_metrics

        # All should be numeric
        assert all(isinstance(v, (int, float)) for v in overall_metrics.values())

    def test_validate_predictions_actuals_length(self, simple_timeseries_data):
        """Test predictions and actuals have same length."""
        validator = WalkForwardValidator(initial_train_size=40, horizon=5, step_size=10)

        model = LinearRegression()

        results = validator.validate(data=simple_timeseries_data, target_col="value", model=model)

        # Predictions and actuals should have same length
        assert len(results["predictions"]) == len(results["actuals"])

    def test_cross_val_score(self, simple_timeseries_data):
        """Test cross_val_score method."""
        validator = WalkForwardValidator(initial_train_size=40, horizon=5, step_size=10)

        model = LinearRegression()

        scores = validator.cross_val_score(
            data=simple_timeseries_data, target_col="value", model=model, scoring="mae"
        )

        assert isinstance(scores, np.ndarray)
        assert len(scores) > 0
        # All scores should be numeric
        assert all(np.isfinite(scores))

    def test_cross_val_score_different_metrics(self, simple_timeseries_data):
        """Test cross_val_score with different metrics."""
        validator = WalkForwardValidator(initial_train_size=40, horizon=5, step_size=10)

        model = LinearRegression()

        for metric in ["mae", "mse", "rmse"]:
            scores = validator.cross_val_score(
                data=simple_timeseries_data, target_col="value", model=model, scoring=metric
            )
            assert isinstance(scores, np.ndarray)
            assert len(scores) > 0

    def test_cross_val_score_invalid_metric_raises_error(self, simple_timeseries_data):
        """Test invalid metric raises error."""
        validator = WalkForwardValidator(initial_train_size=40)
        model = LinearRegression()

        with pytest.raises(ValueError, match="Metric.*not available"):
            validator.cross_val_score(
                data=simple_timeseries_data,
                target_col="value",
                model=model,
                scoring="invalid_metric",
            )

    def test_get_train_test_split_info(self, simple_timeseries_data):
        """Test getting split information."""
        validator = WalkForwardValidator(initial_train_size=30, horizon=5, step_size=10)

        split_info = validator.get_train_test_split_info(simple_timeseries_data)

        assert isinstance(split_info, pd.DataFrame)
        assert "fold" in split_info.columns
        assert "train_start" in split_info.columns
        assert "train_end" in split_info.columns
        assert "train_size" in split_info.columns
        assert "test_start" in split_info.columns
        assert "test_end" in split_info.columns
        assert "test_size" in split_info.columns

    def test_validate_with_fit_params(self, simple_timeseries_data):
        """Test validation with fit parameters."""
        validator = WalkForwardValidator(initial_train_size=40, horizon=5, step_size=10)

        model = LinearRegression()
        fit_params = {}  # LinearRegression doesn't need extra params

        results = validator.validate(
            data=simple_timeseries_data, target_col="value", model=model, fit_params=fit_params
        )

        assert "fold_metrics" in results

    def test_validate_auto_feature_selection(self, simple_timeseries_data):
        """Test validation with automatic feature selection."""
        validator = WalkForwardValidator(initial_train_size=40, horizon=5, step_size=10)

        model = LinearRegression()

        # Don't specify feature_cols (should use all except target)
        results = validator.validate(
            data=simple_timeseries_data, target_col="value", model=model, feature_cols=None
        )

        assert "fold_metrics" in results

    def test_different_horizons(self, simple_timeseries_data):
        """Test with different forecast horizons."""
        for horizon in [1, 3, 7]:
            validator = WalkForwardValidator(initial_train_size=40, horizon=horizon, step_size=10)

            splits = validator.split(simple_timeseries_data)

            for _, test_idx in splits:
                # Test size should be <= horizon
                assert len(test_idx) <= horizon

    def test_different_step_sizes(self, simple_timeseries_data):
        """Test with different step sizes."""
        for step_size in [1, 5, 10]:
            validator = WalkForwardValidator(initial_train_size=40, horizon=5, step_size=step_size)

            splits = validator.split(simple_timeseries_data)

            # Number of splits depends on step_size
            assert len(splits) > 0

    def test_expanding_vs_sliding_window_difference(self, simple_timeseries_data):
        """Test difference between expanding and sliding windows."""
        expanding_validator = WalkForwardValidator(
            initial_train_size=30, horizon=5, step_size=5, window_type="expanding"
        )

        sliding_validator = WalkForwardValidator(
            initial_train_size=30, horizon=5, step_size=5, window_type="sliding"
        )

        expanding_splits = expanding_validator.split(simple_timeseries_data)
        sliding_splits = sliding_validator.split(simple_timeseries_data)

        # Expanding should have increasing train sizes
        expanding_train_sizes = [len(train) for train, _ in expanding_splits]
        assert expanding_train_sizes == sorted(expanding_train_sizes)

        # Sliding should have more consistent train sizes
        sliding_train_sizes = [len(train) for train, _ in sliding_splits]
        # Most should be same size
        assert len(set(sliding_train_sizes)) <= 2  # Allow for edge cases

    def test_short_data_handling(self):
        """Test handling of short data."""
        short_data = pd.DataFrame(
            {"value": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "feature": np.random.randn(10)}
        )

        validator = WalkForwardValidator(initial_train_size=5, horizon=2, step_size=1)

        splits = validator.split(short_data)

        # Should handle short data
        assert len(splits) > 0

    def test_validation_fold_count_matches_splits(self, simple_timeseries_data):
        """Test that validation fold count matches splits."""
        validator = WalkForwardValidator(initial_train_size=30, horizon=5, step_size=10)

        model = LinearRegression()

        results = validator.validate(data=simple_timeseries_data, target_col="value", model=model)

        splits = validator.split(simple_timeseries_data)

        assert results["n_folds"] == len(splits)
        assert len(results["fold_metrics"]) == len(splits)

    def test_seasonal_data_validation(self, seasonal_timeseries_data):
        """Test validation on seasonal data."""
        validator = WalkForwardValidator(
            initial_train_size=50, horizon=14, step_size=7  # Two weeks  # Weekly
        )

        model = LinearRegression()

        results = validator.validate(
            data=seasonal_timeseries_data, target_col="target", model=model
        )

        # Should produce valid results
        assert results["n_folds"] > 0
        assert "mae" in results["overall_metrics"]


def most_common_value(lst):
    """Helper function to find most common value in list."""
    return max(set(lst), key=lst.count)

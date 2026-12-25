"""Tests for TemporalMetrics."""

import numpy as np
import pandas as pd
import pytest

from autoxgb.temporal.metrics import TemporalMetrics


@pytest.fixture
def perfect_predictions():
    """Perfect predictions (y_true == y_pred)."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    return y_true, y_pred


@pytest.fixture
def simple_predictions():
    """Simple predictions with some error."""
    y_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    y_pred = np.array([11.0, 19.0, 31.0, 39.0, 51.0])
    return y_true, y_pred


@pytest.fixture
def training_data():
    """Training data for MASE calculation."""
    return np.array([5.0, 6.0, 7.0, 8.0, 9.0, 10.0])


class TestTemporalMetrics:
    """Test TemporalMetrics functionality."""

    def test_initialization(self):
        """Test metrics initialization."""
        metrics = TemporalMetrics()
        assert metrics is not None

    def test_mase_perfect_predictions(self, perfect_predictions, training_data):
        """Test MASE with perfect predictions."""
        y_true, y_pred = perfect_predictions
        metrics = TemporalMetrics()

        mase = metrics.mase(y_true, y_pred, training_data)

        # Perfect predictions should have MASE close to 0
        assert mase < 0.01

    def test_mase_simple_predictions(self, simple_predictions, training_data):
        """Test MASE with simple predictions."""
        y_true, y_pred = simple_predictions
        metrics = TemporalMetrics()

        mase = metrics.mase(y_true, y_pred, training_data)

        # MASE should be positive
        assert mase > 0
        assert isinstance(mase, float)

    def test_mase_seasonal_period(self, simple_predictions, training_data):
        """Test MASE with different seasonal periods."""
        y_true, y_pred = simple_predictions
        metrics = TemporalMetrics()

        mase_1 = metrics.mase(y_true, y_pred, training_data, seasonal_period=1)
        mase_2 = metrics.mase(y_true, y_pred, training_data, seasonal_period=2)

        # Different seasonal periods may give different MASE values
        assert isinstance(mase_1, float)
        assert isinstance(mase_2, float)

    def test_mase_pandas_series_input(self, simple_predictions, training_data):
        """Test MASE with pandas Series input."""
        y_true, y_pred = simple_predictions
        metrics = TemporalMetrics()

        y_true_series = pd.Series(y_true)
        y_pred_series = pd.Series(y_pred)
        y_train_series = pd.Series(training_data)

        mase = metrics.mase(y_true_series, y_pred_series, y_train_series)

        assert isinstance(mase, float)
        assert mase > 0

    def test_mase_better_than_naive(self):
        """Test MASE < 1 when better than naive forecast."""
        # Create predictable series
        y_train = np.array([10, 11, 12, 13, 14, 15])
        y_true = np.array([16, 17, 18, 19, 20])
        # Good predictions following the trend
        y_pred = np.array([16.1, 17.1, 18.1, 19.1, 20.1])

        metrics = TemporalMetrics()
        mase = metrics.mase(y_true, y_pred, y_train)

        # Should be better than naive (MASE < 1)
        assert mase < 1.0

    def test_smape_perfect_predictions(self, perfect_predictions):
        """Test SMAPE with perfect predictions."""
        y_true, y_pred = perfect_predictions
        metrics = TemporalMetrics()

        smape = metrics.smape(y_true, y_pred)

        # Perfect predictions should have SMAPE close to 0
        assert smape < 0.01

    def test_smape_simple_predictions(self, simple_predictions):
        """Test SMAPE with simple predictions."""
        y_true, y_pred = simple_predictions
        metrics = TemporalMetrics()

        smape = metrics.smape(y_true, y_pred)

        # SMAPE should be between 0 and 200
        assert 0 <= smape <= 200
        assert smape > 0

    def test_smape_symmetric_property(self):
        """Test SMAPE symmetry (swap y_true and y_pred gives similar result)."""
        y_true = np.array([10.0, 20.0, 30.0])
        y_pred = np.array([12.0, 18.0, 32.0])

        metrics = TemporalMetrics()

        smape1 = metrics.smape(y_true, y_pred)
        smape2 = metrics.smape(y_pred, y_true)

        # Should be equal due to symmetry
        assert abs(smape1 - smape2) < 0.01

    def test_mape_perfect_predictions(self, perfect_predictions):
        """Test MAPE with perfect predictions."""
        y_true, y_pred = perfect_predictions
        metrics = TemporalMetrics()

        mape = metrics.mape(y_true, y_pred)

        # Perfect predictions should have MAPE close to 0
        assert mape < 0.01

    def test_mape_simple_predictions(self, simple_predictions):
        """Test MAPE with simple predictions."""
        y_true, y_pred = simple_predictions
        metrics = TemporalMetrics()

        mape = metrics.mape(y_true, y_pred)

        # MAPE should be positive
        assert mape > 0
        assert isinstance(mape, float)

    def test_mape_with_zero_values(self):
        """Test MAPE handling of zero values."""
        y_true = np.array([0.0, 10.0, 20.0])
        y_pred = np.array([1.0, 11.0, 19.0])

        metrics = TemporalMetrics()
        mape = metrics.mape(y_true, y_pred)

        # Should handle zeros by masking or returning inf
        assert isinstance(mape, float)

    def test_mape_warns_when_zero_actuals_skipped(self):
        """Test MAPE warns when rows with zero actuals are excluded."""
        with pytest.warns(UserWarning, match="3 of 4"):
            result = TemporalMetrics.mape([0, 0, 0, 100], [50, 50, 50, 100])

        assert result == 0.0

    def test_mape_no_warning_without_zero_actuals(self, recwarn):
        """Test MAPE emits no warning when no actuals are zero."""
        TemporalMetrics.mape([10, 20, 30, 100], [12, 18, 33, 100])

        assert len(recwarn) == 0

    def test_rmsse_perfect_predictions(self, perfect_predictions, training_data):
        """Test RMSSE with perfect predictions."""
        y_true, y_pred = perfect_predictions
        metrics = TemporalMetrics()

        rmsse = metrics.rmsse(y_true, y_pred, training_data)

        # Perfect predictions should have RMSSE close to 0
        assert rmsse < 0.01

    def test_rmsse_simple_predictions(self, simple_predictions, training_data):
        """Test RMSSE with simple predictions."""
        y_true, y_pred = simple_predictions
        metrics = TemporalMetrics()

        rmsse = metrics.rmsse(y_true, y_pred, training_data)

        # RMSSE should be positive
        assert rmsse > 0
        assert isinstance(rmsse, float)

    def test_forecast_bias_no_bias(self, perfect_predictions):
        """Test forecast bias with no bias."""
        y_true, y_pred = perfect_predictions
        metrics = TemporalMetrics()

        bias = metrics.forecast_bias(y_true, y_pred)

        # No bias
        assert abs(bias) < 0.01

    def test_forecast_bias_over_forecasting(self):
        """Test forecast bias with over-forecasting."""
        y_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        y_pred = np.array([15.0, 25.0, 35.0, 45.0, 55.0])  # Consistently higher

        metrics = TemporalMetrics()
        bias = metrics.forecast_bias(y_true, y_pred)

        # Positive bias (over-forecasting)
        assert bias > 0

    def test_forecast_bias_under_forecasting(self):
        """Test forecast bias with under-forecasting."""
        y_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        y_pred = np.array([5.0, 15.0, 25.0, 35.0, 45.0])  # Consistently lower

        metrics = TemporalMetrics()
        bias = metrics.forecast_bias(y_true, y_pred)

        # Negative bias (under-forecasting)
        assert bias < 0

    def test_prediction_interval_coverage_full_coverage(self):
        """Test prediction interval coverage with 100% coverage."""
        y_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        lower_bound = np.array([5.0, 15.0, 25.0, 35.0, 45.0])
        upper_bound = np.array([15.0, 25.0, 35.0, 45.0, 55.0])

        metrics = TemporalMetrics()
        coverage = metrics.prediction_interval_coverage(y_true, lower_bound, upper_bound)

        # All values within bounds
        assert coverage == 100.0

    def test_prediction_interval_coverage_partial_coverage(self):
        """Test prediction interval coverage with partial coverage."""
        y_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        lower_bound = np.array([12.0, 22.0, 32.0, 42.0, 52.0])  # Some values outside
        upper_bound = np.array([15.0, 25.0, 35.0, 45.0, 55.0])

        metrics = TemporalMetrics()
        coverage = metrics.prediction_interval_coverage(y_true, lower_bound, upper_bound)

        # Partial coverage
        assert 0 <= coverage < 100

    def test_prediction_interval_coverage_no_coverage(self):
        """Test prediction interval coverage with 0% coverage."""
        y_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        lower_bound = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
        upper_bound = np.array([200.0, 200.0, 200.0, 200.0, 200.0])

        metrics = TemporalMetrics()
        coverage = metrics.prediction_interval_coverage(y_true, lower_bound, upper_bound)

        # No coverage
        assert coverage == 0.0

    def test_calculate_all_without_optional_params(self, simple_predictions):
        """Test calculate_all without optional parameters."""
        y_true, y_pred = simple_predictions
        metrics = TemporalMetrics()

        result = metrics.calculate_all(y_true, y_pred)

        # Check standard metrics are present
        assert "mae" in result
        assert "mse" in result
        assert "rmse" in result
        assert "r2" in result
        assert "mape" in result
        assert "smape" in result
        assert "bias" in result

        # MASE should not be present (no training data)
        assert "mase" not in result

    def test_calculate_all_with_training_data(self, simple_predictions, training_data):
        """Test calculate_all with training data."""
        y_true, y_pred = simple_predictions
        metrics = TemporalMetrics()

        result = metrics.calculate_all(y_true, y_pred, y_train=training_data)

        # Check all metrics including scale-independent
        assert "mae" in result
        assert "mase" in result
        assert "rmsse" in result

    def test_calculate_all_with_prediction_intervals(self, simple_predictions):
        """Test calculate_all with prediction intervals."""
        y_true, y_pred = simple_predictions
        lower_bound = y_pred - 2
        upper_bound = y_pred + 2

        metrics = TemporalMetrics()

        result = metrics.calculate_all(
            y_true, y_pred, lower_bound=lower_bound, upper_bound=upper_bound
        )

        # Check interval coverage is calculated
        assert "interval_coverage" in result
        assert 0 <= result["interval_coverage"] <= 100

    def test_calculate_all_metric_values(self, simple_predictions):
        """Test calculate_all metric values are reasonable."""
        y_true, y_pred = simple_predictions
        metrics = TemporalMetrics()

        result = metrics.calculate_all(y_true, y_pred)

        # All metrics should be floats
        assert all(isinstance(v, float) for v in result.values())

        # MAE, MSE, RMSE should be non-negative
        assert result["mae"] >= 0
        assert result["mse"] >= 0
        assert result["rmse"] >= 0

        # RMSE should be sqrt of MSE
        assert abs(result["rmse"] - np.sqrt(result["mse"])) < 0.01

    def test_get_best_metric_for_task_with_training_data(self):
        """Test recommended metric with training data."""
        metrics = TemporalMetrics()

        recommended = metrics.get_best_metric_for_task(has_training_data=True)

        # Should recommend MASE
        assert recommended == "mase"

    def test_get_best_metric_for_task_without_training_data(self):
        """Test recommended metric without training data."""
        metrics = TemporalMetrics()

        recommended = metrics.get_best_metric_for_task(has_training_data=False)

        # Should recommend SMAPE
        assert recommended == "smape"

    def test_metrics_with_negative_values(self):
        """Test metrics with negative values."""
        y_true = np.array([-10.0, -20.0, -30.0, -40.0, -50.0])
        y_pred = np.array([-11.0, -19.0, -31.0, -39.0, -51.0])

        metrics = TemporalMetrics()

        # SMAPE should handle negative values
        smape = metrics.smape(y_true, y_pred)
        assert 0 <= smape <= 200

        # Bias should work
        bias = metrics.forecast_bias(y_true, y_pred)
        assert isinstance(bias, float)

    def test_metrics_with_very_small_values(self):
        """Test metrics with very small values."""
        y_true = np.array([0.001, 0.002, 0.003, 0.004, 0.005])
        y_pred = np.array([0.0011, 0.0019, 0.0031, 0.0039, 0.0051])

        metrics = TemporalMetrics()

        result = metrics.calculate_all(y_true, y_pred)

        # Should handle small values
        assert result["mae"] > 0
        assert result["rmse"] > 0

    def test_metrics_with_very_large_values(self):
        """Test metrics with very large values."""
        y_true = np.array([1e6, 2e6, 3e6, 4e6, 5e6])
        y_pred = np.array([1.1e6, 1.9e6, 3.1e6, 3.9e6, 5.1e6])

        metrics = TemporalMetrics()

        result = metrics.calculate_all(y_true, y_pred)

        # Should handle large values
        assert result["mae"] > 0
        assert np.isfinite(result["mae"])

    def test_smape_with_all_zeros(self):
        """Test SMAPE when all values are zero."""
        y_true = np.array([0.0, 0.0, 0.0])
        y_pred = np.array([0.0, 0.0, 0.0])

        metrics = TemporalMetrics()
        smape = metrics.smape(y_true, y_pred)

        # Should return 0 or handle gracefully
        assert smape == 0.0

    def test_mase_with_constant_training_data(self):
        """Test MASE with constant training data."""
        y_true = np.array([11.0, 12.0, 13.0])
        y_pred = np.array([11.5, 12.5, 13.5])
        y_train = np.array([10.0, 10.0, 10.0, 10.0])  # Constant

        metrics = TemporalMetrics()
        mase = metrics.mase(y_true, y_pred, y_train)

        # Should handle gracefully (may return inf)
        assert isinstance(mase, float)

    def test_all_metrics_pandas_series(self):
        """Test all metrics with pandas Series."""
        y_true = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
        y_pred = pd.Series([11.0, 19.0, 31.0, 39.0, 51.0])
        y_train = pd.Series([5.0, 6.0, 7.0, 8.0, 9.0])

        metrics = TemporalMetrics()

        result = metrics.calculate_all(y_true, y_pred, y_train=y_train)

        # All should work with Series input
        assert "mae" in result
        assert "mase" in result
        assert all(isinstance(v, float) for v in result.values())

    def test_r2_score_included(self, simple_predictions):
        """Test that R² score is included in calculate_all."""
        y_true, y_pred = simple_predictions
        metrics = TemporalMetrics()

        result = metrics.calculate_all(y_true, y_pred)

        assert "r2" in result
        # R² should be between -inf and 1 (can be negative for poor models)
        assert result["r2"] <= 1.0


class TestTemporalMetricsListInputs:
    """List inputs give the same results as array and Series inputs."""

    y_true = [100.0, 200.0, 400.0]
    y_pred = [110.0, 200.0, 400.0]
    y_train = [80.0, 90.0, 100.0, 110.0]

    def test_mape_list_input(self):
        assert TemporalMetrics.mape(self.y_true, self.y_pred) == pytest.approx(0.1 / 3)

    @pytest.mark.parametrize(
        "metric",
        ["smape", "mape", "forecast_bias"],
    )
    def test_pair_metrics_agree_across_input_types(self, metric):
        func = getattr(TemporalMetrics, metric)
        expected = func(np.array(self.y_true), np.array(self.y_pred))
        assert func(self.y_true, self.y_pred) == pytest.approx(expected)
        assert func(pd.Series(self.y_true), pd.Series(self.y_pred)) == pytest.approx(expected)

    @pytest.mark.parametrize("metric", ["mase", "rmsse"])
    def test_scaled_metrics_agree_across_input_types(self, metric):
        func = getattr(TemporalMetrics, metric)
        expected = func(np.array(self.y_true), np.array(self.y_pred), np.array(self.y_train))
        assert func(self.y_true, self.y_pred, self.y_train) == pytest.approx(expected)
        assert func(
            pd.Series(self.y_true), pd.Series(self.y_pred), pd.Series(self.y_train)
        ) == pytest.approx(expected)

    def test_prediction_interval_coverage_list_input(self):
        coverage = TemporalMetrics.prediction_interval_coverage(
            self.y_true, [90.0, 190.0, 390.0], [120.0, 210.0, 410.0]
        )
        assert coverage == 100.0

    def test_calculate_all_list_input(self):
        result = TemporalMetrics().calculate_all(
            self.y_true,
            self.y_pred,
            y_train=self.y_train,
            lower_bound=[90.0, 190.0, 390.0],
            upper_bound=[120.0, 210.0, 410.0],
        )
        assert result["mape"] == pytest.approx(0.1 / 3)
        assert result["interval_coverage"] == 100.0

    @pytest.mark.parametrize(
        "call",
        [
            lambda: TemporalMetrics.smape([1.0, 2.0], [1.0]),
            lambda: TemporalMetrics.mape([1.0, 2.0], [1.0]),
            lambda: TemporalMetrics.forecast_bias([1.0, 2.0], [1.0]),
            lambda: TemporalMetrics.mase([1.0, 2.0], [1.0], [1.0, 2.0]),
            lambda: TemporalMetrics.rmsse([1.0, 2.0], [1.0], [1.0, 2.0]),
            lambda: TemporalMetrics().calculate_all([1.0, 2.0], [1.0]),
        ],
    )
    def test_mismatched_lengths_raise(self, call):
        with pytest.raises(ValueError, match="different lengths"):
            call()

    @pytest.mark.parametrize(
        ("metric", "kwargs"),
        [
            ("mase", {"y_train": [1.0, 2.0]}),
            ("smape", {}),
            ("mape", {}),
            ("rmsse", {"y_train": [1.0, 2.0]}),
            ("forecast_bias", {}),
            ("calculate_all", {}),
        ],
    )
    def test_empty_pair_raises(self, metric, kwargs):
        with pytest.raises(ValueError, match="^need at least one value$"):
            getattr(TemporalMetrics(), metric)([], [], **kwargs)

    def test_one_empty_input_raises_length_error(self):
        with pytest.raises(ValueError, match="different lengths: 0 != 1"):
            TemporalMetrics.forecast_bias([], [1.0])

    def test_mismatched_interval_lengths_raise(self):
        with pytest.raises(ValueError, match="different lengths"):
            TemporalMetrics.prediction_interval_coverage([1.0, 2.0], [0.0, 1.0], [2.0])

    def test_empty_interval_raises(self):
        with pytest.raises(ValueError, match="need at least one value"):
            TemporalMetrics.prediction_interval_coverage([], [], [])

    def test_crossed_interval_bounds_raise_with_index(self):
        with pytest.raises(ValueError, match="index 1"):
            TemporalMetrics.prediction_interval_coverage(
                [1.0, 5.0, 2.0],
                [0.0, 6.0, 3.0],
                [2.0, 4.0, 1.0],
            )


@pytest.mark.parametrize("metric", [TemporalMetrics.mase, TemporalMetrics.rmsse])
@pytest.mark.parametrize("period", [0, -2, 2.5, True])
def test_invalid_seasonal_period(metric, period):
    with pytest.raises(ValueError, match="seasonal_period"):
        metric([1, 2], [2, 3], [1, 3, 5, 7], seasonal_period=period)


@pytest.mark.parametrize("metric", [TemporalMetrics.mase, TemporalMetrics.rmsse])
@pytest.mark.parametrize("length", [1, 2])
def test_insufficient_seasonal_history(metric, length):
    with pytest.raises(ValueError, match=rf"y_train.*{length}.*seasonal_period.*2"):
        metric([1, 2], [2, 3], [1] * length, seasonal_period=2)


@pytest.mark.parametrize("metric", [TemporalMetrics.mase, TemporalMetrics.rmsse])
def test_numpy_seasonal_period(metric):
    assert metric([1, 2], [2, 3], [1, 3, 5], seasonal_period=np.int64(2)) == 0.25


def test_calculate_all_rejects_short_history():
    with pytest.raises(ValueError, match="y_train"):
        TemporalMetrics().calculate_all([1, 2, 3], [2, 3, 4], y_train=[1])

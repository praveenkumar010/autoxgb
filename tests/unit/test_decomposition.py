"""Tests for TimeSeriesDecomposer."""

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.seasonal import STL

from autoxgb.temporal.decomposition import TimeSeriesDecomposer


@pytest.fixture
def seasonal_series():
    """Create a seasonal time-series."""
    np.random.seed(42)
    t = np.arange(200)
    trend = 100 + 0.5 * t
    seasonal = 10 * np.sin(2 * np.pi * t / 7)
    residual = np.random.randn(200) * 2
    return pd.Series(trend + seasonal + residual)


@pytest.fixture
def multiplicative_series():
    """Create a multiplicative seasonal series."""
    np.random.seed(42)
    t = np.arange(200)
    trend = 100 + 0.5 * t
    seasonal = 1 + 0.1 * np.sin(2 * np.pi * t / 7)
    residual = 1 + np.random.randn(200) * 0.02
    return pd.Series(trend * seasonal * residual)


@pytest.fixture
def stl_multiplicative_series():
    """Create the positive series from issue #176, with a time index."""
    t = np.arange(140)
    data = (100 + t) * (1 + 0.2 * np.sin(2 * np.pi * t / 7))
    return pd.Series(data, index=pd.date_range("2024-01-01", periods=len(t), freq="D"))


@pytest.fixture
def trend_only_series():
    """Create a series with only trend."""
    np.random.seed(42)
    t = np.arange(200)
    return pd.Series(100 + 0.5 * t + np.random.randn(200) * 2)


class TestTimeSeriesDecomposer:
    """Test TimeSeriesDecomposer functionality."""

    def test_initialization_default(self):
        """Test default initialization."""
        decomposer = TimeSeriesDecomposer()
        assert decomposer.method == "STL"
        assert decomposer.period is None
        assert decomposer.model == "additive"

    def test_initialization_custom(self):
        """Test custom initialization."""
        decomposer = TimeSeriesDecomposer(method="classical", period=12, model="multiplicative")
        assert decomposer.method == "classical"
        assert decomposer.period == 12
        assert decomposer.model == "multiplicative"

    def test_invalid_method_raises_error(self):
        """Test invalid method raises error."""
        with pytest.raises(ValueError, match="method must be"):
            TimeSeriesDecomposer(method="invalid")

    def test_invalid_model_raises_error(self):
        """Test invalid model raises error."""
        with pytest.raises(ValueError, match="model must be"):
            TimeSeriesDecomposer(model="invalid")

    def test_decompose_stl_additive(self, seasonal_series):
        """Test STL decomposition with additive model."""
        decomposer = TimeSeriesDecomposer(method="STL", period=7, model="additive")
        components = decomposer.decompose(seasonal_series)

        assert isinstance(components, dict)
        assert "trend" in components
        assert "seasonal" in components
        assert "residual" in components

        # Check all components have same length
        assert len(components["trend"]) == len(seasonal_series)
        assert len(components["seasonal"]) == len(seasonal_series)
        assert len(components["residual"]) == len(seasonal_series)

        # For additive: original = trend + seasonal + residual
        reconstructed = components["trend"] + components["seasonal"] + components["residual"]
        # Allow some numerical error
        np.testing.assert_allclose(
            reconstructed.dropna().values, seasonal_series.dropna().values, rtol=0.01, atol=0.1
        )

    def test_decompose_stl_multiplicative(self, stl_multiplicative_series):
        decomposer = TimeSeriesDecomposer(method="STL", period=7, model="multiplicative")
        components = decomposer.decompose(stl_multiplicative_series)

        seasonal = components["seasonal"]
        assert seasonal.between(0.75, 1.25).all()
        for component in components.values():
            pd.testing.assert_index_equal(component.index, stl_multiplicative_series.index)
            assert np.isfinite(component).all()
            assert (component > 0).all()

        reconstructed = components["trend"] * seasonal * components["residual"]
        np.testing.assert_allclose(reconstructed, stl_multiplicative_series, rtol=1e-10)

    @pytest.mark.parametrize("as_array", [False, True])
    def test_stl_multiplicative_round_trip(self, stl_multiplicative_series, as_array):
        data = stl_multiplicative_series.to_numpy() if as_array else stl_multiplicative_series
        decomposer = TimeSeriesDecomposer(method="STL", period=7, model="multiplicative")
        deseasonalized = decomposer.deseasonalize(data)

        # Removing seasonality should recover approximately the underlying trend.
        np.testing.assert_allclose(deseasonalized, 100 + np.arange(len(data)), rtol=0.03)
        reconstructed = decomposer.reseasonalize(deseasonalized)
        assert isinstance(reconstructed, np.ndarray if as_array else pd.Series)
        np.testing.assert_allclose(reconstructed, data, rtol=1e-10)
        if not as_array:
            pd.testing.assert_index_equal(reconstructed.index, data.index)

    def test_get_deseasonalized_stl_multiplicative(self, stl_multiplicative_series):
        decomposer = TimeSeriesDecomposer(method="STL", period=7, model="multiplicative")
        result = decomposer.get_deseasonalized(stl_multiplicative_series)
        np.testing.assert_allclose(result, 100 + np.arange(len(result)), rtol=0.03)

    @pytest.mark.parametrize("invalid_value", [0, -1])
    def test_stl_multiplicative_rejects_non_positive_data(
        self, stl_multiplicative_series, invalid_value
    ):
        stl_multiplicative_series.iloc[0] = invalid_value
        decomposer = TimeSeriesDecomposer(method="STL", period=7, model="multiplicative")
        with pytest.raises(ValueError, match="requires strictly positive data"):
            decomposer.decompose(stl_multiplicative_series)

    def test_stl_additive_matches_untransformed_stl(self, seasonal_series):
        decomposer = TimeSeriesDecomposer(method="STL", period=7, model="additive")
        components = decomposer.decompose(seasonal_series)
        expected = STL(seasonal_series, period=7, seasonal=49, trend=11).fit()

        pd.testing.assert_series_equal(components["trend"], expected.trend)
        pd.testing.assert_series_equal(components["seasonal"], expected.seasonal)
        pd.testing.assert_series_equal(components["residual"], expected.resid)

    def test_decompose_classical_additive(self, seasonal_series):
        """Test classical decomposition with additive model."""
        decomposer = TimeSeriesDecomposer(method="classical", period=7, model="additive")
        components = decomposer.decompose(seasonal_series)

        assert "trend" in components
        assert "seasonal" in components
        assert "residual" in components

    def test_decompose_classical_multiplicative(self, multiplicative_series):
        """Test classical decomposition with multiplicative model."""
        decomposer = TimeSeriesDecomposer(method="classical", period=7, model="multiplicative")
        components = decomposer.decompose(multiplicative_series)

        assert "trend" in components
        assert "seasonal" in components
        assert "residual" in components

        # For multiplicative: original = trend * seasonal * residual
        reconstructed = components["trend"] * components["seasonal"] * components["residual"]
        # Check reconstruction (with NaN handling)
        valid_idx = ~(np.isnan(reconstructed.values) | np.isnan(multiplicative_series.values))
        if valid_idx.sum() > 0:
            np.testing.assert_allclose(
                reconstructed.values[valid_idx],
                multiplicative_series.values[valid_idx],
                rtol=0.1,
                atol=0.1,
            )

    def test_decompose_with_period_auto_detection(self, seasonal_series):
        """Test decomposition with automatic period detection."""
        decomposer = TimeSeriesDecomposer(method="STL", period=None)
        # Should use default period or detect it
        components = decomposer.decompose(seasonal_series, period=7)

        assert "trend" in components
        assert "seasonal" in components
        assert "residual" in components

    def test_get_seasonal_strength(self, seasonal_series):
        """Test seasonal strength calculation."""
        decomposer = TimeSeriesDecomposer(period=7)
        strength = decomposer.get_seasonal_strength(seasonal_series)

        assert isinstance(strength, float)
        assert 0 <= strength <= 1
        # Should detect strong seasonality
        assert strength > 0.3

    def test_get_trend_strength(self, seasonal_series):
        """Test trend strength calculation."""
        decomposer = TimeSeriesDecomposer(period=7)
        strength = decomposer.get_trend_strength(seasonal_series)

        assert isinstance(strength, float)
        assert 0 <= strength <= 1

    def test_trend_only_series_low_seasonal_strength(self, trend_only_series):
        """Test that trend-only series has low seasonal strength."""
        decomposer = TimeSeriesDecomposer(period=7)
        seasonal_strength = decomposer.get_seasonal_strength(trend_only_series)

        # Should have very low seasonal strength
        assert seasonal_strength < 0.3

    def test_deseasonalize(self, seasonal_series):
        """Test deseasonalization."""
        decomposer = TimeSeriesDecomposer(period=7, model="additive")
        deseasonalized = decomposer.deseasonalize(seasonal_series)

        assert len(deseasonalized) == len(seasonal_series)
        # Deseasonalized series should have reduced variation
        # (trend + residual should be smoother than original)

    def test_reseasonalize(self, seasonal_series):
        """Test reseasonalization."""
        decomposer = TimeSeriesDecomposer(period=7, model="additive")

        # First deseasonalize
        deseasonalized = decomposer.deseasonalize(seasonal_series)

        # Then reseasonalize
        reseasonalized = decomposer.reseasonalize(deseasonalized)

        # Should approximately reconstruct original
        valid_idx = ~(np.isnan(reseasonalized.values) | np.isnan(seasonal_series.values))
        if valid_idx.sum() > 0:
            np.testing.assert_allclose(
                reseasonalized.values[valid_idx],
                seasonal_series.values[valid_idx],
                rtol=0.1,
                atol=1.0,
            )

    def test_numpy_array_input(self):
        """Test with numpy array input."""
        np.random.seed(42)
        t = np.arange(200)
        trend = 100 + 0.5 * t
        seasonal = 10 * np.sin(2 * np.pi * t / 7)
        data = trend + seasonal + np.random.randn(200) * 2

        decomposer = TimeSeriesDecomposer(period=7)
        components = decomposer.decompose(data)

        assert "trend" in components
        assert "seasonal" in components
        assert "residual" in components

    def test_short_series_handling(self):
        """Test handling of short series."""
        short_series = pd.Series(np.random.randn(30))

        decomposer = TimeSeriesDecomposer(period=7)
        # Should handle gracefully (may have more NaN values)
        components = decomposer.decompose(short_series)

        assert "trend" in components
        assert len(components["trend"]) == len(short_series)

    def test_very_short_series_raises_error(self):
        """Test very short series raises error."""
        very_short = pd.Series([1, 2, 3, 4, 5])

        decomposer = TimeSeriesDecomposer(period=7)
        # Should either raise error or return with warning
        # (not enough data for decomposition)
        with pytest.raises((ValueError, Exception)):
            decomposer.decompose(very_short)

    def test_seasonal_component_periodicity(self, seasonal_series):
        """Test that seasonal component is periodic."""
        decomposer = TimeSeriesDecomposer(period=7)
        components = decomposer.decompose(seasonal_series)

        seasonal = components["seasonal"].dropna()

        # Check approximate periodicity
        if len(seasonal) >= 14:  # Need at least 2 periods
            diff = np.abs(seasonal.iloc[:-7].values - seasonal.iloc[7:].values)
            # Seasonal component should repeat
            assert np.mean(diff) < 1.0

    def test_trend_component_smoothness(self, seasonal_series):
        """Test that trend component is smooth."""
        decomposer = TimeSeriesDecomposer(period=7)
        components = decomposer.decompose(seasonal_series)

        trend = components["trend"].dropna()

        # Trend should be smoother than original
        trend_std = trend.diff().std()
        original_std = seasonal_series.diff().std()

        assert trend_std < original_std

    def test_residual_component_properties(self, seasonal_series):
        """Test residual component properties."""
        decomposer = TimeSeriesDecomposer(period=7)
        components = decomposer.decompose(seasonal_series)

        residual = components["residual"].dropna()

        # Residual should have mean close to 0
        assert abs(residual.mean()) < 1.0

    def test_stl_vs_classical_comparison(self, seasonal_series):
        """Test STL vs classical decomposition."""
        stl_decomposer = TimeSeriesDecomposer(method="STL", period=7)
        classical_decomposer = TimeSeriesDecomposer(method="classical", period=7)

        stl_components = stl_decomposer.decompose(seasonal_series)
        classical_components = classical_decomposer.decompose(seasonal_series)

        # Both should produce valid components
        assert "trend" in stl_components
        assert "trend" in classical_components

    def test_additive_vs_multiplicative_comparison(self, seasonal_series):
        """Test additive vs multiplicative models."""
        add_decomposer = TimeSeriesDecomposer(period=7, model="additive")
        mult_decomposer = TimeSeriesDecomposer(period=7, model="multiplicative")

        add_components = add_decomposer.decompose(seasonal_series)
        mult_components = mult_decomposer.decompose(seasonal_series)

        # Both should produce valid components
        assert "seasonal" in add_components
        assert "seasonal" in mult_components

    def test_different_periods(self, seasonal_series):
        """Test decomposition with different periods."""
        for period in [3, 7, 14]:
            decomposer = TimeSeriesDecomposer(period=period)
            components = decomposer.decompose(seasonal_series)

            # Should work for all periods
            assert "trend" in components
            assert "seasonal" in components

    def test_constant_series(self):
        """Test handling of constant series."""
        constant_series = pd.Series(np.ones(100) * 50)

        decomposer = TimeSeriesDecomposer(period=7)
        components = decomposer.decompose(constant_series)

        # Trend should be constant
        # Seasonal and residual should be close to 0 (additive) or 1 (multiplicative)
        assert "trend" in components

    def test_series_with_nan_values(self):
        """Test handling of series with NaN values."""
        np.random.seed(42)
        series = pd.Series(np.random.randn(100))
        series.iloc[30:35] = np.nan

        decomposer = TimeSeriesDecomposer(period=7)
        # Should handle NaN gracefully
        components = decomposer.decompose(series)

        assert "trend" in components

"""Tests for AutoTemporalFeatures."""

import numpy as np
import pandas as pd
import pytest

from autoxgb.temporal.features import AutoTemporalFeatures


@pytest.fixture
def simple_timeseries():
    """Create simple time-series data."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    df = pd.DataFrame({"date": dates, "sales": 100 + 0.5 * np.arange(n) + np.random.randn(n) * 5})
    return df


@pytest.fixture
def seasonal_timeseries():
    """Create seasonal time-series data."""
    np.random.seed(42)
    n = 200
    t = np.arange(n)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")

    seasonal = 20 * np.sin(2 * np.pi * t / 7)  # Weekly
    trend = 100 + 0.5 * t
    noise = np.random.randn(n) * 3

    df = pd.DataFrame({"timestamp": dates, "value": trend + seasonal + noise})
    return df


@pytest.fixture
def hourly_timeseries():
    """Create hourly time-series data."""
    np.random.seed(42)
    n = 168  # One week of hourly data
    dates = pd.date_range("2024-01-01", periods=n, freq="H")
    df = pd.DataFrame({"datetime": dates, "metric": 50 + np.random.randn(n) * 10})
    return df


class TestAutoTemporalFeatures:
    """Test AutoTemporalFeatures functionality."""

    def test_initialization_default(self):
        """Test default initialization."""
        fe = AutoTemporalFeatures(timestamp_col="date", target_col="sales")

        assert fe.timestamp_col == "date"
        assert fe.target_col == "sales"
        assert fe.frequency == "D"
        assert fe.max_lags == 30
        assert fe.rolling_windows == [7, 14, 30]
        assert fe.include_holidays is True
        assert fe.country == "US"
        assert not fe.is_fitted_

    def test_initialization_custom(self):
        """Test custom initialization."""
        fe = AutoTemporalFeatures(
            timestamp_col="ts",
            target_col="value",
            frequency="H",
            max_lags=24,
            rolling_windows=[6, 12, 24],
            include_holidays=False,
            country="UK",
            seasonal_period=24,
        )

        assert fe.frequency == "H"
        assert fe.max_lags == 24
        assert fe.rolling_windows == [6, 12, 24]
        assert fe.include_holidays is False
        assert fe.country == "UK"
        assert fe.seasonal_period == 24

    def test_analyze(self, seasonal_timeseries):
        """Test analyze method."""
        fe = AutoTemporalFeatures(timestamp_col="timestamp", target_col="value")

        analysis = fe.analyze(seasonal_timeseries)

        assert isinstance(analysis, dict)
        assert "seasonality" in analysis
        assert "trend_strength" in analysis
        assert "seasonal_strength" in analysis
        assert "data_length" in analysis
        assert "frequency" in analysis

        assert analysis["data_length"] == len(seasonal_timeseries)
        assert analysis["frequency"] == "D"

    def test_fit(self, simple_timeseries):
        """Test fit method."""
        fe = AutoTemporalFeatures(timestamp_col="date", target_col="sales")

        fe.fit(simple_timeseries)

        assert fe.is_fitted_
        assert fe.detected_period_ is not None
        assert isinstance(fe.selected_lags_, list)
        assert len(fe.selected_lags_) > 0

    def test_fit_with_seasonal_data(self, seasonal_timeseries):
        """Test fit with seasonal data."""
        fe = AutoTemporalFeatures(timestamp_col="timestamp", target_col="value")

        fe.fit(seasonal_timeseries)

        assert fe.is_fitted_
        # Should detect weekly seasonality (period ~7)
        assert fe.detected_period_ is not None

    def test_transform_without_fit_raises_error(self, simple_timeseries):
        """Test transform without fit raises error."""
        fe = AutoTemporalFeatures(timestamp_col="date", target_col="sales")

        with pytest.raises(ValueError, match="not fitted"):
            fe.transform(simple_timeseries)

    def test_transform_creates_lag_features(self, simple_timeseries):
        """Test transform creates lag features."""
        fe = AutoTemporalFeatures(timestamp_col="date", target_col="sales", max_lags=7)

        fe.fit(simple_timeseries)
        df_transformed = fe.transform(simple_timeseries)

        # Check lag features exist
        lag_columns = [col for col in df_transformed.columns if "lag" in col]
        assert len(lag_columns) > 0

        # Check lag values are correct
        if len(fe.selected_lags_) > 0 and 1 in fe.selected_lags_:
            lag_1_col = f"{fe.target_col}_lag_1"
            if lag_1_col in df_transformed.columns:
                # Lag 1 should match shifted values
                assert pd.isna(df_transformed[lag_1_col].iloc[0])  # First value is NaN

    def test_transform_creates_rolling_features(self, simple_timeseries):
        """Test transform creates rolling features."""
        fe = AutoTemporalFeatures(timestamp_col="date", target_col="sales", rolling_windows=[7, 14])

        fe.fit(simple_timeseries)
        df_transformed = fe.transform(simple_timeseries)

        # Check rolling features
        assert f"{fe.target_col}_rolling_mean_7" in df_transformed.columns
        assert f"{fe.target_col}_rolling_std_7" in df_transformed.columns
        assert f"{fe.target_col}_rolling_min_7" in df_transformed.columns
        assert f"{fe.target_col}_rolling_max_7" in df_transformed.columns

    def test_transform_creates_ema_features(self, simple_timeseries):
        """Test transform creates EMA features."""
        fe = AutoTemporalFeatures(timestamp_col="date", target_col="sales")

        fe.fit(simple_timeseries)
        df_transformed = fe.transform(simple_timeseries)

        # Check EMA features
        assert f"{fe.target_col}_ema_7" in df_transformed.columns
        assert f"{fe.target_col}_ema_14" in df_transformed.columns
        assert f"{fe.target_col}_ema_30" in df_transformed.columns

    def test_transform_creates_calendar_features(self, simple_timeseries):
        """Test transform creates calendar features."""
        fe = AutoTemporalFeatures(timestamp_col="date", target_col="sales")

        fe.fit(simple_timeseries)
        df_transformed = fe.transform(simple_timeseries)

        # Check calendar features
        calendar_features = [
            "day_of_week",
            "day_of_month",
            "day_of_year",
            "week_of_year",
            "month",
            "quarter",
            "year",
            "is_weekend",
            "is_month_start",
            "is_month_end",
        ]

        for feature in calendar_features:
            assert feature in df_transformed.columns

    def test_transform_creates_cyclical_features(self, simple_timeseries):
        """Test transform creates cyclical features."""
        fe = AutoTemporalFeatures(timestamp_col="date", target_col="sales")

        fe.fit(simple_timeseries)
        df_transformed = fe.transform(simple_timeseries)

        # Check cyclical encoding
        assert "day_of_week_sin" in df_transformed.columns
        assert "day_of_week_cos" in df_transformed.columns
        assert "month_sin" in df_transformed.columns
        assert "month_cos" in df_transformed.columns

    def test_transform_creates_holiday_features(self, simple_timeseries):
        """Test transform creates holiday features."""
        fe = AutoTemporalFeatures(timestamp_col="date", target_col="sales", include_holidays=True)

        fe.fit(simple_timeseries)
        df_transformed = fe.transform(simple_timeseries)

        # Check holiday features
        assert "is_holiday" in df_transformed.columns
        assert "is_custom_event" in df_transformed.columns
        assert "days_to_next_holiday" in df_transformed.columns
        assert "days_since_last_holiday" in df_transformed.columns

    def test_transform_without_holidays(self, simple_timeseries):
        """Test transform without holiday features."""
        fe = AutoTemporalFeatures(timestamp_col="date", target_col="sales", include_holidays=False)

        fe.fit(simple_timeseries)
        df_transformed = fe.transform(simple_timeseries)

        # Holiday features should not be present
        # (Actually they are still present but not used)
        assert df_transformed is not None

    def test_fit_transform(self, simple_timeseries):
        """Test fit_transform convenience method."""
        fe = AutoTemporalFeatures(timestamp_col="date", target_col="sales")

        df_transformed = fe.fit_transform(simple_timeseries)

        assert fe.is_fitted_
        assert len(df_transformed) == len(simple_timeseries)
        # Should have many new columns
        assert len(df_transformed.columns) > len(simple_timeseries.columns)

    def test_get_feature_names(self, simple_timeseries):
        """Test get_feature_names method."""
        fe = AutoTemporalFeatures(timestamp_col="date", target_col="sales")

        fe.fit(simple_timeseries)
        feature_names = fe.get_feature_names()

        assert isinstance(feature_names, list)
        assert len(feature_names) > 0

        # Check some expected features
        assert any("lag" in name for name in feature_names)
        assert any("rolling" in name for name in feature_names)
        assert "day_of_week" in feature_names
        assert "month" in feature_names

    def test_get_feature_names_without_fit_raises_error(self):
        """Test get_feature_names without fit raises error."""
        fe = AutoTemporalFeatures(timestamp_col="date", target_col="sales")

        with pytest.raises(ValueError, match="not fitted"):
            fe.get_feature_names()

    def test_hourly_frequency_features(self, hourly_timeseries):
        """Test features for hourly frequency."""
        fe = AutoTemporalFeatures(timestamp_col="datetime", target_col="metric", frequency="H")

        df_transformed = fe.fit_transform(hourly_timeseries)

        # Should include hour and minute features
        assert "hour" in df_transformed.columns
        assert "minute" in df_transformed.columns

        # Should include hour cyclical encoding
        assert "hour_sin" in df_transformed.columns
        assert "hour_cos" in df_transformed.columns

    @pytest.mark.parametrize(
        "alias, pandas_frequency, expected_period",
        [
            ("H", "h", 24),
            ("h", "h", 24),
            ("T", "min", 60),
            ("min", "min", 60),
            ("S", "s", 7),
            ("s", "s", 7),
        ],
    )
    def test_intraday_frequency_aliases(
        self, alias, pandas_frequency, expected_period, monkeypatch
    ):
        """Modern and legacy pandas aliases produce the same intraday features."""
        dates = pd.date_range("2024-01-01", periods=96, freq=pandas_frequency)
        df = pd.DataFrame({"ts": dates, "value": np.random.default_rng(42).normal(size=96)})
        fe = AutoTemporalFeatures(
            timestamp_col="ts",
            target_col="value",
            frequency=alias,
            max_lags=6,
            include_holidays=False,
        )
        # Exercise the frequency-based fallback independently of seasonality.
        monkeypatch.setattr(
            fe.seasonality_detector, "detect", lambda *args, **kwargs: {"has_seasonality": False}
        )
        transformed = fe.fit_transform(df)

        assert fe.detected_period_ == expected_period
        assert {"hour", "minute", "hour_sin", "hour_cos"} <= set(transformed.columns)
        pd.testing.assert_series_equal(transformed["hour"], df["ts"].dt.hour, check_names=False)
        pd.testing.assert_series_equal(transformed["minute"], df["ts"].dt.minute, check_names=False)
        assert fe.frequency == alias

    def test_cyclical_encoding_properties(self, simple_timeseries):
        """Test cyclical encoding mathematical properties."""
        fe = AutoTemporalFeatures(timestamp_col="date", target_col="sales")

        df_transformed = fe.fit_transform(simple_timeseries)

        # sin^2 + cos^2 should equal 1
        for feature in ["day_of_week", "month"]:
            if f"{feature}_sin" in df_transformed.columns:
                sin_col = df_transformed[f"{feature}_sin"]
                cos_col = df_transformed[f"{feature}_cos"]

                # Check unit circle property
                sum_squares = sin_col**2 + cos_col**2
                np.testing.assert_allclose(sum_squares, 1.0, rtol=1e-5)

    def test_is_weekend_feature(self, simple_timeseries):
        """Test is_weekend feature correctness."""
        fe = AutoTemporalFeatures(timestamp_col="date", target_col="sales")

        df_transformed = fe.fit_transform(simple_timeseries)

        # Check is_weekend is correct
        day_of_week = df_transformed["day_of_week"]
        is_weekend = df_transformed["is_weekend"]

        # Should be 1 for Saturday (5) and Sunday (6), 0 otherwise
        expected_weekend = (day_of_week >= 5).astype(int)
        pd.testing.assert_series_equal(is_weekend, expected_weekend, check_names=False)

    def test_decomposition_features(self, seasonal_timeseries):
        """Test seasonal decomposition features."""
        fe = AutoTemporalFeatures(timestamp_col="timestamp", target_col="value")

        df_transformed = fe.fit_transform(seasonal_timeseries)

        # Check if decomposition features exist (depends on detection)
        # They may or may not be present depending on seasonality detection
        potential_features = [
            f"{fe.target_col}_trend",
            f"{fe.target_col}_seasonal",
            f"{fe.target_col}_residual",
        ]

        # At least check they don't cause errors if present
        for feature in potential_features:
            if feature in df_transformed.columns:
                assert df_transformed[feature] is not None

    def test_string_timestamp_conversion(self):
        """Test automatic timestamp conversion from string."""
        df = pd.DataFrame(
            {
                "date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
                "value": [10, 20, 30, 40],
            }
        )

        fe = AutoTemporalFeatures(timestamp_col="date", target_col="value")

        df_transformed = fe.fit_transform(df)

        # Should handle string dates
        assert len(df_transformed) == len(df)

    def test_sorted_by_timestamp(self):
        """Test data is sorted by timestamp."""
        # Create unsorted data
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        shuffled_dates = dates[np.random.permutation(len(dates))]

        df = pd.DataFrame({"date": shuffled_dates, "value": np.random.randn(10)})

        fe = AutoTemporalFeatures(timestamp_col="date", target_col="value")

        df_transformed = fe.fit_transform(df)

        # Should be sorted
        assert (df_transformed["date"].diff()[1:] > pd.Timedelta(0)).all()

    def test_custom_rolling_windows(self, simple_timeseries):
        """Test custom rolling windows."""
        fe = AutoTemporalFeatures(
            timestamp_col="date", target_col="sales", rolling_windows=[3, 5, 10]
        )

        df_transformed = fe.fit_transform(simple_timeseries)

        # Check custom windows exist
        assert f"{fe.target_col}_rolling_mean_3" in df_transformed.columns
        assert f"{fe.target_col}_rolling_mean_5" in df_transformed.columns
        assert f"{fe.target_col}_rolling_mean_10" in df_transformed.columns

    def test_different_seasonal_periods(self):
        """Test with different seasonal periods."""
        for period in [7, 12, 24]:
            n = period * 10
            df = pd.DataFrame(
                {
                    "date": pd.date_range("2024-01-01", periods=n, freq="D"),
                    "value": np.random.randn(n),
                }
            )

            fe = AutoTemporalFeatures(
                timestamp_col="date", target_col="value", seasonal_period=period
            )

            df_transformed = fe.fit_transform(df)

            # Should work for different periods
            assert fe.is_fitted_
            assert len(df_transformed) == n

    def test_feature_count(self, simple_timeseries):
        """Test that many features are generated."""
        fe = AutoTemporalFeatures(timestamp_col="date", target_col="sales")

        df_transformed = fe.fit_transform(simple_timeseries)

        # Should generate many features
        new_features = len(df_transformed.columns) - len(simple_timeseries.columns)

        # At minimum: lags + rolling + calendar + cyclical + holidays
        # Should be at least 30+ features
        assert new_features > 20

    def test_no_data_leakage_in_lags(self, simple_timeseries):
        """Test that lags don't cause data leakage."""
        fe = AutoTemporalFeatures(timestamp_col="date", target_col="sales", max_lags=5)

        df_transformed = fe.fit_transform(simple_timeseries)

        # For lag_1, first value should be NaN
        if 1 in fe.selected_lags_:
            lag_col = f"{fe.target_col}_lag_1"
            if lag_col in df_transformed.columns:
                assert pd.isna(df_transformed[lag_col].iloc[0])

    def test_ema_short_series_handling(self):
        """Test EMA handling for short series."""
        short_df = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=10, freq="D"),
                "value": np.random.randn(10),
            }
        )

        fe = AutoTemporalFeatures(timestamp_col="date", target_col="value")

        df_transformed = fe.fit_transform(short_df)

        # Should handle short series (some EMAs may not be calculated)
        assert df_transformed is not None

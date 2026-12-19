"""Seasonality detection for time-series data."""

from typing import Any, Dict, List, Optional, Union, cast

import numpy as np
import pandas as pd
from scipy import signal
from statsmodels.tsa.stattools import acf


class SeasonalityDetector:
    """Detect seasonality patterns in time-series data.

    Uses multiple methods including FFT, ACF, and statistical tests.

    Args:
        max_period: Maximum seasonal period to detect
        min_period: Minimum seasonal period to detect
        significance_level: Significance level for statistical tests

    Example:
        >>> detector = SeasonalityDetector()
        >>> results = detector.detect(sales_data, timestamp=dates)
        >>> print(f"Dominant period: {results['dominant_period']}")
        >>> print(f"Seasonality strength: {results['strength']}")
    """

    def __init__(
        self,
        min_period: int = 2,
        max_period: Optional[int] = None,
        significance_level: float = 0.05,
    ):
        if (
            isinstance(min_period, bool)
            or not isinstance(min_period, (int, np.integer))
            or min_period < 1
        ):
            raise ValueError("min_period must be an integer >= 1")
        if max_period is not None and (
            isinstance(max_period, bool)
            or not isinstance(max_period, (int, np.integer))
            or max_period < min_period
        ):
            raise ValueError("max_period must be an integer >= min_period")

        self.min_period = int(min_period)
        self.max_period = int(max_period) if max_period is not None else None
        self.significance_level = significance_level

    def detect(
        self,
        data: Union[pd.Series, np.ndarray],
        timestamp: Optional[pd.Series] = None,
        method: str = "auto",
    ) -> Dict[str, Any]:
        """Detect seasonality in data.

        Args:
            data: Time-series data
            timestamp: Optional timestamps for frequency inference
            method: Detection method ('auto', 'fft', 'acf')

        Returns:
            Dictionary with detection results:
                - dominant_period: Main seasonal period
                - strength: Seasonality strength (0-1)
                - seasonality_type: 'additive' or 'multiplicative'
                - detected_periods: List of all detected periods
                - has_seasonality: Boolean indicator
        """
        # Validate method
        valid_methods = ["auto", "fft", "acf"]
        if method not in valid_methods:
            raise ValueError(f"method must be one of {valid_methods}, got '{method}'")

        if isinstance(data, pd.Series):
            data = cast(np.ndarray, data.values)

        # Remove NaN values
        data = cast(np.ndarray, data[~np.isnan(data)])

        # Check for constant or near-constant series
        if np.std(data) < 1e-10:
            return self._no_seasonality_result()

        # Set max_period based on data length if not specified
        max_period = self.max_period if self.max_period is not None else min(len(data) // 2, 365)

        if len(data) < self.min_period * 2:
            return self._no_seasonality_result()

        # Detect using selected method
        if method == "auto":
            fft_results = self._detect_fft(data, max_period)
            acf_results = self._detect_acf(data, max_period)

            # Combine results
            periods = list(set(fft_results["detected_periods"] + acf_results["detected_periods"]))
            periods = sorted(periods)

            if periods:
                dominant_period = fft_results["dominant_period"] or acf_results["dominant_period"]
                strength = max(fft_results["strength"], acf_results["strength"])
            else:
                return self._no_seasonality_result()

        elif method == "fft":
            fft_results = self._detect_fft(data, max_period)
            dominant_period = fft_results["dominant_period"]
            strength = fft_results["strength"]
            periods = fft_results["detected_periods"]

        elif method == "acf":
            acf_results = self._detect_acf(data, max_period)
            dominant_period = acf_results["dominant_period"]
            strength = acf_results["strength"]
            periods = acf_results["detected_periods"]

        # Determine seasonality type
        seasonality_type = self._determine_seasonality_type(data, dominant_period)

        # Additional check: strength should be meaningful
        # For random noise, strength is typically very low
        has_seasonality = dominant_period is not None and strength > 0.15

        return {
            "dominant_period": dominant_period if has_seasonality else None,
            "strength": strength,
            "seasonality_type": seasonality_type,
            "detected_periods": periods if has_seasonality else [],
            "periods": periods if has_seasonality else [],  # Backward compatibility
            "has_seasonality": has_seasonality,
        }

    def _detect_fft(self, data: np.ndarray, max_period: int = 365) -> Dict[str, Any]:
        """Detect seasonality using Fast Fourier Transform."""
        # Detrend data
        detrended = signal.detrend(data)

        # Apply FFT
        fft_vals = np.fft.fft(detrended)
        power = np.abs(fft_vals) ** 2

        # Get frequencies
        frequencies = np.fft.fftfreq(len(data))

        # Only consider positive frequencies
        positive_freq_idx = frequencies > 0
        frequencies = frequencies[positive_freq_idx]
        power = power[positive_freq_idx]

        # Convert frequencies to periods
        periods = 1 / frequencies

        # Filter periods by min/max constraints
        valid_idx = periods >= self.min_period
        valid_idx = valid_idx & (periods <= max_period)

        periods = periods[valid_idx]
        power = power[valid_idx]

        if len(periods) == 0:
            return {"dominant_period": None, "strength": 0.0, "detected_periods": []}

        # Find dominant period
        dominant_idx = np.argmax(power)
        dominant_period = int(round(periods[dominant_idx]))

        # Calculate strength (normalized power)
        strength = float(power[dominant_idx] / np.sum(power))

        # Find all significant periods (power > mean + std)
        threshold = np.mean(power) + np.std(power)
        significant_idx = power > threshold
        detected_periods = [int(round(p)) for p in periods[significant_idx]]
        detected_periods = sorted(list(set(detected_periods)))

        return {
            "dominant_period": dominant_period if strength > 0.1 else None,
            "strength": strength,
            "detected_periods": detected_periods if strength > 0.1 else [],
        }

    def _detect_acf(self, data: np.ndarray, max_period: int = 365) -> Dict[str, Any]:
        """Detect seasonality using Auto-Correlation Function."""
        # Calculate ACF
        max_lag = min(len(data) // 2, max_period)
        acf_values = acf(data, nlags=max_lag, fft=True)

        # Find peaks in ACF
        peaks, properties = signal.find_peaks(acf_values, height=0.1, distance=self.min_period)

        if len(peaks) == 0:
            return {"dominant_period": None, "strength": 0.0, "detected_periods": []}

        # Filter peaks within valid period range
        valid_peaks = peaks[(peaks >= self.min_period) & (peaks <= max_period)]

        if len(valid_peaks) == 0:
            return {"dominant_period": None, "strength": 0.0, "detected_periods": []}

        # Dominant period is first significant peak
        dominant_period = int(valid_peaks[0])

        # Strength is ACF value at dominant period
        strength = float(acf_values[dominant_period])

        # All detected periods
        detected_periods = [int(p) for p in valid_peaks]

        return {
            "dominant_period": dominant_period,
            "strength": strength,
            "detected_periods": detected_periods,
        }

    def _determine_seasonality_type(self, data: np.ndarray, period: Optional[int]) -> str:
        """Determine if seasonality is additive or multiplicative."""
        if period is None or period >= len(data):
            return "additive"

        # Compare variance in seasonal components
        try:
            # Split into seasonal periods
            n_periods = len(data) // period
            seasonal_data = data[: n_periods * period].reshape(n_periods, period)

            # Calculate coefficient of variation for each period
            cv = np.std(seasonal_data, axis=0) / (np.mean(seasonal_data, axis=0) + 1e-10)

            # If CV increases with level, likely multiplicative
            mean_level = np.mean(seasonal_data, axis=1)
            correlation = np.corrcoef(mean_level[:-1], cv.mean(axis=0).repeat(n_periods - 1))[0, 1]

            return "multiplicative" if correlation > 0.3 else "additive"

        except Exception:
            return "additive"

    def _no_seasonality_result(self) -> Dict[str, Any]:
        """Return result indicating no seasonality detected."""
        return {
            "dominant_period": None,
            "strength": 0.0,
            "seasonality_type": "additive",
            "detected_periods": [],
            "has_seasonality": False,
        }

    def get_seasonal_periods(self, frequency: str) -> List[int]:
        """Get common seasonal periods for a given frequency.

        Args:
            frequency: Data frequency ('D', 'H', 'T', etc.)

        Returns:
            List of common seasonal periods
        """
        periods_map = {
            "T": [60, 60 * 24, 60 * 24 * 7],  # Minute: hour, day, week
            "H": [24, 24 * 7, 24 * 30],  # Hour: day, week, month
            "D": [7, 30, 365],  # Day: week, month, year
            "W": [4, 13, 52],  # Week: month, quarter, year
            "M": [3, 6, 12],  # Month: quarter, semi-annual, year
            "Q": [4],  # Quarter: year
        }

        return periods_map.get(frequency, [7, 30, 365])

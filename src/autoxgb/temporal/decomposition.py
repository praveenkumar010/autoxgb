"""Time-series decomposition methods."""

from types import SimpleNamespace
from typing import Dict, Optional, Union, cast

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL, seasonal_decompose


class TimeSeriesDecomposer:
    """Decompose time-series into trend, seasonal, and residual components.

    Supports STL (Seasonal-Trend decomposition using LOESS) and classical methods.

    Args:
        method: Decomposition method ('STL' or 'classical')
        period: Seasonal period
        seasonal_deg: Degree of seasonal smoothing for STL (0 or 1)
        trend_deg: Degree of trend smoothing for STL (0 or 1)
        model: Type of seasonality ('additive' or 'multiplicative')

    Example:
        >>> decomposer = TimeSeriesDecomposer(method='STL', period=7)
        >>> components = decomposer.decompose(sales_data)
        >>> trend = components['trend']
        >>> seasonal = components['seasonal']
    """

    def __init__(
        self,
        method: str = "STL",
        period: Optional[int] = None,
        seasonal_deg: int = 1,
        trend_deg: int = 1,
        model: str = "additive",
    ):
        # Validate method
        valid_methods = ["STL", "classical"]
        if method not in valid_methods:
            raise ValueError(f"method must be one of {valid_methods}, got '{method}'")

        # Validate model
        valid_models = ["additive", "multiplicative"]
        if model not in valid_models:
            raise ValueError(f"model must be one of {valid_models}, got '{model}'")

        self.method = method
        self.period = period
        self.seasonal_deg = seasonal_deg
        self.trend_deg = trend_deg
        self.model = model

        # Store last decomposition for reseasonalize
        self._last_seasonal: Optional[pd.Series] = None
        self._last_data_length: Optional[int] = None

    def decompose(
        self,
        data: Union[pd.Series, np.ndarray],
        period: Optional[int] = None,
    ) -> Dict[str, pd.Series]:
        """Decompose time-series into components.

        Args:
            data: Time-series data
            period: Seasonal period (overrides initialized period)

        Returns:
            Dictionary with keys: 'trend', 'seasonal', 'residual'
        """
        if isinstance(data, np.ndarray):
            data = pd.Series(data)

        period = period or self.period

        if period is None:
            raise ValueError("Period must be specified")

        if period >= len(data):
            raise ValueError(f"Period ({period}) must be less than data length ({len(data)})")

        if self.method == "STL":
            result = self._decompose_stl(data, period)
        elif self.method == "classical":
            result = self._decompose_classical(data, period)
        else:
            raise ValueError(f"Unknown decomposition method: {self.method}")

        # Store seasonal component for reseasonalize
        self._last_seasonal = result.seasonal
        self._last_data_length = len(data)

        return {
            "trend": result.trend,
            "seasonal": result.seasonal,
            "residual": result.resid,
        }

    def _decompose_stl(self, data: pd.Series, period: int):
        """Decompose using STL method."""
        # STL requires at least 2 full periods
        if len(data) < 2 * period:
            raise ValueError(
                f"STL requires at least {2 * period} observations "
                f"for period={period}, got {len(data)}"
            )

        # STL is additive. On the log scale its components describe multiplicative factors.
        if self.model == "multiplicative":
            if (data <= 0).any():
                raise ValueError("Multiplicative STL decomposition requires strictly positive data")
            data = cast(pd.Series, np.log(data))

        stl = STL(
            data,
            period=period,
            seasonal=self._get_seasonal_param(period),
            trend=self._get_trend_param(len(data), period),
            seasonal_deg=self.seasonal_deg,
            trend_deg=self.trend_deg,
        )

        result = stl.fit()
        if self.model == "multiplicative":
            return SimpleNamespace(
                trend=np.exp(result.trend),
                seasonal=np.exp(result.seasonal),
                resid=np.exp(result.resid),
            )
        return result

    def _decompose_classical(self, data: pd.Series, period: int):
        """Decompose using classical method."""
        return seasonal_decompose(
            data,
            model=self.model,
            period=period,
            extrapolate_trend="freq",
        )

    def _get_seasonal_param(self, period: int) -> int:
        """Calculate seasonal smoothing parameter for STL.

        Args:
            period: Seasonal period

        Returns:
            Seasonal smoothing parameter (must be odd)
        """
        # Default: 7 * period, must be odd
        seasonal = 7 * period
        if seasonal % 2 == 0:
            seasonal += 1
        return seasonal

    def _get_trend_param(self, n: int, period: int) -> int:
        """Calculate trend smoothing parameter for STL.

        Args:
            n: Length of data
            period: Seasonal period

        Returns:
            Trend smoothing parameter (must be odd)
        """
        # Default: smallest odd integer >= 1.5 * period / (1 - 1.5/seasonal)
        seasonal = self._get_seasonal_param(period)
        trend = int(np.ceil(1.5 * period / (1 - 1.5 / seasonal)))

        # Ensure odd and not larger than data length
        if trend % 2 == 0:
            trend += 1

        trend = min(trend, n - 1)
        if trend % 2 == 0:
            trend -= 1

        return max(trend, 3)  # Minimum of 3

    def fit_transform(
        self,
        data: pd.DataFrame,
        target_col: str,
        period: Optional[int] = None,
        add_to_dataframe: bool = True,
    ) -> pd.DataFrame:
        """Decompose and add components as features.

        Args:
            data: DataFrame with time-series data
            target_col: Name of target column
            period: Seasonal period
            add_to_dataframe: If True, add components to dataframe

        Returns:
            DataFrame with added decomposition features
        """
        components = self.decompose(data[target_col], period=period)

        if add_to_dataframe:
            df = data.copy()
            df[f"{target_col}_trend"] = components["trend"]
            df[f"{target_col}_seasonal"] = components["seasonal"]
            df[f"{target_col}_residual"] = components["residual"]
            return df
        else:
            # Return components as new DataFrame
            return pd.DataFrame(
                {
                    f"{target_col}_trend": components["trend"],
                    f"{target_col}_seasonal": components["seasonal"],
                    f"{target_col}_residual": components["residual"],
                },
                index=data.index,
            )

    def get_deseasonalized(
        self,
        data: Union[pd.Series, np.ndarray],
        period: Optional[int] = None,
    ) -> Union[pd.Series, np.ndarray]:
        """Remove seasonal component from data.

        Args:
            data: Time-series data
            period: Seasonal period

        Returns:
            Deseasonalized data
        """
        components = self.decompose(data, period=period)

        if self.model == "additive":
            deseasonalized = data - components["seasonal"]
        else:  # multiplicative
            deseasonalized = data / components["seasonal"]

        return deseasonalized

    def get_seasonal_strength(
        self,
        data: Union[pd.Series, np.ndarray],
        period: Optional[int] = None,
    ) -> float:
        """Calculate seasonal strength.

        Args:
            data: Time-series data
            period: Seasonal period

        Returns:
            Seasonal strength (0-1)
        """
        components = self.decompose(data, period=period)

        # Seasonal strength = 1 - Var(Residual) / Var(Seasonal + Residual)
        var_residual = np.var(components["residual"].dropna())
        var_seasonal_residual = np.var((components["seasonal"] + components["residual"]).dropna())

        if var_seasonal_residual == 0:
            return 0.0

        strength = max(0, 1 - var_residual / var_seasonal_residual)
        return float(strength)

    def get_trend_strength(
        self,
        data: Union[pd.Series, np.ndarray],
        period: Optional[int] = None,
    ) -> float:
        """Calculate trend strength.

        Args:
            data: Time-series data
            period: Seasonal period

        Returns:
            Trend strength (0-1)
        """
        components = self.decompose(data, period=period)

        # Trend strength = 1 - Var(Residual) / Var(Trend + Residual)
        var_residual = np.var(components["residual"].dropna())
        var_trend_residual = np.var((components["trend"] + components["residual"]).dropna())

        if var_trend_residual == 0:
            return 0.0

        strength = max(0, 1 - var_residual / var_trend_residual)
        return float(strength)

    def deseasonalize(
        self,
        data: Union[pd.Series, np.ndarray],
        period: Optional[int] = None,
    ) -> Union[pd.Series, np.ndarray]:
        """Remove seasonal component from data.

        Args:
            data: Time-series data
            period: Seasonal period

        Returns:
            Deseasonalized data (trend + residual)
        """
        was_array = isinstance(data, np.ndarray)
        if was_array:
            data = pd.Series(data)

        components = self.decompose(data, period=period)

        if self.model == "additive":
            # Deseasonalized = Original - Seasonal = Trend + Residual
            deseasonalized = data - components["seasonal"]
        else:  # multiplicative
            # Deseasonalized = Original / Seasonal = Trend * Residual
            deseasonalized = data / components["seasonal"]

        if was_array:
            return cast(np.ndarray, deseasonalized.values)
        return deseasonalized

    def reseasonalize(
        self,
        data: Union[pd.Series, np.ndarray],
    ) -> Union[pd.Series, np.ndarray]:
        """Add back the seasonal component to deseasonalized data.

        This uses the seasonal component from the last decompose() call.

        Args:
            data: Deseasonalized time-series data

        Returns:
            Reseasonalized data

        Raises:
            ValueError: If decompose() hasn't been called yet
        """
        if self._last_seasonal is None:
            raise ValueError(
                "No seasonal component available. Call decompose() or deseasonalize() first."
            )

        was_array = isinstance(data, np.ndarray)
        if was_array:
            data = pd.Series(data)

        # Ensure lengths match
        if len(data) != self._last_data_length:
            # Try to use the available seasonal component
            # by repeating or truncating as needed
            if len(data) < len(self._last_seasonal):
                seasonal = self._last_seasonal[: len(data)]
            else:
                # Repeat seasonal pattern
                n_repeats = int(np.ceil(len(data) / len(self._last_seasonal)))
                seasonal = pd.concat([self._last_seasonal] * n_repeats, ignore_index=True)
                seasonal = seasonal[: len(data)]
        else:
            seasonal = self._last_seasonal

        if self.model == "additive":
            # Reseasonalized = Deseasonalized + Seasonal
            reseasonalized = data + seasonal
        else:  # multiplicative
            # Reseasonalized = Deseasonalized * Seasonal
            reseasonalized = data * seasonal

        if was_array:
            return cast(np.ndarray, reseasonalized.values)
        return reseasonalized

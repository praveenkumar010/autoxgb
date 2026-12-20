"""Drift detection for data and model monitoring.

This module provides statistical drift detection to monitor:
- Data drift (input feature distribution changes)
- Prediction drift (output distribution changes)
- Concept drift (model performance degradation)
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats


class DriftDetector:
    """Detect data and prediction drift over time.

    Uses statistical tests to detect significant changes in:
    - Feature distributions (data drift)
    - Prediction distributions (prediction drift)
    - Model performance (concept drift)

    Args:
        baseline_data: Reference dataset to compare against
        baseline_predictions: Reference predictions (optional)
        significance_level: P-value threshold for drift detection (default: 0.05)
        categorical_method: Method for categorical drift ('chi2' or 'psi').
            PSI flags drift above 0.10, the start of the moderate band.
        numerical_method: Method for numerical drift ('ks' or 'wasserstein')

    Note:
        PSI bands follow Siddiqi, *Credit Risk Scorecards* (Wiley, 2006):
        below 0.10 indicates little change, 0.10 to 0.25 moderate change and
        above 0.25 a significant shift.

    Example:
        >>> detector = DriftDetector(baseline_data=X_train)
        >>> drift_report = detector.detect_drift(new_data=X_new)
        >>> if drift_report['overall_drift']:
        ...     print(f"Drift detected! Score: {drift_report['drift_score']}")
    """

    def __init__(
        self,
        baseline_data: pd.DataFrame,
        baseline_predictions: Optional[np.ndarray] = None,
        significance_level: float = 0.05,
        categorical_method: str = "chi2",
        numerical_method: str = "ks",
    ):
        self.baseline_data = baseline_data.copy()
        self.baseline_predictions = baseline_predictions
        self.significance_level = significance_level
        self.categorical_method = categorical_method
        self.numerical_method = numerical_method

        # Detect column types
        self.numerical_cols = baseline_data.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = baseline_data.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()

        self.drift_history: List[Dict[str, Any]] = []

    def detect_drift(
        self,
        new_data: pd.DataFrame,
        new_predictions: Optional[np.ndarray] = None,
        timestamp: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Detect drift between baseline and new data.

        Args:
            new_data: New dataset to check for drift
            new_predictions: New predictions (optional)
            timestamp: Timestamp for this drift check

        Returns:
            Dictionary containing drift detection results. Compared features report the
            missing fraction for each input, or None for inputs with zero rows.
            A feature with baseline values and only missing values in a non-empty batch
            is drifted and listed in empty_features without a test statistic.
        """
        if timestamp is None:
            timestamp = datetime.now()

        results: Dict[str, Any] = {
            "timestamp": timestamp,
            "overall_drift": False,
            "drift_score": 0.0,
            "feature_drift": {},
            "prediction_drift": None,
            "drifted_features": [],
            "missing_features": [],
            "empty_features": [],
        }

        feature_drifts = []
        baseline_size = len(self.baseline_data)
        new_size = len(new_data)
        feature_groups = (
            (self.numerical_cols, self.numerical_method, "numerical", self._detect_numerical_drift),
            (
                self.categorical_cols,
                self.categorical_method,
                "categorical",
                self._detect_categorical_drift,
            ),
        )

        for columns, method, feature_type, detect in feature_groups:
            for col in columns:
                if col not in new_data.columns:
                    results["missing_features"].append(col)
                    results["drifted_features"].append(col)
                    feature_drifts.append(1.0)
                    continue

                baseline = self.baseline_data[col].dropna()
                new = new_data[col].dropna()
                p_value: Optional[float]
                statistic: Optional[float]
                if new_size > 0 and new.empty and not baseline.empty:
                    results["empty_features"].append(col)
                    drift_detected, p_value, statistic = True, None, None
                else:
                    drift_detected, p_value, statistic = detect(baseline, new)

                results["feature_drift"][col] = {
                    "drift_detected": drift_detected,
                    "p_value": float(p_value) if p_value is not None else None,
                    "statistic": float(statistic) if statistic is not None else None,
                    "method": method,
                    "type": feature_type,
                    "missing_rate_baseline": (
                        (baseline_size - len(baseline)) / baseline_size if baseline_size else None
                    ),
                    "missing_rate_new": (new_size - len(new)) / new_size if new_size else None,
                }
                if drift_detected:
                    results["drifted_features"].append(col)
                feature_drifts.append(float(drift_detected))

        # Check prediction drift
        if self.baseline_predictions is not None and new_predictions is not None:
            pred_drift = self._detect_prediction_drift(
                self.baseline_predictions,
                new_predictions,
            )
            results["prediction_drift"] = pred_drift

        # Calculate overall drift score (percentage of drifted features)
        if feature_drifts:
            results["drift_score"] = float(np.mean(feature_drifts))
            results["overall_drift"] = results["drift_score"] > 0.2  # 20% threshold

        # Add to history
        self.drift_history.append(results)

        return results

    def _detect_numerical_drift(
        self,
        baseline: pd.Series,
        new: pd.Series,
    ) -> Tuple[bool, float, float]:
        """Detect drift in numerical features.

        Uses Kolmogorov-Smirnov test or Wasserstein distance.
        """
        if len(baseline) == 0 or len(new) == 0:
            return False, 1.0, 0.0

        if self.numerical_method == "ks":
            # Kolmogorov-Smirnov test
            statistic, p_value = stats.ks_2samp(baseline, new)
            drift_detected = p_value < self.significance_level
            return drift_detected, p_value, statistic

        elif self.numerical_method == "wasserstein":
            # Wasserstein distance
            distance = stats.wasserstein_distance(baseline, new)
            # Normalize by std of baseline
            baseline_std = baseline.std()
            if baseline_std > 0:
                normalized_distance = distance / baseline_std
            else:
                normalized_distance = distance

            # Use threshold of 0.1 (10% of std)
            drift_detected = normalized_distance > 0.1
            # Create pseudo p-value
            p_value = 1.0 - min(normalized_distance, 1.0)
            return drift_detected, p_value, distance

        else:
            raise ValueError(f"Unknown numerical method: {self.numerical_method}")

    def _detect_categorical_drift(
        self,
        baseline: pd.Series,
        new: pd.Series,
    ) -> Tuple[bool, Optional[float], Optional[float]]:
        """Detect drift in categorical features.

        Uses Chi-square test or Population Stability Index (PSI).
        """
        if len(baseline) == 0 or len(new) == 0:
            return False, None, None

        if self.categorical_method == "chi2":
            # Chi-square test of independence on 2 x k paired counts
            baseline_map = {k: int(v) for k, v in baseline.value_counts().items() if v > 0}
            new_map = {k: int(v) for k, v in new.value_counts().items() if v > 0}

            if not baseline_map or not new_map:
                return False, None, None

            # Align categories across both samples
            chi2_categories = list(dict.fromkeys([*baseline_map, *new_map]))
            if len(chi2_categories) < 2:
                return False, 1.0, 0.0

            baseline_freq = np.array([baseline_map.get(cat, 0) for cat in chi2_categories])
            new_freq = np.array([new_map.get(cat, 0) for cat in chi2_categories])
            contingency_table = np.vstack([baseline_freq, new_freq])

            statistic, p_value, _, _ = stats.chi2_contingency(contingency_table)
            drift_detected = bool(p_value < self.significance_level)
            return drift_detected, float(p_value), float(statistic)

        elif self.categorical_method == "psi":
            # Population Stability Index
            baseline_dist = baseline.value_counts(normalize=True)
            new_dist = new.value_counts(normalize=True)

            all_categories = set(baseline_dist.index) | set(new_dist.index)

            psi = 0.0
            for cat in all_categories:
                baseline_pct = baseline_dist.get(cat, 0.0001)  # Small value to avoid log(0)
                new_pct = new_dist.get(cat, 0.0001)

                psi += (new_pct - baseline_pct) * np.log(new_pct / baseline_pct)

            # PSI bands (Siddiqi, Credit Risk Scorecards, Wiley 2006): <0.10
            # little change, 0.10-0.25 moderate, >0.25 significant. Flag at
            # the start of the moderate band.
            drift_detected = psi > 0.10
            return drift_detected, None, psi

        else:
            raise ValueError(f"Unknown categorical method: {self.categorical_method}")

    def _detect_prediction_drift(
        self,
        baseline_predictions: np.ndarray,
        new_predictions: np.ndarray,
    ) -> Dict[str, Any]:
        """Detect drift in model predictions."""
        # Check if predictions are continuous or discrete
        unique_baseline = len(np.unique(baseline_predictions))
        unique_new = len(np.unique(new_predictions))

        if unique_baseline <= 20 and unique_new <= 20:
            # Treat as categorical (classification)
            method = self.categorical_method
            baseline_series = pd.Series(baseline_predictions)
            new_series = pd.Series(new_predictions)
            drift_detected, p_value, statistic = self._detect_categorical_drift(
                baseline_series, new_series
            )
        else:
            # Treat as numerical (regression)
            method = self.numerical_method
            baseline_series = pd.Series(baseline_predictions)
            new_series = pd.Series(new_predictions)
            drift_detected, p_value, statistic = self._detect_numerical_drift(
                baseline_series, new_series
            )

        return {
            "drift_detected": drift_detected,
            "p_value": p_value,
            "statistic": statistic,
            "method": method,
        }

    def get_drift_summary(self) -> pd.DataFrame:
        """Get summary of drift history.

        Returns:
            DataFrame with drift history over time
        """
        if not self.drift_history:
            return pd.DataFrame()

        summary_data = []
        for record in self.drift_history:
            summary_data.append(
                {
                    "timestamp": record["timestamp"],
                    "overall_drift": record["overall_drift"],
                    "drift_score": record["drift_score"],
                    "n_drifted_features": len(record["drifted_features"]),
                    "drifted_features": (
                        ", ".join(record["drifted_features"])
                        if record["drifted_features"]
                        else None
                    ),
                }
            )

        return pd.DataFrame(summary_data)

    def generate_report(self, latest_only: bool = True) -> str:
        """Generate drift detection report.

        Args:
            latest_only: If True, only report on latest drift check

        Returns:
            Formatted drift report
        """
        if not self.drift_history:
            return "No drift checks performed yet."

        sections = []
        sections.append("# Drift Detection Report\n")

        if latest_only and self.drift_history:
            results = self.drift_history[-1]
            sections.append(self._format_drift_result(results))
        else:
            # Report all drift checks
            for i, results in enumerate(self.drift_history, 1):
                sections.append(f"## Drift Check #{i}\n")
                sections.append(self._format_drift_result(results))

        return "\n".join(sections)

    def _format_drift_result(self, results: Dict[str, Any]) -> str:
        """Format single drift detection result."""
        sections = []

        sections.append(f"**Timestamp:** {results['timestamp']}\n")
        sections.append(f"**Overall Drift:** {'⚠️ YES' if results['overall_drift'] else '✅ NO'}")
        sections.append(f"**Drift Score:** {results['drift_score']:.2%}\n")

        empty_features = results.get("empty_features", [])
        measured_drifts = [
            feature
            for feature in results["drifted_features"]
            if feature in results["feature_drift"] and feature not in empty_features
        ]
        if measured_drifts:
            sections.append("### Drifted Features\n")
            for feature in measured_drifts:
                drift_info = results["feature_drift"][feature]
                sections.append(f"- **{feature}** ({drift_info['type']})")
                sections.append(f"  - Method: {drift_info['method']}")
                if drift_info["p_value"] is not None:
                    sections.append(f"  - P-value: {drift_info['p_value']:.4f}")
                if drift_info["statistic"] is not None:
                    sections.append(f"  - Statistic: {drift_info['statistic']:.4f}")
        elif not empty_features and not results.get("missing_features"):
            sections.append("### No Feature Drift Detected ✅\n")

        if results.get("missing_features"):
            sections.append(f"### Missing Features\n\n- {', '.join(results['missing_features'])}\n")

        if empty_features:
            sections.append(
                f"### Empty Features (all values missing)\n\n- {', '.join(map(str, empty_features))}\n"
            )

        if results["prediction_drift"] is not None:
            sections.append("### Prediction Drift\n")
            pred_drift = results["prediction_drift"]
            sections.append(
                f"- **Drift Detected:** {'⚠️ YES' if pred_drift['drift_detected'] else '✅ NO'}"
            )
            if pred_drift["p_value"] is not None:
                sections.append(f"- **P-value:** {pred_drift['p_value']:.4f}")

        return "\n".join(sections)

    def save_report(self, output_path: Union[str, Path], latest_only: bool = True) -> Path:
        """Save drift report to file.

        Args:
            output_path: Path to save report
            latest_only: If True, only save latest drift check

        Returns:
            Path to saved file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        report = self.generate_report(latest_only=latest_only)
        with open(output_path, "w") as f:
            f.write(report)

        return output_path


def _shares(values: np.ndarray, reference: dict[str, Any]) -> np.ndarray:
    """Apply the original bins, always reserving the last bucket for missing values."""
    if not len(values):
        raise ValueError("Cannot monitor an empty sample")
    present = values[~np.isnan(values)]
    if "values" in reference:
        # Exact matches for low cardinality, plus one bucket for previously unseen values.
        counts = [int(np.count_nonzero(present == v)) for v in reference["values"]]
        counts.append(len(present) - sum(counts))
    else:
        # Internal cut points only: both tails remain open on future samples.
        cuts = reference["cuts"]
        indices = np.searchsorted(cuts, present, side="left")
        counts = np.bincount(indices, minlength=len(cuts) + 1).tolist()
    counts.append(len(values) - len(present))
    return np.asarray(counts, dtype=float) / len(values)


def numeric_reference(values: np.ndarray) -> dict[str, Any]:
    """Store deciles and actual reference shares, never the individual training rows."""
    present = values[~np.isnan(values)]
    distinct = pd.unique(present)
    reference: dict[str, Any]
    if len(distinct) < 10:
        reference = {"values": np.sort(distinct).tolist()}
    else:
        cuts = np.unique(np.quantile(present, np.arange(1, 10) / 10))
        reference = {"cuts": cuts[cuts < present.max()].tolist()}
    reference["shares"] = _shares(values, reference).tolist()
    return reference


def population_stability(reference: dict[str, Any], current: np.ndarray) -> float:
    """Compare shares in fixed bins, replacing zero shares with 0.0001 before taking logs."""
    base = np.asarray(reference["shares"])
    new = _shares(current, reference)
    base = np.where(base == 0, 1e-4, base)
    new = np.where(new == 0, 1e-4, new)
    return float(np.sum((new - base) * np.log(new / base)))

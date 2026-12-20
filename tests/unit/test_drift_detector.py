"""Unit tests for DriftDetector."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from autoxgb.mlops.drift_detector import DriftDetector


@pytest.fixture
def sample_data():
    """Create sample dataset for testing."""
    np.random.seed(42)

    df = pd.DataFrame(
        {
            "numerical_1": np.random.randn(1000),
            "numerical_2": np.random.randn(1000) * 10 + 50,
            "categorical_1": np.random.choice(["A", "B", "C"], 1000),
            "categorical_2": np.random.choice([f"cat_{i}" for i in range(10)], 1000),
        }
    )

    return df


def test_drift_detector_initialization(sample_data):
    """Test drift detector initialization."""
    detector = DriftDetector(baseline_data=sample_data)

    assert detector.baseline_data is not None
    assert len(detector.numerical_cols) == 2
    assert len(detector.categorical_cols) == 2
    assert detector.significance_level == 0.05


def test_no_drift_detection(sample_data):
    """Test when there is no drift (same distribution)."""
    detector = DriftDetector(baseline_data=sample_data)

    # Use same data - should detect no drift
    result = detector.detect_drift(new_data=sample_data)

    assert not result["overall_drift"]
    assert result["drift_score"] < 0.2  # Less than 20% threshold
    assert len(result["drifted_features"]) == 0


def test_numerical_drift_detection(sample_data):
    """Test detection of drift in numerical features."""
    detector = DriftDetector(baseline_data=sample_data, numerical_method="ks")

    # Create drifted data (shift mean)
    drifted_data = sample_data.copy()
    drifted_data["numerical_1"] = drifted_data["numerical_1"] + 5  # Significant shift

    result = detector.detect_drift(new_data=drifted_data)

    assert "numerical_1" in result["drifted_features"]
    assert result["feature_drift"]["numerical_1"]["drift_detected"]


def test_categorical_drift_detection(sample_data):
    """Test detection of drift in categorical features."""
    detector = DriftDetector(baseline_data=sample_data, categorical_method="chi2")

    # Create drifted data (change distribution)
    drifted_data = sample_data.copy()
    # Change most values to "A"
    drifted_data["categorical_1"] = "A"

    result = detector.detect_drift(new_data=drifted_data)

    assert "categorical_1" in result["drifted_features"]
    assert result["feature_drift"]["categorical_1"]["drift_detected"]


def _categorical_frame(counts):
    """Build a single categorical column with exact value counts."""
    return pd.DataFrame(
        {"category": [value for value, count in counts.items() for _ in range(count)]}
    )


def _assert_chi2_matches_reference(feature, observed, expected):
    """Check detector chi-square output against scipy and a manual Pearson sum."""
    statistic, p_value, _, scipy_expected = stats.chi2_contingency(observed, correction=False)
    np.testing.assert_allclose(scipy_expected, expected)
    pearson = ((observed - expected) ** 2 / expected).sum()
    np.testing.assert_allclose(feature["statistic"], statistic)
    np.testing.assert_allclose(feature["statistic"], pearson)
    np.testing.assert_allclose(feature["p_value"], p_value)


def test_categorical_chi2_drift_deterministic():
    """Chi-square flags a deterministic categorical shift."""
    baseline = _categorical_frame({"A": 600, "B": 300, "C": 100})
    shifted = _categorical_frame({"A": 50, "B": 150, "C": 300})

    detector = DriftDetector(baseline_data=baseline, categorical_method="chi2")
    result = detector.detect_drift(new_data=shifted)

    feature = result["feature_drift"]["category"]
    observed = np.array([[600, 300, 100], [50, 150, 300]])
    expected = np.array([[1300 / 3, 300.0, 800 / 3], [650 / 3, 150.0, 400 / 3]])
    _assert_chi2_matches_reference(feature, observed, expected)
    assert feature["drift_detected"]
    assert feature["p_value"] < 0.05


def test_categorical_chi2_no_drift_identical_proportions():
    """Identical categorical proportions produce no drift and a finite p-value."""
    baseline = _categorical_frame({"A": 600, "B": 300, "C": 100})
    new = _categorical_frame({"A": 300, "B": 150, "C": 50})

    detector = DriftDetector(baseline_data=baseline, categorical_method="chi2")
    result = detector.detect_drift(new_data=new)

    feature = result["feature_drift"]["category"]
    observed = np.array([[600, 300, 100], [300, 150, 50]])
    expected = np.array([[600.0, 300.0, 100.0], [300.0, 150.0, 50.0]])
    _assert_chi2_matches_reference(feature, observed, expected)
    assert not feature["drift_detected"]
    assert np.isfinite(feature["p_value"])
    assert feature["p_value"] >= detector.significance_level


def test_categorical_chi2_single_category_unequal_sizes():
    """A single identical category across unequal sizes reports no drift."""
    baseline = _categorical_frame({"A": 300})
    new = _categorical_frame({"A": 100})

    detector = DriftDetector(baseline_data=baseline, categorical_method="chi2")
    result = detector.detect_drift(new_data=new)

    feature = result["feature_drift"]["category"]
    assert not feature["drift_detected"]
    assert feature["p_value"] == 1.0
    assert feature["statistic"] == 0.0


def test_categorical_chi2_unseen_category():
    """An unseen category is handled and flagged as drift."""
    baseline = _categorical_frame({"A": 600, "B": 300, "C": 100})
    new = _categorical_frame({"A": 600, "B": 300, "C": 100, "D": 100})

    detector = DriftDetector(baseline_data=baseline, categorical_method="chi2")
    result = detector.detect_drift(new_data=new)

    feature = result["feature_drift"]["category"]
    assert feature["drift_detected"]
    assert np.isfinite(feature["p_value"])
    assert feature["p_value"] < 0.05


def test_wasserstein_method(sample_data):
    """Test Wasserstein distance method for numerical drift."""
    detector = DriftDetector(baseline_data=sample_data, numerical_method="wasserstein")

    # Create drifted data
    drifted_data = sample_data.copy()
    drifted_data["numerical_1"] = drifted_data["numerical_1"] * 2  # Scale change

    result = detector.detect_drift(new_data=drifted_data)

    assert "numerical_1" in result["feature_drift"]
    assert result["feature_drift"]["numerical_1"]["method"] == "wasserstein"


def test_psi_method(sample_data):
    """Test PSI method for categorical drift."""
    detector = DriftDetector(baseline_data=sample_data, categorical_method="psi")

    # Create drifted data
    drifted_data = sample_data.copy()
    drifted_data["categorical_1"] = np.random.choice(["A", "B"], 1000, p=[0.9, 0.1])

    result = detector.detect_drift(new_data=drifted_data)

    assert "categorical_1" in result["feature_drift"]
    assert result["feature_drift"]["categorical_1"]["method"] == "psi"


def test_psi_matches_worked_example():
    """PSI matches the hand-computed example from issue #29."""
    baseline = _categorical_frame({"A": 500, "B": 300, "C": 200})
    new = _categorical_frame({"A": 300, "B": 300, "C": 400})

    detector = DriftDetector(baseline_data=baseline, categorical_method="psi")
    feature = detector.detect_drift(new_data=new)["feature_drift"]["category"]

    # Sum of (new - baseline) * ln(new / baseline) over the three buckets.
    assert feature["statistic"] == pytest.approx(0.2408, abs=5e-5)
    assert feature["drift_detected"]


def test_psi_near_identical_distributions_reports_no_drift():
    """Small share changes stay below the PSI alert threshold."""
    baseline = _categorical_frame({"A": 500, "B": 300, "C": 200})
    new = _categorical_frame({"A": 505, "B": 295, "C": 200})

    detector = DriftDetector(baseline_data=baseline, categorical_method="psi")
    feature = detector.detect_drift(new_data=new)["feature_drift"]["category"]

    assert feature["statistic"] < 0.01
    assert not feature["drift_detected"]


def test_prediction_drift_detection(sample_data):
    """Test prediction drift detection."""
    baseline_predictions = np.random.choice([0, 1], 1000, p=[0.5, 0.5])
    detector = DriftDetector(baseline_data=sample_data, baseline_predictions=baseline_predictions)

    # Create drifted predictions (different distribution)
    new_predictions = np.random.choice([0, 1], 1000, p=[0.8, 0.2])

    result = detector.detect_drift(new_data=sample_data, new_predictions=new_predictions)

    assert result["prediction_drift"] is not None
    assert result["prediction_drift"]["drift_detected"]


@pytest.mark.parametrize("method", ["chi2", "psi"])
def test_categorical_prediction_drift_reports_configured_method(method):
    """Discrete predictions report the categorical test that actually ran."""
    baseline = np.repeat([0, 1], [60, 40])
    current = np.repeat([0, 1], [20, 80])
    data = pd.DataFrame({"feature": np.arange(100)})
    detector = DriftDetector(
        baseline_data=data, baseline_predictions=baseline, categorical_method=method
    )

    prediction = detector.detect_drift(data, new_predictions=current)["prediction_drift"]

    assert prediction["drift_detected"]
    assert prediction["method"] == method


@pytest.mark.parametrize("method", ["ks", "wasserstein"])
def test_numerical_prediction_drift_reports_configured_method(method):
    """Continuous predictions report the numerical test that actually ran."""
    baseline = np.linspace(0.0, 1.0, 100)
    current = baseline + 0.5
    data = pd.DataFrame({"feature": np.arange(100)})
    detector = DriftDetector(
        baseline_data=data, baseline_predictions=baseline, numerical_method=method
    )

    prediction = detector.detect_drift(data, new_predictions=current)["prediction_drift"]

    assert prediction["drift_detected"]
    assert prediction["method"] == method


def test_drift_history(sample_data):
    """Test drift history tracking."""
    detector = DriftDetector(baseline_data=sample_data)

    # Run multiple drift checks
    detector.detect_drift(new_data=sample_data)
    detector.detect_drift(new_data=sample_data)

    assert len(detector.drift_history) == 2


def test_drift_summary(sample_data):
    """Test drift summary generation."""
    detector = DriftDetector(baseline_data=sample_data)

    detector.detect_drift(new_data=sample_data)
    summary = detector.get_drift_summary()

    assert isinstance(summary, pd.DataFrame)
    assert len(summary) == 1
    assert "drift_score" in summary.columns


def test_generate_report(sample_data):
    """Test drift report generation."""
    detector = DriftDetector(baseline_data=sample_data)

    detector.detect_drift(new_data=sample_data)
    report = detector.generate_report()

    assert "Drift Detection Report" in report
    assert "Overall Drift" in report


def test_save_report(sample_data, tmp_path):
    """Test saving drift report to file."""
    detector = DriftDetector(baseline_data=sample_data)

    detector.detect_drift(new_data=sample_data)

    output_path = tmp_path / "drift_report.md"
    saved_path = detector.save_report(output_path)

    assert saved_path.exists()
    assert saved_path == output_path


def test_missing_numerical_and_categorical_features_reported_as_drift():
    rng = np.random.default_rng(0)
    baseline = pd.DataFrame(
        {
            "a": rng.normal(0, 1, 100),
            "b": rng.normal(0, 1, 100),
            "c": rng.normal(0, 1, 100),
            "d": rng.normal(0, 1, 100),
            "e": rng.normal(0, 1, 100),
        }
    )
    detector = DriftDetector(baseline)

    # No missing features -> missing_features is empty
    clean = detector.detect_drift(baseline.copy())
    assert clean["missing_features"] == []

    # Drop two numerical features -> drift_score == 0.4, overall_drift == True
    partial = baseline[["a", "b", "c"]].copy()
    res = detector.detect_drift(partial)
    assert res["missing_features"] == ["d", "e"]
    assert "d" in res["drifted_features"]
    assert "e" in res["drifted_features"]
    assert res["drift_score"] == pytest.approx(0.4)
    assert res["overall_drift"] is True

    report = detector.generate_report(latest_only=True)
    assert "Missing Features" in report
    assert "d, e" in report

    # Missing categorical column is also reported
    cat_base = pd.DataFrame(
        {
            "num": rng.normal(0, 1, 100),
            "cat": rng.choice(["x", "y"], 100),
        }
    )
    cat_detector = DriftDetector(cat_base)
    cat_res = cat_detector.detect_drift(cat_base[["num"]].copy())
    assert cat_res["missing_features"] == ["cat"]
    assert "cat" in cat_res["drifted_features"]
    assert cat_res["drift_score"] == pytest.approx(0.5)
    assert cat_res["overall_drift"] is True


@pytest.mark.parametrize(
    ("baseline", "new", "feature_type"),
    [
        ([1.0, np.nan, 2.0, 2.0], [np.nan] * 4, "numerical"),
        (pd.Categorical(["a", None, "b", "b"]), pd.Categorical([None] * 4), "categorical"),
    ],
)
def test_new_all_missing_feature_is_drifted(baseline, new, feature_type):
    detector = DriftDetector(pd.DataFrame({"feature": baseline}))
    result = detector.detect_drift(pd.DataFrame({"feature": new}))

    assert result["empty_features"] == ["feature"]
    assert result["missing_features"] == []
    assert result["drifted_features"] == ["feature"]
    assert result["drift_score"] == 1.0
    assert result["overall_drift"]
    feature = result["feature_drift"]["feature"]
    assert feature["drift_detected"]
    assert feature["type"] == feature_type
    assert feature["p_value"] is None
    assert feature["statistic"] is None
    assert feature["missing_rate_baseline"] == 0.25
    assert feature["missing_rate_new"] == 1.0
    assert "### Empty Features" in detector.generate_report()


def test_missing_rates_are_reported_without_changing_distribution_tests():
    baseline = pd.DataFrame({"number": [1.0, 1.0, 1.0, np.nan], "category": ["A", "A", "A", None]})
    current = pd.DataFrame(
        {"number": [1.0, np.nan, np.nan, np.nan], "category": ["A", None, None, None]}
    )

    result = DriftDetector(baseline).detect_drift(current)

    assert not result["overall_drift"]
    assert result["empty_features"] == []
    for name in baseline.columns:
        feature = result["feature_drift"][name]
        assert not feature["drift_detected"]
        assert feature["p_value"] == 1.0
        assert feature["missing_rate_baseline"] == 0.25
        assert feature["missing_rate_new"] == 0.75


def test_all_missing_baseline_and_zero_row_batch_do_not_create_empty_feature_drift():
    baseline = pd.DataFrame({"always_missing": [np.nan, np.nan], "number": [1.0, 2.0]})
    detector = DriftDetector(baseline)

    result = detector.detect_drift(baseline)
    assert result["empty_features"] == []
    assert not result["overall_drift"]
    assert result["feature_drift"]["always_missing"]["missing_rate_baseline"] == 1.0
    assert result["feature_drift"]["always_missing"]["missing_rate_new"] == 1.0

    result = detector.detect_drift(baseline.iloc[:0])
    assert result["empty_features"] == []
    assert not result["overall_drift"]
    assert result["feature_drift"]["number"]["missing_rate_new"] is None


def test_numeric_psi_uses_frozen_bins_and_keeps_both_tails():
    from autoxgb.mlops.drift_detector import numeric_reference, population_stability

    ref = numeric_reference(np.arange(100.0))
    assert len(ref["cuts"]) == 9
    assert ref["shares"] == pytest.approx([0.1] * 10 + [0.0])
    # Only the first two deciles change, from (10%, 10%) to (5%, 15%).
    current = np.r_[np.arange(5.0), np.arange(10.0, 15.0), np.arange(10.0, 100.0)]
    current[0], current[-1] = -1e6, 1e6
    assert population_stability(ref, current) == pytest.approx(0.05 * np.log(3))
    assert population_stability(ref, np.arange(100.0)) == pytest.approx(0.0)


def test_discrete_psi_separates_unseen_values_and_missing():
    from autoxgb.mlops.drift_detector import numeric_reference, population_stability

    ref = numeric_reference(np.array([1.0, 1.0, 3.0, np.nan]))
    assert ref["values"] == [1.0, 3.0]
    assert ref["shares"] == [0.5, 0.25, 0, 0.25]
    assert population_stability(ref, np.array([3.0, 1.0, np.nan, 1.0])) == 0
    # Missing stays at 25%. A previously unseen value replaces the entire 3.0 bin.
    shifted = np.array([2.0, 1.0, np.nan, 1.0])
    assert population_stability(ref, shifted) == pytest.approx(
        2 * (0.25 - 1e-4) * np.log(0.25 / 1e-4)
    )
    assert population_stability(ref, np.array([3.0, 1.0, 1.0, 1.0])) > 0


@pytest.mark.parametrize("value", [np.nan, 1.0])
def test_constant_psi_reports_new_values(value):
    from autoxgb.mlops.drift_detector import numeric_reference, population_stability

    baseline = np.full(30, value)
    ref = numeric_reference(baseline)
    assert population_stability(ref, baseline) == 0.0
    assert 0 < population_stability(ref, np.full(10, 2.0)) < np.inf

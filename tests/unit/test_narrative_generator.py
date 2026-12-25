"""Unit tests for LLMNarrativeGenerator."""

import pytest

from autoxgb.narrative.generator import LLMNarrativeGenerator


@pytest.fixture
def generator():
    """Create narrative generator instance."""
    return LLMNarrativeGenerator()


def test_generator_initialization(generator):
    """Test generator initialization."""
    assert generator is not None
    assert generator.llm_provider is None
    assert generator.use_llm is False


def test_classification_performance_summary(generator):
    """Test classification performance summary generation."""
    metrics = {
        "accuracy": 0.92,
        "precision": 0.89,
        "recall": 0.85,
        "f1_score": 0.87,
        "roc_auc": 0.95,
    }

    summary = generator.generate_performance_summary(
        metrics=metrics, task_type="classification", model_name="Test Model"
    )

    assert isinstance(summary, str)
    assert "Test Model" in summary
    assert "92" in summary or "0.92" in summary  # Accuracy mentioned
    assert "precision" in summary.lower()
    assert "recall" in summary.lower()
    assert "auc" in summary.lower()
    assert "0.950" in summary
    assert "exceptional discrimination ability" in summary
    assert "0.000" not in summary


def test_classification_performance_summary_accepts_legacy_auc_roc(generator):
    """Test that callers passing the old auc_roc key still get the real score."""
    summary = generator.generate_performance_summary(
        metrics={"accuracy": 0.92, "auc_roc": 0.91},
        task_type="classification",
    )

    assert "0.910" in summary
    assert "exceptional discrimination ability" in summary
    assert "0.000" not in summary


def test_regression_performance_summary(generator):
    """Test regression performance summary generation."""
    metrics = {"mae": 2.5, "rmse": 3.2, "r2_score": 0.85, "mape": 0.123}

    summary = generator.generate_performance_summary(
        metrics=metrics, task_type="regression", model_name="Regression Model"
    )

    assert isinstance(summary, str)
    assert "Regression Model" in summary
    assert "2.5" in summary or "mae" in summary.lower()
    assert "r2" in summary.lower() or "r²" in summary.lower()
    assert "rmse" in summary.lower()


def test_performance_comparison(generator):
    """Test performance comparison generation."""
    current_metrics = {"accuracy": 0.92, "precision": 0.89, "recall": 0.85}

    baseline_metrics = {"accuracy": 0.88, "precision": 0.85, "recall": 0.82}

    summary = generator.generate_performance_summary(
        metrics=current_metrics,
        task_type="classification",
        context={"baseline_metrics": baseline_metrics},
    )

    assert "improved" in summary.lower() or "comparison" in summary.lower()


def test_drift_narrative_no_drift(generator):
    """Test drift narrative when no drift detected."""
    drift_report = {"overall_drift": False, "drift_score": 0.15, "drifted_features": []}

    narrative = generator.generate_drift_narrative(drift_report)

    assert isinstance(narrative, str)
    assert "no" in narrative.lower() and "drift" in narrative.lower()
    assert "0.15" in narrative or "15" in narrative


def test_drift_narrative_with_drift(generator):
    """Test drift narrative when drift is detected."""
    drift_report = {
        "overall_drift": True,
        "drift_score": 0.45,
        "drifted_features": ["age", "income", "credit_score"],
    }

    narrative = generator.generate_drift_narrative(drift_report, severity="moderate")

    assert isinstance(narrative, str)
    assert "drift" in narrative.lower()
    assert "age" in narrative
    assert "income" in narrative
    assert "45" in narrative or "0.45" in narrative


def test_drift_narrative_high_severity(generator):
    """Test drift narrative with high severity."""
    drift_report = {
        "overall_drift": True,
        "drift_score": 0.75,
        "drifted_features": ["feature1", "feature2", "feature3"],
    }

    narrative = generator.generate_drift_narrative(drift_report, severity="high")

    assert "immediate" in narrative.lower() or "attention" in narrative.lower()


def test_insight_summary(generator):
    """Test feature importance insight generation."""
    feature_importance = {
        "age": 0.25,
        "income": 0.20,
        "credit_score": 0.15,
        "employment_status": 0.12,
        "debt_ratio": 0.10,
        "other": 0.18,
    }

    summary = generator.generate_insight_summary(feature_importance, top_n=5)

    assert isinstance(summary, str)
    assert "age" in summary
    assert "income" in summary
    assert "25" in summary or "0.25" in summary
    assert "influential" in summary.lower()


def test_retraining_summary(generator):
    """Test retraining summary generation."""
    old_metrics = {"accuracy": 0.88, "precision": 0.85, "f1_score": 0.86}

    new_metrics = {"accuracy": 0.92, "precision": 0.90, "f1_score": 0.91}

    summary = generator.generate_retraining_summary(
        trigger_reason="Drift detected",
        old_metrics=old_metrics,
        new_metrics=new_metrics,
        training_duration=125.5,
    )

    assert isinstance(summary, str)
    assert "drift" in summary.lower()
    assert "125" in summary or "125.5" in summary
    assert "improved" in summary.lower()


def test_retraining_summary_no_improvement(generator):
    """Test retraining summary when performance declined."""
    old_metrics = {"accuracy": 0.92, "precision": 0.90}

    new_metrics = {"accuracy": 0.88, "precision": 0.85}

    summary = generator.generate_retraining_summary(
        trigger_reason="Scheduled retraining",
        old_metrics=old_metrics,
        new_metrics=new_metrics,
        training_duration=100.0,
    )

    assert "decline" in summary.lower() or "no improvement" in summary.lower()


def test_save_narrative(generator, tmp_path):
    """Test saving narrative to file."""
    narrative = "This is a test narrative."

    output_path = tmp_path / "test_narrative.md"
    saved_path = generator.save_narrative(narrative, output_path)

    assert saved_path.exists()
    content = saved_path.read_text()
    assert "test narrative" in content
    assert "Generated" in content  # Metadata included

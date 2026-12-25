"""Regression tests for consistent MAPE units across public components."""

import numpy as np
import pytest

from autoxgb.mlops.performance_monitor import PerformanceMonitor
from autoxgb.narrative.generator import LLMNarrativeGenerator
from autoxgb.temporal.metrics import TemporalMetrics
from autoxgb.validation.evaluator import ModelEvaluator


def test_mape_uses_fraction_in_all_metric_components_and_percent_in_displays():
    y_true = np.array([100.0, 200.0, 400.0])
    y_pred = np.array([110.0, 200.0, 400.0])
    expected = 0.1 / 3

    evaluator = ModelEvaluator(task="regression")
    evaluator_metrics = evaluator.evaluate(y_true, y_pred)

    monitor = PerformanceMonitor(task_type="regression")
    monitor_metrics = monitor.log_performance(y_true, y_pred)

    temporal_metrics = TemporalMetrics().calculate_all(y_true, y_pred)

    assert evaluator_metrics["mape"] == pytest.approx(expected)
    assert monitor_metrics["mape"] == pytest.approx(expected)
    assert temporal_metrics["mape"] == pytest.approx(expected)

    assert "MAPE: 3.33%" in evaluator.generate_report()
    assert "mape: 3.33%" in monitor.generate_report()

    narrative = LLMNarrativeGenerator().generate_performance_summary(
        metrics={"mae": 3.333, "rmse": 5.774, "r2_score": 0.99, "mape": expected},
        task_type="regression",
    )
    assert "MAPE)**: 3.3%" in narrative
    assert "High MAPE" not in narrative


def test_narrative_high_mape_threshold_uses_fraction_units():
    narrative = LLMNarrativeGenerator().generate_performance_summary(
        metrics={"mae": 30.0, "rmse": 35.0, "r2_score": 0.5, "mape": 0.25},
        task_type="regression",
    )

    assert "25.0%" in narrative
    assert "High MAPE" in narrative

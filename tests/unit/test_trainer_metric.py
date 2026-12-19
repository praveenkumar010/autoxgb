"""Metric selection in AutoXGBTrainer: r2_score works, unknown names fail."""

import math

import numpy as np
import optuna
import pandas as pd
import pytest

from autoxgb import AutoXGBTrainer


def _regression_data():
    rng = np.random.default_rng(0)
    n = 120
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = 2 * X["a"] - X["b"] + rng.normal(scale=0.1, size=n)
    return X, y


@pytest.mark.parametrize("metric", ["r2_score", "rmse"])
def test_regression_reports_finite_trial_scores(monkeypatch, metric):
    X, y = _regression_data()
    study = optuna.create_study(direction="maximize")
    monkeypatch.setattr(optuna, "create_study", lambda **kwargs: study)
    trainer = AutoXGBTrainer(task="regression", n_trials=2, metric=metric)
    progress = []
    trainer.fit(X, y, progress_callback=progress.append)

    assert len(study.trials) == 2
    assert all(math.isfinite(trial.value) for trial in study.trials)
    assert len(progress) == 2
    for event, trial in zip(progress, study.trials, strict=True):
        assert event["trial"] == trial.number + 1
        assert event["n_trials"] == 2
        assert event["metric"] == metric
        assert event["duration_seconds"] >= 0
        assert event["best_value"] >= event["value"]
        assert event["params"] == trial.params
        assert event["value"] == trial.value
        assert event["state"] == "complete"
        if metric == "rmse":
            assert event["value"] <= 0
    assert trainer.training_metrics is not None
    assert "r2_score" in trainer.training_metrics
    assert trainer.training_metrics["r2_score"] == trainer.training_metrics["r2"]


def test_regression_metric_disambiguates_small_integer_targets():
    X, y = _regression_data()
    trainer = AutoXGBTrainer(metric="r2_score", n_trials=1)
    trainer.fit(X.head(20), y.head(20).round().astype(int))
    assert trainer.task == "regression"
    assert math.isfinite(trainer.training_metrics["r2_score"])


def test_unknown_classification_metric_raises_before_training():
    rng = np.random.default_rng(1)
    n = 60
    X = pd.DataFrame({"a": rng.normal(size=n)})
    y = pd.Series((X["a"] > 0).astype(int))
    trainer = AutoXGBTrainer(task="classification", n_trials=1, metric="auc")

    with pytest.raises(ValueError, match="Valid metrics are:.*roc_auc"):
        trainer.fit(X, y)
    assert trainer.model is None


def test_unknown_regression_metric_raises_before_training():
    X, y = _regression_data()
    trainer = AutoXGBTrainer(task="regression", n_trials=1, metric="accuracy")

    with pytest.raises(ValueError, match="Valid metrics are:.*r2_score"):
        trainer.fit(X, y)
    assert trainer.model is None

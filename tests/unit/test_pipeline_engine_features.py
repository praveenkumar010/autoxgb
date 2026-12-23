"""Tests for the feature-engineering step of the pipeline engine."""

import numpy as np
import pandas as pd
import pytest

from autoxgb.pipelines.engine import PipelineEngine
from autoxgb.pipelines.models import PipelineStep, StepType


def build_features(tmp_path, df):
    step = PipelineStep(
        id="f",
        name="fe",
        step_type=StepType.FEATURE_ENGINEERING,
        config={"datetime_columns": ["d"], "target_column": "y"},
    )
    context = {"df": df}
    PipelineEngine(output_dir=str(tmp_path))._handle_feature_engineering(step, context)
    return context["df"]


@pytest.mark.parametrize(
    ("periods", "as_text"),
    [
        pytest.param(20, True, id="text-label-encoding-path"),
        pytest.param(5, True, id="text-one-hot-path"),
        pytest.param(20, False, id="datetime64"),
    ],
)
def test_datetime_columns_become_date_features(tmp_path, periods, as_text):
    dates = pd.date_range("2024-01-30", periods=periods)
    df = pd.DataFrame({"d": dates.astype(str) if as_text else dates, "y": range(periods)})

    result = build_features(tmp_path, df)

    # No "d" column and no "d_2024-..." dummy columns are left behind.
    assert list(result.columns) == ["y", "d_year", "d_month", "d_day", "d_dayofweek"]
    assert result["d_year"].tolist() == [2024] * periods
    assert result["d_month"].tolist() == dates.month.tolist()
    assert result["d_day"].tolist() == dates.day.tolist()
    assert result["d_dayofweek"].tolist() == dates.dayofweek.tolist()


def test_other_text_columns_are_still_encoded(tmp_path):
    df = pd.DataFrame({"d": ["2024-01-01", "2024-02-02"], "c": ["a", "b"], "y": [0, 1]})

    result = build_features(tmp_path, df)

    assert result["d_month"].tolist() == [1, 2]
    assert result["c_b"].tolist() == [False, True]
    assert "c" not in result.columns


@pytest.mark.parametrize("text_feature", [False, True])
def test_scale_features_skips_when_there_are_no_numeric_features(tmp_path, text_feature):
    expected = pd.DataFrame({"y": [1, 2, 3]})
    if text_feature:
        expected["category"] = ["a", "b", "c"]

    context = {"df": expected.copy()}
    step = PipelineStep(
        id="features",
        name="features",
        step_type=StepType.FEATURE_ENGINEERING,
        config={
            "scale_features": True,
            "target_column": "y",
            "encode_categorical": False,
        },
    )
    result = PipelineEngine(output_dir=str(tmp_path))._handle_feature_engineering(step, context)

    pd.testing.assert_frame_equal(context["df"], expected)
    assert "scaler" not in context
    assert result["features_added"] == 0


def test_scale_features_scales_numeric_feature_but_not_target(tmp_path):
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1, 2, 3]})
    target = df["y"].copy()
    context = {"df": df}
    step = PipelineStep(
        id="features",
        name="features",
        step_type=StepType.FEATURE_ENGINEERING,
        config={"scale_features": True, "target_column": "y"},
    )
    result = PipelineEngine(output_dir=str(tmp_path))._handle_feature_engineering(step, context)

    np.testing.assert_allclose(context["df"]["x"], [-np.sqrt(1.5), 0, np.sqrt(1.5)])
    pd.testing.assert_series_equal(context["df"]["y"], target)
    assert context["scaler"].n_features_in_ == 1
    assert result["features_added"] == 0

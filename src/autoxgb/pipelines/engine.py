"""
Pipeline execution engine.

Handles running pipelines, managing state, and executing steps.
"""

import pandas as pd
import numpy as np
from typing import Any, Dict, Optional, Callable, List, TYPE_CHECKING
from datetime import datetime
from pathlib import Path
import json
import logging
import re

from .models import (
    Pipeline,
    PipelineStep,
    PipelineRun,
    StepType,
    StepStatus,
    PipelineStatus,
    StepResult,
)

if TYPE_CHECKING:
    from autoxgb.storage import StorageBackend

logger = logging.getLogger(__name__)

# A pipeline id is one plain name: letters, digits, '.', '_' or '-', starting with a
# letter or digit. Default ids (``uuid4`` strings) and hand-picked names such as
# ``churn-v2`` both match; '.', '..', separators and absolute paths do not.
_PIPELINE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def validate_pipeline_id(pipeline_id: Any) -> str:
    """Return ``pipeline_id`` if it is a single safe name, else raise ``ValueError``."""
    if not isinstance(pipeline_id, str) or not _PIPELINE_ID_RE.fullmatch(pipeline_id):
        raise ValueError(f"Invalid pipeline id: {pipeline_id!r}")
    return pipeline_id


class PipelineEngine:
    """Engine for executing pipelines.

    Supports pluggable storage backends for persistence.

    Example:
        >>> # Default local storage
        >>> engine = PipelineEngine()

        >>> # With custom storage
        >>> from autoxgb.storage import get_storage, StorageConfig, StorageType
        >>> config = StorageConfig(storage_type=StorageType.S3, bucket="my-bucket")
        >>> engine = PipelineEngine(storage=get_storage(config))
    """

    def __init__(
        self,
        output_dir: str = "./pipeline_outputs",
        storage: Optional["StorageBackend"] = None,
    ):
        """Initialize pipeline engine.

        Args:
            output_dir: Local output directory (used if storage is None)
            storage: Optional storage backend. If None, uses local file storage.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Storage backend
        self._storage = storage
        self._use_storage = storage is not None

        self._runs: Dict[str, PipelineRun] = {}
        self._pipelines: Dict[str, Pipeline] = {}

        # Step handlers
        self._handlers: Dict[StepType, Callable] = {
            StepType.LOAD_DATA: self._handle_load_data,
            StepType.PREPROCESS: self._handle_preprocess,
            StepType.FEATURE_ENGINEERING: self._handle_feature_engineering,
            StepType.SPLIT_DATA: self._handle_split_data,
            StepType.TRAIN_MODEL: self._handle_train_model,
            StepType.EVALUATE: self._handle_evaluate,
            StepType.EXPLAIN: self._handle_explain,
            StepType.SAVE_MODEL: self._handle_save_model,
            StepType.PREDICT: self._handle_predict,
            StepType.CUSTOM: self._handle_custom,
        }

        # Progress callback
        self._progress_callback: Optional[Callable[[str, int, str], None]] = None

    def set_progress_callback(self, callback: Callable[[str, int, str], None]):
        """Set callback for progress updates. Args: (run_id, progress, message)"""
        self._progress_callback = callback

    def _report_progress(self, run_id: str, progress: int, message: str):
        """Report progress."""
        if self._progress_callback:
            self._progress_callback(run_id, progress, message)

    def _pipeline_file(self, pipeline_id: str) -> Path:
        """Local file for ``pipeline_id``, checked to stay inside ``output_dir``."""
        validate_pipeline_id(pipeline_id)
        base = self.output_dir.resolve()
        filepath = (base / f"pipeline_{pipeline_id}.json").resolve()
        if filepath.parent != base:
            raise ValueError(f"Invalid pipeline id: {pipeline_id!r}")
        return filepath

    def save_pipeline(self, pipeline: Pipeline) -> str:
        """Save a pipeline definition.

        Raises:
            ValueError: If ``pipeline.id`` is not a single safe name.
        """
        validate_pipeline_id(pipeline.id)
        self._pipelines[pipeline.id] = pipeline

        if self._storage is not None:
            self._storage.save_pipeline(pipeline.id, pipeline.to_dict())
        else:
            # Fallback to local file
            filepath = self._pipeline_file(pipeline.id)
            with open(filepath, "w") as f:
                json.dump(pipeline.to_dict(), f, indent=2)

        return pipeline.id

    def load_pipeline(self, pipeline_id: str) -> Optional[Pipeline]:
        """Load a pipeline by ID.

        Raises:
            ValueError: If ``pipeline_id`` is not a single safe name.
        """
        validate_pipeline_id(pipeline_id)
        if pipeline_id in self._pipelines:
            return self._pipelines[pipeline_id]

        data = None

        if self._storage is not None:
            data = self._storage.load_pipeline(pipeline_id)
        else:
            # Fallback to local file
            filepath = self._pipeline_file(pipeline_id)
            if filepath.exists():
                with open(filepath) as f:
                    data = json.load(f)

        if data:
            pipeline = Pipeline.from_dict(data)
            self._pipelines[pipeline_id] = pipeline
            return pipeline

        return None

    def list_pipelines(self) -> List[Pipeline]:
        """List all saved pipelines."""
        pipelines = []

        if self._storage is not None:
            pipeline_ids = self._storage.list_pipelines()
            for pid in pipeline_ids:
                try:
                    validate_pipeline_id(pid)
                except ValueError:
                    logger.warning(f"Skipping pipeline with invalid id: {pid!r}")
                    continue
                data = self._storage.load_pipeline(pid)
                if data:
                    try:
                        pipelines.append(Pipeline.from_dict(data))
                    except Exception as e:
                        logger.warning(f"Failed to load pipeline {pid}: {e}")
        else:
            # Fallback to local files
            for filepath in self.output_dir.glob("pipeline_*.json"):
                try:
                    with open(filepath) as f:
                        data = json.load(f)
                        pipelines.append(Pipeline.from_dict(data))
                except Exception as e:
                    logger.warning(f"Failed to load pipeline from {filepath}: {e}")

        return pipelines

    def delete_pipeline(self, pipeline_id: str) -> bool:
        """Delete a pipeline.

        Raises:
            ValueError: If ``pipeline_id`` is not a single safe name.
        """
        validate_pipeline_id(pipeline_id)
        if pipeline_id in self._pipelines:
            del self._pipelines[pipeline_id]

        if self._storage is not None:
            return self._storage.delete_pipeline(pipeline_id)
        else:
            # Fallback to local file
            filepath = self._pipeline_file(pipeline_id)
            if filepath.exists():
                filepath.unlink()
                return True
            return False

    def run(
        self,
        pipeline: Pipeline,
        context: Optional[Dict[str, Any]] = None,
    ) -> PipelineRun:
        """Execute a pipeline."""
        # Validate pipeline
        errors = pipeline.validate()
        if errors:
            raise ValueError(f"Invalid pipeline: {errors}")

        # Create run
        run = PipelineRun(
            pipeline_id=pipeline.id,
            pipeline_name=pipeline.name,
            context=context or {},
        )
        self._runs[run.id] = run

        # Initialize step results
        for step in pipeline.steps:
            run.step_results[step.id] = StepResult(status=StepStatus.PENDING)

        self._report_progress(run.id, 0, f"Starting pipeline: {pipeline.name}")

        try:
            # Get execution order
            ordered_steps = pipeline.get_execution_order()
            total_steps = len(ordered_steps)

            for i, step in enumerate(ordered_steps):
                # Check if dependencies succeeded
                deps_ok = all(
                    run.step_results.get(dep_id, StepResult(status=StepStatus.FAILED)).status
                    == StepStatus.COMPLETED
                    for dep_id in step.depends_on
                )

                if not deps_ok:
                    if step.optional:
                        run.step_results[step.id] = StepResult(status=StepStatus.SKIPPED)
                        continue
                    else:
                        raise RuntimeError(f"Step '{step.name}' dependencies failed")

                # Execute step
                progress = int((i / total_steps) * 100)
                self._report_progress(run.id, progress, f"Running: {step.name}")

                result = self._execute_step(step, run.context)
                run.step_results[step.id] = result

                if result.status == StepStatus.FAILED and not step.optional:
                    raise RuntimeError(f"Step '{step.name}' failed: {result.error}")

            # Complete
            run.status = PipelineStatus.COMPLETED
            run.completed_at = datetime.now()
            self._report_progress(run.id, 100, "Pipeline completed")

        except Exception as e:
            run.status = PipelineStatus.FAILED
            run.error = str(e)
            run.completed_at = datetime.now()
            self._report_progress(run.id, -1, f"Pipeline failed: {e}")
            logger.exception(f"Pipeline execution failed: {e}")

        # Save run
        self._save_run(run)

        return run

    def _execute_step(self, step: PipelineStep, context: Dict[str, Any]) -> StepResult:
        """Execute a single step."""
        started_at = datetime.now()

        try:
            handler = self._handlers.get(step.step_type)
            if not handler:
                raise ValueError(f"Unknown step type: {step.step_type}")

            output = handler(step, context)

            completed_at = datetime.now()
            duration = (completed_at - started_at).total_seconds()

            return StepResult(
                status=StepStatus.COMPLETED,
                output=output,
                duration_seconds=duration,
                started_at=started_at,
                completed_at=completed_at,
                metrics=context.get("_step_metrics", {}),
            )

        except Exception as e:
            completed_at = datetime.now()
            duration = (completed_at - started_at).total_seconds()

            return StepResult(
                status=StepStatus.FAILED,
                error=str(e),
                duration_seconds=duration,
                started_at=started_at,
                completed_at=completed_at,
            )

    def _handle_load_data(self, step: PipelineStep, context: Dict[str, Any]) -> Any:
        """Load data from file or context."""
        config = step.config

        # Check if data already in context
        if "data" in context and context["data"] is not None:
            df = context["data"]
            if isinstance(df, pd.DataFrame):
                context["df"] = df
                return {"rows": len(df), "columns": len(df.columns)}

        # Load from file
        filepath = config.get("filepath") or context.get("filepath")
        if not filepath:
            raise ValueError("No filepath provided for load_data step")

        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")

        suffix = filepath.suffix.lower()
        if suffix == ".csv":
            df = pd.read_csv(filepath)
        elif suffix in (".parquet", ".pq"):
            df = pd.read_parquet(filepath)
        elif suffix in (".xls", ".xlsx"):
            df = pd.read_excel(filepath)
        else:
            raise ValueError(f"Unsupported file format: {filepath.suffix}")

        context["df"] = df
        context["filepath"] = str(filepath)

        return {"rows": len(df), "columns": len(df.columns), "columns_list": df.columns.tolist()}

    def _handle_preprocess(self, step: PipelineStep, context: Dict[str, Any]) -> Any:
        """Preprocess data."""
        df = context.get("df")
        if df is None:
            raise ValueError("No data in context. Run load_data first.")

        config = step.config
        original_shape = df.shape
        df = df.copy()

        # Measure missing ratios before filling gaps.
        if "max_missing_ratio" in config:
            threshold = config["max_missing_ratio"]
            cols_to_drop = [col for col in df.columns if df[col].isnull().mean() > threshold]
            df = df.drop(columns=cols_to_drop)

        # Handle missing values
        if config.get("handle_missing", True):
            strategy = config.get("missing_strategy", "mean")
            if strategy not in ("mean", "median", "zero"):
                raise ValueError(
                    f"Unknown missing_strategy {strategy!r}. Use one of: mean, median, zero."
                )

            for col in df.columns:
                if df[col].isnull().any():
                    dtype = df[col].dtype
                    is_bool = pd.api.types.is_bool_dtype(dtype)
                    if not is_bool and pd.api.types.is_numeric_dtype(dtype):
                        if strategy == "zero":
                            fill_value = 0
                        elif strategy == "mean":
                            fill_value = df[col].mean()
                        else:
                            # Avoid pandas overflowing on masked Int32 values on Windows.
                            fill_value = df[col].dropna().median()

                        if (
                            pd.api.types.is_integer_dtype(dtype)
                            and pd.notna(fill_value)
                            and not float(fill_value).is_integer()
                        ):
                            df[col] = df[col].astype("Float64")
                        df[col] = df[col].fillna(fill_value)
                    else:
                        df[col] = df[col].fillna(
                            df[col].mode()[0] if len(df[col].mode()) > 0 else "unknown"
                        )

        # Remove duplicates
        if config.get("remove_duplicates", False):
            df = df.drop_duplicates()

        context["df"] = df

        return {
            "original_shape": original_shape,
            "new_shape": df.shape,
            "rows_removed": original_shape[0] - df.shape[0],
            "columns_removed": original_shape[1] - df.shape[1],
        }

    def _handle_feature_engineering(self, step: PipelineStep, context: Dict[str, Any]) -> Any:
        """Feature engineering step."""
        df = context.get("df")
        if df is None:
            raise ValueError("No data in context")

        config = step.config
        original_cols = len(df.columns)

        # Create datetime features before encoding, which would replace text dates with category codes
        datetime_cols = config.get("datetime_columns", [])
        for col in datetime_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
                df[f"{col}_year"] = df[col].dt.year
                df[f"{col}_month"] = df[col].dt.month
                df[f"{col}_day"] = df[col].dt.day
                df[f"{col}_dayofweek"] = df[col].dt.dayofweek
                df = df.drop(columns=[col])

        # Encode categorical columns
        if config.get("encode_categorical", True):
            categorical_cols = df.select_dtypes(include=["object", "category", "string"]).columns
            for col in categorical_cols:
                if col != config.get("target_column"):
                    # Label encoding for high cardinality, one-hot for low
                    if df[col].nunique() > 10:
                        df[col] = df[col].astype("category").cat.codes
                    else:
                        dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
                        df = pd.concat([df.drop(columns=[col]), dummies], axis=1)

        # Scale numeric columns
        if config.get("scale_features", False):
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            target_col = config.get("target_column")
            cols_to_scale = [c for c in numeric_cols if c != target_col]

            if cols_to_scale:
                from sklearn.preprocessing import StandardScaler

                scaler = StandardScaler()
                df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
                context["scaler"] = scaler

        context["df"] = df

        return {
            "original_columns": original_cols,
            "new_columns": len(df.columns),
            "features_added": len(df.columns) - original_cols,
        }

    def _handle_split_data(self, step: PipelineStep, context: Dict[str, Any]) -> Any:
        """Split data into train/test sets."""
        df = context.get("df")
        if df is None:
            raise ValueError("No data in context")

        config = step.config
        target_column = config.get("target_column") or context.get("target_column")

        if not target_column:
            raise ValueError("target_column not specified")

        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found")

        X = df.drop(columns=[target_column])
        y = df[target_column]

        test_size = config.get("test_size", 0.2)
        random_state = config.get("random_state", 42)

        # Check for time series split
        timestamp_column = config.get("timestamp_column") or context.get("timestamp_column")

        if timestamp_column and timestamp_column in df.columns:
            # Time-based split
            df_sorted = df.sort_values(timestamp_column)
            split_idx = int(len(df_sorted) * (1 - test_size))
            X_train = df_sorted.iloc[:split_idx].drop(columns=[target_column])
            X_test = df_sorted.iloc[split_idx:].drop(columns=[target_column])
            y_train = df_sorted.iloc[:split_idx][target_column]
            y_test = df_sorted.iloc[split_idx:][target_column]
        else:
            from sklearn.model_selection import train_test_split

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )

        context["X_train"] = X_train
        context["X_test"] = X_test
        context["y_train"] = y_train
        context["y_test"] = y_test
        context["target_column"] = target_column

        return {
            "train_size": len(X_train),
            "test_size": len(X_test),
            "features": len(X_train.columns),
        }

    def _handle_train_model(self, step: PipelineStep, context: Dict[str, Any]) -> Any:
        """Train a model."""
        X_train = context.get("X_train")
        y_train = context.get("y_train")

        if X_train is None or y_train is None:
            raise ValueError("Training data not found. Run split_data first.")

        config = step.config

        # Use AutoXGBTrainer
        from autoxgb import AutoXGBTrainer

        task = config.get("task", "auto")
        n_trials = config.get("n_trials", 20)

        trainer = AutoXGBTrainer(
            task=task,
            n_trials=n_trials,
            test_size=0.0,  # Already split
        )

        trainer.fit(X_train, y_train)

        context["trainer"] = trainer
        context["model"] = trainer.model

        return {
            "task": trainer.task,
            "n_trials": n_trials,
            "best_params": trainer.get_best_params() if hasattr(trainer, "get_best_params") else {},
        }

    def _handle_evaluate(self, step: PipelineStep, context: Dict[str, Any]) -> Any:
        """Evaluate the model."""
        trainer = context.get("trainer")
        X_test = context.get("X_test")
        y_test = context.get("y_test")

        if trainer is None:
            raise ValueError("No trained model. Run train_model first.")

        if X_test is None or y_test is None:
            raise ValueError("Test data not found")

        predictions = trainer.predict(X_test)

        # Calculate metrics
        from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score

        metrics = {}

        if trainer.task == "classification":
            metrics["accuracy"] = float(accuracy_score(y_test, predictions))
            metrics["f1_score"] = float(f1_score(y_test, predictions, average="weighted"))
        else:
            metrics["mse"] = float(mean_squared_error(y_test, predictions))
            metrics["rmse"] = float(np.sqrt(metrics["mse"]))
            metrics["r2"] = float(r2_score(y_test, predictions))

        context["metrics"] = metrics
        context["predictions"] = predictions
        context["_step_metrics"] = metrics

        return metrics

    def _handle_explain(self, step: PipelineStep, context: Dict[str, Any]) -> Any:
        """Generate model explanations."""
        trainer = context.get("trainer")
        if trainer is None:
            raise ValueError("No trained model")

        # Get feature importance
        feature_importance = trainer.get_feature_importance(top_n=20)

        context["feature_importance"] = feature_importance

        return {
            "top_features": feature_importance[:10] if feature_importance else [],
        }

    def _handle_save_model(self, step: PipelineStep, context: Dict[str, Any]) -> Any:
        """Save the trained model."""
        trainer = context.get("trainer")

        if trainer is None:
            raise ValueError("No trained model")

        config = step.config
        output_path = config.get("output_path") or str(
            self.output_dir / f"model_{context.get('run_id', 'default')}.pkl"
        )

        trainer.save(output_path)

        context["model_path"] = output_path

        return {"model_path": output_path}

    def _handle_predict(self, step: PipelineStep, context: Dict[str, Any]) -> Any:
        """Make predictions."""
        trainer = context.get("trainer")
        config = step.config

        if trainer is None:
            raise ValueError("No trained model")

        # Get data to predict on
        candidates = (config.get("data"), context.get("predict_data"), context.get("X_test"))
        data = next((d for d in candidates if d is not None), None)

        if data is None:
            raise ValueError("No data to predict on")

        predictions = trainer.predict(data)

        context["predictions"] = predictions

        return {"n_predictions": len(predictions)}

    def _handle_custom(self, step: PipelineStep, context: Dict[str, Any]) -> Any:
        """Handle custom step (user-defined function)."""
        config = step.config

        func = config.get("function")
        if func and callable(func):
            return func(context, config)

        # If function name provided, look it up
        func_name = config.get("function_name")
        if func_name:
            import importlib

            module_name = config.get("module", "autoxgb.pipelines.custom_steps")
            try:
                module = importlib.import_module(module_name)
                func = getattr(module, func_name)
                return func(context, config)
            except (ImportError, AttributeError) as e:
                raise ValueError(f"Custom function not found: {func_name} - {e}")

        raise ValueError("Custom step requires 'function' or 'function_name' in config")

    def get_run(self, run_id: str) -> Optional[PipelineRun]:
        """Get a run by ID."""
        return self._runs.get(run_id)

    def list_runs(self, pipeline_id: Optional[str] = None) -> List[PipelineRun]:
        """List runs, optionally filtered by pipeline."""
        runs = list(self._runs.values())

        if pipeline_id:
            runs = [r for r in runs if r.pipeline_id == pipeline_id]

        return sorted(runs, key=lambda r: r.started_at, reverse=True)

    def _save_run(self, run: PipelineRun):
        """Save run to storage."""
        if self._storage is not None:
            self._storage.save_run(run.id, run.to_dict())
        else:
            # Fallback to local file
            filepath = self.output_dir / f"run_{run.id}.json"
            with open(filepath, "w") as f:
                json.dump(run.to_dict(), f, indent=2, default=str)

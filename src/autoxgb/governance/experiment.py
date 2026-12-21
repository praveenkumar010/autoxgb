"""Governed experiments: ledger, sealed holdout and leakage checks around the workspace.

A governed experiment lives in ``<AUTOXGB_HOME>/experiments/<experiment_id>/``::

    experiment.json          # declaration: data, target, time column, OOT window
    ledger.jsonl             # every fit, trial, leakage check and holdout event
    data/<sha256>.csv        # the exact development rows each fit trained on
    cards/<model_id>.md      # model card with the governance section
    inventory/<model_id>.json  # model inventory record with a governance block

Fits go through :class:`autoxgb.workspace.Workspace`, so models are stored and
documented exactly as elsewhere in autoxgb. The difference is that the trainer
only ever sees development rows, each fit is counted, and leakage errors block a
fit until the agent drops the column or records why the finding is wrong.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from autoxgb.governance.errors import GovernanceError
from autoxgb.governance.holdout import (
    HoldoutSealedError,
    OutOfTimeWindow,
    SealedHoldout,
    _parse_times,
)
from autoxgb.governance.leakage import (
    LeakageError,
    LeakageReport,
    check_leakage,
    entity_overlap_finding,
    summarise_entity_overlap,
)
from autoxgb.governance.ledger import ExperimentLedger, data_fingerprint
from autoxgb.training.trainer import AutoXGBTrainer, split_evaluation_columns
from autoxgb.workspace import Workspace, WorkspaceError, _jsonable, _nothing_to_record

_ID = re.compile(r"^[A-Za-z0-9_-]+$")
# Workspace.train arguments a governed fit sets itself.
_RESERVED = {"data_path", "target", "time_column", "progress_callback", "name"}


def _experiments_dir(workspace: Workspace) -> Path:
    return workspace.root / "experiments"


def _fit_counts(counts: dict[str, int]) -> dict[str, int]:
    return {
        "fits": counts.get("fit", 0),
        "fit_attempts": sum(counts.get(k, 0) for k in ("fit", "fit_failed", "fit_blocked")),
    }


def _trial_score_summary(values: list[float]) -> dict[str, int | float | None]:
    """Summarise finite, completed Optuna objectives for one fit."""
    return {
        "count": len(values),
        "min": min(values) if values else None,
        "median": float(np.median(values)) if values else None,
        "max": max(values) if values else None,
    }


def list_experiments(
    workspace: Workspace | None = None, *, include_status: bool = False
) -> list[dict[str, Any]]:
    """Declarations, newest first, optionally with fit counts and live holdout state."""
    ws = workspace or Workspace()
    root = _experiments_dir(ws)
    out = []
    for path in sorted(root.glob("*/experiment.json"), reverse=True):
        spec = json.loads(path.read_text(encoding="utf-8"))
        if include_status:
            counts = ExperimentLedger(path.with_name("ledger.jsonl")).counts()
            state = None
            if spec.get("holdout"):
                state = "unsealed" if counts.get("holdout_unsealed") else "sealed"
            spec.update(holdout_state=state, **_fit_counts(counts))
        out.append(spec)
    return out


def experiment_for_model(workspace: Workspace, model_id: str) -> GovernedExperiment | None:
    """The governed experiment whose ledger records a fit of ``model_id``, or ``None``."""
    for path in sorted(_experiments_dir(workspace).glob("*/ledger.jsonl")):
        if any(e.get("model_id") == model_id for e in ExperimentLedger(path).entries("fit")):
            return GovernedExperiment(path.parent.name, workspace)
    return None


class GovernedExperiment:
    """One modelling question on one dataset, with a ledger and an optional sealed holdout.

    Create one with :meth:`start`, reopen it with ``GovernedExperiment(experiment_id)``.
    """

    def __init__(self, experiment_id: str, workspace: Workspace | None = None) -> None:
        self.workspace = workspace or Workspace()
        if not _ID.match(experiment_id or ""):
            raise GovernanceError(
                f"Invalid experiment id: {experiment_id!r}", code="INVALID_EXPERIMENT_ID"
            )
        self.dir = _experiments_dir(self.workspace) / experiment_id
        spec_path = self.dir / "experiment.json"
        if not spec_path.exists():
            raise GovernanceError(
                f"Unknown experiment {experiment_id!r}",
                code="UNKNOWN_EXPERIMENT",
                next_actions=["Call start_experiment first, or list_experiments"],
            )
        self.spec: dict[str, Any] = json.loads(spec_path.read_text(encoding="utf-8"))
        self.experiment_id = experiment_id
        self.ledger = ExperimentLedger(self.dir / "ledger.jsonl")
        window = self.spec.get("holdout")
        self.holdout = (
            SealedHoldout(OutOfTimeWindow(**window["window"]), self.ledger) if window else None
        )

    # --------------------------------------------------------------- start

    @classmethod
    def start(
        cls,
        data_path: str | Path,
        target: str,
        *,
        time_column: str | None = None,
        holdout_start: str | None = None,
        holdout_end: str | None = None,
        id_columns: list[str] | None = None,
        name: str | None = None,
        workspace: Workspace | None = None,
        entity_column: str | None = None,
        entity_disjoint: bool = False,
    ) -> GovernedExperiment:
        """Declare an experiment and, for time-ordered data, seal its out-of-time window.

        With ``time_column`` set, ``holdout_start`` is required: rows on or after it
        are sealed before any model is fitted. A declared entity column is excluded
        from features and used to report overlap of distinct development and holdout
        IDs. With entity_disjoint, any overlap blocks fitting.
        """
        ws = workspace or Workspace()
        try:
            df = ws.load_data(data_path)
        except WorkspaceError as exc:
            raise GovernanceError(str(exc), code="DATA_NOT_FOUND") from exc
        for column in [target, time_column, entity_column, *(id_columns or [])]:
            if column is not None and column not in df.columns:
                raise GovernanceError(
                    f"Column {column!r} not found",
                    code="COLUMN_NOT_FOUND",
                    details={"column": column, "columns": [str(c) for c in df.columns]},
                )
        if holdout_start is not None and time_column is None:
            raise GovernanceError(
                "holdout_start needs a time_column",
                code="TIME_COLUMN_REQUIRED",
                next_actions=["Pass time_column, the column holding each row's as-of time"],
            )
        if time_column is not None and holdout_start is None:
            raise GovernanceError(
                "Time-ordered data needs an out-of-time holdout declared up front",
                code="HOLDOUT_REQUIRED",
                details={"time_column": time_column},
                next_actions=[
                    "Pass holdout_start (ISO date): rows on or after it are sealed until "
                    "the final model is chosen"
                ],
            )

        if entity_disjoint and entity_column is None:
            raise GovernanceError("entity_disjoint needs an entity_column", code="INVALID_ARGUMENT")
        if entity_column is not None and (
            time_column is None or entity_column in (target, time_column)
        ):
            raise GovernanceError(
                "entity_column needs a time_column and must differ from target and time_column",
                code="INVALID_ARGUMENT",
            )

        overlap = None
        holdout_spec = None
        development = df
        if time_column is not None:
            assert holdout_start is not None
            window = OutOfTimeWindow(time_column, str(holdout_start), holdout_end)
            development, sealed = window.split(df)
            if len(sealed) == 0 or len(development) == 0:
                raise GovernanceError(
                    f"The window leaves {len(development)} development and {len(sealed)} "
                    "holdout rows; both must be non-empty",
                    code="INVALID_HOLDOUT_WINDOW",
                    details={"development_rows": len(development), "holdout_rows": len(sealed)},
                )
            if entity_column is not None:
                overlap = summarise_entity_overlap(
                    development[entity_column], sealed[entity_column]
                )
            holdout_spec = {
                "window": window.to_dict(),
                "rows": int(len(sealed)),
                "sha256": data_fingerprint(sealed)["sha256"],
            }

        created = datetime.now(timezone.utc)
        experiment_id = f"exp-{created:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        directory = _experiments_dir(ws) / experiment_id
        directory.mkdir(parents=True)
        spec = _jsonable(
            {
                "experiment_id": experiment_id,
                "name": name or f"{Path(data_path).stem}-{target}",
                "created_at": created.isoformat(timespec="seconds"),
                "data_path": str(ws.resolve_data_path(data_path)),
                "data": data_fingerprint(df),
                "target": target,
                "time_column": time_column,
                "id_columns": list(id_columns or []),
                "development_rows": int(len(development)),
                "holdout": holdout_spec,
                **(
                    {
                        "entity_column": entity_column,
                        "entity_disjoint": entity_disjoint,
                        "entity_overlap": overlap,
                    }
                    if entity_column is not None
                    else {}
                ),
            }
        )
        (directory / "experiment.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
        exp = cls(experiment_id, ws)
        exp.ledger.append(
            "experiment_started",
            experiment_id=experiment_id,
            data=spec["data"],
            target=target,
            time_column=time_column,
            id_columns=spec["id_columns"],
            holdout=holdout_spec,
            **(
                dict(
                    entity_column=entity_column,
                    entity_disjoint=entity_disjoint,
                    entity_overlap=overlap,
                )
                if entity_column is not None
                else {}
            ),
        )
        return exp

    # ---------------------------------------------------------------- data

    def _load(self) -> pd.DataFrame:
        df = self.workspace.load_data(self.spec["data_path"])
        now = data_fingerprint(df)["sha256"]
        if now != self.spec["data"]["sha256"]:
            raise GovernanceError(
                "The data file changed since the experiment started",
                code="DATA_CHANGED",
                details={"expected_sha256": self.spec["data"]["sha256"], "found_sha256": now},
                next_actions=["Start a new experiment on the new data"],
            )
        return df

    def _development(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.holdout.development(df) if self.holdout else df

    def _training_frame(self, drop_columns: list[str]) -> pd.DataFrame:
        df = self._development(self._load())
        unknown = [c for c in drop_columns if c not in df.columns]
        if unknown:
            raise GovernanceError(
                f"drop_columns not in the data: {unknown}",
                code="COLUMN_NOT_FOUND",
                details={"columns": unknown},
            )
        entity_column = self.spec.get("entity_column")
        protected = {self.spec["target"], self.spec["time_column"], entity_column} & set(
            drop_columns
        )
        if protected:
            raise GovernanceError(
                f"Cannot drop the target, time or declared entity column: {sorted(protected)}",
                code="INVALID_DROP",
            )
        drop = list(
            dict.fromkeys([c for c in self.spec["id_columns"] if c != entity_column] + drop_columns)
        )
        return df.drop(columns=drop)

    # ------------------------------------------------------------ leakage

    def check_leakage(
        self,
        drop_columns: list[str] | None = None,
        evaluation_only_columns: list[str] | None = None,
    ) -> LeakageReport:
        """Check development rows and any declared entity overlap; evaluation-only findings warn."""
        _, report = self._checked_frame(list(drop_columns or []), evaluation_only_columns, "check")
        return report

    def _checked_frame(
        self, drop: list[str], evaluation_only: list[str] | None, context: str
    ) -> tuple[pd.DataFrame, LeakageReport]:
        frame = self._training_frame(drop)
        target, time_column = self.spec["target"], self.spec["time_column"]
        entity_column = self.spec.get("entity_column")
        if evaluation_only:
            self._require_holdout()
        try:
            training, _ = split_evaluation_columns(
                frame,
                evaluation_only,
                target=target,
                time_column=time_column,
                entity_column=entity_column,
            )
        except ValueError as exc:
            raise GovernanceError(str(exc), code="INVALID_ARGUMENT") from exc

        report = check_leakage(
            frame,
            target,
            time_column=time_column,
            id_columns=[entity_column] if entity_column is not None else [],
        )
        if evaluation_only:
            # Keep proxy findings visible without blocking training on unrelated features.
            report.findings = [
                (
                    replace(
                        f,
                        severity="warning",
                        suggested_action="Review this evaluation-only column for potential bias",
                    )
                    if f.column in evaluation_only
                    else f
                )
                for f in report.findings
            ]
            report.findings.sort(key=lambda f: f.severity != "error")
        overlap = self.spec.get("entity_overlap")
        if entity_column is not None and overlap is not None:
            report.entity_overlap = overlap
            if overlap["overlapping_entities"]:
                report.findings.append(
                    entity_overlap_finding(entity_column, overlap, self.spec["entity_disjoint"])
                )
                report.findings.sort(key=lambda f: f.severity != "error")
        self._record_leakage(report, training, drop, context=context)
        return training, report

    def _record_leakage(
        self, report: LeakageReport, frame: pd.DataFrame, drop: list[str], context: str
    ) -> None:
        self.ledger.append(
            "leakage_check",
            context=context,
            data_sha256=data_fingerprint(frame)["sha256"],
            drop_columns=drop,
            ok=report.ok,
            n_errors=len(report.errors),
            n_warnings=len(report.warnings),
            **(
                {"entity_overlap": report.entity_overlap}
                if report.entity_overlap is not None
                else {}
            ),
            findings=[
                {"code": f.code, "severity": f.severity, "column": f.column}
                for f in report.findings
            ],
        )

    # ---------------------------------------------------------------- fit

    def fit(
        self,
        *,
        n_trials: int = 10,
        drop_columns: list[str] | None = None,
        acknowledged: dict[str, str] | None = None,
        evaluation_only_columns: list[str] | None = None,
        min_group_size: int = 30,
        _structured_failures: bool = False,
        **train_kwargs: Any,
    ) -> dict[str, Any]:
        """Fit on development rows only, after a leakage check, and record everything.

        Args:
            n_trials: Optuna trials; each is recorded in the ledger.
            drop_columns: Columns to leave out of this fit.
            acknowledged: ``{column: reason}`` for leakage errors you have checked and
                judge to be false positives. The reasons are recorded.
            evaluation_only_columns: Group columns excluded from training. Only the
                selected model gets group metrics, when its out-of-time holdout is unsealed.
            min_group_size: Minimum number of holdout rows for a group to be reported.
            **train_kwargs: Passed to :meth:`Workspace.train` (``n_splits``, ``gap``,
                ``metric``, ``template``, ``calibration``, ...).

        Raises:
            LeakageError: unacknowledged leakage errors; the attempt is recorded as
                ``fit_blocked``.
        """
        reserved = _RESERVED | (
            {"entity_column"} if self.spec.get("entity_column") is not None else set()
        )
        bad = sorted(reserved & set(train_kwargs))
        if bad:
            raise GovernanceError(
                f"These arguments are set by the experiment: {bad}", code="INVALID_ARGUMENT"
            )
        drop = list(drop_columns or [])
        acknowledged = {str(k): str(v) for k, v in (acknowledged or {}).items()}
        frame, report = self._checked_frame(drop, evaluation_only_columns, "fit")
        target, time_column = self.spec["target"], self.spec["time_column"]
        blocking = [
            f for f in report.errors if f.code == "entity_overlap" or f.column not in acknowledged
        ]
        if self.spec.get("entity_column") is not None:
            train_kwargs["entity_column"] = self.spec["entity_column"]
        params = {"n_trials": n_trials, **train_kwargs}
        if evaluation_only_columns:
            if (
                isinstance(min_group_size, bool)
                or not isinstance(min_group_size, int)
                or min_group_size < 2
            ):
                raise GovernanceError(
                    "min_group_size must be an integer of at least 2", code="INVALID_ARGUMENT"
                )
            task = train_kwargs.get("task", "auto")
            labels = frame[target].dropna()
            if task == "auto":
                task = AutoXGBTrainer._detect_task(labels, train_kwargs.get("metric"))
            if task != "classification" or labels.nunique() != 2:
                raise GovernanceError(
                    "Group metrics require binary classification", code="INVALID_ARGUMENT"
                )
            # Record the options without asking Workspace for a development group report.
            params.update(
                evaluation_only_columns=evaluation_only_columns, min_group_size=min_group_size
            )
        fingerprint = data_fingerprint(frame)
        after_unseal = self.holdout is not None and not self.holdout.is_sealed
        if blocking:
            self.ledger.append(
                "fit_blocked",
                params=params,
                data=fingerprint,
                blocking=[f.to_dict() for f in blocking],
            )
            blocked = LeakageReport(
                report.target, report.time_column, report.n_rows, blocking, report.entity_overlap
            )
            raise LeakageError(blocked)

        path = self._cache(frame, fingerprint["sha256"])
        fit_no = len(self.ledger.entries("fit")) + len(self.ledger.entries("fit_failed")) + 1

        def on_trial(progress: dict[str, Any]) -> None:
            self.ledger.append("trial", fit=fit_no, **progress)

        try:
            meta = self._train_workspace().train(
                path,
                target,
                time_column=time_column,
                n_trials=n_trials,
                name=f"{self.spec['name']}-fit{fit_no}",
                progress_callback=on_trial,
                **train_kwargs,
            )
        except Exception as exc:
            failure = self.ledger.append(
                "fit_failed",
                fit=fit_no,
                params=params,
                data=fingerprint,
                error=f"{type(exc).__name__}: {exc}",
            )
            # MCP needs the exact failure we just counted. Python callers keep the
            # original exception.
            if _structured_failures:
                raise GovernanceError(
                    failure["error"],
                    code="FIT_FAILED",
                    details={"fit": failure["fit"]},
                    next_actions=[
                        "This attempt was counted. Check experiment_report before retrying."
                    ],
                ) from exc
            raise
        wf = meta.get("walk_forward") or {}
        entry = self.ledger.append(
            "fit",
            fit=fit_no,
            model_id=meta["model_id"],
            params=params,
            data=fingerprint,
            features=[c for c in meta.get("input_columns") or [] if c != time_column],
            dropped_columns=drop,
            acknowledged=acknowledged,
            leakage_warnings=[{"code": f.code, "column": f.column} for f in report.warnings],
            metrics={
                # The trainer's own holdout, carved from the development rows.
                "development_validation": meta.get("metrics"),
                "development_validation_label": (meta.get("validation") or {}).get("holdout_label"),
                "walk_forward_mean": wf.get("mean"),
            },
            after_unseal=after_unseal,
        )
        return {
            "ok": True,
            "experiment_id": self.experiment_id,
            "fit": fit_no,
            "model_id": meta["model_id"],
            "metrics": entry["metrics"],
            "features": entry["features"],
            "leakage_warnings": [f.to_dict() for f in report.warnings],
            "after_unseal": after_unseal,
            "ledger": self._counts(),
        }

    def _train_workspace(self) -> Workspace:
        allowed = self.workspace.allowed_dirs
        return Workspace(self.workspace.root, [*allowed, self.dir] if allowed else None)

    def _cache(self, frame: pd.DataFrame, sha: str) -> Path:
        path = self.dir / "data" / f"{sha[:16]}.csv"
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            tmp = path.with_suffix(".tmp")
            frame.to_csv(tmp, index=False)
            tmp.replace(path)
        return path

    # ------------------------------------------------------------ holdout

    def _model_ids(self) -> list[str]:
        return [e["model_id"] for e in self.ledger.entries("fit")]

    def _require_holdout(self) -> SealedHoldout:
        if self.holdout is None:
            raise GovernanceError(
                "This experiment has no out-of-time holdout",
                code="NO_HOLDOUT",
                next_actions=["Start an experiment with time_column and holdout_start"],
            )
        return self.holdout

    def _evaluator(self, model_id: str, *, unsealing: bool = False):
        fit = next((f for f in self.ledger.entries("fit") if f["model_id"] == model_id), None)
        if fit is None:
            raise GovernanceError(
                f"Model {model_id!r} was not fitted in this experiment",
                code="UNKNOWN_MODEL",
                details={"models": self._model_ids()},
            )
        trainer = self.workspace.load_trainer(model_id)
        meta = self.workspace.get_model(model_id)
        columns = [*meta["input_columns"]]
        target = self.spec["target"]

        params = fit["params"]
        group_columns = params.get("evaluation_only_columns") if unsealing else None

        def evaluate(holdout: pd.DataFrame) -> dict[str, Any]:
            return _holdout_metrics(
                trainer,
                holdout[columns],
                holdout[target],
                len(holdout),
                groups=holdout[group_columns] if group_columns else None,
                min_group_size=params.get("min_group_size", 30),
            )

        return evaluate

    def unseal(self, model_id: str, reason: str) -> dict[str, Any]:
        """Unseal the holdout once, for ``model_id``, and return its OOT metrics."""
        holdout = self._require_holdout()
        evaluate = self._evaluator(model_id, unsealing=True)
        entry = holdout.unseal(self._load(), model_id=model_id, reason=reason, evaluate=evaluate)
        return {
            "ok": True,
            "experiment_id": self.experiment_id,
            "model_id": model_id,
            "metrics": entry["metrics"],
            "ledger_seq": entry["seq"],
            "ledger": self._counts(),
        }

    def evaluate_holdout(self, model_id: str) -> dict[str, Any]:
        """A recorded holdout evaluation after the unseal; raises while sealed."""
        holdout = self._require_holdout()
        holdout.guard()
        entry = holdout.evaluate(
            self._load(), model_id=model_id, evaluate=self._evaluator(model_id)
        )
        return {"ok": True, "model_id": model_id, "metrics": entry["metrics"], "seq": entry["seq"]}

    def check_scoring(
        self,
        model_id: str,
        frame: pd.DataFrame,
        *,
        labelled: bool,
        source: str,
    ) -> Callable[[], None]:
        """Apply the seal to a model of this experiment scored outside the experiment.

        Overlap uses the experiment's own time column and out-of-time window. Labelled
        scoring of rows in the window is refused while the holdout is sealed; after the
        unseal it is allowed and recorded as ``holdout_evaluated``. Unlabelled scoring
        is always allowed, and recorded as ``holdout_scored`` when it touches the
        window. Call the returned function once the scoring has succeeded, so a failed
        attempt leaves no entry.
        """
        if self.holdout is None:
            return _nothing_to_record
        window = self.holdout.window
        if labelled:
            # Fail closed: a missing or unparseable time column cannot hide sealed rows.
            times = window.times(frame)
        elif window.time_column in frame.columns:
            times = _parse_times(frame[window.time_column])
        else:
            return _nothing_to_record
        inside = times >= pd.Timestamp(window.start)
        if window.end is not None:
            inside &= times <= pd.Timestamp(window.end)
        unparseable = int(times.isna().sum())
        rows = int(inside.sum())
        if rows == 0 and unparseable == 0:
            return _nothing_to_record
        sealed = self.holdout.is_sealed
        details = {
            "experiment_id": self.experiment_id,
            "model_id": model_id,
            "window": window.to_dict(),
            "rows_in_window": rows,
        }
        if labelled and sealed:
            raise HoldoutSealedError(
                f"Model {model_id!r} belongs to governed experiment {self.experiment_id!r}, "
                f"and {rows} of the rows are in its sealed out-of-time holdout",
                details=details,
                next_actions=[
                    f"Score only rows with {window.time_column} before {window.start}",
                    "Compare candidates on development (walk-forward) metrics",
                    "Unseal the holdout once for the final candidate with unseal_holdout",
                ],
            )
        held = frame.loc[inside]
        fields = {
            "model_id": model_id,
            "source": source,
            "rows": rows,
            "scored_rows": int(len(frame)),
            "holdout_sha256": data_fingerprint(held)["sha256"],
        }

        def record() -> None:
            if labelled:
                self.ledger.append("holdout_evaluated", **fields)
            else:
                self.ledger.append(
                    "holdout_scored",
                    **fields,
                    sealed=sealed,
                    labels_present=self.spec["target"] in frame.columns,
                    unparseable_time_rows=unparseable,
                )

        return record

    # ------------------------------------------------------------- report

    def _counts(self) -> dict[str, int]:
        counts = self.ledger.counts()
        return {
            **_fit_counts(counts),
            "trials": counts.get("trial", 0),
            "leakage_checks": counts.get("leakage_check", 0),
            "holdout_evaluations": counts.get("holdout_unsealed", 0)
            + counts.get("holdout_evaluated", 0),
        }

    def report(self) -> dict[str, Any]:
        """Everything a reviewer needs to judge the experiment's search, in one object.

        Trial score summaries use finite completed objectives only (the maximised
        Optuna objective, including negated loss metrics). Older ledger entries
        without scores are not counted.
        """
        fits = self.ledger.entries("fit")
        scores_by_fit: dict[int, list[float]] = {}
        for trial in self.ledger.entries("trial"):
            value = trial.get("value")
            if (
                trial.get("state") == "complete"
                and isinstance(value, (int, float))
                and np.isfinite(value)
            ):
                scores_by_fit.setdefault(trial["fit"], []).append(float(value))
        unseal = self.holdout.unseal_entry if self.holdout else None
        holdout: dict[str, Any] | None = None
        if self.holdout is not None:
            holdout = {
                "window": self.holdout.window.to_dict(),
                "rows": self.spec["holdout"]["rows"],
                "state": "sealed" if unseal is None else "unsealed",
                "unsealed_for": unseal.get("model_id") if unseal else None,
                "unseal_reason": unseal.get("reason") if unseal else None,
                "metrics": unseal.get("metrics") if unseal else None,
                "fits_after_unseal": sum(1 for f in fits if f.get("after_unseal")),
                "evaluations_after_unseal": len(self.ledger.entries("holdout_evaluated")),
                "unlabelled_scorings": len(self.ledger.entries("holdout_scored")),
            }
        notes = []
        if self.holdout is None:
            notes.append("No out-of-time holdout: validation is within the development data only.")
        elif unseal is None:
            notes.append("The out-of-time holdout is still sealed; no OOT estimate exists yet.")
        if holdout and holdout["fits_after_unseal"]:
            notes.append(
                f"{holdout['fits_after_unseal']} fit(s) ran after the holdout was unsealed; "
                "the OOT estimate is not independent of those models."
            )
        problems = self.ledger.verify()
        if problems:
            notes.append("The ledger hash chain is broken: " + "; ".join(problems[:3]))
        return {
            "ok": True,
            "experiment_id": self.experiment_id,
            "name": self.spec["name"],
            "target": self.spec["target"],
            "time_column": self.spec["time_column"],
            "data": self.spec["data"],
            "development_rows": self.spec["development_rows"],
            **(
                {k: self.spec[k] for k in ("entity_column", "entity_disjoint", "entity_overlap")}
                if self.spec.get("entity_overlap") is not None
                else {}
            ),
            "counts": self._counts(),
            "fits": [
                {
                    "fit": f["fit"],
                    "model_id": f["model_id"],
                    "n_trials": f["params"].get("n_trials"),
                    "trial_scores": _trial_score_summary(scores_by_fit.get(f["fit"], [])),
                    "n_features": len(f.get("features") or []),
                    "dropped_columns": f.get("dropped_columns"),
                    "acknowledged": f.get("acknowledged"),
                    "metrics": f.get("metrics"),
                    "after_unseal": f.get("after_unseal"),
                }
                for f in fits
            ],
            "blocked_fits": [
                {"seq": e["seq"], "columns": [b["column"] for b in e.get("blocking", [])]}
                for e in self.ledger.entries("fit_blocked")
            ],
            "holdout": holdout,
            "ledger_intact": not problems,
            "ledger_path": str(self.ledger.path),
            "notes": notes,
        }

    # -------------------------------------------------------- model card

    def model_card(
        self,
        model_id: str,
        intended_use: list[str] | None = None,
        limitations: list[str] | None = None,
    ) -> dict[str, Any]:
        """Write the model card and inventory record, each with a governance section."""
        if model_id not in self._model_ids():
            raise GovernanceError(
                f"Model {model_id!r} was not fitted in this experiment",
                code="UNKNOWN_MODEL",
                details={"models": self._model_ids()},
            )
        governance = _governance_block(self, model_id, self.report())
        holdout = governance["holdout"]
        if holdout is None:
            note = "No out-of-time holdout was declared."
        elif holdout["state"] == "sealed":
            note = "The experiment's out-of-time holdout is sealed."
        elif holdout["unsealed_for"] == model_id:
            note = "See [Governance](#governance) for this model's out-of-time holdout results."
        else:
            note = "The out-of-time holdout was unsealed for another model, not this one."
        text = self.workspace._render_model_card(
            model_id, intended_use, limitations, development_note=note
        )
        markdown = text.rstrip() + "\n\n" + _governance_markdown(governance) + "\n"
        cards = self.dir / "cards"
        cards.mkdir(exist_ok=True)
        card_path = cards / f"{model_id}.md"
        card_path.write_text(markdown, encoding="utf-8")

        inventory = self.workspace.inventory(model_id) | {"governance": governance}
        inv_dir = self.dir / "inventory"
        inv_dir.mkdir(exist_ok=True)
        inv_path = inv_dir / f"{model_id}.json"
        inv_path.write_text(json.dumps(_jsonable(inventory), indent=2), encoding="utf-8")
        self.ledger.append("model_card", model_id=model_id, path=str(card_path))
        return {
            "ok": True,
            "model_id": model_id,
            "path": str(card_path),
            "inventory_path": str(inv_path),
            "markdown": markdown,
            "inventory": _jsonable(inventory),
        }


def _holdout_metrics(
    trainer: Any,
    X: pd.DataFrame,
    y: pd.Series,
    rows: int,
    *,
    groups: pd.DataFrame | None = None,
    min_group_size: int = 30,
) -> dict[str, Any]:
    from autoxgb.validation.evaluator import ModelEvaluator

    if trainer.task == "classification":
        proba = trainer.predict_proba(X)
        y_true = np.asarray(y)
        if trainer.label_encoder is not None:
            unseen = sorted(set(map(str, pd.unique(y))) - set(map(str, trainer.classes_)))
            if unseen:
                raise GovernanceError(
                    f"The holdout has classes the model never saw: {unseen}",
                    code="UNSEEN_CLASSES",
                )
            y_true = trainer.label_encoder.transform(y_true)
        metrics = ModelEvaluator("classification").evaluate(y_true, proba.argmax(axis=1), proba)
        if proba.shape[1] == 2:
            metrics["brier_score"] = float(np.mean((proba[:, 1] - y_true) ** 2))
            if groups is not None:
                metrics["group_report"] = trainer._group_report(
                    proba[:, 1], y_true, groups, min_group_size
                )
    else:
        metrics = ModelEvaluator("regression").evaluate(np.asarray(y, float), trainer.predict(X))
    return _jsonable({"rows": rows, **metrics})


def _governance_block(exp: GovernedExperiment, model_id: str, report: dict[str, Any]) -> dict:
    fit = next(f for f in exp.ledger.entries("fit") if f["model_id"] == model_id)
    checks = exp.ledger.entries("leakage_check")
    last = next((c for c in reversed(checks) if c["seq"] < fit["seq"]), None)
    holdout = report["holdout"]
    if holdout and holdout["metrics"] and holdout["unsealed_for"] != model_id:
        # The experiment-wide summary is shared. Group results belong to one model.
        metrics = {k: v for k, v in holdout["metrics"].items() if k != "group_report"}
        holdout = {**holdout, "metrics": metrics}
    return {
        "experiment_id": exp.experiment_id,
        "ledger_path": str(exp.ledger.path),
        "ledger_intact": report["ledger_intact"],
        "fit": fit["fit"],
        "fits_in_experiment": report["counts"]["fits"],
        "fit_attempts_in_experiment": report["counts"]["fit_attempts"],
        "trials_in_experiment": report["counts"]["trials"],
        "training_data_sha256": fit["data"]["sha256"],
        "dropped_columns": fit.get("dropped_columns") or [],
        "acknowledged_findings": fit.get("acknowledged") or {},
        "leakage_findings_at_fit": last["findings"] if last else None,
        "evaluation_only_columns": fit["params"].get("evaluation_only_columns") or [],
        "holdout": holdout,
        **(
            {k: report[k] for k in ("entity_column", "entity_disjoint", "entity_overlap")}
            if report.get("entity_overlap") is not None
            else {}
        ),
        "notes": report["notes"],
    }


def _number(value: int | float) -> str:
    if isinstance(value, float) and not value.is_integer():
        return f"{value:.4f}"
    return str(int(value))


def _governance_markdown(g: dict[str, Any]) -> str:
    lines = [
        "## Governance",
        "",
        f"- Experiment: `{g['experiment_id']}` (ledger hash chain "
        f"{'intact' if g['ledger_intact'] else 'BROKEN'})",
        f"- This model is fit {g['fit']} of {g['fits_in_experiment']} completed fits "
        f"({g['fit_attempts_in_experiment']} attempts, {g['trials_in_experiment']} "
        "hyperparameter trials) in the experiment. Validation scores are the best of "
        "this search, not a single pre-registered test.",
        f"- Training data SHA-256: `{g['training_data_sha256']}`",
    ]
    if g["evaluation_only_columns"]:
        lines.append("- Evaluation only: " + ", ".join(g["evaluation_only_columns"]))
    if g["dropped_columns"]:
        lines.append(f"- Columns dropped: {', '.join(f'`{c}`' for c in g['dropped_columns'])}")
    for column, reason in g["acknowledged_findings"].items():
        lines.append(f"- Leakage finding on `{column}` acknowledged: {reason}")
    findings = g["leakage_findings_at_fit"] or []
    if findings:
        listed = ", ".join(f"{f['code']} on `{f['column']}` ({f['severity']})" for f in findings)
        lines.append(f"- Leakage checks at fit time: {listed}")
    else:
        lines.append("- Leakage checks at fit time: no findings")
    h = g["holdout"]
    if overlap := g.get("entity_overlap"):
        lines.append(
            f"- Entity overlap (`{g['entity_column']}`): {overlap['overlapping_entities']} of "
            f"{overlap['holdout_entities']} holdout entities ({overlap['share']:.1%}) also appear "
            f"in development; entity-disjoint required: {'yes' if g['entity_disjoint'] else 'no'}"
        )
    if h is None:
        lines.append("- Out-of-time holdout: none declared")
    else:
        w = h["window"]
        span = f"{w['start']} to {w['end']}" if w.get("end") else f"from {w['start']}"
        lines.append(f"- Out-of-time holdout: `{w['time_column']}` {span}, {h['rows']} rows")
        if h["state"] == "sealed":
            lines.append("- Holdout state: sealed; no out-of-time metric has been computed")
        else:
            lines.append(
                f"- Holdout unsealed once, for `{h['unsealed_for']}`. Reason: {h['unseal_reason']}"
            )
            metrics = h.get("metrics") or {}
            shown = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
            if shown:
                lines += ["", "| OOT metric | Value |", "| --- | --- |"]
                lines += [f"| {k} | {_number(v)} |" for k, v in shown.items()]
                lines.append("")
    for note in g["notes"]:
        lines.append(f"- Note: {note}")
    if h and (group_report := (h["metrics"] or {}).get("group_report")):
        lines += ["", "## Bias Analysis", "", "Out-of-time holdout only.", "", group_report]
    return "\n".join(lines)

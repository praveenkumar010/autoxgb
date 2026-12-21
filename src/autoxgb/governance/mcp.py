"""A governed MCP server: experiments, counted fits, leakage checks and a sealed holdout.

Run over stdio::

    python -m autoxgb.governance.mcp
    python -m autoxgb.governance.mcp --home /path/to/workspace

It shares the workspace (``AUTOXGB_HOME``) with ``autoxgb mcp``, so models fitted
here are visible to ``list_models``, ``explain_model`` and ``predict`` there.

Refusals come back as ordinary results with ``ok: false`` and an ``error`` object
(``code``, ``message``, ``details``, ``next_actions``), so an agent can branch on the
code. ``fit`` runs synchronously; keep ``n_trials`` small or use the main server's
job queue for long searches.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from functools import wraps
from typing import Any, Literal

from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field, StrictInt

from autoxgb import __version__
from autoxgb.governance.errors import GovernanceError
from autoxgb.governance.experiment import GovernedExperiment, list_experiments
from autoxgb.workspace import Workspace, WorkspaceError

try:  # mcp >= 2.0 renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as _ServerClass

    MCP_V2 = True
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _ServerClass

    MCP_V2 = False

INSTRUCTIONS = """\
Governed model building with AutoXGBoost. Every fit and hyperparameter trial is counted
in an experiment ledger, and the out-of-time holdout stays sealed until you unseal it once.
Flow: start_experiment (declare target, time_column and holdout_start) -> check_leakage ->
fit (repeat; compare on development metrics only) -> unseal_holdout once for the final
candidate -> model_card. When a result has ok=false, read error.code and
error.next_actions: LEAKAGE_DETECTED explains how to address findings; HOLDOUT_SEALED means compare on
development metrics; HOLDOUT_ALREADY_UNSEALED means the one clean test is spent. Report the
fit and trial counts with any metric. Outputs are estimates; do not present them as credit
decisions or advice.
"""

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
WRITES = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)


class _ExperimentSummary(BaseModel, extra="allow"):
    """Keep all declaration fields alongside the current ledger status."""

    experiment_id: str
    holdout_state: Literal["sealed", "unsealed"] | None
    fits: int
    fit_attempts: int


class _ExperimentList(BaseModel, extra="allow"):
    ok: bool
    experiments: list[_ExperimentSummary] = Field(default_factory=list)


def _structured[T](func: Callable[..., T]) -> Callable[..., T | dict[str, Any]]:
    """Return refusals as ``{"ok": false, "error": {...}}`` instead of tool errors."""

    @wraps(func)
    def wrapped(*args: Any, **kwargs: Any) -> T | dict[str, Any]:
        try:
            return func(*args, **kwargs)
        except GovernanceError as exc:
            return exc.to_dict()
        except WorkspaceError as exc:
            return GovernanceError(str(exc), code="WORKSPACE_ERROR").to_dict()

    return wrapped


def create_governed_server(workspace: Workspace | None = None) -> Any:
    """Build the governed MCP server; separate from ``main`` so tests can drive it in memory."""
    ws = workspace or Workspace()
    if MCP_V2:
        mcp = _ServerClass("autoxgb-governed", instructions=INSTRUCTIONS, version=__version__)
    else:
        mcp = _ServerClass("autoxgb-governed", instructions=INSTRUCTIONS)

    def experiment(experiment_id: str) -> GovernedExperiment:
        return GovernedExperiment(experiment_id, ws)

    @mcp.tool(annotations=WRITES)
    @_structured
    def start_experiment(
        path: str,
        target: str,
        time_column: str | None = None,
        holdout_start: str | None = None,
        holdout_end: str | None = None,
        id_columns: list[str] | None = None,
        name: str | None = None,
        entity_column: str | None = None,
        entity_disjoint: bool = False,
    ) -> dict[str, Any]:
        """Declare an experiment on a CSV/Parquet file. With time_column, holdout_start (ISO
        date) is required: rows on or after it are sealed out-of-time rows that no fit or
        metric can touch until unseal_holdout. id_columns are excluded from every fit.
        entity_column declares IDs for the overlap check (not model features); setting
        entity_disjoint=true blocks fitting if any holdout IDs appear in development."""
        exp = GovernedExperiment.start(
            path,
            target,
            time_column=time_column,
            holdout_start=holdout_start,
            holdout_end=holdout_end,
            id_columns=id_columns,
            name=name,
            workspace=ws,
            entity_column=entity_column,
            entity_disjoint=entity_disjoint,
        )
        return {"ok": True, **exp.spec}

    @mcp.tool(annotations=READ_ONLY)
    @_structured
    def list_governed_experiments() -> _ExperimentList:
        """List experiments newest first with completed fits, attempts and holdout state
        (sealed, unsealed or null if no out-of-time window was declared)."""
        return _ExperimentList(ok=True, experiments=list_experiments(ws, include_status=True))

    @mcp.tool(annotations=WRITES)
    @_structured
    def check_leakage(
        experiment_id: str,
        drop_columns: list[str] | None = None,
        evaluation_only_columns: list[str] | None = None,
    ) -> dict[str, Any]:
        """Check the development rows for target leakage, post-dated columns, identifiers and
        row counters. Errors block fit; each finding has a code, column and suggested_action.
        Findings on evaluation_only_columns are warnings. Pass the same columns to fit.
        Declared entity overlap is a warning or, if entity_disjoint is set, a blocking error."""
        return (
            experiment(experiment_id).check_leakage(drop_columns, evaluation_only_columns).to_dict()
        )

    @mcp.tool(annotations=WRITES)
    @_structured
    def fit(
        experiment_id: str,
        n_trials: int = 5,
        drop_columns: list[str] | None = None,
        acknowledged: dict[str, str] | None = None,
        n_splits: int = 5,
        gap: int = 0,
        metric: str | None = None,
        template: str | None = None,
        calibration: str | None = None,
        monotone_constraints: dict[str, int] | None = None,
        evaluation_only_columns: list[str] | None = None,
        min_group_size: StrictInt = 30,
    ) -> dict[str, Any]:
        """Fit a model on development rows only (never the sealed holdout). Runs the leakage
        check first; blocking findings return error LEAKAGE_DETECTED unless the column is in
        drop_columns, or in acknowledged as {column: reason} after you have checked it. Every
        fit and trial is recorded. Returns development metrics and ledger counts, or
        FIT_FAILED with the reason and fit number if training fails. For binary classification,
        evaluation_only_columns stay out of training. The selected model's card shows metrics
        for groups with at least min_group_size rows only after the out-of-time unseal."""
        kwargs: dict[str, Any] = {"n_splits": n_splits, "gap": gap}
        for key, value in {
            "metric": metric,
            "template": template,
            "calibration": calibration,
            "monotone_constraints": monotone_constraints,
        }.items():
            if value is not None:
                kwargs[key] = value
        return experiment(experiment_id).fit(
            n_trials=n_trials,
            drop_columns=drop_columns,
            acknowledged=acknowledged,
            evaluation_only_columns=evaluation_only_columns,
            min_group_size=min_group_size,
            _structured_failures=True,
            **kwargs,
        )

    @mcp.tool(annotations=READ_ONLY)
    @_structured
    def experiment_report(experiment_id: str) -> dict[str, Any]:
        """Counts of fits, attempts, trials and leakage checks; each fit's features and
        development metrics and finite completed objective score summaries (loss
        objectives are negated); holdout state and, once unsealed, the OOT metrics."""
        return experiment(experiment_id).report()

    @mcp.tool(annotations=WRITES)
    @_structured
    def unseal_holdout(experiment_id: str, model_id: str, reason: str) -> dict[str, Any]:
        """Unseal the out-of-time holdout ONCE for the chosen model and return its OOT
        metrics. Irreversible: a second call returns HOLDOUT_ALREADY_UNSEALED. Choose the
        model on development metrics first and give the reason for choosing it."""
        return experiment(experiment_id).unseal(model_id, reason)

    @mcp.tool(annotations=WRITES)
    @_structured
    def model_card(
        experiment_id: str,
        model_id: str,
        intended_use: list[str] | None = None,
        limitations: list[str] | None = None,
    ) -> dict[str, Any]:
        """Write a Markdown model card and a model inventory record for a model in this
        experiment, each with a governance section: fit and trial counts, leakage findings,
        dropped and acknowledged columns, holdout state and OOT metrics."""
        return experiment(experiment_id).model_card(model_id, intended_use, limitations)

    return mcp


def main(argv: list[str] | None = None) -> None:
    from autoxgb.mcp_server import _run_stdio

    parser = argparse.ArgumentParser(
        prog="python -m autoxgb.governance.mcp", description="Governed AutoXGBoost MCP server"
    )
    parser.add_argument("--home", default=None, help="Workspace (default $AUTOXGB_HOME)")
    args = parser.parse_args(argv)
    os.environ.setdefault("AUTOXGB_PROGRESS_BAR", "0")
    _run_stdio(create_governed_server(Workspace(args.home) if args.home else Workspace()))


if __name__ == "__main__":
    main()

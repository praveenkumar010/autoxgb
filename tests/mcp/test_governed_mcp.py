"""In-memory tests for the governed MCP server (autoxgb.governance.mcp)."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import pytest

pytest.importorskip("mcp")

from autoxgb.governance import GovernedExperiment  # noqa: E402
from autoxgb.governance.mcp import MCP_V2, create_governed_server  # noqa: E402
from autoxgb.workspace import Workspace  # noqa: E402
from tests.unit.test_governance import LEAKS, credit_frame  # noqa: E402

TOOLS = {
    "start_experiment",
    "list_governed_experiments",
    "check_leakage",
    "fit",
    "experiment_report",
    "unseal_holdout",
    "model_card",
}


@asynccontextmanager
async def client_for(server):
    if MCP_V2:
        from mcp.client.client import Client

        async with Client(server) as client:
            yield client
    else:
        from mcp.shared.memory import create_connected_server_and_client_session

        async with create_connected_server_and_client_session(server._mcp_server) as session:
            yield session


def _payload(result) -> dict:
    assert not (getattr(result, "is_error", None) or getattr(result, "isError", None))
    sc = getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)
    if sc:
        return sc.get("result", sc) if set(sc) == {"result"} else sc
    return json.loads(result.content[0].text)


def test_governed_tools_end_to_end(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AUTOXGB_PROGRESS_BAR", "0")
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    server = create_governed_server(Workspace(tmp_path / "ws"))

    async def run() -> None:
        async with client_for(server) as client:
            tools = await client.list_tools()
            assert TOOLS <= {t.name for t in tools.tools}
            listing = next(t for t in tools.tools if t.name == "list_governed_experiments")
            schema = getattr(listing, "output_schema", None) or listing.outputSchema
            item = schema["properties"]["experiments"]["items"]
            if "$ref" in item:
                item = schema["$defs"][item["$ref"].split("/")[-1]]
            assert {"holdout_state", "fits", "fit_attempts"} <= item["properties"].keys()

            async def call(name: str, **args) -> dict:
                return _payload(await client.call_tool(name, args))

            refused = await call(
                "start_experiment", path=str(data), target="default", time_column="application_date"
            )
            assert refused["ok"] is False
            assert refused["error"]["code"] == "HOLDOUT_REQUIRED"
            assert refused["error"]["next_actions"]

            exp = await call(
                "start_experiment",
                path=str(data),
                target="default",
                time_column="application_date",
                holdout_start="2019-12-01",
            )
            eid = exp["experiment_id"]

            leaks = await call("check_leakage", experiment_id=eid)
            assert leaks["columns_to_drop"] == LEAKS

            blocked = await call("fit", experiment_id=eid, n_trials=1)
            assert blocked["error"]["code"] == "LEAKAGE_DETECTED"
            drop = blocked["error"]["details"]["columns_to_drop"]

            fit = await call("fit", experiment_id=eid, n_trials=1, n_splits=2, drop_columns=drop)
            assert fit["ok"] and fit["ledger"]["fit_attempts"] == 2

            (sealed,) = (await call("list_governed_experiments"))["experiments"]
            assert sealed["holdout"] == exp["holdout"]
            assert sealed["holdout_state"] == "sealed"
            assert sealed["fits"] == 1 and sealed["fit_attempts"] == 2

            card_before = await call("model_card", experiment_id=eid, model_id=fit["model_id"])
            assert "Holdout state: sealed" in card_before["markdown"]

            oot = await call(
                "unseal_holdout", experiment_id=eid, model_id=fit["model_id"], reason="only fit"
            )
            assert oot["metrics"]["rows"] == 66
            again = await call(
                "unseal_holdout", experiment_id=eid, model_id=fit["model_id"], reason="again"
            )
            assert again["error"]["code"] == "HOLDOUT_ALREADY_UNSEALED"

            report = await call("experiment_report", experiment_id=eid)
            assert report["counts"]["fits"] == 1 and report["holdout"]["state"] == "unsealed"

            listed = await call("list_governed_experiments")
            assert [e["experiment_id"] for e in listed["experiments"]] == [eid]
            assert listed["experiments"][0] == {**sealed, "holdout_state": "unsealed"}

            plain = await call("start_experiment", path=str(data), target="default")
            rows = (await call("list_governed_experiments"))["experiments"]
            assert len(rows) == 2
            entries = {e["experiment_id"]: e for e in rows}
            assert entries[eid] == listed["experiments"][0]
            other = entries[plain["experiment_id"]]
            assert other["holdout_state"] is None
            assert other["fits"] == other["fit_attempts"] == 0

            unknown = await call("experiment_report", experiment_id="nope")
            assert unknown["error"]["code"] == "UNKNOWN_EXPERIMENT"

    anyio.run(run)


def test_failed_fit_returns_the_recorded_error(tmp_path: Path):
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(
        str(data),
        "default",
        time_column="application_date",
        holdout_start="2019-12-01",
        workspace=ws,
    )
    params = dict(n_trials=1, n_splits=2, drop_columns=LEAKS, monotone_constraints={"region": 1})

    # Python callers still see the original training exception.
    with pytest.raises(ValueError, match="Constrained feature 'region'") as exc:
        exp.fit(**params)
    assert type(exc.value) is ValueError

    async def run() -> None:
        async with client_for(create_governed_server(ws)) as client:
            args = {"experiment_id": exp.experiment_id}
            # A leakage refusal counts as an attempt but does not take a fit number.
            blocked = _payload(await client.call_tool("fit", args))
            assert blocked["error"]["code"] == "LEAKAGE_DETECTED"

            result = _payload(await client.call_tool("fit", {**args, **params}))
            assert result["ok"] is False
            error = result["error"]
            assert error["code"] == "FIT_FAILED"
            first, second = exp.ledger.entries("fit_failed")
            assert first["fit"] == 1
            assert error["details"]["fit"] == second["fit"] == 2
            assert error["message"] == second["error"] == f"ValueError: {exc.value}"
            assert any("counted" in action for action in error["next_actions"])

            report = _payload(await client.call_tool("experiment_report", args))
            listed = _payload(await client.call_tool("list_governed_experiments", {}))
            (entry,) = listed["experiments"]
            assert entry["fit_attempts"] == report["counts"]["fit_attempts"] == 3
            assert entry["fits"] == report["counts"]["fits"] == 0
            assert report["holdout"]["state"] == "sealed"

    anyio.run(run)


def test_governed_fit_reports_groups_only_after_unseal(tmp_path: Path):
    frame = credit_frame()
    frame.loc[334:, "region"] = ["oot_only"] * 60 + ["small_group"] * 6
    data = tmp_path / "credit.csv"
    frame.to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")

    async def run() -> None:
        async with client_for(create_governed_server(ws)) as client:

            async def call(name: str, **args) -> dict:
                return _payload(await client.call_tool(name, args))

            exp = await call(
                "start_experiment",
                path=str(data),
                target="default",
                time_column="application_date",
                holdout_start="2019-12-01",
            )
            eid = exp["experiment_id"]
            check = await call(
                "check_leakage", experiment_id=eid, evaluation_only_columns=["region"]
            )
            fit = await call(
                "fit",
                experiment_id=eid,
                n_trials=1,
                n_splits=2,
                drop_columns=check["columns_to_drop"],
                evaluation_only_columns=["region"],
                min_group_size=7,
            )
            assert fit["ok"] and "region" not in fit["features"]
            (entry,) = GovernedExperiment(eid, ws).ledger.entries("fit")
            assert entry["params"]["evaluation_only_columns"] == ["region"]
            assert entry["params"]["min_group_size"] == 7
            model = dict(experiment_id=eid, model_id=fit["model_id"])
            before = await call("model_card", **model)
            assert before["inventory"]["governance"]["evaluation_only_columns"] == ["region"]
            assert "oot_only" not in json.dumps(before)
            assert "Holdout group metrics" not in before["markdown"]
            await call("unseal_holdout", **model, reason="Selected on development rows")
            card = await call("model_card", **model)
            assert "| oot_only | 60 |" in card["markdown"]
            assert "small_group" not in json.dumps(card)
            again = await call("unseal_holdout", **model, reason="Again")
            assert again["error"]["code"] == "HOLDOUT_ALREADY_UNSEALED"

    anyio.run(run)


def test_entity_overlap_through_mcp(tmp_path: Path):
    frame = credit_frame().drop(columns=["chargeoff_amount", "closed_date"])
    frame.loc[334, "loan_id"] = frame.loc[0, "loan_id"]
    path = tmp_path / "panel.csv"
    frame.to_csv(path, index=False)
    ws = Workspace(tmp_path / "ws")

    async def run() -> None:
        async with client_for(create_governed_server(ws)) as client:

            async def call(name, **kwargs):
                return _payload(await client.call_tool(name, kwargs))

            started = await call(
                "start_experiment",
                path=str(path),
                target="default",
                time_column="application_date",
                holdout_start="2019-12-01",
                entity_column="loan_id",
                entity_disjoint=True,
            )
            assert started["ok"] and started["entity_disjoint"]
            eid = started["experiment_id"]
            report = await call("check_leakage", experiment_id=eid)
            evidence = report["entity_overlap"]
            assert evidence == {
                "holdout_entities": 66,
                "overlapping_entities": 1,
                "share": 1 / 66,
            }
            blocked = await call("fit", experiment_id=eid, n_trials=1)
            assert blocked["error"]["code"] == "LEAKAGE_DETECTED"
            summary = await call("experiment_report", experiment_id=eid)
            assert summary["holdout"]["state"] == "sealed"
            assert summary["entity_overlap"] == evidence

    anyio.run(run)

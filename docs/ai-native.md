# AI-native modelling

autoxgb should be the safe tool an AI agent reaches for when it is asked to build
a credit or risk model. An agent is fast and tireless, which makes the usual
failure modes worse: it will try a hundred feature sets, peek at the test set
"just to check", and keep the strong column it does not understand. The library
can't make the agent careful. It can make the careless path hard and leave a
record a model reviewer can check.

This page describes the direction, what exists today, and the issues that
remain. It is a plan, not a promise; see also the general [roadmap](roadmap.md).

## The governed loop

```
start_experiment ──> check_leakage ──> fit ──> fit ──> ... ──> unseal_holdout ──> model_card
  declare target,      structured        every fit and          once, for the       card +
  time column and      findings;         trial counted;         chosen model;       inventory
  OOT window; the      errors block      development rows       recorded with a     record with
  window is sealed     the fit           only                   reason              the counts
```

Five properties hold in every governed experiment:

1. **Every fit is counted.** An append-only ledger records each fit attempt
   (completed, failed or blocked) and each hyperparameter trial, with the fit
   parameters, a fingerprint of the exact training rows, the feature list and
   the metrics. A validation score after 300 trials is reported as such.
2. **The out-of-time holdout stays sealed.** The out-of-time (OOT) window is
   declared before the first fit. Its rows never reach training or tuning, and
   no metric is computed on them until the holdout is unsealed, once, for a
   named model, with a reason. Fits and evaluations after the unseal are allowed
   but flagged, because the holdout is no longer a clean test.
3. **Leakage is caught before the fit, as data.** Leakage checks return findings
   with a stable `code`, the `column`, `evidence` and a `suggested_action`.
   Errors block the fit until the column is dropped, or the agent records why
   the finding is a false positive. Either choice is written to the ledger.
4. **Refusals are actionable.** Every refusal is
   `{"ok": false, "error": {"code", "message", "details", "next_actions"}}`, so
   an agent branches on `LEAKAGE_DETECTED`, `HOLDOUT_SEALED` or
   `HOLDOUT_ALREADY_UNSEALED` instead of parsing prose.
5. **Documentation is a by-product.** The model card and the model inventory
   record carry a governance section: how many fits and trials preceded this
   model, what was dropped or acknowledged, the training data hash, the holdout
   window and state, and the OOT metrics once unsealed.

## What exists today

| Piece | Where | Status |
| --- | --- | --- |
| Experiment ledger (JSON lines, hash-chained) | `autoxgb.governance.ExperimentLedger` | Done |
| Sealed OOT holdout | `autoxgb.governance.OutOfTimeWindow`, `SealedHoldout` | Done |
| Leakage checks with structured findings | `autoxgb.governance.check_leakage` | Done (heuristics, see below) |
| Governed experiment (ties the above to the workspace) | `autoxgb.governance.GovernedExperiment` | Done |
| Model card and inventory record with governance section | `GovernedExperiment.model_card`, reusing `Workspace.inventory` from #122 / PR #123 | Done; schema in [#130](https://github.com/esploro-group/autoxgb/issues/130) |
| Governed MCP tools | `python -m autoxgb.governance.mcp` | Done as a separate server; merge into `autoxgb mcp` in [#124](https://github.com/esploro-group/autoxgb/issues/124) |
| JSON output from the CLI | `autoxgb train/validate/forecast --json` | Done; governed CLI in [#125](https://github.com/esploro-group/autoxgb/issues/125) |
| `llms.txt` | [`llms.txt`](../llms.txt) | Done; link check in [#134](https://github.com/esploro-group/autoxgb/issues/134) |
| Claude Code and Codex plugin (both servers, skills) | `.claude-plugin/`, `.mcp.json`, `skills/` | Done; see [coding agents](agent-harnesses.md) |

### Python

```python
from autoxgb.governance import GovernedExperiment, LeakageError, check_leakage

exp = GovernedExperiment.start(
    "loans.csv",
    "default",
    time_column="application_date",
    holdout_start="2024-01-01",      # rows on or after this date are sealed
    id_columns=["loan_id"],          # never used as features
)
report = exp.check_leakage()         # LeakageReport; report.to_dict() is plain JSON
fit = exp.fit(n_trials=10, drop_columns=report.columns_to_drop)
exp.report()["counts"]               # {"fits": 1, "fit_attempts": 1, "trials": 10, ...}
exp.unseal(fit["model_id"], reason="best mean walk-forward AUC of 4 candidates")
exp.model_card(fit["model_id"])      # cards/<model_id>.md and inventory/<model_id>.json
```

`check_leakage(frame, target, time_column=...)` also works on its own, outside
an experiment.

Time-ordered data must declare its OOT window up front: `start` with a
`time_column` and no `holdout_start` is refused with `HOLDOUT_REQUIRED`. Data
without a time column can be governed too. There is then no OOT holdout, and
the report and card say so.

For panel data, declare `entity_column="account_id"` (with a time column and
OOT window) to count distinct holdout entity IDs also present in development.
The count and share of distinct holdout IDs appear in the leakage report,
experiment report and model card, without using holdout labels. Nonzero
overlap is a warning by default. If `entity_disjoint=True` is declared, any
overlap blocks fits and cannot be cleared by dropping or acknowledging the
entity column: start a new experiment with disjoint entities instead.
IDs must be present on development and holdout rows. The entity column is
passed to the trainer for entity-aware validation, not used as a feature.

### MCP

```bash
# from a clone, over stdio
uv run --directory /path/to/autoxgb python -m autoxgb.governance.mcp

claude mcp add autoxgb-governed -e AUTOXGB_HOME="$HOME/.autoxgb" -- \
  uv run --directory /path/to/autoxgb python -m autoxgb.governance.mcp
```

| Tool | What it does |
| --- | --- |
| `start_experiment(path, target, time_column?, holdout_start?, holdout_end?, id_columns?, name?, entity_column?, entity_disjoint?)` | Declare the experiment and seal the OOT window |
| `list_governed_experiments()` | Experiment declarations with `holdout_state` (sealed, unsealed or null for no holdout), `fits` and `fit_attempts` (including blocked and failed fits) |
| `check_leakage(experiment_id, drop_columns?, evaluation_only_columns?)` | Findings on the development rows; recorded |
| `fit(experiment_id, n_trials?, drop_columns?, acknowledged?, n_splits?, gap?, metric?, template?, calibration?, monotone_constraints?, evaluation_only_columns?, min_group_size?)` | Leakage check, then a fit on development rows; recorded. Synchronous for now |
| `experiment_report(experiment_id)` | Counts, each fit's features and development metrics, holdout state |
| `unseal_holdout(experiment_id, model_id, reason)` | The single unseal; returns OOT metrics |
| `model_card(experiment_id, model_id, intended_use?, limitations?)` | Card and inventory record with the governance section |

The governed server shares `AUTOXGB_HOME` with `autoxgb mcp`, so a governed
model can be explained or scored there. The seal goes with the model.

### Scoring a governed model outside its experiment

`Workspace.governed_experiment(model_id)` finds the experiment whose ledger
records the fit of that model, or returns `None`. When a governed model is
scored on a file or on inline records, autoxgb places each row with the
experiment's own `time_column` and out-of-time window, exactly as `start` did:

| Scoring | Rows in the window, holdout sealed | Rows in the window, after the unseal |
| --- | --- | --- |
| With labels: `compare_models` (MCP), `autoxgb compare`, `autoxgb validate` | Refused with `HOLDOUT_SEALED`; nothing is scored or saved | Allowed; a `holdout_evaluated` entry is written |
| Without labels: `predict`, `check_stability`, `explain_model` (MCP), `autoxgb monitor`, `autoxgb explain` | Allowed; a `holdout_scored` entry is written | Allowed; a `holdout_scored` entry is written |

Rows outside the window are scored as before, with no ledger entry. Each entry
names the model, the tool (`source`), the number of rows in the window, the total
rows scored and the SHA-256 of the rows in the window. `holdout_scored` also
says whether the holdout was still sealed and whether the file held the target
column. For labelled scoring, a missing or unparseable time column is refused
with `COLUMN_NOT_FOUND` or `UNPARSEABLE_TIME`, so a row cannot hide its date.
`experiment_report` counts these entries in `holdout_evaluations` and
`holdout.unlabelled_scorings`.

The CLI loads models by file. It applies the seal when the file is
`$AUTOXGB_HOME/models/<model_id>/model.pkl`. A copy of the file elsewhere is
not recognised: as the non-goals below say, these guards make the honest path
easy and are not access control. Models trained outside a governed experiment
behave exactly as before.

### Group metrics on the out-of-time holdout

For binary classification with a sealed window, pass the same `evaluation_only_columns`
to `check_leakage` and `fit`. For example, use `["region"]` to compare regions without
training on that column. Findings on these columns are warnings. Errors on training
features still block the fit. Keep the group columns in the source data and out of
`drop_columns`.

The fit records the column names and `min_group_size` in the ledger. The card and
inventory identify the reserved columns while the holdout is sealed. No group metrics
are computed on the development split. Once you unseal the holdout, call `model_card`
for the selected model to see selection rates, true positive rates and false positive
rates on those out-of-time rows. The table excludes missing labels and groups below
`min_group_size` (default 30, minimum 2). Regenerating the card reuses the recorded
aggregates. A missing table is no evidence of fairness.

### Error codes

| Code | Meaning | Typical next action |
| --- | --- | --- |
| `LEAKAGE_DETECTED` | A fit was blocked; `details.findings` lists the errors | Refit with `drop_columns=details.columns_to_drop`, or `acknowledged={column: reason}` |
| `FIT_FAILED` | Training failed on fit `details.fit`. `error.message` gives the exception type and reason. | The attempt was counted. Check `experiment_report` and correct the cause before retrying. |
| `HOLDOUT_REQUIRED` | Time-ordered data without an OOT window | Pass `holdout_start` |
| `HOLDOUT_SEALED` | Evaluation on the holdout before the unseal, inside the experiment or by scoring a governed model on labelled rows from its window | Compare on development metrics; score rows outside the window; unseal once |
| `HOLDOUT_ALREADY_UNSEALED` | Second unseal | Use the recorded result; start a new experiment with a later window for a fresh test |
| `DATA_CHANGED` | The data file's fingerprint changed since `start` | Start a new experiment |
| `UNKNOWN_MODEL`, `UNKNOWN_EXPERIMENT`, `COLUMN_NOT_FOUND`, `INVALID_DROP`, `INVALID_HOLDOUT_WINDOW`, `NO_HOLDOUT`, `REASON_REQUIRED` | Bad input | Read `message` and `details` |

### On disk

```
$AUTOXGB_HOME/experiments/<experiment_id>/
  experiment.json        declaration, data fingerprint, OOT window, row counts
  ledger.jsonl           experiment_started, leakage_check, fit, fit_blocked, fit_failed,
                         trial, holdout_unsealed, holdout_evaluated, holdout_scored,
                         model_card
  data/<sha256>.csv      the development rows each distinct fit trained on
  cards/<model_id>.md
  inventory/<model_id>.json
```

Models themselves are stored in the ordinary workspace (`models/<model_id>/`).
Each ledger line holds the SHA-256 of the previous line. `experiment_report`
shows whether the chain is intact, which makes a casual edit visible. The chain
is not a signature: anyone who can write the file can rebuild it. A
tamper-evident audit log for Studio and MCP actions is tracked in
[#77](https://github.com/esploro-group/autoxgb/issues/77).

## What the leakage checks do and do not catch

| Code | Severity | Fires when |
| --- | --- | --- |
| `target_copy` | error | A column equals the label, or each of its values maps to one label value |
| `target_proxy` | error at 0.98, warning at 0.90 | One column alone separates the label (AUC for a binary label, absolute Spearman correlation for a continuous one) |
| `future_dated_column` | error | A date column is later than the row's `time_column` on at least 1% of rows |
| `time_proxy` | warning | A numeric column moves with time (absolute Spearman correlation of at least 0.99): a row counter or a running total |
| `missing_time_column` | warning | No `time_column` was given but a column looks like a date |
| `id_column` | error, or warning for an increasing integer | An identifier by name or by near-unique text values |
| `outcome_name` | warning | The name suggests a post-outcome field (`chargeoff`, `recovery`, `collection`, the target's own name, ...) |

These are heuristics on the data alone. They catch the blunt cases. They can't
detect a feature that was computed with future information before it reached
autoxgb, such as a bureau attribute refreshed after the application date.
Whether that can be detected from data at all is the research question in
[#21](https://github.com/esploro-group/autoxgb/issues/21). The practical answer
is probably to declare when each column becomes available
([#126](https://github.com/esploro-group/autoxgb/issues/126)).

## Roadmap

New issues, all on the [project board](https://github.com/orgs/esploro-group/projects/1)
under the `ai-native` label:

- [#124](https://github.com/esploro-group/autoxgb/issues/124) Serve the governed tools from `autoxgb mcp` and run governed fits as jobs (after #38)
- [#125](https://github.com/esploro-group/autoxgb/issues/125) `autoxgb experiment` CLI with `--json`
- [#126](https://github.com/esploro-group/autoxgb/issues/126) Declare when each column becomes available, and block fits that use it too early
- [#127](https://github.com/esploro-group/autoxgb/issues/127) Report entity overlap between development rows and the OOT holdout
- [#128](https://github.com/esploro-group/autoxgb/issues/128) Record each trial's hyperparameters and score in the ledger
- [#129](https://github.com/esploro-group/autoxgb/issues/129) Enforce the seal when governed models are scored outside their experiment (done)
- [#130](https://github.com/esploro-group/autoxgb/issues/130) JSON schemas for ledger entries and the inventory governance block
- [#131](https://github.com/esploro-group/autoxgb/issues/131) Agent evaluation harness for the governed MCP tools

Good first issues:

- [#132](https://github.com/esploro-group/autoxgb/issues/132) Leakage check: missingness that tracks the label
- [#133](https://github.com/esploro-group/autoxgb/issues/133) Example script for a governed credit-scoring experiment
- [#134](https://github.com/esploro-group/autoxgb/issues/134) Check `llms.txt` links in a unit test

Related issues already open:

- [#21](https://github.com/esploro-group/autoxgb/issues/21) Research: automatic detection of look-ahead leakage
- [#38](https://github.com/esploro-group/autoxgb/issues/38) Training jobs that survive restarts and can be cancelled (needed for async governed fits)
- [#77](https://github.com/esploro-group/autoxgb/issues/77) Tamper-evident audit log for Studio and MCP actions
- [#76](https://github.com/esploro-group/autoxgb/issues/76) Token authentication for the MCP HTTP transport
- [#83](https://github.com/esploro-group/autoxgb/issues/83) Threat model for the Studio API and the MCP server
- [#86](https://github.com/esploro-group/autoxgb/issues/86) Map autoxgb to SR 11-7, EU AI Act and other controls
- [#19](https://github.com/esploro-group/autoxgb/issues/19) Domain review of the credit-scoring template and model card

## Non-goals

- autoxgb does not decide whether a model is fit for use. It records what was
  done, so a person can decide.
- The ledger is evidence for a reviewer, not access control. An agent with
  shell access can bypass any Python-level guard. The aim is that the honest
  path is the easy one, and that bypassing it leaves traces.
- No advice framing: outputs are estimates, not credit decisions.

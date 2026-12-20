# Changelog

All notable changes to AutoXGBoost will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

First public release. The PyPI distribution is `autoxgboost`; the import
package and the command stay `autoxgb`.

### Migrations
<!-- For each schema change list the version transition, affected data and upgrade notes. -->
- Studio schema 0 → 1 converts managed dataset and model paths to paths relative
  to the data directory on start-up. [Back up before upgrading](docs/upgrading.md).

- Studio schema 1 → 2 adds persistent training jobs and marks legacy running
  experiments as interrupted. Stop the old server before upgrading.

### Added
- A Lean model checks the arithmetic of row-based time-series splits; CI compares
  its folds against the Python splitter (#158).
- Governed experiment ledgers record each Optuna trial's sampled parameters, objective
  value and state; experiment reports include finite completed trial score summaries (#128).
- `profile_dataset` reports date ranges, unparseable counts and 75th/80th percentile
  timestamps for likely time columns (#144).
- The governed MCP tool `list_governed_experiments` now shows each experiment's
  holdout state, completed fits and fit attempts in its results and output schema.

- Governed binary fits can reserve columns for group metrics. The selected model's
  card reports them only after the out-of-time holdout is unsealed (#146).
- Claude Code and Codex plugin: `.claude-plugin/` manifests, `.mcp.json` that starts both
  MCP servers, skills for governed training, model review and model cards, the
  `/autoxgb:train` and `/autoxgb:doctor` commands, and a setup guide in
  [docs/agent-harnesses.md](docs/agent-harnesses.md).
- Pre-fit `missingness_proxy` leakage check in `autoxgb.governance.check_leakage`
  to flag columns whose missingness indicator separates a binary target above
  `proxy_warning` / `proxy_error` (#132).
- Governed experiments for agent-driven modelling (`autoxgb.governance`): an
  append-only JSON-lines ledger that counts every fit, trial and leakage check
  with a data fingerprint, feature list and metrics; a sealed out-of-time holdout
  that refuses evaluation until a single recorded unseal; pre-fit leakage checks
  (label copies and proxies, post-dated columns, identifiers, row counters)
  returned as structured findings; and model cards and inventory records with a
  governance section. A separate MCP server, `python -m autoxgb.governance.mcp`,
  exposes them as tools. See `docs/ai-native.md`.
- Export a workspace model inventory with `autoxgb inventory MODEL_ID --json`,
  `Workspace.inventory` or the `inventory` MCP tool. Workspace monitoring and
  comparisons now save aggregate evidence for the inventory (#122). The export
  filters credential-like names and non-numeric metrics, and uses null for
  invalid metadata, time windows, calibration values, monitoring reports and
  comparison fields. It also filters camelCase credential names and provider
  keys, checks calibration ranges and interval ordering, and omits monitoring
  evidence with more than 100 score PSI values.
- Studio and MCP training jobs run in local subprocesses. Check earlier results
  after a restart, cancel a job between trials and identify interrupted runs.
  See the [Studio guide](docs/studio-guide.md) and [MCP tools](docs/mcp.md).
- Compare two binary classifiers on one holdout with paired intervals, realised alert budgets and an optional logistic benchmark in the CLI, workspace and MCP.

- Show reproducible 90% percentile bootstrap intervals for binary holdout
  metrics on workspace model cards. Time-based holdouts resample whole periods;
  alert cutoffs are recomputed per resample and sparse holdouts explain omissions.

- Report binary holdout metrics by group on model cards and in the training
  report. Evaluation-only columns stay out of the features, and small groups
  are excluded from both the tables and comparisons.
- Compare scores and numeric inputs with the development sample using
  `autoxgb monitor`, `Workspace.monitor` or the `check_stability` MCP tool (#36).
- Set monotone constraints by numeric feature name in the trainer, sklearn
  estimators, CLI, workspace and MCP. Model cards show the directions (#34).
- Binary holdout Brier scores and reliability tables. Optional sigmoid or
  isotonic calibration uses walk-forward predictions and survives save/load
  and MLflow export. ONNX rejects calibrated models (#33).
- Report precision and recall at alert budgets for binary models. The fraud
  template selects a prediction cutoff from training folds and records the
  resulting alert rate on the holdout.
- Show holdout score bands for binary classifiers on workspace model cards,
  with cumulative class shares and KS at each band boundary.
- Add opt-in JSON results for the train, validate and forecast CLI commands.
- Document the supported versions, public interfaces and deprecation policy.
- Check that source changes have an Unreleased entry unless labelled `skip-changelog`.
- Include limitations on standalone model cards, flag reused tuning data and link
  [model review and reproducibility](docs/model-risk.md) from generated cards.
- Add an offline scikit-learn Pipeline example with chronological validation
  and class probabilities for later rows.
- Keep [walk-forward scores for every trial](docs/time-series-validation.md#backtest-overfitting)
  and report the probability of backtest overfitting when the search is large enough.
- Choose the tree count inside each walk-forward training window with optional
  [early stopping](docs/time-series-validation.md#early-stopping-within-folds).
  The model card records the final count and any skipped inner splits.
- Opt in to pruning weak trials across tuning folds. Set XGBoost threads and
  device independently of Optuna trial concurrency in Python, the CLI, the
  scikit-learn estimators and MCP. See [tuning controls](docs/time-series-validation.md#tuning-controls).
- Studio adds a storage readiness check, request IDs and opt-in Prometheus
  metrics. Studio and MCP can emit structured JSON logs for requests and
  training jobs. See [observability](docs/observability.md).
- `ConversationalAssistant` can call OpenAI-compatible servers, Azure OpenAI
  and Amazon Bedrock. The `gpt4` and `claude` options now call the selected
  model too. [Choose a model explicitly](docs/integrations.md#conversational-assistant)
  to send the current message. Studio and the default Python assistant stay local.
- `autoxgb backup` and `autoxgb restore` move Studio data between directories.
- Check saved model bytes before loading. Training writes a SHA-256 digest and,
  with `AUTOXGB_MODEL_SIGNING_KEY`, an HMAC signature. Storage backends and
  MLflow keep the companion files alongside the model.
- Record training versions, seed, Git revision and data fingerprint in saved
  models, model cards and workspace metadata. Loading a model warns if the
  AutoXGBoost or XGBoost major or minor version has changed.
- Opt into `cv="purged_kfold"` for overlapping labels. The model card reports
  purged and embargoed rows per fold and flags training on later observations.
- Use an elapsed gap such as `gap="1D"` before each walk-forward test window
  and the holdout, even when dates are missing. Integer gaps keep their units.
- Set `entity_column` for walk-forward validation to exclude IDs seen in each
  test window from its training data. Model cards show the exclusions.
- Opt into `split_by="period"` to keep each timestamp together in walk-forward
  folds and the final holdout. The gap then counts observed timestamps.
- Regression tests for CLI version output, training input errors, and one-trial training.
- **Walk-forward validation in `AutoXGBTrainer`.** `time_column`, `n_splits` and `gap`
  give expanding-window folds with per-fold preprocessing and an out-of-time holdout.
  Results are in `walk_forward_results` and `validation_info`. Also new:
  `metric=` selects the optimisation target, and `log_loss` is reported.
- CLI `train` options `--time-column`, `--n-splits`, `--gap` and `--metric`, plus a fold table.
- **MCP server** (`autoxgb mcp`, `autoxgb-mcp`) on the official MCP Python SDK, with
  stdio and streamable-HTTP transports. It has 10 tools, job-based training with progress,
  resources, a prompt, a workspace directory and an optional data-directory allowlist.
  `mcp/server.json` is included for the MCP registry.
- `autoxgb.sklearn.AutoXGBClassifier` / `AutoXGBRegressor`.
- `autoxgb.integrations.mlflow.log_to_mlflow` (a pyfunc that takes raw frames, per-fold
  metrics and the model card) and `autoxgb.integrations.onnx.export_onnx`.
- `autoxgb.datasets`: runtime downloaders for UCI credit default and FRED Treasury yields.
- Compare tuning and later scores in a [walk-forward study](research/selection-bias/README.md)
  using weekly Treasury yields and synthetic credit applications.
- Examples: a walk-forward rates study, a credit-default notebook, and OpenAI Agents SDK and
  LangChain MCP clients.
- Studio: a time-column field, live Optuna progress, a walk-forward fold table, SHAP on
  held-out rows, and model-card generation and download (`GET /api/experiments/{id}/model-card`).
- Examples `credit_scoring.py` and `fraud_detection.py` run the finance templates end to
  end (walk-forward on a time column, out-of-time holdout, SHAP reason codes, alert-budget
  precision/recall, model card). Both are smoke-tested in CI.
- Studio Models view: activate, download the `.pkl` (`GET /api/models/{id}/download`) and
  test-score JSON rows; `POST /api/models/{id}/predict` returns class probabilities.
- CI workflow (tests, lint, mypy, package build with `twine check`, Studio type-check and
  build) and a release workflow that publishes to PyPI by trusted publishing on `v*` tags.
- `SECURITY.md`, `CODE_OF_CONDUCT.md`, issue and pull request templates, Dependabot for
  Actions and npm, and screenshots.

### Security
- **The Studio API accepted cross-site requests from any web page** (#11). It sent
  `Access-Control-Allow-Origin: *` with credentials allowed, so any site open in the
  user's browser could list, download, upload and delete Studio data while `autoxgb serve`
  was running. The API now refuses (403) browser requests whose `Origin` is not the
  Studio's (`http://localhost:3000`, `http://127.0.0.1:3000`) or the API's own, including
  form posts and WebSocket handshakes that CORS alone does not stop, and no longer allows
  credentials. When bound to loopback (the default) it also rejects `Host` headers other
  than `localhost`, `127.0.0.1` and `::1`, which blocks DNS rebinding. Use
  `autoxgb serve --cors-origin URL` (repeatable) or `AUTOXGB_CORS_ORIGINS` to allow another
  origin, and `AUTOXGB_ALLOWED_HOSTS` to change the Host check. A wildcard origin is refused.

### Fixed
- `HolidayCalendar.is_holiday` now checks holidays outside the calendar's
  initial year range (#213).
- `WalkForwardValidator.validate` and `cross_val_score` now raise a `ValueError`
  naming the required and actual row counts when the data is too short for one
  fold, instead of an sklearn error about empty arrays (#219).
- `SeasonalityDetector` now recognises multiplicative seasonality when the spread
  grows with the cycle mean and avoids undefined correlations for constant inputs (#223).
- `TemporalMetrics.prediction_interval_coverage` now rejects empty inputs and
  crossed intervals where `lower_bound > upper_bound`, naming the first offending
  index (#217).
- `SeasonalityDetector.detect` now interpolates interior gaps and trims missing
  values at the edges so missing observations no longer compress the time axis (#215).
- `ModelRegistry` now preserves the next version number across deletions and
  reloads so registering a model cannot overwrite a surviving version (#197).
- `PerformanceMonitor.calculate_trend` now reports rising MAE, MSE, RMSE and
  MAPE as negative trends. It rejects windows shorter than two periods and
  returns `None` for missing, non-numeric or non-finite values (#205).
- `HolidayCalendar` now counts days to and from holidays across the first and
  last calendar years of a dataset, including New Year's Day after a December
  training window (#214).
- `DriftDetector` flags a feature whose values all become missing, lists it under
  `empty_features`, and reports baseline and current missing-value rates for
  compared features (#208).
- `DriftDetector` now reports the configured categorical or numerical method
  for prediction drift, rather than always naming chi-square or KS (#207).
- `PerformanceMonitor._check_degradation` scales the change by `abs(baseline)`, so a
  negative `r2` baseline no longer flips the verdict and a zero baseline no longer raises
  `ZeroDivisionError`; non-numeric metric entries are skipped (#204).
- `RetrainingWorkflow` averages only the numeric `change_pct` values and reports a
  zero-baseline alert when none are left, instead of raising on the all-`None` column (#204).
- `RetrainingWorkflow` now rejects unknown strategies, negative or non-finite
  thresholds and invalid intervals at construction. A misspelt strategy no
  longer silently disables retraining (#200).
- `AutoEncoder` applies its low-cardinality categorical rule to every numeric dtype
  (all integer and float widths, including nullable `Int*`/`Float*`), not only
  `int64`, `int32`, `float64` and `float32`, so encoding no longer depends on how a
  column was stored (#192).
- `AutoEncoder.transform`, `predict` and `predict_proba` now list all missing input
  columns before scoring, matching `monitor`. Extra columns are still ignored (#190).
- `AutoXGBTrainer` now rejects invalid `task`, `n_trials` and `test_size` values before
  training. A non-positive test fraction no longer creates a one-row or one-period
  holdout on time-ordered data (#188).
- `AutoEncoder` now fills categorical `None` and `NaN` with the training mode before
  fitting and applying encoders, avoiding unused one-hot columns (#186).
- **Domain templates advertised settings that training never used** (#12). Templates no
  longer declare hyperparameters or compliance checks: `scale_pos_weight` and the other
  "recommended" values never reached XGBoost, and most checks reported a pass without
  testing anything. `get_hyperparameters()` and `check_compliance()` now raise
  `NotImplementedError`, and a custom template that sets `recommended_hyperparameters`
  or `compliance_checks` raises `ValueError`. The column-name checks that did read the
  data (protected attributes for credit scoring, direct identifiers for healthcare and
  retail churn) are now `sensitive_columns` warnings in `validate_data`, which training
  records in `template_validation`. `evaluation_metrics` lists only metrics training
  reports (unknown names raise `ValueError`); `Workspace.train` copies them from the
  holdout metrics into `template_metrics` in `meta.json`, and the model card shows them.
  Template descriptions no longer claim regulatory or HIPAA compliance.
- Multiplicative STL decomposition fits on the log scale and returns positive
  seasonal factors instead of additive components; non-positive data is rejected (#176).
- `TemporalMetrics` converts list inputs to arrays like array and Series inputs,
  so `mape` no longer returns a wrong value and the other metrics no longer
  crash on lists; mismatched `y_true`/`y_pred` lengths raise `ValueError` (#178).
- `AutoLagSelector` preserves selected lags when filling `min_lags` and respects `max_lags`
  on short series (#180).
- `HolidayCalendar` raises `ValueError` naming the country for an unsupported country
  code instead of silently using US holidays. Without the `holidays` package only `"US"`
  falls back to the built-in US holidays; other countries raise an error saying to
  install it (#165).
- `SeasonalityDetector` rejects invalid methods even for short or constant series,
  and validates seasonal period bounds at construction (#174).
- Custom holiday events normalise date inputs to calendar days and reject invalid
  dates with an error identifying the event (#172).
- `WalkForwardValidator` rejects invalid numeric fold arguments at construction,
  preventing hangs and empty training or test windows (#170).
- Temporal features recognise pandas intraday frequency aliases `h`, `min` and `s`
  alongside legacy aliases when generating calendar features and selecting default periods (#169).
- `TimeSeriesSplitter` rejects invalid `n_splits` and `test_size` values at
  construction with an error naming the argument (#164).
- Workspace and governed model cards distinguish input columns, the time column
  used for ordering and the number of features after encoding (#147).
- Governed model cards label development validation separately and show the
  experiment's holdout status in Performance Metrics (#145).
- The governed `fit` tool returns `FIT_FAILED` with the training error and fit number
  when a counted attempt fails (#143).
- FastWorker's `train_model_task` uses `horizon` and `frequency` for forecasting
  and rejects these options for other tasks (#24).
- Studio and MCP remove lock files for finished training jobs and clean up
  leftover files on startup without disturbing active jobs (#148).
- `missingness_proxy` and `target_proxy` leakage findings now use
  severity-appropriate wording: warnings say the column "strongly separates
  the target" instead of "separates the target almost perfectly", which is
  kept for errors (#139).
- **`fit_temporal(use_walk_forward=True)` now runs the walk-forward folds** (#50).
  It built a `WalkForwardValidator` and never ran it, so forecasts carried no
  out-of-sample metrics. Each fold now refits a fresh forecaster on past rows
  only and scores its test window; per-fold MAE, RMSE, sMAPE and MASE land in
  `walk_forward_results`, and `autoxgb forecast` prints the fold table.
- A missing time column now raises an error instead of silently switching to
  a shuffled holdout. The CLI lists the available feature columns (#26).
- Studio model cards distinguish categorical and numerical input columns from
  features after encoding. New experiments record the fit duration and store
  completion times in UTC. Older cards omit unmeasured durations (#40).
- **Regression tuning with `metric="r2_score"` scored every trial -inf** (#25).
  `evaluate_regression` returned the key `r2`, so the trainer never found
  `r2_score`. It now returns both names. An unknown metric name also raises
  `ValueError` listing the valid choices, before any training, instead of
  tuning on nothing.
- **Random-holdout mode tuned on the holdout it reported.** Optuna selected
  hyperparameters on the same 20% holdout whose metrics were then shown, which biases them
  upwards. It now tunes on an inner split of the training rows, and the holdout is scored
  once. If there are too few rows to split, the validation description says the metrics
  are optimistic. Walk-forward mode was not affected.
- **Forecasting leaked the target into its own features.** Rolling statistics and EMAs
  on row t included y_t, and the STL trend/seasonal/residual features summed to y_t
  exactly. These features now use values up to t-1 only, and STL components are no longer
  features. `TemporalForecaster.predict` now builds features with the training transform;
  previously a separate code path zeroed 21 of 53 features, and forecasts could fall
  outside their own intervals. Forecast dates follow the data's spacing, and
  `autoxgb forecast` writes them to `forecast.csv`.
- Model cards printed zero confusion-matrix counts as `0.0000`, and the walk-forward
  heading ran into the list above it.
- The fraud template ignored `transaction_time` when it was a string, as it always is when
  read from CSV.
- Studio: the Models view used fields and API calls that did not exist (42 TypeScript
  errors across Models, Chat and Pipelines), the sidebar never highlighted the active
  page, and `PATCH /api/models/{id}/active` ignored the JSON body the UI sent.
- Categorical imputation crashed (`ValueError: 2`). Multiclass targets and non-0/1
  labels (such as -1/+1 or strings) now work.
- `TimeSeriesSplitter` with `gap` produced too few folds.
- Forecasting on short series dropped every feature.
- The Studio UI sent camelCase fields, so the API rejected new experiments (422).
  Experiment detail failed to parse metrics.
- `autoxgb forecast` failed because `pandas` was used before it was imported. `autoxgb worker` imported a module that does not exist (the command was removed).
- Importing `autoxgb.api.server` no longer creates `data/autoxgb.db` as a side effect.
- **Categorical chi-square drift detection missed shifts when sample sizes differed** (#28).
  It now compares unequal sample sizes instead of silently reporting no drift.
- `HolidayCalendar._days_since_last_holiday` now measures from the most recent past holiday instead of the earliest one, so `days_since_last_holiday` is correct for calendars with several holidays (#162).

### Changed
- Categorical PSI in `DriftDetector` documents its 0.10 and 0.25 bands and is
  pinned by a worked-example test (#29).
- Label fold scores used for tuning in model cards, the CLI and Studio, and
  point readers to the out-of-time holdout for evaluation.
- `fit_temporal` now scores the most recent walk-forward folds, so reported
  metrics may change when `n_splits` limits the number of folds (#90).
- The distribution is renamed `autoxgboost` (an `autoxgboost` console script is added).
  The PyPI name `autoxgb` belongs to an unrelated project that also installs a top-level
  `autoxgb` package, so do not install both.
- `npm run build` in the Studio type-checks with `vue-tsc` first.
- `mypy src` is enforced in CI with a realistic configuration.
- `autoxgb serve` binds to `127.0.0.1` by default.
- `pandas<3` is pinned until the preprocessing is verified on pandas 3.
- The ruff configuration now targets py312 and lints `E,F,W,B`. `src` and `tests` pass.

### Removed
- Studio Chat and Pipelines views. Every call they made went to endpoints that were never
  implemented. Use the MCP server for conversational use; the Python `autoxgb.pipelines`
  module and the read-only `/api/pipelines` endpoints remain.
- Committed `node_modules`, runtime `data/` (SQLite database and uploaded CSVs), and
  internal planning documents.

## Pre-release history (0.1.0 to 0.5.0, 2025)

These versions were developed in a private repository. They were not tagged or
published; they are summarised here for context.

- **0.5.0**: temporal toolkit (`AutoLagSelector`, `SeasonalityDetector`,
  `TimeSeriesDecomposer`, `HolidayCalendar`, `AutoTemporalFeatures`,
  `TemporalForecaster` with quantile intervals, `WalkForwardValidator`,
  `TemporalMetrics`) and `autoxgb forecast`.
- **0.4.0**: domain templates (finance, retail, manufacturing, healthcare,
  logistics) with a `TemplateRegistry`, and narrative summaries.
- **0.3.0**: monitoring helpers: drift detection, performance monitoring, a
  retraining workflow, notifications and a simple model registry.
- **0.2.0**: reporting: `ModelCardGenerator`, `DatasetDiagnostics`,
  `BiasAnalyzer`.
- **0.1.0**: core engine: `AutoEncoder` preprocessing, `AutoXGBTrainer` with
  Optuna tuning, `ModelEvaluator`, `TimeSeriesSplitter`, `SHAPAnalyzer`, and the
  `train`, `validate` and `explain` commands.

## Links

- [GitHub Repository](https://github.com/esploro-group/autoxgb)
- [Documentation](https://github.com/esploro-group/autoxgb/tree/main/docs)
- [Issue Tracker](https://github.com/esploro-group/autoxgb/issues)
- [Roadmap](https://github.com/esploro-group/autoxgb/blob/main/docs/roadmap.md)

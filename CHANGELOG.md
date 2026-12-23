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

### Removed
- Unused Studio chat endpoint `/api/chat` and WebSocket endpoint `/ws` (#14).

### Added
- Optional bearer-token authentication with `read`, `train` and `admin` scopes for the
  Studio API and the MCP HTTP transports (`--tokens-file`, `AUTOXGB_API_TOKENS_FILE`,
  `autoxgb hash-token`); off by default. Deleting, activating and downloading models
  need `admin`. Non-loopback binds without tokens log a warning unless
  `--insecure-no-auth` (#76).
- `SeasonalityDetector.get_seasonal_periods("B")` returns business-day periods `[5, 21, 252]` (#393).
- `score_forecasts` and `compare_forecasts` in `autoxgb.validation.forecast_scoring` score externally supplied binary probabilities (Brier with Murphy decomposition, log loss with a documented clipping epsilon and a count of clipped forecasts, Wilson-interval calibration bins, optional groups) and compare two forecasts with paired bootstrap intervals (#380).
- `calibration_report` returns expected and maximum calibration error (`ece`, `mce`), and the model card shows them next to the Brier score (#379).
- Write canonical model artefact manifests and add read-only `autoxgb verify-artefact` (#373).
- Write versioned JSON model cards alongside Markdown reports, including validation evidence and model/data hashes (#374).
- Add `--mlflow-experiment` and `--mlflow-tracking-uri` flags to `autoxgb train` for optional MLflow run tracking (#39).
- Add opt-in native XGBoost save and load with a versioned JSON preprocessing
  specification for uncalibrated tabular models. Model cards can record the save
  format. Pickle remains the default (#375).
- A governed model keeps its out-of-time holdout sealed outside its experiment:
  `compare_models`, `autoxgb compare` and `autoxgb validate` refuse labelled rows from
  the sealed window with `HOLDOUT_SEALED` and record a `holdout_evaluated` ledger entry
  after the unseal; `predict`, `check_stability` and `explain_model` on those rows are
  allowed and recorded as `holdout_scored`. Other models behave as before (#129)
- A Lean model checks the arithmetic of row-based time-series splits; CI compares
  its folds against the Python splitter (#158).
- Governed experiment ledgers record each Optuna trial's sampled parameters, objective
  value and state; experiment reports include finite completed trial score summaries (#128).
- Flag experiments whose ledger hash chain is broken in `list_experiments(include_status=True)` and `list_governed_experiments` (#155).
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
- Upgrade locked Python dependencies and Studio npm dependencies with known advisories
  (Python: anyio, black, fastapi/starlette, filelock, fonttools, mako, pillow, pyarrow,
  pydantic-settings, pygments, pytest, python-dotenv, python-multipart, requests, urllib3,
  virtualenv; Studio: vue, axios, follow-redirects, form-data, nanoid, postcss,
  source-map-js). Code is reformatted for black 26's stable style.

### Fixed
- `PipelineEngine` feature-engineering steps with `scale_features=True` skip scaling when there are no numeric feature columns to scale, instead of raising a scikit-learn error (#524).
- `PipelineEngine` feature-engineering steps build date features from text date columns instead of encoding them as categories first, which made every date 1970-01-01.
- `PipelineEngine` preprocess steps apply `max_missing_ratio` before filling missing values, so columns with too many gaps are dropped instead of always kept.
- `PipelineEngine` preprocess steps fill missing values in `float32`, `int32` and nullable numeric columns with the requested mean, median or zero instead of the mode.
- `PipelineEngine` preprocess steps reject an unknown `missing_strategy` instead of silently leaving numeric gaps unfilled.
- `PipelineEngine` preprocess steps no longer change the DataFrame passed in through `context["data"]`, and no longer rely on chained `fillna(inplace=True)`.
- `PipelineEngine` `load_data` steps match file extensions case-insensitively and accept `.pq` Parquet files (#525).
- `Config` rejects `default_test_size` outside (0, 1) and `default_n_trials` or `early_stopping_rounds` below 1 instead of storing them (#511).
- `autoxgb forecast` accepts `.pq` Parquet files, as `train`, `validate` and `explain` already do (#513).
- `PipelineEngine` checks a pipeline id before reading or writing its file: an id must be one plain name (letters, digits, `.`, `_`, `-`), and `GET /api/pipelines/{pipeline_id}` answers 404 for a malformed id.
- `PipelineEngine` predict steps accept a DataFrame in `config["data"]` or
  `context["predict_data"]` instead of failing with "The truth value of a DataFrame is
  ambiguous" (#510).
- `SHAPAnalyzer.get_feature_importance` averages over all classes of a multiclass model instead of reporting class 1 only (#505).
- `setup_logger` closes the handlers it replaces, so an earlier log file is released when the logger is set up again (#504).
- `WalkForwardValidator.cross_val_score` checks `scoring` before fitting any fold and rejects the bookkeeping columns `fold`, `train_size` and `test_size` (#493).
- PerformanceMonitor regression metrics no longer crash when actual or predicted values arrive as plain Python lists instead of NumPy arrays (#351).
- `TemporalMetrics` raises `ValueError` for missing or infinite values in `y_true`, `y_pred`, `y_train` or interval bounds instead of returning `nan` or counting the row as outside the interval (#487).
- `DomainTemplate.get_template_info` returns copies of the feature, metric and sensitive-column lists, so editing the result no longer changes the template (#494).
- Reject empty or path-like `model_name` values in `ModelRegistry`, so a registry can no longer be written outside `registry_dir` (#473).
- Reject an unknown `status` in `NotificationService.send_retraining_notification` instead of reporting it as a failed retrain (#464).
- check_leakage rejects a single string for id_columns and proxy thresholds outside 0 < proxy_warning <= proxy_error <= 1, instead of flagging the declared ID column or silently skipping proxy checks (#478).
- AutoEncoder rejects a max_categories that is not an integer >= 1 instead of failing during fit or silently target encoding every categorical column.
- Raise a clear `ValueError` naming the position of a missing date in `HolidayCalendar.generate_features`, instead of an unrelated custom-event error or a `TypeError` (#474).
- Reject predictions, labels and sensitive features of different lengths in `BiasAnalyzer` with a clear `ValueError` instead of an unrelated `IndexError` (#472).
- Store feature ranges as Python floats so scaling suggestions for integer columns can be saved as JSON (#471).
- `Pipeline.validate` reports repeated step ids, which made a pipeline run its first step twice and silently skip the other (#495).
- HyperparameterOptimizer rejects an n_trials that is not a positive integer when it is created, matching AutoXGBTrainer, instead of failing after the study with "No trials are completed yet".
- `WalkForwardValidator.validate()` adds cross-fold `_mean` and `_std` to `overall_metrics` for every metric in the fold table, so `rmsse`, `bias` and `r2` are summarised too (#454).
- Return plain Python booleans for per-feature `drift_detected` in `DriftDetector.detect_drift`, so the result can be saved as JSON (#470).
- `TemporalForecaster` rejects `quantiles` that are not two increasing values between 0 and 1 when it is created, instead of failing inside `fit` with an `IndexError` or `XGBoostError` (#488).
- Return a NumPy array from `TimeSeriesDecomposer.get_deseasonalized` for array input, matching `deseasonalize` (#465).
- Write reports and template catalogues as UTF-8 so symbols such as ✅ save on Windows (#443).
- Reject a `lookback_periods` below 1 in `PerformanceMonitor.is_degraded`; `0` used to check the whole history (#463).
- `S3Storage.delete()` checks `exists()` before calling `delete_object()` and returns `False` for missing keys, matching `LocalStorage.delete()` (#456).
- `TemporalMetrics.smape()` counts rows where both actual and forecast are zero as zero error and keeps them in the average, instead of dropping them and inflating the score (#453).
- `DatasetDiagnostics._analyze_basic_info()` returns `duplicates` as a plain Python `int` and `duplicate_percentage` as a plain Python `float`, so `DatasetDiagnostics.analyze()` results with duplicate rows can be serialized with `json.dumps()` (#455).
- `DomainTemplate.save_report()` and `TemplateRegistry.save_catalog()` create missing parent directories before writing the output file (#444).
- `TemplateRegistry.recommend_template()` applies both `domain` and `use_case` filters (case-insensitively) when both are provided, instead of ignoring `use_case` (#441).
- `calibration_report()` validates `y_true` and `scores` through `_binary_inputs()` so column-vector scores, mismatched lengths, non-binary labels and non-finite scores raise `ValueError`, and Python list inputs work like arrays (#421).
- `NotificationService` closes SMTP connections on success and failure, and applies a 10-second SMTP timeout (#445).
- `HolidayCalendar.add_custom_event` treats a single date string, `date`, `datetime` or `Timestamp` as a one-item list instead of iterating over the characters of a string and reporting `Invalid date '2'` (#446).
- `LocalStorage` rejects keys that are absolute or resolve outside its
  `base_path`, with a `ValueError`.
- `autoxgb.narrative.generator` imports on its own again: `LOWER_IS_BETTER_METRICS` now lives in a dependency-free `autoxgb._metric_direction` module (still re-exported from `autoxgb.mlops.performance_monitor`), which breaks the import cycle through `autoxgb.mlops.notifications`.
- Template validation lists missing required and optional features in their declared order, keeping messages stable across runs (#442).
- `TimeSeriesDecomposer.reseasonalize` adds the seasonal component by position, so series with a date index no longer come back as all `NaN` with doubled length. (#389)
- `OutOfTimeWindow.split` aligns timezone-aware and naive time columns and holdout boundaries (`start` and `end`) instead of raising `TypeError` (#407).
- `SuggestionsEngine._check_temporal_features()` skips numeric and boolean columns so columns like `lifetime_value` and `runtime_minutes` are no longer flagged as dates (#428).
- `LLMNarrativeGenerator.generate_performance_summary()` raises `ValueError` for any `task_type` other than `"classification"` or `"regression"` instead of silently generating a regression summary (#431).
- `LLMNarrativeGenerator` rounds percentages for accuracy, explained variance and feature drift without reporting near-perfect accuracy as perfect (#430).
- `AutoTemporalFeatures` validates `seasonal_period` in `__init__()` (raising `ValueError` for booleans, non-integers, or values `< 1`) and checks `self.seasonal_period is not None` in `fit()` (#433).
- `SuggestionsEngine._check_data_types()` and `_check_categorical_encoding()` now handle pandas `string` dtype columns alongside `object` columns (#429).
- `LLMNarrativeGenerator` comparisons (`_generate_comparison()` and `generate_retraining_summary()`) now reuse `LOWER_IS_BETTER_METRICS` (including `log_loss`) and report unchanged metrics (`change == 0`) as unchanged instead of declined (#432).
- `DatasetDiagnostics` rejects frames with no rows or no columns instead of reporting a NaN duplicate rate and a misleading quality score, and `Workspace.profile_dataset` reports such a file as a `WorkspaceError` (#422).
- `BiasAnalyzer` rejects any `task_type` other than `"classification"` or `"regression"` (including typos and non-strings) with `ValueError`, and `analyze()` uses an explicit `"regression"` branch (#419).
- `ExperimentLedger.verify()` reports malformed or non-object JSON lines in `ledger.jsonl` as problems using their 1-based entry number instead of crashing with `json.JSONDecodeError`, while `entries()` and `append()` keep raising on damaged files (#420).
- `bootstrap_holdout_intervals` rejects non-integer or boolean `n_resamples` and `seed` with `ValueError`, and stores NumPy integer arguments as plain `int` so the result is JSON-serializable (#412).
- `ModelEvaluator.evaluate` accepts plain Python lists when `task="auto"`, instead of failing with `AttributeError` in task detection (#410).
- `AutoLagSelector`'s docstring now documents `method` (not `selection_method`) and `include_seasonal_lags`, and says that `min_lags` is capped at `max_lags` (#411).
- `OutOfTimeWindow` rejects an empty, `None` or unparseable `start` or `end` with `GovernanceError(code="INVALID_HOLDOUT_WINDOW")` instead of treating it as `NaT` (#408).
- `ModelEvaluator` raises `ValueError` naming the value when `task` is not `"classification"`, `"regression"` or `"auto"`, instead of scoring a typo such as `"clasification"` as regression (#409).
- `SeasonalityDetector` rejects a `significance_level` outside (0, 1) when it is created, and its docstring says the value is not used by detection (#392).
- `SchemaValidator.infer_schema` records allowed values for pandas `string` columns, so `validate` reports unseen categories whatever the text dtype (#399).
- `TemporalMetrics.calculate_all` raises `ValueError` when only one interval bound is given, instead of silently leaving out `interval_coverage` (#394).
- `AutoTemporalFeatures(rolling_windows=[])` no longer falls back to the default windows, and window sizes below 1 are rejected when the object is created (#390).
- `SchemaValidator.infer_schema` accepts DataFrames with non-string column names (for example integer columns from a NumPy array) instead of failing with a pydantic `ValidationError` (#398).
- `gap` rejects `True` and `False` instead of treating them as gaps of 1 and 0 rows, matching how `n_splits` and `test_size` handle booleans.
- `SeasonalityDetector.detect` accepts a plain Python list instead of failing with `AttributeError` (#391).
- `HolidayCalendar(include_custom=False)` never adds the `is_custom_event`
  column, even after custom events are added, so feature columns no longer
  depend on calendar state (#263).
- `NotificationService` retraining methods annotate metric values as `Optional[float]`, matching the None values they accept (#386).
- AutoTemporalFeatures adds hour and minute features for multiple-unit intraday frequencies such as "15min" and "4h" (#363).
- `SeasonalityDetector.detect()` now includes the backward-compatible `"periods": []` key when no seasonality is found (#364).
- AutoLagSelector no longer selects seasonal lags as long as or longer than the fitted series, which produced all-NaN lag columns (#360).
- BiasAnalyzer treats a true-positive rate or precision with no cases as undefined instead of 0, so it no longer flags perfect classifiers as unfair (#294).
- AutoTemporalFeatures now falls back to 12 months for MS and ME and 4 weeks for anchored weekly frequencies such as W-SUN when no seasonality is detected (#353).
- DriftDetector now checks boolean feature columns for drift instead of silently skipping them (#352).
- NotificationService sends retraining notifications whose metrics include None instead of crashing, and shows a training duration of 0.0s (#346).
- The finance template puts applicants with zero income in the "very_low" income_bracket instead of leaving it blank (#337).
- DatasetDiagnostics no longer reports constant numeric columns as "not normally distributed (p=nan)"; the normality line is omitted for them (#347).
- NotificationService sends performance alerts for zero-baseline and failed-metric entries from PerformanceMonitor instead of crashing while formatting them (#330).
- The logistics template puts zero-distance shipments in the "local" distance_category instead of leaving it blank (#338).
- The predictive maintenance template puts equipment with zero operating age in the "new" age_category instead of leaving it blank (#339).
- SuggestionsEngine.analyze no longer crashes on DataFrames with integer or other non-string column names (#324).
- ModelRegistry.generate_report prints non-numeric metric values such as None as text instead of crashing (#331).
- The healthcare template assigns BMI values on the WHO cut points (18.5, 25, 30, 35, 40) to the higher category, matching its obesity flags (#323).
- The healthcare template puts patients with a Charlson comorbidity score of 0 in the "low" cci_category instead of leaving it blank (#333).
- The retail template puts customers who bought today or have zero lifetime value in the first recency and value segments instead of leaving them blank (#322).
- The narrative performance summary reads the model's ROC AUC instead of always reporting 0.000 (#321).
- DriftDetector reports prediction drift when every new prediction is missing, as it already does for features (#361).
- DriftDetector ignores NaN predictions instead of reporting no drift with a nan p-value (#313).
- check_leakage compares timezone-aware and naive date columns instead of crashing (#315).
- AutoEncoder rejects unknown categorical_strategy and numerical_strategy values instead of silently falling back (#316).
- SchemaValidator no longer counts repeated nulls as duplicates in a unique column (#314).
- ModelEvaluator omits MAPE when an actual value is 0 instead of reporting a huge number (#295).
- AutoLagSelector never returns a lag of the series length or more on short series, and checks every selected lag is a positive integer (#161).
- ModelEvaluator accepts string class labels (#298).
- HolidayCalendar.generate_features accepts a pandas PeriodIndex and uses the start of each period (#354).

- DatasetDiagnostics keeps the sign of target correlations (#296).
- CI workflows pin third-party actions to immutable commit SHAs and add an
  OpenSSF Scorecard analysis with SARIF upload (#73).
- CI now audits locked Python dependencies with `pip-audit` and production
  Studio dependencies with `npm audit`, and Dependabot tracks Python lockfile
  updates (#72).
- PerformanceMonitor records ROC AUC and log loss when classification probabilities are supplied, and treats log loss as lower-is-better (#243).
- AutoLagSelector rejects invalid max_lags, min_lags, significance_level and seasonal_period values; a negative seasonal_period no longer produces negative (future) lags (#276).
- AutoLagSelector's no-significant-lag fallback respects max_lags instead of returning lags 2, 3 or the seasonal period above it (#277).
- `TemporalForecaster.predict` raises `ValueError` when a model fitted with
  exogenous columns receives missing, too-short or misnamed `exog_future` values,
  instead of silently forecasting with missing inputs.
- TemporalMetrics.mase and rmsse reject a seasonal_period that is not an integer >= 1 and a training series no longer than it, instead of returning nan (#272).
- `TemporalForecaster.predict` rejects a `steps` value that is not an integer >= 1 with a clear `ValueError`.
- `NotificationService` uses the `timestamp` passed to `send_*` for the history record, the log entry and the log file's date, so replayed alerts are logged at their own time (#251).
- `SeasonalityDetector.get_seasonal_periods` understands pandas 2.2+ frequency aliases (`h`, `min`, `ME`, `W-SUN`, `QE-DEC`, ...) instead of falling back to daily periods, and rejects an unknown alias (#258).
- `TimeSeriesDecomposer` rejects a period that is not an integer >= 2, and
  `decompose(period=0)` no longer falls back to the constructor's period (#254).
- `AutoLagSelector.fit` clears stored ACF and PACF values at the start of each
  fit, so `get_acf_values()` and `get_pacf_values()` return `None` after
  refitting on short or all-missing data (#253).
- `NotificationService` rejects an unknown channel name when it is created, instead of silently never sending on it (#252).
- `DriftDetector` validates `categorical_method`, `numerical_method` and
  `significance_level` when it is created, so a misspelt method or an
  out-of-range threshold fails before the first batch (#245).
- `PerformanceMonitor` raises `ValueError` when it is created with a `task_type`
  other than `"classification"` or `"regression"`, or with a negative or
  non-finite `degradation_threshold`, instead of silently computing the wrong
  metrics (#239).
- `ModelRegistry.register_model` and `promote_model` now reject unsupported stage
  names before registry metadata or model files are changed (#228).
- Temporal forecast metrics, including `calculate_all`, raise `ValueError` when
  both the actual and predicted series are empty (#235).
- `PerformanceMonitor` marks a batch whose metrics fail to compute as degraded and
  records the error in its alerts, instead of reporting it as healthy (#240).
- `HolidayCalendar.get_holidays_in_range` raises `ValueError` naming both dates
  when the start is after the end, instead of returning `[]`; a one-day range
  stays valid (#238).
- `AutoTemporalFeatures.transform` returns the caller's rows in their original
  order and index, even when the input is not sorted by time (#233).
  `TemporalForecaster.fit` resets the index before fitting, so a duplicated one
  cannot misalign its rows.
- `AutoTemporalFeatures.transform` always creates the 7/14/30 EMA columns, so a
  short scoring batch has the same feature columns as training (#232).
- `TemporalMetrics.mape` now emits a `UserWarning` naming how many rows with
  `y_true == 0` were excluded, so a poor forecast no longer scores 0% silently (#230).
- `AutoLagSelector` interpolates interior gaps and trims missing values at the edges
  before computing ACF/PACF, so missing observations no longer shift the seasonal
  correlation (#224).
- Prediction drift reports the categorical or numerical method that actually ran,
  rather than always `chi2` or `ks` when PSI or Wasserstein is configured (#207).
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
- `PerformanceMonitor._check_degradation` scales the change by `abs(baseline)`, so a
  negative `r2` baseline no longer flips the verdict and a zero baseline no longer raises
  `ZeroDivisionError`; non-numeric metric entries are skipped (#204).
- `RetrainingWorkflow.retrain` records the replay timestamp in its history and
  schedule. Both retraining and trigger checks reject backwards timestamps (#201).
- `RetrainingWorkflow` averages only the numeric `change_pct` values and reports a
  zero-baseline alert when none are left, instead of raising on the all-`None` column (#204).
- `RetrainingWorkflow` now rejects unknown strategies, negative or non-finite
  thresholds and invalid intervals at construction. A misspelt strategy no
  longer silently disables retraining (#200).
- `AutoEncoder` applies its low-cardinality categorical rule to every numeric dtype
  (all integer and float widths, including nullable `Int*`/`Float*`), not only
  `int64`, `int32`, `float64` and `float32`, so encoding no longer depends on how a
  column was stored (#192).
- `ModelRegistry.compare_models` handles zero and non-numeric metrics and
  keeps NumPy scores numeric when the registry is reopened (#198).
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
- `AutoTemporalFeatures.get_feature_names` includes intraday time features, and
  short series now produce all three advertised exponential moving averages (#195).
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
- Reject unsupported `AUTOXGB_STORAGE_TYPE` values instead of silently falling
  back to local storage, and ignore surrounding whitespace and case differences
  (#457).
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
- Upgrade xgboost, scikit-learn, numpy, typer, scipy and related minor releases; fix the type errors they exposed (#305).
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

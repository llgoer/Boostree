# Changelog

English | [简体中文](CHANGELOG_CN.md)

All notable changes to Boostree are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## Unreleased

### Added

- Model probing, explicit contracts and snapshot observability (`xgb`):
  - `xgb.ProbeFile` / `ProbeBytes` / `ProbeBytesWithOptions` returning `ProbeReport` (format, support level, metadata, output/feature contracts, `Warnings`, actionable `Reason`/`Hint`) without trial loading.
  - `Model.OutputSpec()` (`OutputKind`: `positive_probability`, `class_probabilities`, `class_id`, `regression`, `multi_target`, `raw_margin`) and `Model.FeatureSpec()`; ONNX classifier `ClassLabels` from `classlabels_int64s` are preserved.
  - `FeatureSchema` / `Model.ValidateFeatureSchema` with `MissingPolicy=nan_only` (only NaN is missing; numeric 0 stays a real value); name/type counts and order are checked at load time.
  - `Model.Info()` (`ModelInfo`), `Model.Format()`, `Model.Source()` and `Model.Name()`; model loaders record format and source path.
  - `Reloadable.Snapshot()` / `LastError()` / `Info()` / `OutputSpec()` / `FeatureSpec()` / `ValidateFeatureSchema`, plus `ReloadWithVersion` and `ReloadBytesWithVersion` recording source, version and load time; failed reloads keep the previous snapshot and record the error.
  - `PredictOne` / `Predict` reuse a pooled raw-margin buffer for small multi-class models (`multi:softmax`), keeping single-row multi-class inference at 0 allocs/op after warmup.
  - ONNX tree imports also accept `Reshape` / `Flatten` pass-through wrapper nodes (row-major feature order preserved).
  - `cmd/xgb-inspect` now derives support and contract fields from `ProbeReport` and prints `output`, `features` and `warnings` in JSON output.
  - New `cmd/xgb-convert` for ONNX ↔ XGBoost JSON conversion (`-to xgbjson|onnx`) with `-verify -data` prediction-parity checking; shared input parsing in `internal/predinput`.
- DeepFM contracts (`deepfm`):
  - `Model.InputSpec()` (`InputLayout`: `two_input` / `single_input`, names and static widths) and `Model.ValidateFeatureLayout(fields, numerics)`.
  - `Model.OutputSpec()` (`DeepFMOutputKind`: `probability` / `logit`, inferred from the graph output producer tracing through stateless wrappers), `PlattParams`, `ValidatePlatt`, and `OutputSpec.CalibrateInPlace` to apply sigmoid (for logit models) and Platt calibration exactly once.
- DeepFM inference performance and operator coverage:
  - `internal/onnxrt` executes graphs with a pooled `workspace` (typed bump arenas for float32/int64/int32 data and int metadata, reusable tensor headers, per-call slot/input/output slices) and folds constant `BatchNormalization` scale/offset vectors at load time; `deepfm.PredictOne`/`Predict` reuse feed-encoding scratch and `PredictInto` avoids shape-result allocations.
  - On the DeepFM fixtures `PredictOne`/`Predict` now report `0 B/op, 0 allocs/op` after warmup (was ~10 KB and 293 allocs/op); `PredictOne` latency dropped from ~32 µs to ~6–8 µs on the reference machine (parallel concurrent calls ~2.6–3.3 µs, 8-row batch ~18 µs).
  - Additional hot-path optimizations: precompiled step attributes (no per-call attribute map lookups), load-time transpose of constant `transB=1` Gemm weights, cached tensor shape/numel reuse, uninitialized tensor allocation, scalar/same-shape/row-vector binary elementwise fast paths with exact `x*x` power-of-two handling, k-major 2D `MatMul`, contiguous last-axis `Slice` and contiguous-axis `ReduceSum`/`ReduceMean`.
  - Pooled parallel chunk tasks/results: 64-row `Workers=4` batch execution reduced from 808 B/op, 15 allocs/op to 64 B/op, 4 allocs/op.
  - Added common DeepFM/neural operators: `Softmax`, `LogSoftmax`, `Min`, `Max`, `Expand`, `Tile`, `Split` (split sizes input/attribute/`num_outputs`), `GatherElements`, `LayerNormalization` (1 or 3 outputs), `Gelu` (`none`/`tanh`), `Erf`, `HardSwish`, `Swish`, `Mish`, `Softplus`; new fixtures and ORT golden outputs in `deepfm/testdata/extra_*` (`gen_extra_ops.py`).
- ONNX support extensions:
  - `TreeEnsemble` (ai.onnx.ml opset 5) with numeric branch modes, `BRANCH_MEMBER` exact float `membership_values`, missing-value routing, `SUM` / `AVERAGE` aggregation, multi-target output and post transforms.
  - `TreeEnsembleRegressor` with single/multi-output (multi-target / vector-leaf) models and `SUM` / `AVERAGE` aggregation.
  - `*_as_tensor` attribute variants (`nodes_values_as_tensor`, `target_weights_as_tensor`, `class_weights_as_tensor`, `base_values_as_tensor`) for classifier and regressor nodes.
  - Stateless wrapper nodes `Identity` / `Cast` / `ZipMap` and single-input `Concat`; unsupported wrapper errors include the concrete `op_type` and node name.
  - `BRANCH_NEQ` NaN routing matches ONNX Runtime; detailed errors for unsupported nodes/attributes and multi-input `Concat`.
- DeepFM ONNX neural inference (`deepfm` package + `internal/onnxproto` / `internal/onnxrt`):
  - pure-Go ONNX subset executor supporting `Gather`, `Concat`, `Reshape`/`Shape`/`Slice`/`Squeeze`/`Unsqueeze`/`Flatten`/`Transpose`, elementwise `Add`/`Sub`/`Mul`/`Div`/`Pow`, `Clip`, `ReduceSum`/`ReduceMean`, `MatMul`, `Gemm`, eval `BatchNormalization`/`Dropout`, `Relu`/`Sigmoid`/`Tanh`/`LeakyRelu`, `Identity`/`Cast`/`Constant`.
  - `deepfm.Load` / `LoadBytes` / `LoadReader`, `Info` / `Inputs` / `Outputs`, `ValidateInputs`, `OutputShape`, `Predict` and single-row `PredictOne`; two-input (`x_cat` + `x_num`) and single-input DeepFM layouts; dynamic batch; `ApplyPlatt` / `ApplyPlattInPlace` calibration helpers.
  - verified against ONNX Runtime within `1e-4`; benchmarks and concurrent inference tests.
  - load-time graph simplification: `Identity` alias elimination, constant `BatchNormalization` parameter folding, `Gemm → BatchNormalization → activation` chain fusion, and uninitialized tensor allocation for fully overwritten outputs.
  - row-parallel batch `Predict` via `PredictOptions.Workers` (`0` = auto for dynamic-batch, row-independent graphs with batch ≥ 32; static analyzer rejects batch-axis mixing and falls back to sequential; `PredictOne` and fixed-batch models always run sequentially; pooled chunk tasks/results keep steady-state overhead at 4 allocs/op).
  - standalone test scripts `testscripts/deepfm_train_export.py` (synthetic training, two-input/single-input ONNX export and ONNX Runtime verification) and `testscripts/deepfm_smoke_test.py` (end-to-end Go `deepfm` vs ONNX Runtime parity); `deepfm/testdata/gen_fixtures.py` reuses the standalone exporter.
- scikit-learn preprocessing hardening: unsupported `ColumnTransformer` transformers (for example `StandardScaler` or `np.log1p`) now fail with a clear error instead of being treated as pass-through; fixed pickle protocol 4 list memoization used by `ColumnTransformer.transformers_`.
- Modern XGBoost API:
  - Zero-allocation single-row `PredictOne`.
  - `ValidateFeatureCount` helper for early feature-count checks.
  - `LoadOptions.IgnoreBestIteration` to force all iterations by default when comparing native models against ONNX exports.
  - `rows=1` single-threaded and parallel `-benchmem` benchmarks.
- Deployment, export, diagnostics and tooling:
  - actionable `xgb.LoadError` with format, support level and `hint:` line, plus `xgb.SupportTable()`; hardened legacy `xgbin` parsing with string/slice length limits, bounded chunk reads and tree/node count validation.
  - `xgb.Reloadable` hot-reload holder (atomic snapshot swap, failed reload keeps the previous model, concurrent prediction safe).
  - `Model.ExportXGBoostJSON[File]` (XGBoost 3.x JSON, BFS node layout, DART weights, base-score inverse conversion, categorical splits) and `Model.ExportONNX[File]` (TreeEnsembleRegressor / TreeEnsembleClassifier with logistic/softmax/identity objectives, ONNX Runtime verified).
  - `Model.QuantizeThresholds` per-feature int8 affine threshold quantization plus `QuantizeGate` / `CheckQuantizedParity[WithGate]`; `Model.QuantizationInfo()`.
  - profiling and introspection: `ProfileWalk`, `ProfileDense`, `TreeStats`, `DumpText`, `DumpDOT`, `FeatureImportanceNamed`, `ExpectedValue`.
  - ONNX classifier loader accepts both class-id 0 and class-id 1 binary LOGISTIC layouts.
- Command-line tools:
  - `cmd/xgb-inspect`: `-json`, `-per-tree`, tree depth/node/leaf stats, base score, parallel/DART metadata and `-importance`.
  - `cmd/compare`: labeled CSV/TSV evaluation for two or more models with `auc`/`logloss`/`rmse`/`mae`/`accuracy`/`mlogloss`/`brier`, paired bootstrap mean delta, 95% CI, win rate and p-value (`-json`).
- Consolidated compatibility documentation in `docs/compatibility-matrix.md` with ONNX support and cross-format differences.
- GitHub Actions CI expanded to Linux/Windows/macOS multi-Go matrix, race, scheduled deeper fuzzing and a WASM build + size gate.

### Documentation

- Modern XGBoost output shapes, missing-sentinel conversion example and `LoadReader` memory notes in README.
- ONNX `TreeEnsemble`, `*_as_tensor` attribute support and updated `post_transform` / membership semantics in README and compatibility matrix.
- Native XGBoost vs ONNX differences for default iteration range, `base_score` and DART / `num_parallel_tree`.
- DeepFM support, usage example, limitations and ONNX neural subset documented in `docs/deepfm-support-design.md`, README and compatibility matrix.
- Removed stale `docs/xgboost` source-path reference from README compatibility notes.
- Documented hot reload, export, quantization, diagnostics, `cmd/compare` and the new error/support model in README.

## v20261224

### Added

- Full scikit-learn 1.10.0 inference support:
  - Pickle protocols 0, 4 and 5, NumPy 2.x module paths and structured dtype
    parsing (including legacy 56-byte and new 96-byte tree node layouts).
  - Modern `GradientBoostingClassifier` / `GradientBoostingRegressor` with
    `DummyClassifier` / `DummyRegressor` / `"zero"` init estimators, loss/link
    conversions, early-stopping model shapes, missing values and `float32`
    input semantics.
  - `DecisionTree*`, `ExtraTree*`, `RandomForest*` and `ExtraTrees*` with
    scikit-learn 1.10 categorical bitset/hash splits and ordinal category
    preprocessing.
  - `HistGradientBoostingClassifier` / `HistGradientBoostingRegressor` with
    categorical features, missing-value routing, baseline predictions and
    link transforms.
  - `SKLoadOptions` / `SKEnsembleFrom*WithOptions` and protocol-0/4/5 golden
    fixtures generated with scikit-learn 1.10.0 and NumPy 2.5.5.
  - Performance optimizations for sklearn inference: compact 24-byte tree nodes,
    pre-scaled leaf values, NaN-free/float32 fast paths, pooled row buffers,
    single-output fast paths, and lower-allocation pickle/dtype decoding.

## v20261223

### Changed

- Renamed the project to **Boostree**: a high-performance, pure Go inference
  engine for Gradient Boosted Decision Trees.
- Renamed the Go module to `github.com/llgoer/boostree` and the root package to
  `boostree`.
- Rewrote the repository based on `go-xgboost`, keeping the unified `Ensemble`
  API while upgrading it to Go 1.21.
- Replaced the legacy `leaves.go` / `leaves_test.go` entry files with
  `ensemble.go` / `ensemble_test.go`.
- Updated `README.md`, added `README_CN.md`, and refreshed package documentation
  and examples for the new project name and module path.

### Added

- Modern `xgb` inference runtime for XGBoost 1.6+/2.x/3.x models:
  - Native JSON and UBJSON model loading, including bare `NaN`, `Infinity` and
    `-Infinity` numeric literals.
  - `float32` prediction semantics aligned with XGBoost 3.x.
  - `base_score` margin conversion (`ProbToMargin`) and objective transforms.
  - Iteration range control, including `best_iteration` truncation,
    `iteration_indptr`, `tree_info` and `num_parallel_tree`.
  - Numerical, categorical and missing-value splits with strict `<` comparison.
  - Vector-leaf multi-target trees, DART `weight_drop` and `gblinear` models.
  - Objectives including `binary:logistic`, `reg:logistic`, `binary:logitraw`,
    `multi:softprob`, `multi:softmax`, `count:poisson`, `reg:gamma`,
    `reg:tweedie`, `reg:squaredlog1perror`, `binary:hinge`, `survival:aft`,
    `survival:cox`, `reg:normal`, `reg:quantileerror` and
    `reg:expectileerror`.
  - Compact breadth-first arena layout, branchless split-key comparison and
    lockstep traversal with scalar fallback for categorical/deep trees.
  - Reusable process-wide worker pool and 256-row prediction blocks with
    `PredictOptions.Workers` parallelism.
  - Dense, CSR sparse and per-row `BaseMargin` prediction (`PredictCSR`,
    `PredictRawCSR`).
  - TreeSHAP (`PredictContribs`, `PredictInteractions`), approximate
    contributions (`ApproxContribs`) and feature importance (`Weight`,
    `TotalGain`, `Gain`, `TotalCover`, `Cover`) with optional
    `LoadOptions{KeepStats: true}`.
- Pure Go ONNX `TreeEnsembleClassifier` import for binary logistic and
  multiclass softmax models, including missing-value branch tracking.
- Unified model loading auto-detects modern XGBoost JSON/UBJSON/ONNX models in
  `XGEnsembleFromFile` and related loaders.
- LightGBM 4.x support:
  - `text` and `JSON` model formats for versions `v2`, `v3` and `v4`.
  - `gbdt`, `rf` and `dart`, plus linear trees (`is_linear=1`).
  - Extended objectives and transforms (`regression` including `sqrt`,
    `regression_l1`, `huber`, `fair`, `mape`, `quantile`, `poisson`, `gamma`,
    `tweedie`, `binary`, `multiclass`, `multiclassova`, `cross_entropy`,
    `cross_entropy_lambda`, `lambdarank`, `rank_xendcg`, `custom` and
    LightGBM aliases).
- Property tests, fuzz targets, benchmarks, XGBoost 2.1 compatibility fixtures,
  LightGBM 4.x fixtures and ONNX test models.
- Added the XGBoost algorithm introduction under `docs/`.
- Added copyright attribution for `llgoer` in `LICENSE.md`.

### Removed

- Removed the superseded `leaves.go` and `leaves_test.go` files.

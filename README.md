# Boostree

**A high-performance, pure Go inference engine for Gradient Boosted Decision Trees.**

[![GoDoc](https://godoc.org/github.com/llgoer/boostree?status.png)](https://godoc.org/github.com/llgoer/boostree)
[![Go Report Card](https://goreportcard.com/badge/github.com/llgoer/boostree)](https://goreportcard.com/report/github.com/llgoer/boostree)

![Logo](logo.png)

English | [简体中文](README_CN.md)

## Introduction

Boostree is a high-performance, pure Go inference engine for GBRT (Gradient
Boosting Regression Trees) models. It lets Go programs run models trained with
popular frameworks without C API bindings or dynamic libraries.

The repository provides three packages:

- The root package `boostree` keeps the long-standing unified `Ensemble` API for
  LightGBM, legacy XGBoost binary, scikit-learn pickle and modern XGBoost models.
  Loading functions automatically detect XGBoost JSON/UBJSON/ONNX models.
- The `xgb` package provides a focused, `float32`-native runtime for modern
  XGBoost models (XGBoost 1.6+/2.x/3.x JSON, UBJSON and ONNX).
- The `deepfm` package runs ONNX DeepFM (and similar MLP/FM) neural graphs with a
  pure-Go ONNX subset executor, with no cgo or ONNX Runtime dependency.

**NOTE**: Before `1.0.0` release the API is subject to change.

## Features

- General:
  - parallel batch prediction (`PredictDense`, `PredictCSR`)
  - logistic, softmax, exponential, hinge and custom objective transforms
  - leaf-index predictions
  - concurrency-safe immutable models
  - strict structural validation when loading models
- Modern `xgb` inference kernel:
  - compact breadth-first arena layout with branchless numeric split keys,
    fixed-depth lockstep traversal (`LANES=16`) and scalar fallback for
    categorical/deep trees
  - single-row/ small-batch multi-tree lockstep using a pre-encoded row key
    table, plus a reusable process-wide worker pool for prediction
  - 256-row prediction blocks with `PredictOptions.Workers` parallelism
    (automatic for batches >= 256 rows, deterministic per-row accumulation)
  - parallel objective transforms (reusing `PredictOptions.Workers`)
  - dense and CSR sparse prediction (`PredictCSR` / `PredictRawCSR`); sparse
    rows are block-densified with absent entries treated as missing, and wide
    sparse rows reuse a buffer by resetting only touched columns
  - per-row `PredictOptions.BaseMargin` overriding `base_score` for tree,
    DART and gblinear models
  - optional training statistics (`LoadOptions{KeepStats: true}`), XGBoost
    3.5 QuadratureTreeSHAP (`PredictContribs`, `PredictInteractions`, scalar
    and vector-leaf trees), approximate contributions (`ApproxContribs`) and
    `FeatureImportance` (`Weight`, `TotalGain`, `Gain`, `TotalCover`, `Cover`)
  - property tests, fuzz targets and benchmarks for the prediction kernel
- Modern XGBoost (`xgb` package and root auto-detection):
  - native JSON and UBJSON model formats, including bare `NaN`, `Infinity`
    and `-Infinity` numeric literals in JSON
  - `float32` prediction semantics matching XGBoost 3.x
  - `base_score` margin conversion (`ProbToMargin`) for each objective
  - `best_iteration` default truncation and explicit iteration ranges
  - `iteration_indptr`, `tree_info`, `num_parallel_tree`
  - numerical splits with strict `<`, NaN/default-child missing handling
  - categorical splits (`split_type`, `categories_*`)
  - vector-leaf multi-target trees (`size_leaf_vector > 1` /
    `multi_output_tree`), supporting both the XGBoost 2.x
    `base_weights` layout and the 3.5 `leaf_weights` + leaf-mapping layout;
    numeric vector-leaf trees use the compact arena/lockstep kernel
  - lazy decode of scalar-tree `base_weights` and single-pass JSON
    `sum_hessian`/`loss_changes` statistics loading
  - DART `weight_drop`, both modern and legacy `dart` JSON layouts
  - `gblinear` JSON models
  - objectives: `binary:logistic`, `reg:logistic`, `binary:logitraw`,
    `multi:softprob`, `multi:softmax`, `count:poisson`, `reg:gamma`,
    `reg:tweedie`, `reg:squaredlog1perror`, `binary:hinge`, `survival:aft`,
    `survival:cox`, `reg:normal`, `reg:quantileerror` and `reg:expectileerror`
    (multi-alpha sorting / cumulative SoftPlus transforms and vector
    `ProbToMargin`), and identity-link regression/ranking objectives
- ONNX import (`xgb` package and root auto-detection):
  - `TreeEnsemble` (ai.onnx.ml opset 5) plus `OnnxMLTools` / XGBoost `TreeEnsembleClassifier` and `TreeEnsembleRegressor` models
  - binary logistic, multiclass softmax, regression and multi-output models (multi-target / vector-leaf; `aggregate_function` supports `SUM` and `AVERAGE`)
  - `LEAF`, `BRANCH_LT`, `BRANCH_LEQ`, `BRANCH_GT`, `BRANCH_GTE`, `BRANCH_EQ` and `BRANCH_NEQ` nodes plus `BRANCH_MEMBER` with exact float `membership_values`, missing-value branch tracking; unknown node modes are rejected before tree construction
  - `*_as_tensor` attribute variants for `nodes_values`, `target_weights`, `class_weights` and `base_values`
  - stateless wrapper nodes `Identity` / `Cast` / `ZipMap` / `Reshape` / `Flatten` and single-input `Concat` are accepted (`ZipMap` still returns the tree probability tensor view; `Reshape`/`Flatten` preserve row-major feature order); unsupported nodes report the concrete `op_type` and node name
  - pure Go protobuf parsing, no ONNX Runtime dependency
- DeepFM ONNX neural inference (`deepfm` package):
  - pure-Go ONNX subset executor (no cgo or ONNX Runtime): `Gather`/`GatherElements`, `Concat`, `Reshape`/`Shape`/`Slice`/`Squeeze`/`Unsqueeze`/`Flatten`/`Transpose`/`Expand`/`Tile`, `Split`, elementwise `Add`/`Sub`/`Mul`/`Div`/`Pow`/`Min`/`Max`, `Clip`, `ReduceSum`/`ReduceMean`, `Softmax`/`LogSoftmax`, `MatMul`, `Gemm`, `BatchNormalization` (eval), `Relu`/`Sigmoid`/`Tanh`/`LeakyRelu`/`Gelu`/`Erf`/`HardSwish`/`Swish`/`Mish`/`Softplus`, `Dropout` (eval), `LayerNormalization`, `Identity`/`Cast`/`Constant`
  - workspace arenas and tensor/scratch pooling with load-time `BatchNormalization` scale/offset folding, `Identity` alias elimination, `Gemm → BatchNormalization → activation` fusion, precompiled hot-path attributes, load-time transpose of constant `transB=1` Gemm weights and cached tensor shapes/numel: `PredictOne`/`Predict` are allocation-free after warmup (0 B/op, 0 allocs/op on the DeepFM fixtures) and single-row inference is ~6–8 µs/op (baseline ~32 µs/op)
  - scalar/same-shape/row-vector fast paths for binary elementwise ops, k-major 2D `MatMul`, contiguous last-axis `Slice` and contiguous-axis `ReduceSum`/`ReduceMean`; pooled tasks/results bring 64-row parallel batch execution to 64 B/op, 4 allocs/op
  - row-parallel batch `Predict` via `PredictOptions.Workers` (`0` = auto; only enabled for dynamic-batch, row-independent graphs, chunked when batch ≥ 32; `PredictOne` and fixed-batch models always run sequentially, graphs that reduce across the batch axis fall back to sequential execution)
  - supports two-input (`x_cat` int64 + `x_num` float32) and single-input (`input_features` float32) DeepFM exports, dynamic batch, in-graph numeric standardization / PCA, prior logit shift
  - explicit input/output contracts: `InputSpec` / `OutputSpec` / `ValidateFeatureLayout`, `PlattParams` / `ValidatePlatt` and `OutputSpec.CalibrateInPlace` (sigmoid for logit models, then Platt, each applied at most once)
  - (opset 17) exports are verified against ONNX Runtime within `1e-4`; optional `ApplyPlatt` / `ApplyPlattInPlace` helpers for post-ONNX calibration
- Deployment, export, diagnostics and tooling:
  - actionable `xgb.LoadError` (format, support level, `hint:` line) and `xgb.SupportTable()`; hardened legacy `xgbin` parser with bounded string/slice/tree/node limits
  - model probing via `xgb.ProbeFile` / `xgb.ProbeBytes` (`ProbeReport`: format, support level, metadata, output/feature contracts, warnings, actionable `Reason`/`Hint`)
  - explicit contracts: `Model.OutputSpec()` (`OutputKind`), `FeatureSpec` / `FeatureSchema` / `ValidateFeatureSchema` (`MissingPolicy=nan_only`), `ModelInfo`, `Format()`, `Source()`
  - hot reload with `xgb.Reloadable` (atomic snapshot swap, failed reload keeps the previous model, concurrency-safe) plus `Snapshot()` / `LastError()` / `ReloadWithVersion` / `ReloadBytesWithVersion` for version and source observability
  - `Model.ExportXGBoostJSON[File]` and `Model.ExportONNX[File]` for scalar numeric tree models (DART weights and base-score inverses included)
  - `Model.QuantizeThresholds` (per-feature int8 affine thresholds, leaves unchanged) and `CheckQuantizedParity[WithGate]` parity gates
  - profiling (`ProfileWalk`, `ProfileDense`), structure stats (`TreeStats`), text/DOT dumps (`DumpText`, `DumpDOT`), `FeatureImportanceNamed` and `ExpectedValue`
  - `cmd/compare` labeled evaluation with paired bootstrap; `cmd/xgb-inspect` JSON output based on `ProbeReport` with tree stats and feature importance; `cmd/xgb-convert` for ONNX ↔ XGBoost JSON conversion with parity verification
- Legacy XGBoost binary:
  - `gbtree`, `gblinear`, `dart`
  - multiclass and missing (`NaN`) values
- LightGBM ([repo](https://github.com/Microsoft/LightGBM)), including 4.x:
  - `text` and `JSON` model formats, versions `v2`, `v3` and `v4`
  - `gbdt`, `rf` and `dart`; transformations now also supported for JSON
    models (text/JSON transformer selection is shared)
  - linear trees (`is_linear=1`: `leaf_const`, `leaf_features`, `leaf_coeff`,
    including 1-leaf linear stumps; missing linear features fall back to
    `leaf_value` same as LightGBM)
  - multiclass predictions and categorical feature optimizations (one-hot and
    bitset)
  - objectives/transforms: `regression` (including `sqrt`), `regression_l1`,
    `huber`, `fair`, `mape`, `quantile`, `poisson`, `gamma`, `tweedie`,
    `binary` (`sigmoid:<slope>`), `multiclass`, `multiclassova`,
    `cross_entropy`, `cross_entropy_lambda`, `lambdarank`, `rank_xendcg`,
    `custom`, plus LightGBM objective aliases (`mse`, `l1`, `softmax`, `ova`,
    `xentropy`, `xentlambda`, ...)
- scikit-learn ([repo](https://github.com/scikit-learn/scikit-learn)) tree models,
  including 1.10 models:
  - pickle protocols `0`, `4` and `5`; NumPy 1.x / 2.x structured dtypes
  - `GradientBoostingClassifier` / `GradientBoostingRegressor` with modern
    `DummyClassifier` / `DummyRegressor` / `"zero"` init estimators, log-loss
    and exponential links, multi-class softmax, regression losses, early-stopping
    model shapes and `float32` input semantics
  - `DecisionTree*`, `ExtraTree*`, `RandomForest*` and `ExtraTrees*`
    classification/regression, including scikit-learn 1.10 categorical splits
    (bitset and hash), missing values and ordinal category encoding
  - `HistGradientBoostingClassifier` / `HistGradientBoostingRegressor` with
    categorical features, missing-value routing, baseline predictions and
    identity/logit/softmax/log links
  - optional target transforms via `loadTransformation` (logistic, softmax,
    half-logit and exponential) and raw margin output

## Usage

```sh
go get github.com/llgoer/boostree
```

Minimal example with the unified API:

```go
package main

import (
	"fmt"

	"github.com/llgoer/boostree"
)

func main() {
	useTransformation := true
	model, err := boostree.LGEnsembleFromFile("lightgbm_model.txt", useTransformation)
	if err != nil {
		panic(err)
	}

	fvals := []float64{1.0, 2.0, 3.0}
	p := model.PredictSingle(fvals, 0)
	fmt.Printf("Prediction for %v: %f\n", fvals, p)
}
```

For XGBoost models, `boostree.XGEnsembleFromFile` accepts legacy binary models as well as modern JSON/UBJSON/ONNX models and auto-detects the format from file contents.

### Modern XGBoost API

```go
package main

import (
	"fmt"

	"github.com/llgoer/boostree/xgb"
)

func main() {
	model, err := xgb.Load("model.json") // supports .json, .ubj and .onnx
	if err != nil {
		panic(err)
	}

	input := []float32{1.0, 2.0, 3.0, 4.0}
	out := make([]float32, len(input)/model.NumFeatures())
	if err := model.Predict(input, len(out), model.NumFeatures(), out, xgb.PredictOptions{}); err != nil {
		panic(err)
	}
	fmt.Println(out)
}
```

For online `rows=1` inference use the zero-allocation `PredictOne` entry point:

```go
out := make([]float32, model.TransformedOutputGroups())
if err := model.PredictOne(input, out, xgb.PredictOptions{}); err != nil {
	panic(err)
}
```

Output shape per row:

| Model / objective | `Predict` (transformed) | `PredictRaw` (raw margin) |
|---|---:|---:|
| `binary:logistic` / `reg:logistic` | 1 positive-class probability | 1 margin |
| `multi:softprob` | `num_class` probabilities | `num_class` margins |
| `multi:softmax` | 1 class id | `num_class` margins |
| vector-leaf / multi-target regression (`reg:normal`, ONNX `TreeEnsembleRegressor`) | `num_targets` values | `num_targets` values |
| other identity regression / ranking / ONNX `NONE` | 1 or `num_targets` values | same |

Helpers: `model.ValidateFeatureCount(cols)` fails fast after loading; `model.OutputGroups()` is the raw output width and `model.TransformedOutputGroups()` is the `Predict` output width.

If online features use `0` / `-1` as a missing sentinel, convert them to `NaN` explicitly before prediction (the runtime treats only `NaN` as missing; absent CSR columns are missing):

```go
input := make([]float32, rows*model.NumFeatures())
for r := 0; r < rows; r++ {
	for c := 0; c < model.NumFeatures(); c++ {
		v := rawFeature(r, c)
		if v == 0 || v == -1 { // use the sentinel required by your feature contract
			v = float32(math.NaN())
		}
		input[r*model.NumFeatures()+c] = v
	}
}
```

`xgb.Load` / `xgb.LoadReader` currently read the complete model bytes before parsing; for hot reload of large models prefer reusing bytes with `LoadBytesWithOptions` or avoid concurrent duplicate reads. `LoadOptions.IgnoreBestIteration` makes native models with `best_iteration` default to all iterations for ONNX shadow comparisons; alternatively pass `PredictOptions{AllIterations: true}` per call.

`xgb.Model.Predict` applies the model objective transform by default
(`binary:logistic` returns one positive-class probability per row). When the
model has a `best_iteration` attribute, the default iteration range is
`best_iteration+1`, matching the XGBoost sklearn wrapper. Use
`PredictOptions{AllIterations: true}` or `IterationEnd` to override it, and
`PredictOptions{OutputMargin: true}` to obtain raw margins.

### Model probe, contracts and snapshots

```go
// Classify a model file without trial loading.
report := xgb.ProbeFile("model.onnx")
if !report.Supported {
	log.Printf("unsupported: %s (hint: %s)", report.Reason, report.Hint)
}
for _, w := range report.Warnings {
	log.Println("warning:", w)
}

model, err := xgb.Load("model.onnx")
if err != nil {
	panic(err)
}

// Dispatch on the explicit output contract instead of guessing output columns.
if model.OutputSpec().Kind == xgb.OutputPositiveProbability {
	p1 := make([]float32, model.OutputSpec().Groups)
	if err := model.PredictOne(features, p1, xgb.PredictOptions{}); err != nil {
		panic(err)
	}
}

// Validate the serving feature layout (order, count and missing policy).
if err := model.ValidateFeatureSchema(xgb.FeatureSchema{
	Names:         []string{"feature_0", "feature_1"},
	Types:         []string{"float", "float"},
	MissingPolicy: xgb.MissingNaNOnly, // only NaN is missing; 0 is a real value
}); err != nil {
	panic(err)
}

info := model.Info() // Format, Source, Features, Output, NumTrees, Attributes, ...
_ = info
```

`OutputSpec.Kind` is `positive_probability`, `class_probabilities`, `class_id`, `regression`, `multi_target` or `raw_margin` (for `binary:logitraw` / ONNX classifiers without post-processing); `OutputSpec.Groups` is the `Predict` width and `OutputSpec.RawGroups` is the `PredictRaw` width. `ProbeReport.Warnings` surfaces `best_iteration`, DART and `num_parallel_tree` caveats that may cause differences between native and ONNX models.

### Parallel, sparse and base-margin prediction

```go
// Parallel dense batch (Workers=0 uses the automatic 256-row block policy).
err := model.PredictRaw(input, rows, cols, raw, xgb.PredictOptions{Workers: 4})

// CSR sparse prediction: omitted entries are missing (NaN).
err = model.PredictCSR(indptr, indices, values, rows, cols, out, xgb.PredictOptions{})

// Per-row initial margins override the model base_score.
err = model.Predict(input, rows, cols, out, xgb.PredictOptions{
	BaseMargin: make([]float32, rows),
})
```

### TreeSHAP and feature importance

TreeSHAP and gain/cover importance need the per-node `sum_hessian` and
`loss_changes` statistics. Load them explicitly so the default prediction-only
model stays low-memory:

```go
model, err := xgb.LoadWithOptions("model.json", xgb.LoadOptions{KeepStats: true})
if err != nil {
	panic(err)
}

// Single-output layout: rows × (NumFeatures()+1); last column is the bias.
contribs := make([]float32, rows*(model.NumFeatures()+1))
err = model.PredictContribs(input, rows, model.NumFeatures(), contribs, xgb.PredictOptions{})

// Quadrature TreeSHAP interaction matrix per row: (NumFeatures()+1)^2.
width := model.NumFeatures() + 1
interactions := make([]float32, rows*width*width)
err = model.PredictInteractions(input, rows, model.NumFeatures(), interactions, xgb.PredictOptions{})

// Fast approximate contributions (XGBoost approx_contribs layout).
approx := make([]float32, rows*width)
err = model.ApproxContribs(input, rows, model.NumFeatures(), approx, xgb.PredictOptions{})

// Importance: Weight needs no stats; gain/cover types need KeepStats.
importance, err := model.FeatureImportance(xgb.ImportanceTotalGain)
```

For every row and output, `sum(contribs) + bias` equals the raw margin; for
interactions the full matrix sums to the raw margin. `ApproxContribs` uses the
much cheaper XGBoost `approx_contribs` decision-path approximation (which still
telescopes to the raw margin). `gblinear` models compute linear contributions
directly and do not need statistics.

### ONNX model loading

```go
model, err := xgb.LoadONNX("model.onnx")
if err != nil {
	panic(err)
}
```

For ONNX `TreeEnsembleClassifier` binary logistic models, `Predict` returns the positive-class probability `p1` per row (matching the second column of the common ONNX `[batch, 2]` output). `TreeEnsemble` and `TreeEnsembleRegressor` return `n_targets` values per row; `aggregate_function` supports `SUM` / `AVERAGE`. `TreeEnsemble` supports numeric branch modes and `BRANCH_MEMBER` (exact float set membership). `*_as_tensor` attributes are supported, and `Identity` / `Cast` / `ZipMap` / `Reshape` / `Flatten` / single-input `Concat` wrapper nodes are accepted (`ZipMap` still returns the probability tensor view). Use `xgb.Load` / `xgb.LoadONNX` or `boostree.XGEnsembleFromFile` to auto-detect `.onnx`.

### DeepFM ONNX inference

```go
package main

import (
	"fmt"

	"github.com/llgoer/boostree/deepfm"
)

func main() {
	model, err := deepfm.Load("deepfm.onnx", deepfm.LoadOptions{})
	if err != nil {
		panic(err)
	}

	// Inputs are fed in model.Inputs() order. Two-input layout: x_cat (int64) + x_num (float32).
	// Shapes may be batched [1, cols] or unbatched [cols] for PredictOne.
	feeds := []deepfm.Tensor{
		deepfm.Int64Tensor([]int64{3, -1, 7}, 1, 3),
		deepfm.Float32Tensor([]float32{0.1, -0.2, 0.3}, 1, 3),
	}
	out := make([]float32, 1)
	if err := model.PredictOne(feeds, out, deepfm.PredictOptions{}); err != nil {
		panic(err)
	}

	// Optional Platt calibration: OutputSpec applies sigmoid (for logit models)
	// and Platt calibration exactly once.
	outSpec := model.OutputSpec()
	if err := outSpec.CalibrateInPlace(out, &deepfm.PlattParams{A: 0.8, B: -0.3}); err != nil {
		panic(err)
	}
	fmt.Printf("prob: %f\n", out[0])
}
```

Single-input exports (`input_features` float32 `[batch, fields+numerics]`) use a single `Float32Tensor` feed. `Predict` runs batch inference (row parallelism via `PredictOptions.Workers` when the graph has dynamic batch and no cross-row dependency; `0` selects the automatic policy); `PredictOne` is the allocation-free single-row path and always sequential. Unknown categorical values are encoded as `-1` and clamped inside the model; in-graph numeric standardization/PCA and the prior logit shift match the training/export script (`testscripts/deepfm_train_export.py`).

Model contracts: `model.InputSpec()` reports the layout (`two_input` or `single_input`), input names and static widths; `model.ValidateFeatureLayout(fields, numerics)` fails fast when the serving feature configuration does not match the model (for single-input models, `fields+numerics` must equal the flattened width). `model.OutputSpec()` detects `probability` (when the graph output is produced by `Sigmoid`, tracing through `Identity`/`Cast`/`Reshape`/`Squeeze`/`Unsqueeze`/`Flatten`/`Dropout`) or `logit`; `OutputSpec.CalibrateInPlace` converts scores to probabilities exactly once and applies optional `PlattParams` (`ValidatePlatt` checks finiteness).

### Hot reload, export, quantization and diagnostics

```go
// Hot reload: predictions read one immutable snapshot; a failed reload keeps the old model
// and records LastError. ReloadWithVersion records a caller-supplied version string.
rm, err := xgb.NewReloadable("model.json", xgb.LoadOptions{})
if err != nil {
	panic(err)
}
snap, err := rm.ReloadWithVersion("model-v2.json", "20261225-01")
if err != nil {
	// keep serving the previous model; rm.LastError() explains the failure
	log.Printf("reload failed: %v", err)
}
out := make([]float32, rm.TransformedOutputGroups())
_ = rm.PredictOne(input, out, xgb.PredictOptions{})
cur := rm.Snapshot() // cur.Model, cur.Info, cur.Source, cur.Version, cur.LoadedAt, cur.LastError
_ = snap
_ = cur

// Export: XGBoost 3.x JSON or ONNX tree ensemble (scalar numeric trees).
if err := model.ExportXGBoostJSONFile("model.out.json"); err != nil {
	panic(err)
}
if err := model.ExportONNXFile("model.onnx"); err != nil {
	panic(err)
}

// Threshold quantization + parity gate (leaves unchanged; categorical/EQ/NE skipped).
qm, err := model.QuantizeThresholds(127)
if err == nil {
	gate := xgb.StrictQuantizeGate()
	res, _ := xgb.CheckQuantizedParityWithGate(model, qm, input, rows, cols, xgb.PredictOptions{}, gate)
	if !res.Pass(gate) {
		// reject the quantized model
	}
}

// Profiling and debugging.
prof, _ := model.ProfileDense(input, rows, cols, out, xgb.PredictOptions{})
ws, _ := model.ProfileWalk(input, xgb.PredictOptions{})
fmt.Println(prof.AvgStepsPerTree, ws.Steps)
fmt.Print(model.DumpText())
dot := model.DumpDOT()
ev, _ := model.ExpectedValue() // requires LoadOptions{KeepStats: true}
```

`xgb.Load*` failures return `*xgb.LoadError` (unwrap with `errors.As`) exposing `Format`, `Level`, `Op`, `Path` and an actionable `Hint`; `xgb.SupportTable()` lists format support levels. `model.TreeStats()` reports per-tree depth/node/leaf counts used by `cmd/xgb-inspect`.

Labeled model comparison with paired bootstrap:

```sh
go run ./cmd/compare -models base.json,candidate.json -data eval.csv -metric logloss -bootstrap 200
```

`cmd/compare` expects a dense CSV/TSV with a numeric label column (last column by default; override with `-label-col`) and reports metric values plus bootstrap mean delta, 95% CI, win rate and p-value (`-json` for machine-readable output).

## Documentation

Documentation is hosted on godoc ([link](https://godoc.org/github.com/llgoer/boostree)).
Additional usage examples live in [ensemble_test.go](ensemble_test.go),
[xgb/model_test.go](xgb/model_test.go) and `deepfm/deepfm_test.go`.

DeepFM test scripts (no project configuration or external services required):
- `python testscripts/deepfm_train_export.py`: train a small synthetic DeepFM, export two-input/single-input ONNX and verify against ONNX Runtime.
- `python testscripts/deepfm_smoke_test.py`: end-to-end comparison of the Go `deepfm` package (batch, `PredictOne`, Platt) against ONNX Runtime.
- `python deepfm/testdata/gen_fixtures.py`: regenerate the Go test fixtures and golden outputs.
- `python deepfm/testdata/gen_extra_ops.py`: regenerate the extended-operator fixtures (`extra_*.onnx`, `extra_ops.json`) and ONNX Runtime golden outputs.

Command-line tools:
- `go run ./cmd/xgb-inspect [-json] [-per-tree] [-importance weight|total_gain|gain|total_cover|cover] [-keep-stats] model.{json,ubj,onnx}`: inspect format, metadata, `best_iteration`, output/feature contracts, warnings, tree depth/node/leaf stats, feature importance and support status (support fields come from `xgb.ProbeBytesWithOptions`).
- `go run ./cmd/compare -models M1,M2[,...] -data eval.csv [-metric auc|logloss|rmse|mae|accuracy|mlogloss|brier] [-bootstrap 200] [-json]`: labeled evaluation with paired bootstrap.
- `go run ./cmd/verify -model model.onnx -data features.tsv -ref reference.txt [-raw] [-tol 1e-5]`: compare predictions against ONNX Runtime / Python reference output.
- `go run ./cmd/xgb-convert -in model.onnx -out model.xgb.json -verify -data golden.tsv`: convert between ONNX tree ensembles and XGBoost JSON (`-to xgbjson|onnx`, default inferred from `-out`) and verify prediction parity on a sample dataset.

## Compatibility

Legacy compatibility results are recorded in [compatibility.md](compatibility.md).
See [docs/compatibility-matrix.md](docs/compatibility-matrix.md) for the consolidated support matrix, ONNX support list and cross-format semantic differences.
API changes and backward-compatibility notes live in [NOTES.md](NOTES.md).

Modern XGBoost semantics are aligned with XGBoost 3.x (prob-to-margin
conversion, strict `<` numerical splits, missing value routing, categorical
decisions, `iteration_indptr` handling and objective transforms).

**Cross-format caveat:** loading the same trained model from native JSON/UBJSON vs ONNX can differ in the default iteration range (native models may default to `best_iteration+1`, while ONNX usually has no such attribute and uses all iterations). `base_score` storage conventions in XGBoost 1.x vs 2.x/3.x and DART / `num_parallel_tree` representation in ONNX can also differ. For shadow comparisons, set `PredictOptions{AllIterations: true}` / `IterationEnd` explicitly, or load native models with `LoadOptions.IgnoreBestIteration: true`.

## Benchmark

Historical benchmark numbers from the original library are kept below for
reference. Batch predictions (~1000 rows) on a 2017 MacBook Pro. C API
implementations were called through Python bindings; Go benchmarks use
`go test -bench`. See [benchmark](benchmark) and [testdata/README.md](testdata/README.md).

Single thread:

| Test Case | Features | Trees | Batch size | C API | Boostree |
|-----------|----------|-------|------------|-------|-----------|
| LightGBM MS LTR | 137 | 500 | 1000 | 49ms | 51ms |
| LightGBM Higgs | 28 | 500 | 1000 | 50ms | 50ms |
| LightGBM KDD Cup 99* | 41 | 1200 | 1000 | 70ms | 85ms |
| XGBoost Higgs | 28 | 500 | 1000 | 44ms | 50ms |

4 threads:

| Test Case | Features | Trees | Batch size | C API | Boostree |
|-----------|----------|-------|------------|-------|-----------|
| LightGBM MS LTR | 137 | 500 | 1000 | 14ms | 14ms |
| LightGBM Higgs | 28 | 500 | 1000 | 14ms | 14ms |
| LightGBM KDD Cup 99* | 41 | 1200 | 1000 | 19ms | 24ms |
| XGBoost Higgs | 28 | 500 | 1000 | ? | 14ms |

## Limitations

- LightGBM transformations cover every LightGBM 4.7.0 objective output transform:
  - regression objectives: `regression`, `regression_l1`, `huber`, `fair`, `poisson`, `quantile`, `mape`, `gamma`, `tweedie` (including the `sqrt` flag and exponential link);
  - classification objectives: `binary` (`sigmoid` parameter), `multiclass`/`softmax`, `multiclassova`/`ova` (`num_class`, `sigmoid`);
  - cross entropy: `cross_entropy`/`xentropy`, `cross_entropy_lambda`/`xentlambda`;
  - ranking and custom: `lambdarank`, `rank_xendcg`, and `custom` output raw scores;
  - `average_output` (random forest) and `loadTransformation=false` always output raw scores. See `docs/LightGBM-4.7.0-transform-support-design.md` for the full list.
- `PredictContribs`/`PredictInteractions` use XGBoost 3.5's
  `QuadratureTreeSHAP` (8-point Gauss-Legendre rule, exact up to 16 distinct
  features per path) and support scalar, multi-class, DART and vector-leaf
  (multi-target) trees. `ApproxContribs` remains scalar-only, matching XGBoost
  3.5 which rejects approximate contributions for multi-target trees.
- `PredictContribs`/`PredictInteractions` and gain/cover importance require
  `LoadOptions{KeepStats: true}`; prediction-only loads stay low-memory and only
  decode `sum_hessian`/`loss_changes` (or non-vector `base_weights`) when needed.
- Legacy XGBoost multiple-inputs-outputs and multithreaded predictions have the
  same caveats as the original implementation.
- Non-NaN missing-value sentinels must be converted to `NaN` by the caller
  before prediction.
- ONNX import supports a single `TreeEnsemble`, `TreeEnsembleClassifier` or `TreeEnsembleRegressor` node. Numeric branch modes `LEAF` / `BRANCH_LT` / `BRANCH_LEQ` / `BRANCH_GT` / `BRANCH_GTE` / `BRANCH_EQ` / `BRANCH_NEQ` and `TreeEnsemble` `BRANCH_MEMBER` are supported; `post_transform` supports `NONE` / `LOGISTIC` / `SOFTMAX` (`TreeEnsemble` integer codes follow ONNX Runtime: `1=LOGISTIC`, `2=SOFTMAX`); `aggregate_function` supports `SUM` / `AVERAGE` (`MIN` / `MAX` are rejected). `*_as_tensor` attribute variants and `Identity` / `Cast` / `ZipMap` / single-input `Concat` wrapper nodes are accepted. Multi-input `Concat`, unknown wrapper nodes, unknown node modes, `MIN`/`MAX` aggregation and `PROBIT` / `SOFTMAX_ZERO` post transforms are rejected with the concrete `op_type` / node name / attribute name.
- Cross-format default behavior: native XGBoost JSON/UBJSON with `best_iteration` defaults to `best_iteration+1`; ONNX usually has no such attribute and uses all iterations. Fix behavior with `LoadOptions.IgnoreBestIteration` or `PredictOptions.AllIterations` / `IterationEnd`. See `docs/compatibility-matrix.md` for `base_score` (XGBoost 1.x vs 2.x/3.x) and DART / `num_parallel_tree` differences.
- ONNX models do not contain training statistics, so TreeSHAP and gain/cover
  importance return an error for them (weight importance still works).
- Trees with categorical splits, non-`<` ONNX comparison operators or
  unsupported thresholds fall back to the scalar tree walker instead of the
  compact lockstep kernel.
- `FeatureImportance` sums node statistics over all loaded trees without DART
  tree weights, matching sequoia-boost's accounting.
- CSR input requires `indptr` to start at 0, be monotonic, and satisfy
  `indptr[rows] == len(values)`; duplicate columns use the first occurrence.
- scikit-learn models require numeric categorical values (strings/objects are
  rejected); custom `init_` predictors, custom losses, pipelines and arbitrary
  Python preprocessors are unsupported and return explicit errors. Categorical
  inference uses the pickled `OrdinalEncoder` categories.
- DeepFM inference supports ONNX models whose graphs stay within the documented
  operator subset: `Gather` / `GatherElements`, `Concat`, `Reshape` / `Shape` /
  `Slice` / `Squeeze` / `Unsqueeze` / `Flatten` / `Transpose` / `Expand` / `Tile`,
  `Split`, elementwise `Add` / `Sub` / `Mul` / `Div` / `Pow` / `Min` / `Max`,
  `Clip`, `ReduceSum` / `ReduceMean`, `Softmax` / `LogSoftmax`, `MatMul`,
  `Gemm`, eval-mode `BatchNormalization` / `Dropout`, `Relu` / `Sigmoid` /
  `Tanh` / `LeakyRelu` / `Gelu` / `Erf` / `HardSwish` / `Swish` / `Mish` /
  `Softplus`, `LayerNormalization`, `Identity` / `Cast` / `Constant`. Models must
  have exactly one float32 output. Training-mode `BatchNormalization` / `Dropout`,
  control flow, custom domains, external data, `Where`, `ConstantOfShape` and
  `ReduceProd`/`ReduceMax`/`ReduceMin` are rejected with the concrete node name.
  `.pt` checkpoints are not loaded directly; export to ONNX first. Platt
  parameters are not embedded in the ONNX graph and must be applied via
  `deepfm.ApplyPlatt`, `deepfm.PlattParams` or `OutputSpec.CalibrateInPlace`.
- `xgb.LoadError` and support levels apply to the `xgb` package (root loaders pass through `*xgb.LoadError` for modern JSON/UBJSON/ONNX models; legacy binary errors remain plain errors).
- Export boundaries: `ExportONNX` supports scalar numeric trees for identity/`binary:logitraw`, logistic (`binary:logistic` / `reg:logistic`) and softmax objectives; gblinear, vector-leaf, categorical/membership splits and nonlinear objectives (exponential, hinge, squaredlog1p, quantile/expectile) are rejected. `ExportXGBoostJSON` rejects vector-leaf trees, `split_type=2` membership sets and comparison operators other than `<`/`<=` (and rewrites `<=` thresholds to strict `<` via nextafter).
- Threshold quantization rounds numeric thresholds to `levels+1` affine levels per feature and stores dequantized float32 values; leaf values are untouched and categorical/EQ/NE nodes are skipped. In the current compact arena layout this does not reduce memory footprint, so use the parity gate to validate any accuracy tradeoff.
- `cmd/compare` currently supports single-output metrics for `auc`/`logloss`/`rmse`/`mae`/`brier`, multiclass probabilities for `mlogloss`/`accuracy`, and binary `accuracy`; regression `accuracy` and multi-output regression metrics are rejected.

## Contact

64703666(at)qq.com

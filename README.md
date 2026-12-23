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

The repository contains two APIs:

- The root package `boostree` keeps the long-standing unified `Ensemble` API for
  LightGBM, legacy XGBoost binary, scikit-learn pickle and modern XGBoost models.
  Loading functions automatically detect XGBoost JSON/UBJSON models.
- The `xgb` package provides a focused, `float32`-native runtime for modern
  XGBoost models (XGBoost 1.6+/2.x/3.x JSON and UBJSON).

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
- ONNX legacy import (`xgb` package and root auto-detection):
  - `OnnxMLTools` / XGBoost `TreeEnsembleClassifier` models
  - binary logistic and multiclass softmax
  - `LEAF`, `BRANCH_LT`, `BRANCH_LEQ`, `BRANCH_GT`, `BRANCH_GTE`,
    `BRANCH_EQ` and `BRANCH_NEQ` nodes, missing-value branch tracking;
    unknown node modes are rejected before tree construction
  - pure Go protobuf parsing, no ONNX Runtime dependency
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

For XGBoost models, `boostree.XGEnsembleFromFile` accepts both legacy binary
models and modern JSON/UBJSON models. The loader detects the format from the file
contents.

### Modern XGBoost API

```go
package main

import (
	"fmt"

	"github.com/llgoer/boostree/xgb"
)

func main() {
	model, err := xgb.Load("model.json") // .json or .ubj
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

`xgb.Model.Predict` applies the model objective transform by default
(`binary:logistic` returns one positive-class probability per row). When the
model has a `best_iteration` attribute, the default iteration range is
`best_iteration+1`, matching the XGBoost sklearn wrapper. Use
`PredictOptions{AllIterations: true}` or `IterationEnd` to override it, and
`PredictOptions{OutputMargin: true}` to obtain raw margins.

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

## Documentation

Documentation is hosted on godoc ([link](https://godoc.org/github.com/llgoer/boostree)).
Additional usage examples live in [ensemble_test.go](ensemble_test.go) and
`xgb/model_test.go`.

## Compatibility

Legacy compatibility results are recorded in [compatibility.md](compatibility.md).
See [NOTES.md](NOTES.md) for API changes and backward-compatibility notes.

Modern XGBoost semantics are aligned with the XGBoost 3.x source in
`docs/xgboost` (prob-to-margin conversion, strict `<` numerical splits, missing
value routing, categorical decisions, `iteration_indptr` handling and objective
transforms).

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
- ONNX import currently supports a single `TreeEnsembleClassifier` node with
  `LEAF` / `BRANCH_LT` / `BRANCH_LEQ` / `BRANCH_GT` / `BRANCH_GTE` /
  `BRANCH_EQ` / `BRANCH_NEQ` nodes and `LOGISTIC` / `SOFTMAX` / `NONE` post
  transforms. Tensor-backed attribute variants (`*_as_tensor`) and unknown node
  modes are rejected; use native XGBoost JSON/UBJSON for new models.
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

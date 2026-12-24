package boostree

import (
	"bufio"
	"bytes"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/llgoer/boostree/transformation"
)

const nativeLogisticJSON = `{
  "version": [1, 7, 0],
  "learner": {
    "learner_model_param": {"base_score": "0.2", "num_feature": "1", "num_class": "0", "num_target": "1"},
    "objective": {"name": "binary:logistic"},
    "gradient_booster": {"name": "gbtree", "model": {
      "gbtree_model_param": {"num_trees": "1", "num_parallel_tree": "1"},
      "trees": [{
        "tree_param": {"num_nodes": "1", "num_roots": "1", "size_leaf_vector": "0"},
        "left_children": [-1], "right_children": [-1], "parents": [-1],
        "split_indices": [0], "split_conditions": [0.5], "default_left": [0],
        "base_weights": [0], "loss_changes": [0], "sum_hessian": [0], "split_type": [0]
      }],
      "tree_info": [0],
      "iteration_indptr": [0, 1]
    }}
  }
}`

const nativeMultiClassJSON = `{
  "version": [1, 7, 0],
  "learner": {
    "learner_model_param": {"base_score": "0", "num_feature": "1", "num_class": "3", "num_target": "1"},
    "objective": {"name": "multi:softprob"},
    "gradient_booster": {"name": "gbtree", "model": {
      "gbtree_model_param": {"num_trees": "3", "num_parallel_tree": "1"},
      "trees": [
        {"tree_param": {"num_nodes": "1", "num_roots": "1", "size_leaf_vector": "0"},
         "left_children": [-1], "right_children": [-1], "parents": [-1],
         "split_indices": [0], "split_conditions": [1.0], "default_left": [0],
         "base_weights": [0], "loss_changes": [0], "sum_hessian": [0], "split_type": [0]},
        {"tree_param": {"num_nodes": "1", "num_roots": "1", "size_leaf_vector": "0"},
         "left_children": [-1], "right_children": [-1], "parents": [-1],
         "split_indices": [0], "split_conditions": [2.0], "default_left": [0],
         "base_weights": [0], "loss_changes": [0], "sum_hessian": [0], "split_type": [0]},
        {"tree_param": {"num_nodes": "1", "num_roots": "1", "size_leaf_vector": "0"},
         "left_children": [-1], "right_children": [-1], "parents": [-1],
         "split_indices": [0], "split_conditions": [0.0], "default_left": [0],
         "base_weights": [0], "loss_changes": [0], "sum_hessian": [0], "split_type": [0]}
      ],
      "tree_info": [0, 1, 2],
      "iteration_indptr": [0, 3]
    }}
  }
}`

const nativeBestIterationJSON = `{
  "version": [1, 7, 0],
  "learner": {
    "learner_model_param": {"base_score": "0", "num_feature": "1", "num_class": "0", "num_target": "1"},
    "objective": {"name": "reg:squarederror"},
    "gradient_booster": {"name": "gbtree", "model": {
      "gbtree_model_param": {"num_trees": "2", "num_parallel_tree": "1"},
      "trees": [
        {"tree_param": {"num_nodes": "1", "num_roots": "1", "size_leaf_vector": "0"},
         "left_children": [-1], "right_children": [-1], "parents": [-1],
         "split_indices": [0], "split_conditions": [1.0], "default_left": [0],
         "base_weights": [0], "loss_changes": [0], "sum_hessian": [0], "split_type": [0]},
        {"tree_param": {"num_nodes": "1", "num_roots": "1", "size_leaf_vector": "0"},
         "left_children": [-1], "right_children": [-1], "parents": [-1],
         "split_indices": [0], "split_conditions": [2.0], "default_left": [0],
         "base_weights": [0], "loss_changes": [0], "sum_hessian": [0], "split_type": [0]}
      ],
      "tree_info": [0, 0],
      "iteration_indptr": [0, 1, 2]
    }},
    "attributes": {"best_iteration": "0"}
  }
}`

func sigmoidRef(x float64) float64 { return 1.0 / (1.0 + math.Exp(-x)) }

func TestXGEnsembleModernJSON(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model.json")
	if err := os.WriteFile(path, []byte(nativeLogisticJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	model, err := XGEnsembleFromFile(path, true)
	if err != nil {
		t.Fatal(err)
	}
	if model.Name() != "xgboost.gbtree" {
		t.Fatalf("Name=%q", model.Name())
	}
	if model.NFeatures() != 1 {
		t.Fatalf("NFeatures=%d (single-feature model must report 1)", model.NFeatures())
	}
	if model.NOutputGroups() != 1 || model.NRawOutputGroups() != 1 || model.NEstimators() != 1 {
		t.Fatalf("groups=%d raw=%d estimators=%d", model.NOutputGroups(), model.NRawOutputGroups(), model.NEstimators())
	}
	if got := model.Transformation().Type(); got != transformation.Logistic {
		t.Fatalf("Transformation=%v", got)
	}
	if leaves := model.NLeaves(); len(leaves) != 1 || leaves[0] != 1 {
		t.Fatalf("NLeaves=%v", leaves)
	}
	rawWant := math.Log(0.2/(1-0.2)) + 0.5
	probWant := sigmoidRef(rawWant)
	if got := model.PredictSingle([]float64{42}, 0); math.Abs(got-probWant) > 1e-6 {
		t.Fatalf("PredictSingle=%v want %v", got, probWant)
	}
	preds := make([]float64, 2)
	if err := model.PredictDense([]float64{0, 1}, 2, 1, preds, 0, 2); err != nil {
		t.Fatal(err)
	}
	for i := range preds {
		if math.Abs(preds[i]-probWant) > 1e-6 {
			t.Fatalf("PredictDense[%d]=%v want %v", i, preds[i], probWant)
		}
	}

	// Raw model returns margin including logit(base_score).
	rawModel, err := XGEnsembleFromFile(path, false)
	if err != nil {
		t.Fatal(err)
	}
	if got := rawModel.PredictSingle([]float64{0}, 0); math.Abs(got-rawWant) > 1e-6 {
		t.Fatalf("raw PredictSingle=%v want %v", got, rawWant)
	}
	if got := model.EnsembleWithRawPredictions().PredictSingle([]float64{0}, 0); math.Abs(got-rawWant) > 1e-6 {
		t.Fatalf("EnsembleWithRawPredictions=%v want %v", got, rawWant)
	}
	if model.XGBModel() == nil || rawModel.XGBModel() == nil {
		t.Fatal("XGBModel() should expose the underlying xgb.Model")
	}

	// Reader path auto-detects modern JSON too.
	readerModel, err := XGEnsembleFromReader(bufio.NewReader(bytes.NewBufferString(nativeLogisticJSON)), true)
	if err != nil {
		t.Fatal(err)
	}
	if got := readerModel.PredictSingle([]float64{0}, 0); math.Abs(got-probWant) > 1e-6 {
		t.Fatalf("reader PredictSingle=%v want %v", got, probWant)
	}
}

func TestXGEnsembleModernMultiClass(t *testing.T) {
	model, err := XGEnsembleFromReader(bufio.NewReader(strings.NewReader(nativeMultiClassJSON)), true)
	if err != nil {
		t.Fatal(err)
	}
	if model.NOutputGroups() != 3 || model.NRawOutputGroups() != 3 {
		t.Fatalf("groups=%d raw=%d", model.NOutputGroups(), model.NRawOutputGroups())
	}
	preds := make([]float64, 3)
	if err := model.PredictDense([]float64{0}, 1, 1, preds, 0, 1); err != nil {
		t.Fatal(err)
	}
	e := []float64{math.Exp(1), math.Exp(2), 1}
	sum := e[0] + e[1] + e[2]
	for i := range preds {
		if math.Abs(preds[i]-e[i]/sum) > 1e-6 {
			t.Fatalf("preds[%d]=%v want %v", i, preds[i], e[i]/sum)
		}
	}
	raw := make([]float64, 3)
	if err := model.EnsembleWithRawPredictions().PredictDense([]float64{0}, 1, 1, raw, 0, 1); err != nil {
		t.Fatal(err)
	}
	wantRaw := []float64{1, 2, 0}
	for i := range raw {
		if math.Abs(raw[i]-wantRaw[i]) > 1e-6 {
			t.Fatalf("raw[%d]=%v want %v", i, raw[i], wantRaw[i])
		}
	}
}

func TestXGEnsembleModernBatchFastPath(t *testing.T) {
	rawModel, err := XGEnsembleFromReader(bufio.NewReader(strings.NewReader(nativeLogisticJSON)), false)
	if err != nil {
		t.Fatal(err)
	}
	model, err := XGEnsembleFromReader(bufio.NewReader(strings.NewReader(nativeLogisticJSON)), true)
	if err != nil {
		t.Fatal(err)
	}
	const rows = 40
	const cols = 2 // extra column must be ignored, matching legacy PredictDense semantics
	dense := make([]float64, rows*cols)
	indptr := make([]int, rows+1)
	var csrCols []int
	var csrVals []float64
	for r := 0; r < rows; r++ {
		v := float64(r % 2)
		dense[r*cols] = v
		dense[r*cols+1] = float64(r)
		indptr[r] = len(csrCols)
		// Leave odd rows empty to exercise missing-value handling too.
		if r%2 == 1 {
			csrCols = append(csrCols, 0)
			csrVals = append(csrVals, v)
		}
	}
	indptr[rows] = len(csrCols)

	rawDense := make([]float64, rows)
	if err := rawModel.PredictDense(dense, rows, cols, rawDense, 0, 4); err != nil {
		t.Fatal(err)
	}
	rawCSR := make([]float64, rows)
	if err := rawModel.PredictCSR(indptr, csrCols, csrVals, rawCSR, 0, 4); err != nil {
		t.Fatal(err)
	}
	rawWant := math.Log(0.2/(1-0.2)) + 0.5
	for r := 0; r < rows; r++ {
		if math.Abs(rawDense[r]-rawWant) > 1e-6 {
			t.Fatalf("rawDense[%d]=%v want %v", r, rawDense[r], rawWant)
		}
		if math.Abs(rawCSR[r]-rawWant) > 1e-6 {
			t.Fatalf("rawCSR[%d]=%v want %v", r, rawCSR[r], rawWant)
		}
	}

	preds := make([]float64, rows)
	if err := model.PredictDense(dense, rows, cols, preds, 0, 4); err != nil {
		t.Fatal(err)
	}
	predsCSR := make([]float64, rows)
	if err := model.PredictCSR(indptr, csrCols, csrVals, predsCSR, 0, 4); err != nil {
		t.Fatal(err)
	}
	wantProb := sigmoidRef(rawWant)
	for r := 0; r < rows; r++ {
		if math.Abs(preds[r]-wantProb) > 1e-6 {
			t.Fatalf("preds[%d]=%v want %v", r, preds[r], wantProb)
		}
		if math.Abs(predsCSR[r]-wantProb) > 1e-6 {
			t.Fatalf("predsCSR[%d]=%v want %v", r, predsCSR[r], wantProb)
		}
	}
}

func TestNativeEnsembleBestIterationDefault(t *testing.T) {
	model, err := XGEnsembleFromReader(bufio.NewReader(strings.NewReader(nativeBestIterationJSON)), true)
	if err != nil {
		t.Fatal(err)
	}
	if model.NEstimators() != 1 {
		t.Fatalf("NEstimators=%d want 1 (best_iteration+1)", model.NEstimators())
	}
	if got := model.PredictSingle([]float64{0}, 0); math.Abs(got-1.0) > 1e-6 {
		t.Fatalf("PredictSingle=%v want 1", got)
	}
	native := model.XGBModel()
	if native == nil {
		t.Fatal("missing native model")
	}
	if best, ok := native.BestIteration(); !ok || best != 0 {
		t.Fatalf("BestIteration=(%d,%v)", best, ok)
	}
}

func TestLGTreeStrictLessAndCategoricalNaN(t *testing.T) {
	makeTree := func(strict bool) *lgTree {
		node := numericalNode(0, missingNan, 1.0, defaultLeft)
		node.Flags |= leftLeaf | rightLeaf
		node.Left = 0
		node.Right = 1
		return &lgTree{
			nodes:      []lgNode{node},
			leafValues: []float64{10, 20},
			strictLess: strict,
		}
	}

	xgbTree := makeTree(true)
	if got, _ := xgbTree.predict([]float64{1.0}); got != 20 {
		t.Fatalf("XGBoost strict '<' prediction=%v want 20", got)
	}
	if got, _ := xgbTree.predict([]float64{0.999}); got != 10 {
		t.Fatalf("XGBoost '<' prediction=%v want 10", got)
	}
	if got, _ := xgbTree.predict([]float64{math.NaN()}); got != 10 {
		t.Fatalf("XGBoost NaN default_left prediction=%v want 10", got)
	}

	lgbTree := makeTree(false)
	if got, _ := lgbTree.predict([]float64{1.0}); got != 10 {
		t.Fatalf("LightGBM '<=' prediction=%v want 10", got)
	}

	catNode := categoricalNode(0, missingNan, 0, catOneHot)
	catTree := &lgTree{nodes: []lgNode{catNode}}
	if catTree.decision(&catTree.nodes[0], math.NaN()) {
		t.Fatal("categorical NaN with missingNan must not match category 0")
	}
	catNodeZero := categoricalNode(0, 0, 0, catOneHot)
	catTreeZero := &lgTree{nodes: []lgNode{catNodeZero}}
	if !catTreeZero.decision(&catTreeZero.nodes[0], math.NaN()) {
		t.Fatal("categorical NaN without missingNan is treated as category 0")
	}
}

func TestXGEnsembleModernONNXRegressor(t *testing.T) {
	path := filepath.Join("xgb", "testdata", "onnx_regressor_multi.onnx")
	model, err := XGEnsembleFromFile(path, false)
	if err != nil {
		t.Fatal(err)
	}
	if model.Name() != "xgboost.gbtree" || model.NFeatures() != 1 || model.NOutputGroups() != 2 {
		t.Fatalf("unexpected metadata: name=%s features=%d groups=%d",
			model.Name(), model.NFeatures(), model.NOutputGroups())
	}
	inputs := []float64{0, 1, math.NaN()}
	out := make([]float64, 3*2)
	if err := model.PredictDense(inputs, 3, 1, out, 0, 1); err != nil {
		t.Fatal(err)
	}
	want := []float64{11, 22, 13, 24, 13, 24}
	for i := range want {
		if math.Abs(out[i]-want[i]) > 1e-6 {
			t.Fatalf("PredictDense[%d]=%v want %v", i, out[i], want[i])
		}
	}
}

func TestXGEnsembleModernONNX(t *testing.T) {
	path := filepath.Join("xgb", "testdata", "onnx_binary.onnx")
	model, err := XGEnsembleFromFile(path, true)
	if err != nil {
		t.Fatal(err)
	}
	if model.Name() != "xgboost.gbtree" || model.NFeatures() != 2 ||
		model.NOutputGroups() != 1 || model.NEstimators() != 2 {
		t.Fatalf("unexpected metadata: name=%s features=%d groups=%d estimators=%d",
			model.Name(), model.NFeatures(), model.NOutputGroups(), model.NEstimators())
	}
	if leaves := model.NLeaves(); len(leaves) != 2 || leaves[0] != 2 || leaves[1] != 1 {
		t.Fatalf("NLeaves=%v", leaves)
	}

	inputs := []float64{1.0, 9, 1.5, 9, math.NaN(), 9}
	preds := make([]float64, 3)
	if err := model.PredictDense(inputs, 3, 2, preds, 0, 1); err != nil {
		t.Fatal(err)
	}
	rawWant := []float64{0.95, -0.05, 0.95}
	for i := range preds {
		want := sigmoidRef(rawWant[i])
		if math.Abs(preds[i]-want) > 1e-6 {
			t.Fatalf("preds[%d]=%v want %v", i, preds[i], want)
		}
	}

	rawModel, err := XGEnsembleFromFile(path, false)
	if err != nil {
		t.Fatal(err)
	}
	raw := make([]float64, 3)
	if err := rawModel.PredictDense(inputs, 3, 2, raw, 0, 1); err != nil {
		t.Fatal(err)
	}
	for i := range raw {
		if math.Abs(raw[i]-rawWant[i]) > 1e-6 {
			t.Fatalf("raw[%d]=%v want %v", i, raw[i], rawWant[i])
		}
	}
	if model.XGBModel() == nil {
		t.Fatal("XGBModel() should expose the parsed ONNX model")
	}

	// XGBLinear loader must reject a classifier ONNX model clearly.
	reader, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()
	if _, err := XGBLinearFromReader(bufio.NewReader(reader), true); err == nil {
		t.Fatal("expected XGBLinearFromReader to reject classifier model")
	}
}

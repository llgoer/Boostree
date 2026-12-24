package xgb

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestONNXBinaryClassifierFixture(t *testing.T) {
	path := filepath.Join("testdata", "onnx_binary.onnx")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	format, err := DetectFormat(data)
	if err != nil {
		t.Fatal(err)
	}
	if format != FormatONNX {
		t.Fatalf("DetectFormat=%v want FormatONNX", format)
	}

	m, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if m.NumFeatures() != 2 || m.OutputGroups() != 1 || m.NumClasses() != 0 ||
		m.NumIterations() != 2 || m.NumTrees() != 2 || m.ObjectiveName() != "binary:logistic" {
		t.Fatalf("unexpected metadata: %s features=%d groups=%d classes=%d iterations=%d trees=%d objective=%s",
			m, m.NumFeatures(), m.OutputGroups(), m.NumClasses(), m.NumIterations(), m.NumTrees(), m.ObjectiveName())
	}
	if m.Attributes["onnx_post_transform"] != "LOGISTIC" {
		t.Fatalf("attributes=%v", m.Attributes)
	}

	rows := 3
	input := []float32{1.0, 9, 1.5, 9, float32(math.NaN()), 9}
	raw := make([]float32, rows)
	if err := m.PredictRaw(input, rows, 2, raw, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	wantRaw := []float32{0.95, -0.05, 0.95}
	for i := range wantRaw {
		approx(t, float64(raw[i]), float64(wantRaw[i]), 1e-6, "onnx raw")
	}
	prob := make([]float32, rows)
	if err := m.Predict(input, rows, 2, prob, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	for i := range prob {
		approx(t, float64(prob[i]), float64(sigmoid32(wantRaw[i])), 1e-6, "onnx prob")
	}

	// LoadONNXBytes and explicit reader format go through the same path.
	m2, err := LoadONNXBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	if m2.NumFeatures() != m.NumFeatures() {
		t.Fatalf("LoadONNXBytes features=%d", m2.NumFeatures())
	}
	m3, err := LoadReader(bytes.NewReader(data), FormatONNX)
	if err != nil {
		t.Fatal(err)
	}
	if m3.OutputGroups() != 1 {
		t.Fatalf("LoadReader ONNX groups=%d", m3.OutputGroups())
	}
}

func TestONNXMultiClassFixture(t *testing.T) {
	m, err := LoadONNX(filepath.Join("testdata", "onnx_multiclass.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	if m.NumFeatures() != 2 || m.OutputGroups() != 3 || m.NumClasses() != 3 ||
		m.NumIterations() != 1 || m.ObjectiveName() != "multi:softprob" {
		t.Fatalf("unexpected metadata: %s groups=%d classes=%d iterations=%d objective=%s",
			m, m.OutputGroups(), m.NumClasses(), m.NumIterations(), m.ObjectiveName())
	}
	raw := make([]float32, 3)
	if err := m.PredictRaw([]float32{5, 6}, 1, 2, raw, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	wantRaw := []float32{1.1, 2.2, 0.3}
	for i := range wantRaw {
		approx(t, float64(raw[i]), float64(wantRaw[i]), 1e-6, "onnx multi raw")
	}
	prob := make([]float32, 3)
	if err := m.Predict([]float32{5, 6}, 1, 2, prob, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	e := []float64{math.Exp(1.1), math.Exp(2.2), math.Exp(0.3)}
	sum := e[0] + e[1] + e[2]
	for i := range prob {
		approx(t, float64(prob[i]), e[i]/sum, 1e-6, "onnx multi softmax")
	}
}

func TestONNXBranchModes(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("testdata", "onnx_branch_modes.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	m, err := LoadONNXBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	if m.NumFeatures() != 5 || m.NumTrees() != 5 || m.OutputGroups() != 1 || m.NumIterations() != 5 {
		t.Fatalf("unexpected metadata: %s features=%d trees=%d groups=%d iterations=%d",
			m, m.NumFeatures(), m.NumTrees(), m.OutputGroups(), m.NumIterations())
	}
	input := []float32{
		2, 2, 2, 2, 2,
		1, 1, 1, 1, 1,
		2.5, 2.5, 2.5, 2.5, 2.5,
		float32(math.NaN()), float32(math.NaN()), float32(math.NaN()), float32(math.NaN()), float32(math.NaN()),
	}
	raw := make([]float32, 4)
	if err := m.PredictRaw(input, 4, 5, raw, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	// ORT evaluates NaN != threshold as true for BRANCH_NEQ, so the last row
	// sums to 2 (EQ with missing_tracks_true=1 plus NEQ).
	compareFloatSlices(t, raw, []float32{3, 2, 3, 2}, 1e-6, "onnx branch modes raw")

	// Unknown node modes must be rejected before any tree is built.
	bad := bytes.Replace(data, []byte("BRANCH_EQ"), []byte("BRANCH_XX"), 1)
	if bytes.Equal(bad, data) {
		t.Fatal("fixture does not contain BRANCH_EQ")
	}
	if _, err := LoadONNXBytes(bad); err == nil || !strings.Contains(err.Error(), "unsupported ONNX node mode") {
		t.Fatalf("expected unsupported node mode error, got %v", err)
	}
}

func TestONNXCategoricalXGBoostConversion(t *testing.T) {
	// Produced by onnxmltools.convert_xgboost on a 3-round categorical
	// XGBoost 2.1.4 model; onnxmltools emits BRANCH_EQ chains for categories.
	m, err := LoadONNX(filepath.Join("testdata", "onnx_categorical.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	if m.NumFeatures() != 3 || m.NumTrees() != 3 || m.OutputGroups() != 1 {
		t.Fatalf("unexpected metadata: %s features=%d trees=%d groups=%d", m, m.NumFeatures(), m.NumTrees(), m.OutputGroups())
	}
	input := []float32{
		5.0, -0.10891472548246384, 2.0,
		3.0, -0.8037318587303162, 1.0,
		3.0, 1.0801633596420288, 1.0,
		1.0, -0.2887665033340454, 0.0,
		1.0, 0.08347535878419876, 1.0,
		0.0, -0.8496059775352478, 2.0,
	}
	want := []float32{0.1165016, 0.1330002, 0.9015678, 0.1165016, 0.6322652, 0.89113706}
	out := make([]float32, 6)
	if err := m.Predict(input, 6, 3, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, out, want, 1e-6, "onnx categorical xgboost conversion")
}

func TestONNXRegressorFixture(t *testing.T) {
	m, err := LoadONNX(filepath.Join("testdata", "onnx_regressor.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	if m.NumFeatures() != 4 || m.NumTrees() != 5 || m.OutputGroups() != 1 || m.NumTargets() != 1 {
		t.Fatalf("unexpected metadata: %s features=%d trees=%d groups=%d targets=%d",
			m, m.NumFeatures(), m.NumTrees(), m.OutputGroups(), m.NumTargets())
	}
	if m.Attributes["onnx_aggregate_function"] != "SUM" {
		t.Fatalf("attributes=%v", m.Attributes)
	}
	input := []float32{
		0, 0, 0, 0,
		1, 0, 0, 0,
		0, 1, 0, 0,
		1, 1, 1, 1,
	}
	got := make([]float32, 4)
	if err := m.Predict(input, 4, 4, got, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	want := []float32{0.06613529473543167, 0.461443692445755, -0.04730723425745964, 0.3480011522769928}
	compareFloatSlices(t, got, want, 1e-5, "onnx regressor")
}

func TestONNXRegressorMultiTarget(t *testing.T) {
	m, err := LoadONNX(filepath.Join("testdata", "onnx_regressor_multi.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	if m.NumFeatures() != 1 || m.NumTargets() != 2 || m.OutputGroups() != 2 || !m.HasVectorLeaf() {
		t.Fatalf("unexpected metadata: %s targets=%d groups=%d vector=%v", m, m.NumTargets(), m.OutputGroups(), m.HasVectorLeaf())
	}
	input := []float32{0, 1, float32(math.NaN())}
	got := make([]float32, 3*2)
	if err := m.Predict(input, 3, 1, got, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	want := []float32{11, 22, 13, 24, 13, 24}
	compareFloatSlices(t, got, want, 1e-6, "onnx regressor multi")
}

func TestONNXRegressorMultiTargetScalarTrees(t *testing.T) {
	m, err := LoadONNX(filepath.Join("testdata", "onnx_regressor_multi_scalar.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	if m.NumFeatures() != 1 || m.NumTargets() != 2 || m.OutputGroups() != 2 || m.HasVectorLeaf() {
		t.Fatalf("unexpected metadata: %s targets=%d groups=%d vector=%v", m, m.NumTargets(), m.OutputGroups(), m.HasVectorLeaf())
	}
	got := make([]float32, 4)
	if err := m.Predict([]float32{0, 1}, 2, 1, got, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, got, []float32{14, 27, 15, 28}, 1e-6, "onnx regressor multi scalar")
}

func TestONNXRegressorAverage(t *testing.T) {
	m, err := LoadONNX(filepath.Join("testdata", "onnx_regressor_avg.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	if m.Attributes["onnx_aggregate_function"] != "AVERAGE" {
		t.Fatalf("attributes=%v", m.Attributes)
	}
	got := make([]float32, 1)
	if err := m.Predict([]float32{0}, 1, 1, got, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, got, []float32{13}, 1e-6, "onnx regressor average")
}

func TestONNXWrappedClassifierAndZipMap(t *testing.T) {
	for _, name := range []string{"onnx_classifier_wrapped.onnx", "onnx_classifier_zipmap.onnx"} {
		m, err := LoadONNX(filepath.Join("testdata", name))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if m.NumFeatures() != 2 || m.OutputGroups() != 1 || m.ObjectiveName() != "binary:logistic" {
			t.Fatalf("%s unexpected metadata: %s", name, m)
		}
		input := []float32{1.0, 9, 1.5, 9, float32(math.NaN()), 9}
		got := make([]float32, 3)
		if err := m.Predict(input, 3, 2, got, PredictOptions{}); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		want := []float32{sigmoid32(0.95), sigmoid32(-0.05), sigmoid32(0.95)}
		compareFloatSlices(t, got, want, 1e-6, name)
	}
}

func TestONNXUnsupportedNodeErrorDetails(t *testing.T) {
	_, err := LoadONNX(filepath.Join("testdata", "onnx_regressor_bad_node.onnx"))
	if err == nil {
		t.Fatal("expected unsupported node error")
	}
	for _, want := range []string{"op_type=\"Add\"", "name=\"bad_add\""} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("error %q does not contain %s", err.Error(), want)
		}
	}

	_, err = LoadONNX(filepath.Join("testdata", "onnx_regressor_bad_attr.onnx"))
	if err == nil {
		t.Fatal("expected unsupported tensor attribute error")
	}
	for _, want := range []string{"TreeEnsembleRegressor", "tree_reg", "nodes_values_as_tensor"} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("error %q does not contain %s", err.Error(), want)
		}
	}

	_, err = LoadONNX(filepath.Join("testdata", "onnx_regressor_bad_post.onnx"))
	if err == nil {
		t.Fatal("expected unsupported post_transform error")
	}
	for _, want := range []string{"tree_reg_post", "PROBIT"} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("error %q does not contain %s", err.Error(), want)
		}
	}

	_, err = LoadONNX(filepath.Join("testdata", "onnx_regressor_bad_concat.onnx"))
	if err == nil {
		t.Fatal("expected unsupported multi-input Concat error")
	}
	for _, want := range []string{"op_type=\"Concat\"", "name=\"bad_concat\"", "2 inputs"} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("error %q does not contain %s", err.Error(), want)
		}
	}
}

func TestONNXTensorAttributes(t *testing.T) {
	reg, err := LoadONNX(filepath.Join("testdata", "onnx_regressor_tensor_attrs.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	if reg.NumFeatures() != 4 || reg.NumTrees() != 5 || reg.OutputGroups() != 1 {
		t.Fatalf("unexpected regressor metadata: %s", reg)
	}
	in := []float32{0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1}
	got := make([]float32, 4)
	if err := reg.Predict(in, 4, 4, got, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	want := []float32{0.06613529473543167, 0.461443692445755, -0.04730723425745964, 0.3480011522769928}
	compareFloatSlices(t, got, want, 1e-5, "onnx regressor tensor attrs")

	clf, err := LoadONNX(filepath.Join("testdata", "onnx_classifier_tensor_attrs.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	if clf.NumFeatures() != 2 || clf.OutputGroups() != 1 || clf.ObjectiveName() != "binary:logistic" {
		t.Fatalf("unexpected classifier metadata: %s", clf)
	}
	clfIn := []float32{1, 9, 1.5, 9, float32(math.NaN()), 9}
	clfGot := make([]float32, 3)
	if err := clf.Predict(clfIn, 3, 2, clfGot, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	// ORT probabilities second column (positive class).
	clfWant := []float32{0.7211151719093323, 0.4875026345252991, 0.7211151719093323}
	compareFloatSlices(t, clfGot, clfWant, 1e-6, "onnx classifier tensor attrs")
}

func TestONNXTreEnsembleMultiTarget(t *testing.T) {
	m, err := LoadONNX(filepath.Join("testdata", "onnx_tree_ensemble_multi.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	if m.NumFeatures() != 2 || m.NumTargets() != 2 || m.OutputGroups() != 2 ||
		m.NumTrees() != 2 || !m.HasVectorLeaf() || m.Attributes["onnx_op"] != "TreeEnsemble" {
		t.Fatalf("unexpected metadata: %s groups=%d targets=%d trees=%d vector=%v attrs=%v",
			m, m.OutputGroups(), m.NumTargets(), m.NumTrees(), m.HasVectorLeaf(), m.Attributes)
	}
	input := []float32{
		-1, 5,
		3, 2,
		4, 2,
		4, 0,
		float32(math.NaN()), 0,
		1, float32(math.NaN()),
		4, float32(math.NaN()),
	}
	want := []float32{
		5, 100,
		5, 200,
		0, 207,
		-2, 200,
		5, 200,
		5, 200,
		-2, 200,
	}
	got := make([]float32, 7*2)
	if err := m.Predict(input, 7, 2, got, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, got, want, 1e-6, "onnx tree ensemble multi target")
}

func TestONNXTreEnsembleModesAverage(t *testing.T) {
	m, err := LoadONNX(filepath.Join("testdata", "onnx_tree_ensemble_modes_avg.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	if m.NumFeatures() != 1 || m.NumTrees() != 6 || m.OutputGroups() != 1 ||
		m.Attributes["onnx_aggregate_function"] != "AVERAGE" ||
		m.Attributes["onnx_post_transform"] != "NONE" {
		t.Fatalf("unexpected metadata: %s attrs=%v", m, m.Attributes)
	}
	input := []float32{2, 1, 2.5, float32(math.NaN())}
	got := make([]float32, 4)
	if err := m.Predict(input, 4, 1, got, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	want := []float32{3.5, 5.8333335, 7.3333335, 8.666667}
	compareFloatSlices(t, got, want, 1e-5, "onnx tree ensemble modes average")
}

func TestONNXTreEnsembleMembership(t *testing.T) {
	m, err := LoadONNX(filepath.Join("testdata", "onnx_tree_ensemble_membership.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	if m.NumFeatures() != 1 || m.NumTargets() != 4 || m.OutputGroups() != 4 ||
		m.Attributes["onnx_op"] != "TreeEnsemble" {
		t.Fatalf("unexpected metadata: %s groups=%d targets=%d", m, m.OutputGroups(), m.NumTargets())
	}
	input := []float32{1.2, 3.4, -0.12, float32(math.NaN()), 12, 7}
	got := make([]float32, 6*4)
	if err := m.Predict(input, 6, 1, got, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	want := []float32{
		1, 0, 0, 0,
		0, 0, 0, 100,
		0, 0, 0, 100,
		0, 0, 1000, 0,
		0, 0, 1000, 0,
		0, 10, 0, 0,
	}
	compareFloatSlices(t, got, want, 1e-6, "onnx tree ensemble membership")
}

func TestONNXTreEnsembleMembershipNegativeAndFractional(t *testing.T) {
	m, err := LoadONNX(filepath.Join("testdata", "onnx_tree_ensemble_membership_neg.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	input := []float32{-1, 2, -2, 1, 0, float32(math.Copysign(0, -1)), float32(math.NaN())}
	got := make([]float32, len(input))
	if err := m.Predict(input, len(input), 1, got, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, got, []float32{10, 10, 20, 20, 10, 10, 20}, 1e-6, "onnx tree ensemble membership negative")

	// ONNX defines membership as set membership on the tensor's scalar value;
	// exact float equality matches the ONNX reference implementation.
	frac, err := LoadONNX(filepath.Join("testdata", "onnx_tree_ensemble_membership_frac.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	fracIn := []float32{-1.5, 2.5, -1.4, 2.0, float32(math.NaN())}
	fracGot := make([]float32, len(fracIn))
	if err := frac.Predict(fracIn, len(fracIn), 1, fracGot, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, fracGot, []float32{10, 10, 20, 20, 20}, 1e-6, "onnx tree ensemble membership fractional")
}

func TestONNXTreEnsemblePostTransforms(t *testing.T) {
	m, err := LoadONNX(filepath.Join("testdata", "onnx_tree_ensemble_softmax.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	if m.NumTargets() != 3 || m.OutputGroups() != 3 || m.Attributes["onnx_post_transform"] != "SOFTMAX" {
		t.Fatalf("unexpected metadata: %s attrs=%v", m, m.Attributes)
	}
	rawWant := []float32{1.0, 0.5, -1.0, 2.0, 3.0, 0.25}
	raw := make([]float32, 6)
	if err := m.PredictRaw([]float32{0, 1}, 2, 1, raw, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, raw, rawWant, 1e-6, "onnx tree ensemble softmax raw")
	got := make([]float32, 6)
	if err := m.Predict([]float32{0, 1}, 2, 1, got, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	want := []float32{
		0.574097, 0.3482074, 0.07769558,
		0.25693363, 0.698418, 0.04464837,
	}
	compareFloatSlices(t, got, want, 1e-5, "onnx tree ensemble softmax")

	logi, err := LoadONNX(filepath.Join("testdata", "onnx_tree_ensemble_logistic.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	if logi.NumTargets() != 2 || logi.Attributes["onnx_post_transform"] != "LOGISTIC" {
		t.Fatalf("unexpected metadata: %s attrs=%v", logi, logi.Attributes)
	}
	lgot := make([]float32, 4)
	if err := logi.Predict([]float32{0, 2}, 2, 1, lgot, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	lwant := []float32{0.880797, 0.11920297, 0.2689414, 0.7310586}
	compareFloatSlices(t, lgot, lwant, 1e-5, "onnx tree ensemble logistic")
}

func TestONNXTreEnsembleSingleLeafTree(t *testing.T) {
	m, err := LoadONNX(filepath.Join("testdata", "onnx_tree_ensemble_single_leaf.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	if m.NumFeatures() != 2 || m.NumTrees() != 1 || m.OutputGroups() != 1 {
		t.Fatalf("unexpected metadata: %s", m)
	}
	input := []float32{0, 0, 1, 2, float32(math.NaN()), 3}
	got := make([]float32, 3)
	if err := m.Predict(input, 3, 2, got, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, got, []float32{7.25, 7.25, 7.25}, 1e-6, "onnx tree ensemble single leaf")
}

func TestONNXTreEnsembleUnsupportedAggregate(t *testing.T) {
	_, err := LoadONNX(filepath.Join("testdata", "onnx_tree_ensemble_min.onnx"))
	if err == nil {
		t.Fatal("expected unsupported aggregate_function error")
	}
	for _, want := range []string{"TreeEnsemble", "aggregate_function code 2", "MIN"} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("error %q does not contain %s", err.Error(), want)
		}
	}
}

func TestONNXMalformed(t *testing.T) {
	if _, err := LoadONNXBytes([]byte{0x08, 0x06}); err == nil {
		t.Fatal("expected error for ONNX without graph")
	}
	if _, err := DetectFormat([]byte{0x08, 0x06}); err == nil {
		t.Fatal("expected DetectFormat error for malformed ONNX")
	}
	if _, err := LoadONNX("does-not-exist.onnx"); err == nil {
		t.Fatal("expected missing file error")
	}
}

// TestONNXExternalModel is an integration check enabled by
// GOXGBOOST_ONNX_MODEL=/path/to/model.onnx.
func TestONNXExternalModel(t *testing.T) {
	path := os.Getenv("GOXGBOOST_ONNX_MODEL")
	if path == "" {
		t.Skip("set GOXGBOOST_ONNX_MODEL to run ONNX integration test")
	}
	m, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded ONNX model: %s features=%d classes=%d groups=%d iterations=%d trees=%d objective=%s",
		m, m.NumFeatures(), m.NumClasses(), m.OutputGroups(), m.NumIterations(), m.NumTrees(), m.ObjectiveName())
	if m.NumFeatures() <= 0 || m.OutputGroups() <= 0 {
		t.Fatalf("invalid metadata")
	}
	rows := 4
	cols := m.NumFeatures()
	input := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			input[r*cols+c] = float32(r*cols + c)
		}
	}
	out := make([]float32, rows*m.TransformedOutputGroups())
	if err := m.Predict(input, rows, cols, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	for i, v := range out {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite prediction at %d: %v", i, v)
		}
	}
	t.Logf("sample predictions: %v", out)
}

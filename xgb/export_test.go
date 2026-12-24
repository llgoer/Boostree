package xgb

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func roundTripJSON(t *testing.T, m *Model) (*Model, []byte) {
	t.Helper()
	var buf bytes.Buffer
	if err := m.ExportXGBoostJSON(&buf); err != nil {
		t.Fatal(err)
	}
	m2, err := LoadBytesWithOptions(buf.Bytes(), LoadOptions{KeepStats: m.HasStats()})
	if err != nil {
		t.Fatalf("reload exported JSON: %v\n%s", err, buf.String())
	}
	return m2, buf.Bytes()
}

func predictRawBoth(t *testing.T, a, b *Model, input []float32, rows, cols int) {
	t.Helper()
	groups := a.OutputGroups()
	if groups != b.OutputGroups() {
		t.Fatalf("output groups mismatch %d vs %d", groups, b.OutputGroups())
	}
	outA := make([]float32, rows*groups)
	outB := make([]float32, rows*groups)
	if err := a.PredictRaw(input, rows, cols, outA, PredictOptions{Workers: 1}); err != nil {
		t.Fatal(err)
	}
	if err := b.PredictRaw(input, rows, cols, outB, PredictOptions{Workers: 1}); err != nil {
		t.Fatal(err)
	}
	for i := range outA {
		if math.IsNaN(float64(outA[i])) && math.IsNaN(float64(outB[i])) {
			continue
		}
		if math.Abs(float64(outA[i]-outB[i])) > 1e-6 {
			t.Fatalf("raw prediction mismatch at %d: %v vs %v", i, outA[i], outB[i])
		}
	}
}

func TestExportXGBoostJSONRegressionRoundTrip(t *testing.T) {
	m := sampleModelData(t, LoadOptions{KeepStats: true})
	m2, raw := roundTripJSON(t, m)
	input := []float32{0.2, 1, 0.9, -2, float32(math.NaN()), 0}
	predictRawBoth(t, m, m2, input, 3, 2)
	if m2.NumFeatures() != 2 || m2.ObjectiveName() != "reg:squarederror" || m2.NumTrees() != 1 {
		t.Fatalf("unexpected reloaded metadata: %s", m2)
	}
	impA, err := m.FeatureImportance(ImportanceTotalGain)
	if err != nil {
		t.Fatal(err)
	}
	impB, err := m2.FeatureImportance(ImportanceTotalGain)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(impA, impB) {
		t.Fatalf("importance changed: %v vs %v", impA, impB)
	}
	if !bytes.Contains(raw, []byte(`"split_conditions"`)) {
		t.Fatalf("export missing split_conditions")
	}
}

func TestExportXGBoostJSONBinaryAndMultiRoundTrip(t *testing.T) {
	// Binary logistic.
	bin := makeTreeModel(t, treeSpec{
		numFeature: 2,
		objective:  "binary:logistic",
		baseScore:  "0.25",
		trees:      []map[string]any{sampleSplitTree()},
	})
	m, err := LoadBytes(bin)
	if err != nil {
		t.Fatal(err)
	}
	m2, _ := roundTripJSON(t, m)
	input := []float32{0.2, 0, 0.9, 0, 0, 0}
	predictRawBoth(t, m, m2, input, 3, 2)
	outA := make([]float32, 3)
	outB := make([]float32, 3)
	if err := m.Predict(input, 3, 2, outA, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	if err := m2.Predict(input, 3, 2, outB, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	for i := range outA {
		if math.Abs(float64(outA[i]-outB[i])) > 1e-6 {
			t.Fatalf("binary probability mismatch at %d: %v vs %v", i, outA[i], outB[i])
		}
	}

	// Multiclass softprob.
	multi := makeTreeModel(t, treeSpec{
		numFeature: 2,
		numClass:   3,
		objective:  "multi:softprob",
		baseScore:  "[1E-01,2E-01,3E-01]",
		trees: []map[string]any{
			constantTree(0.5), constantTree(-0.2), constantTree(1.0),
		},
		treeInfo: []int{0, 1, 2},
		indptr:   []int{0, 3},
	})
	mm, err := LoadBytes(multi)
	if err != nil {
		t.Fatal(err)
	}
	mm2, _ := roundTripJSON(t, mm)
	inM := []float32{0.2, 0, 0.9, 0}
	predictRawBoth(t, mm, mm2, inM, 2, 2)
	omA := make([]float32, 6)
	omB := make([]float32, 6)
	if err := mm.Predict(inM, 2, 2, omA, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	if err := mm2.Predict(inM, 2, 2, omB, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	for i := range omA {
		if math.Abs(float64(omA[i]-omB[i])) > 1e-6 {
			t.Fatalf("multiclass probability mismatch at %d: %v vs %v", i, omA[i], omB[i])
		}
	}
}

func TestExportXGBoostJSONDartCategoricalGBLinear(t *testing.T) {
	// DART weight_drop.
	dart := makeTreeModel(t, treeSpec{
		numFeature: 1,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{constantTree(2), constantTree(4)},
		weightDrop: []float32{0.5, 1.0},
		indptr:     []int{0, 1, 2},
	})
	dm, err := LoadBytes(dart)
	if err != nil {
		t.Fatal(err)
	}
	if dm.BoosterName != "dart" {
		t.Fatalf("booster=%s", dm.BoosterName)
	}
	dm2, _ := roundTripJSON(t, dm)
	if dm2.BoosterName != "dart" {
		t.Fatalf("reloaded booster=%s", dm2.BoosterName)
	}
	predictRawBoth(t, dm, dm2, []float32{1, 2}, 2, 1)

	// Categorical fixture round trip.
	catPath := filepath.Join("testdata", "xgb21", "categorical.json")
	if data, err := os.ReadFile(catPath); err == nil {
		cm, err := LoadBytes(data)
		if err != nil {
			t.Fatal(err)
		}
		cm2, _ := roundTripJSON(t, cm)
		in := []float32{0, 1, 2, 3, 1, 0, 2, 3, 0, 0, 0, 0}
		predictRawBoth(t, cm, cm2, in, 3, 4)
	}

	// gblinear.
	linearDoc := map[string]any{
		"version": []int{1, 7, 0},
		"learner": map[string]any{
			"learner_model_param": map[string]string{
				"base_score": "0", "num_feature": "2", "num_class": "0", "num_target": "1",
			},
			"objective": map[string]any{"name": "reg:squarederror"},
			"gradient_booster": map[string]any{
				"name": "gblinear",
				"model": map[string]any{
					"weights": []float32{1.5, -2, 0.5},
				},
			},
		},
	}
	lb, err := json.Marshal(linearDoc)
	if err != nil {
		t.Fatal(err)
	}
	lm, err := LoadBytes(lb)
	if err != nil {
		t.Fatal(err)
	}
	lm2, _ := roundTripJSON(t, lm)
	predictRawBoth(t, lm, lm2, []float32{1, 2, 3, 4}, 2, 2)
	if lm2.BoosterName != "gblinear" {
		t.Fatalf("reloaded booster=%s", lm2.BoosterName)
	}
}

func TestExportXGBoostJSONRejectsUnsupported(t *testing.T) {
	// Vector leaf fixture cannot be represented by the scalar export.
	multiPath := filepath.Join("testdata", "xgb21", "multiout.json")
	if data, err := os.ReadFile(multiPath); err == nil {
		m, err := LoadBytes(data)
		if err == nil && m.HasVectorLeaf() {
			var buf bytes.Buffer
			if err := m.ExportXGBoostJSON(&buf); err == nil {
				t.Fatal("expected vector-leaf export error")
			} else if !strings.Contains(err.Error(), "vector lea") {
				t.Fatalf("unexpected error: %v", err)
			}
		}
	}
}

func TestExportONNXBinaryRoundTrip(t *testing.T) {
	data := makeTreeModel(t, treeSpec{
		numFeature: 2,
		objective:  "binary:logistic",
		baseScore:  "0.2",
		trees:      []map[string]any{sampleSplitTree(), constantTree(-0.3)},
		indptr:     []int{0, 1, 2},
	})
	m, err := LoadBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	onnxData, err := m.ExportONNX()
	if err != nil {
		t.Fatal(err)
	}
	m2, err := LoadONNXBytes(onnxData)
	if err != nil {
		t.Fatalf("reload ONNX: %v", err)
	}
	if m2.OutputGroups() != 1 || m2.ObjectiveName() != "binary:logistic" || m2.NumFeatures() != 2 {
		t.Fatalf("unexpected ONNX metadata: %s objective=%s features=%d groups=%d",
			m2, m2.ObjectiveName(), m2.NumFeatures(), m2.OutputGroups())
	}
	input := []float32{0.2, 0, 0.9, 0, float32(math.NaN()), 1}
	predictRawBoth(t, m, m2, input, 3, 2)
	outA := make([]float32, 3)
	outB := make([]float32, 3)
	if err := m.Predict(input, 3, 2, outA, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	if err := m2.Predict(input, 3, 2, outB, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	for i := range outA {
		if math.Abs(float64(outA[i]-outB[i])) > 1e-5 {
			t.Fatalf("binary ONNX probability mismatch at %d: %v vs %v", i, outA[i], outB[i])
		}
	}
}

func TestExportONNXMultiAndRegressionRoundTrip(t *testing.T) {
	multi := makeTreeModel(t, treeSpec{
		numFeature: 2,
		numClass:   3,
		objective:  "multi:softprob",
		baseScore:  "[1E-01,2E-01,3E-01]",
		trees: []map[string]any{
			sampleSplitTree(), constantTree(-0.2), constantTree(1.0),
		},
		treeInfo: []int{0, 1, 2},
		indptr:   []int{0, 3},
	})
	mm, err := LoadBytes(multi)
	if err != nil {
		t.Fatal(err)
	}
	ob, err := mm.ExportONNX()
	if err != nil {
		t.Fatal(err)
	}
	mm2, err := LoadONNXBytes(ob)
	if err != nil {
		t.Fatalf("reload multiclass ONNX: %v", err)
	}
	if mm2.NumClasses() != 3 || mm2.OutputGroups() != 3 || mm2.ObjectiveName() != "multi:softprob" {
		t.Fatalf("unexpected multiclass ONNX metadata: %s classes=%d groups=%d objective=%s",
			mm2, mm2.NumClasses(), mm2.OutputGroups(), mm2.ObjectiveName())
	}
	in := []float32{0.2, 0, 0.9, 0}
	predictRawBoth(t, mm, mm2, in, 2, 2)
	// Compare transformed probabilities.
	pa := make([]float32, 6)
	pb := make([]float32, 6)
	if err := mm.Predict(in, 2, 2, pa, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	if err := mm2.Predict(in, 2, 2, pb, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	for i := range pa {
		if math.Abs(float64(pa[i]-pb[i])) > 1e-5 {
			t.Fatalf("multiclass ONNX mismatch at %d: %v vs %v", i, pa[i], pb[i])
		}
	}

	// Regression.
	reg := makeTreeModel(t, treeSpec{
		numFeature: 2,
		objective:  "reg:squarederror",
		baseScore:  "0.5",
		trees:      []map[string]any{sampleSplitTree(), constantTree(1.0)},
		indptr:     []int{0, 1, 2},
	})
	rm, err := LoadBytes(reg)
	if err != nil {
		t.Fatal(err)
	}
	rb, err := rm.ExportONNX()
	if err != nil {
		t.Fatal(err)
	}
	rm2, err := LoadONNXBytes(rb)
	if err != nil {
		t.Fatalf("reload regression ONNX: %v", err)
	}
	predictRawBoth(t, rm, rm2, in, 2, 2)
}

func TestExportONNXRejectsUnsupported(t *testing.T) {
	// Nonlinear objective transform is not representable in ONNX TreeEnsemble.
	exp := makeTreeModel(t, treeSpec{
		numFeature: 1,
		objective:  "count:poisson",
		baseScore:  "1",
		trees:      []map[string]any{constantTree(1)},
	})
	m, err := LoadBytes(exp)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.ExportONNX(); err == nil || !strings.Contains(err.Error(), "not representable") {
		t.Fatalf("expected objective error, got %v", err)
	}
}

package xgb

import (
	"math"
	"testing"
)

func quantSampleTree() map[string]any {
	return testTree(
		[]int{1, 3, 5, -1, -1, -1, -1},
		[]int{2, 4, 6, -1, -1, -1, -1},
		[]int{0, 0, 0, 0, 0, 0, 0},
		[]float64{0.5, 0.01, 0.333, 10, 20, 30, 40},
		[]int{1, 1, 1, 0, 0, 0, 0},
		[]int{0, 0, 0, 0, 0, 0, 0},
	)
}

func TestQuantizeThresholdsAndParity(t *testing.T) {
	data := makeTreeModel(t, treeSpec{
		numFeature: 1,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{quantSampleTree()},
	})
	m, err := LoadBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	qm, err := m.QuantizeThresholds(127)
	if err != nil {
		t.Fatal(err)
	}
	qi := qm.QuantizationInfo()
	if qi == nil || qi.Levels != 127 {
		t.Fatalf("unexpected quant info: %+v", qi)
	}
	if qi.QuantizedNodes != 3 {
		t.Fatalf("QuantizedNodes=%d want 3", qi.QuantizedNodes)
	}
	if qi.MaxThresholdError <= 0 {
		t.Fatalf("expected nonzero quantization error for 0.333, got %v", qi.MaxThresholdError)
	}
	if len(qi.FeatureMin) != 1 || math.Abs(qi.FeatureMin[0]-0.01) > 1e-6 || math.Abs(qi.FeatureSpan[0]-0.49) > 1e-6 {
		t.Fatalf("unexpected feature range: min=%v span=%v", qi.FeatureMin, qi.FeatureSpan)
	}
	// Leaf values must stay unchanged.
	for node := 3; node <= 6; node++ {
		if qm.Trees[0].Value[node] != m.Trees[0].Value[node] {
			t.Fatalf("leaf %d value changed: %v -> %v", node, m.Trees[0].Value[node], qm.Trees[0].Value[node])
		}
	}
	if m.QuantizationInfo() != nil {
		t.Fatal("original model should not report quantization")
	}
	// Copy isolation: mutating quantized threshold must not affect original.
	qm.Trees[0].Value[0] = 999
	if m.Trees[0].Value[0] != 0.5 {
		t.Fatal("quantized model shares memory with original")
	}
	qm, _ = m.QuantizeThresholds(0)
	if qm.QuantizationInfo().Levels != DefaultQuantLevels {
		t.Fatalf("default levels=%d", qm.QuantizationInfo().Levels)
	}

	input := []float32{0.005, 0.05, 0.2, 0.4, 0.5}
	outA := make([]float32, len(input))
	outB := make([]float32, len(input))
	if err := m.PredictRaw(input, len(input), 1, outA, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	if err := qm.PredictRaw(input, len(input), 1, outB, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	for i := range outA {
		if outA[i] != outB[i] {
			t.Fatalf("row %d prediction changed: %v -> %v (thresholds away from boundary)", i, outA[i], outB[i])
		}
	}
	res, err := CheckQuantizedParityWithGate(m, qm, input, len(input), 1, PredictOptions{}, StrictQuantizeGate())
	if err != nil {
		t.Fatal(err)
	}
	if !res.Pass(StrictQuantizeGate()) {
		t.Fatalf("parity result should pass strict gate: %+v", res)
	}
	if res.Samples != len(input) || res.MaxAbsDiff != 0 {
		t.Fatalf("unexpected parity result: %+v", res)
	}
}

func TestQuantizeValidationAndSkippedNodes(t *testing.T) {
	m := sampleModelData(t, LoadOptions{})
	if _, err := m.QuantizeThresholds(-1); err == nil {
		t.Fatal("expected levels error")
	}
	if _, err := m.QuantizeThresholds(128); err == nil {
		t.Fatal("expected levels error")
	}
	if _, err := (*Model)(nil).QuantizeThresholds(127); err == nil {
		t.Fatal("expected nil model error")
	}

	// Categorical nodes are skipped and predictions stay identical.
	tr := testTree(
		[]int{1, -1, -1},
		[]int{2, -1, -1},
		[]int{0, 0, 0},
		[]float64{1e-45, 5, 6},
		[]int{0, 0, 0},
		[]int{1, 0, 0},
	)
	tr["categories"] = toAnySlice(i32s(1, 2))
	tr["categories_nodes"] = toAnySlice(i32s(0))
	tr["categories_segments"] = toAnySlice(i64s(0))
	tr["categories_sizes"] = toAnySlice(i64s(2))
	data := makeTreeModel(t, treeSpec{
		numFeature: 1,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{tr},
	})
	cm, err := LoadBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	qm, err := cm.QuantizeThresholds(127)
	if err != nil {
		t.Fatal(err)
	}
	if qi := qm.QuantizationInfo(); qi.QuantizedNodes != 0 || qi.SkippedNodes == 0 {
		t.Fatalf("categorical tree should skip quantization: %+v", qi)
	}
	in := []float32{0, 1, 2, 3}
	outA := make([]float32, len(in))
	outB := make([]float32, len(in))
	if err := cm.PredictRaw(in, len(in), 1, outA, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	if err := qm.PredictRaw(in, len(in), 1, outB, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	for i := range outA {
		if outA[i] != outB[i] {
			t.Fatalf("categorical prediction changed at %d: %v vs %v", i, outA[i], outB[i])
		}
	}
}

func TestQuantizeGatePass(t *testing.T) {
	strict := StrictQuantizeGate()
	if (ParityResult{Samples: 10, MaxAbsDiff: 1e-4}).Pass(strict) != true {
		t.Fatal("expected pass")
	}
	if (ParityResult{Samples: 10, MaxAbsDiff: 2e-3}).Pass(strict) != false {
		t.Fatal("expected fail")
	}
	def := DefaultQuantizeGate()
	if (ParityResult{Samples: 100, MaxAbsDiff: 0.01, Failures: 1}).Pass(def) != true {
		t.Fatal("expected 1% failure rate to pass default gate")
	}
	if (ParityResult{Samples: 100, MaxAbsDiff: 0.01, Failures: 2}).Pass(def) != false {
		t.Fatal("expected 2% failure rate to fail default gate")
	}
	if (ParityResult{Samples: 0}).Pass(def) != false {
		t.Fatal("zero samples must fail")
	}
	hard := QuantizeGate{MaxAbsDiff: 100, HardMaxAbsDiff: 0.5, MaxFailRate: 1}
	if (ParityResult{Samples: 10, MaxAbsDiff: 0.6}).Pass(hard) != false {
		t.Fatal("expected hard max diff failure")
	}
}

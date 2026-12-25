package xgb

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func loadTestModel(t *testing.T, path string) *Model {
	t.Helper()
	m, err := Load(path)
	if err != nil {
		t.Fatalf("load %s: %v", path, err)
	}
	return m
}

func TestOutputSpecKinds(t *testing.T) {
	t.Run("binary logistic", func(t *testing.T) {
		data := makeTreeModel(t, treeSpec{
			numFeature: 2,
			objective:  "binary:logistic",
			baseScore:  "0.5",
			trees:      []map[string]any{constantTree(0.5)},
		})
		m, err := LoadBytes(data)
		if err != nil {
			t.Fatal(err)
		}
		spec := m.OutputSpec()
		if spec.Kind != OutputPositiveProbability || spec.Groups != 1 || spec.RawGroups != 1 {
			t.Fatalf("unexpected OutputSpec: %+v", spec)
		}
		if spec.RawTransformer != "objective=binary:logistic" {
			t.Fatalf("RawTransformer=%q", spec.RawTransformer)
		}
		if len(spec.ClassLabels) != 0 {
			t.Fatalf("unexpected class labels: %v", spec.ClassLabels)
		}
	})

	t.Run("regression", func(t *testing.T) {
		data := makeTreeModel(t, treeSpec{
			numFeature: 2,
			objective:  "reg:squarederror",
			baseScore:  "0",
			trees:      []map[string]any{constantTree(1)},
		})
		m, err := LoadBytes(data)
		if err != nil {
			t.Fatal(err)
		}
		spec := m.OutputSpec()
		if spec.Kind != OutputRegression || spec.Groups != 1 || spec.RawGroups != 1 {
			t.Fatalf("unexpected OutputSpec: %+v", spec)
		}
	})

	t.Run("multi softprob", func(t *testing.T) {
		data := makeTreeModel(t, treeSpec{
			numFeature: 2,
			numClass:   2,
			objective:  "multi:softprob",
			baseScore:  "0",
			trees:      []map[string]any{constantTree(1), constantTree(2)},
		})
		m, err := LoadBytes(data)
		if err != nil {
			t.Fatal(err)
		}
		spec := m.OutputSpec()
		if spec.Kind != OutputClassProbabilities || spec.Groups != 2 || spec.RawGroups != 2 {
			t.Fatalf("unexpected OutputSpec: %+v", spec)
		}
	})

	t.Run("multi softmax", func(t *testing.T) {
		data := makeTreeModel(t, treeSpec{
			numFeature: 2,
			numClass:   2,
			objective:  "multi:softmax",
			baseScore:  "0",
			trees:      []map[string]any{constantTree(1), constantTree(2)},
		})
		m, err := LoadBytes(data)
		if err != nil {
			t.Fatal(err)
		}
		spec := m.OutputSpec()
		if spec.Kind != OutputClassID || spec.Groups != 1 || spec.RawGroups != 2 {
			t.Fatalf("unexpected OutputSpec: %+v", spec)
		}
	})

	t.Run("binary logitraw", func(t *testing.T) {
		data := makeTreeModel(t, treeSpec{
			numFeature: 2,
			objective:  "binary:logitraw",
			baseScore:  "0",
			trees:      []map[string]any{constantTree(0.5)},
		})
		m, err := LoadBytes(data)
		if err != nil {
			t.Fatal(err)
		}
		spec := m.OutputSpec()
		if spec.Kind != OutputRawMargin || spec.Groups != 1 || spec.RawGroups != 1 {
			t.Fatalf("unexpected OutputSpec: %+v", spec)
		}
	})

	t.Run("onnx binary classifier", func(t *testing.T) {
		m := loadTestModel(t, filepath.Join("testdata", "onnx_binary.onnx"))
		spec := m.OutputSpec()
		if spec.Kind != OutputPositiveProbability || spec.Groups != 1 || spec.RawGroups != 1 {
			t.Fatalf("unexpected OutputSpec: %+v", spec)
		}
		if spec.RawTransformer != "onnx_post_transform=LOGISTIC" {
			t.Fatalf("RawTransformer=%q", spec.RawTransformer)
		}
		if len(spec.ClassLabels) != 2 || spec.ClassLabels[0] != 0 || spec.ClassLabels[1] != 1 {
			t.Fatalf("ClassLabels=%v", spec.ClassLabels)
		}
	})

	t.Run("onnx multiclass classifier", func(t *testing.T) {
		m := loadTestModel(t, filepath.Join("testdata", "onnx_multiclass.onnx"))
		spec := m.OutputSpec()
		if spec.Kind != OutputClassProbabilities || spec.Groups != 3 || spec.RawGroups != 3 {
			t.Fatalf("unexpected OutputSpec: %+v", spec)
		}
		if len(spec.ClassLabels) != 3 || spec.ClassLabels[2] != 2 {
			t.Fatalf("ClassLabels=%v", spec.ClassLabels)
		}
	})

	t.Run("onnx regressor", func(t *testing.T) {
		m := loadTestModel(t, filepath.Join("testdata", "onnx_regressor.onnx"))
		spec := m.OutputSpec()
		if spec.Kind != OutputRegression || spec.Groups != 1 || spec.RawGroups != 1 {
			t.Fatalf("unexpected OutputSpec: %+v", spec)
		}
		if spec.RawTransformer != "onnx_post_transform=NONE" {
			t.Fatalf("RawTransformer=%q", spec.RawTransformer)
		}
	})

	t.Run("onnx multi-output regressor", func(t *testing.T) {
		m := loadTestModel(t, filepath.Join("testdata", "onnx_regressor_multi.onnx"))
		spec := m.OutputSpec()
		if spec.Kind != OutputMultiTarget || spec.Groups < 2 || spec.RawGroups != spec.Groups {
			t.Fatalf("unexpected OutputSpec: %+v (groups=%d)", spec, m.OutputGroups())
		}
	})
}

func TestOutputSpecMatchesPredictWidths(t *testing.T) {
	models := []struct {
		path string
	}{
		{filepath.Join("testdata", "onnx_binary.onnx")},
		{filepath.Join("testdata", "onnx_multiclass.onnx")},
		{filepath.Join("testdata", "onnx_regressor.onnx")},
		{filepath.Join("testdata", "onnx_regressor_multi.onnx")},
		{filepath.Join("testdata", "onnx_tree_ensemble_logistic.onnx")},
		{filepath.Join("testdata", "onnx_tree_ensemble_softmax.onnx")},
		{filepath.Join("testdata", "onnx_tree_ensemble_multi.onnx")},
	}
	for _, tc := range models {
		m := loadTestModel(t, tc.path)
		spec := m.OutputSpec()
		if spec.Groups != m.TransformedOutputGroups() || spec.RawGroups != m.OutputGroups() {
			t.Fatalf("%s: OutputSpec groups=%d/%d does not match model %d/%d",
				tc.path, spec.Groups, spec.RawGroups, m.TransformedOutputGroups(), m.OutputGroups())
		}
	}
}

func TestFeatureSpecAndSchemaValidation(t *testing.T) {
	data := makeTreeModel(t, treeSpec{
		numFeature:   2,
		objective:    "reg:squarederror",
		baseScore:    "0",
		trees:        []map[string]any{constantTree(1)},
		featureNames: []string{"f0", "f1"},
		featureTypes: []string{"float", "float"},
	})
	m, err := LoadBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	fs := m.FeatureSpec()
	if fs.NumFeatures != 2 || fs.MissingPolicy != MissingNaNOnly ||
		len(fs.Names) != 2 || fs.Names[0] != "f0" || fs.Names[1] != "f1" ||
		len(fs.Types) != 2 || fs.Types[0] != "float" {
		t.Fatalf("unexpected FeatureSpec: %+v", fs)
	}

	if err := m.ValidateFeatureSchema(FeatureSchema{}); err != nil {
		t.Fatalf("empty schema should pass: %v", err)
	}
	if err := m.ValidateFeatureSchema(FeatureSchema{
		Names:         []string{"f0", "f1"},
		Types:         []string{"float", "float"},
		MissingPolicy: MissingNaNOnly,
	}); err != nil {
		t.Fatalf("matching schema: %v", err)
	}
	// Case-insensitive and wildcard names.
	if err := m.ValidateFeatureSchema(FeatureSchema{Names: []string{"F0", ""}}); err != nil {
		t.Fatalf("case-insensitive/wildcard schema: %v", err)
	}
	if err := m.ValidateFeatureSchema(FeatureSchema{Names: []string{"f0"}}); err == nil {
		t.Fatal("expected feature name count mismatch")
	}
	if err := m.ValidateFeatureSchema(FeatureSchema{Names: []string{"f1", "f0"}}); err == nil {
		t.Fatal("expected feature order mismatch")
	}
	if err := m.ValidateFeatureSchema(FeatureSchema{Types: []string{"float", "int"}}); err == nil {
		t.Fatal("expected feature type mismatch")
	}
	if err := m.ValidateFeatureSchema(FeatureSchema{MissingPolicy: "zero_as_missing"}); err == nil {
		t.Fatal("expected unsupported missing policy error")
	} else if !strings.Contains(err.Error(), "missing policy") {
		t.Fatalf("unexpected missing policy error: %v", err)
	}

	// Models without feature names still validate counts only.
	plain := makeTreeModel(t, treeSpec{
		numFeature: 2,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{constantTree(1)},
	})
	pm, err := LoadBytes(plain)
	if err != nil {
		t.Fatal(err)
	}
	if err := pm.ValidateFeatureSchema(FeatureSchema{Names: []string{"a", "b"}}); err != nil {
		t.Fatalf("count-only schema validation: %v", err)
	}
	if err := pm.ValidateFeatureSchema(FeatureSchema{Names: []string{"a"}}); err == nil {
		t.Fatal("expected count mismatch for model without names")
	}
}

func TestModelInfoFormatSourceAndAttributes(t *testing.T) {
	dir := t.TempDir()
	jsonModel := makeTreeModel(t, treeSpec{
		numFeature:   2,
		objective:    "binary:logistic",
		baseScore:    "0.5",
		trees:        []map[string]any{constantTree(0.5)},
		attributes:   map[string]string{"best_iteration": "0", "note": "unit"},
		featureNames: []string{"a", "b"},
	})
	jsonPath := filepath.Join(dir, "model.json")
	if err := os.WriteFile(jsonPath, jsonModel, 0o644); err != nil {
		t.Fatal(err)
	}
	m := loadTestModel(t, jsonPath)
	if m.Format() != FormatJSON {
		t.Fatalf("Format=%v want FormatJSON", m.Format())
	}
	if m.Source() != jsonPath || m.Name() != "model.json" {
		t.Fatalf("Source=%q Name=%q", m.Source(), m.Name())
	}
	info := m.Info()
	if info.Format != FormatJSON || info.Source != jsonPath || info.Name != "model.json" {
		t.Fatalf("unexpected info provenance: %+v", info)
	}
	if info.Booster != "gbtree" || info.Objective != "binary:logistic" ||
		info.NumFeatures != 2 || info.RawOutputGroups != 1 || info.OutputGroups != 1 ||
		info.Output.Kind != OutputPositiveProbability || info.NativePrecision != 32 {
		t.Fatalf("unexpected info: %+v", info)
	}
	if info.BestIteration == nil || *info.BestIteration != 0 || info.DefaultIterationEnd != 1 {
		t.Fatalf("unexpected best iteration info: %+v", info)
	}
	if info.Attributes["note"] != "unit" {
		t.Fatalf("attributes=%v", info.Attributes)
	}
	// ModelInfo must be an immutable snapshot.
	info.Attributes["note"] = "mutated"
	if got := m.Info().Attributes["note"]; got != "unit" {
		t.Fatalf("ModelInfo attributes leaked mutation: %q", got)
	}
	if m.FeatureNames()[0] != "a" {
		t.Fatalf("feature names=%v", m.FeatureNames())
	}

	// LoadBytes has no Source/Name.
	bm, err := LoadBytes(jsonModel)
	if err != nil {
		t.Fatal(err)
	}
	if bm.Source() != "" || bm.Name() != "" || bm.Info().Format != FormatJSON {
		t.Fatalf("unexpected bytes provenance: source=%q name=%q format=%v", bm.Source(), bm.Name(), bm.Format())
	}

	// ONNX models report ONNX format and source path.
	onnxPath := filepath.Join("testdata", "onnx_binary.onnx")
	om := loadTestModel(t, onnxPath)
	if om.Format() != FormatONNX || om.Source() != onnxPath || om.Name() != "onnx_binary.onnx" {
		t.Fatalf("unexpected ONNX provenance: %v %q %q", om.Format(), om.Source(), om.Name())
	}
	if oi := om.Info(); oi.Format != FormatONNX || oi.Output.Kind != OutputPositiveProbability || oi.NativePrecision != 32 {
		t.Fatalf("unexpected ONNX info: %+v", oi)
	}
}

func TestProbeSupportedModels(t *testing.T) {
	t.Run("json with best_iteration warning", func(t *testing.T) {
		data := makeTreeModel(t, treeSpec{
			numFeature: 2,
			objective:  "binary:logistic",
			baseScore:  "0.5",
			trees:      []map[string]any{constantTree(0.5), constantTree(0.25)},
			attributes: map[string]string{"best_iteration": "1"},
		})
		rep := ProbeBytes(data)
		if !rep.Supported || rep.Format != FormatJSON || rep.SupportLevel != SupportStable {
			t.Fatalf("unexpected probe report: %+v", rep)
		}
		if rep.NumFeatures != 2 || rep.NumIterations != 2 || rep.BestIteration == nil || *rep.BestIteration != 1 {
			t.Fatalf("unexpected metadata: %+v", rep)
		}
		if rep.DefaultIterationEnd != 2 {
			t.Fatalf("DefaultIterationEnd=%d want 2", rep.DefaultIterationEnd)
		}
		if rep.Output.Kind != OutputPositiveProbability || rep.Features.MissingPolicy != MissingNaNOnly {
			t.Fatalf("unexpected contracts: %+v %+v", rep.Output, rep.Features)
		}
		if len(rep.Warnings) == 0 || !strings.Contains(rep.Warnings[0], "best_iteration=1") {
			t.Fatalf("expected best_iteration warning, got %v", rep.Warnings)
		}
		if rep.Err != nil {
			t.Fatalf("unexpected Err: %v", rep.Err)
		}
	})

	t.Run("onnx binary", func(t *testing.T) {
		path := filepath.Join("testdata", "onnx_binary.onnx")
		rep := ProbeFile(path)
		if !rep.Supported || rep.Format != FormatONNX || rep.SupportLevel != SupportStable {
			t.Fatalf("unexpected probe report: %+v", rep)
		}
		if rep.Output.Kind != OutputPositiveProbability || rep.Features.NumFeatures != 2 {
			t.Fatalf("unexpected contracts: %+v %+v", rep.Output, rep.Features)
		}
	})

	t.Run("probe and load agree across fixtures", func(t *testing.T) {
		paths := []string{
			filepath.Join("testdata", "onnx_binary.onnx"),
			filepath.Join("testdata", "onnx_multiclass.onnx"),
			filepath.Join("testdata", "onnx_regressor.onnx"),
			filepath.Join("testdata", "onnx_regressor_multi.onnx"),
			filepath.Join("testdata", "onnx_classifier_zipmap.onnx"),
			filepath.Join("testdata", "onnx_binary_reshape_flatten.onnx"),
			filepath.Join("testdata", "xgb21", "categorical.json"),
			filepath.Join("testdata", "xgb21", "categorical.ubj"),
		}
		for _, p := range paths {
			rep := ProbeFile(p)
			if !rep.Supported {
				t.Fatalf("%s: probe unsupported: %s", p, rep.Reason)
			}
			m, err := Load(p)
			if err != nil {
				t.Fatalf("%s: load: %v", p, err)
			}
			if rep.NumFeatures != m.NumFeatures() || rep.OutputGroups != m.TransformedOutputGroups() ||
				rep.RawOutputGroups != m.OutputGroups() || rep.Output.Kind != m.OutputSpec().Kind {
				t.Fatalf("%s: probe report disagrees with loaded model", p)
			}
		}
	})
}

func TestProbeUnsupportedAndMalformed(t *testing.T) {
	t.Run("legacy binary", func(t *testing.T) {
		rep := ProbeBytes([]byte("binf\x00\x01"))
		if rep.Supported {
			t.Fatal("legacy binary must be unsupported")
		}
		if rep.Format != FormatAuto || rep.SupportLevel != SupportUnsupported {
			t.Fatalf("unexpected report: %+v", rep)
		}
		if rep.Reason == "" || rep.Hint == "" || rep.Err == nil {
			t.Fatalf("expected reason/hint/error: %+v", rep)
		}
		var le *LoadError
		if !errors.As(rep.Err, &le) {
			t.Fatalf("Err is %T, want *LoadError", rep.Err)
		}
	})

	t.Run("malformed onnx", func(t *testing.T) {
		rep := ProbeBytes([]byte{0x08, 0x06})
		if rep.Supported {
			t.Fatal("malformed onnx must be unsupported")
		}
		if rep.Format != FormatONNX || rep.SupportLevel != SupportStable {
			t.Fatalf("unexpected report: %+v", rep)
		}
		if rep.Reason == "" || rep.Hint == "" {
			t.Fatalf("expected reason and hint: %+v", rep)
		}
	})

	t.Run("unsupported onnx node", func(t *testing.T) {
		rep := ProbeFile(filepath.Join("testdata", "onnx_regressor_bad_node.onnx"))
		if rep.Supported || rep.Format != FormatONNX {
			t.Fatalf("unexpected report: %+v", rep)
		}
		if !strings.Contains(rep.Reason, `op_type="Add"`) || !strings.Contains(rep.Reason, `name="bad_add"`) {
			t.Fatalf("reason lacks node details: %q", rep.Reason)
		}
		if rep.Hint == "" {
			t.Fatal("expected hint")
		}
	})

	t.Run("missing file", func(t *testing.T) {
		rep := ProbeFile(filepath.Join(t.TempDir(), "missing.json"))
		if rep.Supported || rep.Err == nil || rep.Reason == "" {
			t.Fatalf("unexpected report: %+v", rep)
		}
		var le *LoadError
		if !errors.As(rep.Err, &le) || le.Op != "read" {
			t.Fatalf("unexpected error: %v", rep.Err)
		}
	})

	t.Run("empty bytes", func(t *testing.T) {
		rep := ProbeBytes(nil)
		if rep.Supported || rep.Err == nil {
			t.Fatalf("unexpected report: %+v", rep)
		}
	})
}

func TestONNXReshapeFlattenWrapperAccepted(t *testing.T) {
	m := loadTestModel(t, filepath.Join("testdata", "onnx_binary_reshape_flatten.onnx"))
	if m.NumFeatures() != 2 || m.OutputGroups() != 1 || m.ObjectiveName() != "binary:logistic" {
		t.Fatalf("unexpected metadata: %s", m)
	}
	rows := 3
	input := []float32{1.0, 9, 1.5, 9, float32(math.NaN()), 9}
	got := make([]float32, rows)
	if err := m.Predict(input, rows, 2, got, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	wantRaw := []float32{0.95, -0.05, 0.95}
	for i := range wantRaw {
		approx(t, float64(got[i]), float64(sigmoid32(wantRaw[i])), 1e-6, "reshape wrapper prob")
	}
	if rep := ProbeBytes(mustReadFile(t, filepath.Join("testdata", "onnx_binary_reshape_flatten.onnx"))); !rep.Supported {
		t.Fatalf("probe rejected reshape/flatten wrapper: %s", rep.Reason)
	}
}

func mustReadFile(t *testing.T, path string) []byte {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func TestPredictOneMultiSoftmaxAndScratchReuse(t *testing.T) {
	data := makeTreeModel(t, treeSpec{
		numFeature: 2,
		numClass:   2,
		objective:  "multi:softmax",
		baseScore:  "0",
		trees:      []map[string]any{constantTree(1), constantTree(2)},
	})
	m, err := LoadBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	in := []float32{0, 0}
	out := make([]float32, 1)
	if err := m.PredictOne(in, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	if out[0] != 1 {
		t.Fatalf("softmax class id=%v want 1 (raw leaves 1 vs 2)", out[0])
	}
	raw := make([]float32, 2)
	if err := m.PredictOne(in, raw, PredictOptions{OutputMargin: true}); err != nil {
		t.Fatal(err)
	}
	if raw[0] != 1 || raw[1] != 2 {
		t.Fatalf("raw=%v want [1 2]", raw)
	}
	// Repeated calls reuse the pooled raw buffer and keep identical results.
	for i := 0; i < 100; i++ {
		if err := m.PredictOne(in, out, PredictOptions{}); err != nil {
			t.Fatal(err)
		}
		if out[0] != 1 {
			t.Fatalf("iteration %d: class id=%v want 1", i, out[0])
		}
	}
}

func BenchmarkXGBPredictOneMultiSoftmax(b *testing.B) {
	trees := make([]map[string]any, 0, 16)
	for i := 0; i < 4; i++ {
		trees = append(trees, constantTree(float64(i)))
	}
	data := makeTreeModel(b, treeSpec{
		numFeature: 2,
		numClass:   4,
		objective:  "multi:softmax",
		baseScore:  "0",
		trees:      trees,
	})
	m, err := LoadBytes(data)
	if err != nil {
		b.Fatal(err)
	}
	in := []float32{0, 0}
	out := make([]float32, 1)
	if err := m.PredictOne(in, out, PredictOptions{}); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := m.PredictOne(in, out, PredictOptions{}); err != nil {
			b.Fatal(err)
		}
	}
}

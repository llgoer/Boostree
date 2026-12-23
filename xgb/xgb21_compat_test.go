package xgb

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

type xgb21ModelCase struct {
	Raw  json.RawMessage `json:"raw"`
	Pred json.RawMessage `json:"pred"`
}

type xgb21Cases struct {
	Features            json.RawMessage           `json:"features"`
	CategoricalFeatures json.RawMessage           `json:"categorical_features"`
	Models              map[string]xgb21ModelCase `json:"models"`
}

func loadXGB21Cases(t *testing.T) xgb21Cases {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "xgb21", "cases.json"))
	if err != nil {
		t.Fatal(err)
	}
	var c xgb21Cases
	if err := json.Unmarshal(data, &c); err != nil {
		t.Fatal(err)
	}
	return c
}

func decodeFeatureMatrix(t *testing.T, raw json.RawMessage) ([]float32, int, int) {
	t.Helper()
	var rows [][]any
	if err := json.Unmarshal(raw, &rows); err != nil {
		t.Fatal(err)
	}
	if len(rows) == 0 {
		t.Fatal("empty feature matrix")
	}
	cols := len(rows[0])
	out := make([]float32, 0, len(rows)*cols)
	for _, row := range rows {
		if len(row) != cols {
			t.Fatal("ragged feature matrix")
		}
		for _, v := range row {
			if v == nil {
				out = append(out, float32(math.NaN()))
				continue
			}
			f, ok := v.(float64)
			if !ok {
				t.Fatalf("feature value %v is not numeric", v)
			}
			out = append(out, float32(f))
		}
	}
	return out, len(rows), cols
}

func decodeFlatFloats(t *testing.T, raw json.RawMessage) []float32 {
	t.Helper()
	var v any
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatal(err)
	}
	var out []float32
	var walk func(any)
	walk = func(x any) {
		switch y := x.(type) {
		case []any:
			for _, e := range y {
				walk(e)
			}
		case float64:
			out = append(out, float32(y))
		default:
			t.Fatalf("unexpected numeric JSON value %T", x)
		}
	}
	walk(v)
	return out
}

func TestXGB21RealModelsJSONAndUBJ(t *testing.T) {
	c := loadXGB21Cases(t)
	stdFeatures, stdRows, stdCols := decodeFeatureMatrix(t, c.Features)
	catFeatures, catRows, catCols := decodeFeatureMatrix(t, c.CategoricalFeatures)

	type modelCase struct {
		name     string
		features []float32
		rows     int
		cols     int
		groups   int
	}
	cases := []modelCase{
		{"categorical", catFeatures, catRows, catCols, 1},
		{"multiout", stdFeatures, stdRows, stdCols, 2},
		{"multitarget", stdFeatures, stdRows, stdCols, 2},
		{"quantile_1", stdFeatures, stdRows, stdCols, 1},
		{"quantile_3", stdFeatures, stdRows, stdCols, 3},
	}
	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			exp := c.Models[tc.name]
			wantRaw := decodeFlatFloats(t, exp.Raw)
			wantPred := decodeFlatFloats(t, exp.Pred)
			if len(wantRaw) != tc.rows*tc.groups || len(wantPred) != tc.rows*tc.groups {
				t.Fatalf("unexpected golden shape raw=%d pred=%d", len(wantRaw), len(wantPred))
			}
			var jsonRaw, jsonPred []float32
			for _, ext := range []string{".json", ".ubj"} {
				m, err := Load(filepath.Join("testdata", "xgb21", tc.name+ext))
				if err != nil {
					t.Fatalf("load %s: %v", ext, err)
				}
				if m.OutputGroups() != tc.groups {
					t.Fatalf("%s: output groups got %d want %d", ext, m.OutputGroups(), tc.groups)
				}
				if tc.name == "multiout" && !m.HasVectorLeaf() {
					t.Fatalf("%s: expected vector-leaf model", ext)
				}
				raw := make([]float32, tc.rows*tc.groups)
				if err := m.PredictRaw(tc.features, tc.rows, tc.cols, raw, PredictOptions{Workers: 1}); err != nil {
					t.Fatalf("%s PredictRaw: %v", ext, err)
				}
				pred := make([]float32, tc.rows*tc.groups)
				if err := m.Predict(tc.features, tc.rows, tc.cols, pred, PredictOptions{Workers: 1}); err != nil {
					t.Fatalf("%s Predict: %v", ext, err)
				}
				compareFloatSlices(t, raw, wantRaw, 2e-5, tc.name+ext+" raw")
				compareFloatSlices(t, pred, wantPred, 2e-5, tc.name+ext+" pred")
				if ext == ".json" {
					jsonRaw = raw
					jsonPred = pred
				} else {
					compareFloatSlices(t, raw, jsonRaw, 1e-6, tc.name+" json/ubj raw")
					compareFloatSlices(t, pred, jsonPred, 1e-6, tc.name+" json/ubj pred")
				}
			}
		})
	}
}

func TestSanitizeJSONSpecialFloats(t *testing.T) {
	in := []byte(`{"a":[NaN,Infinity,-Infinity,+Infinity],"b":"NaN -Infinity Infinity","c":1.5}`)
	out := sanitizeJSONSpecialFloats(in)
	var v struct {
		A []json.RawMessage `json:"a"`
		B string            `json:"b"`
		C float64           `json:"c"`
	}
	if err := json.Unmarshal(out, &v); err != nil {
		t.Fatalf("sanitized JSON invalid: %v (%s)", err, out)
	}
	if v.B != "NaN -Infinity Infinity" {
		t.Fatalf("string contents changed: %q", v.B)
	}
	if v.C != 1.5 || len(v.A) != 4 {
		t.Fatalf("unexpected decoded values: %+v", v)
	}
	check := []struct {
		idx int
		nan bool
		inf int
	}{
		{0, true, 0},
		{1, false, 1},
		{2, false, -1},
		{3, false, 1},
	}
	for _, tc := range check {
		got, err := parseJSONFloat32Token(v.A[tc.idx])
		if err != nil {
			t.Fatalf("token %d: %v", tc.idx, err)
		}
		if tc.nan {
			if !math.IsNaN(float64(got)) {
				t.Fatalf("token %d: got %v want NaN", tc.idx, got)
			}
		} else if !math.IsInf(float64(got), tc.inf) {
			t.Fatalf("token %d: got %v want inf(%d)", tc.idx, got, tc.inf)
		}
	}
	// A document without special floats must not be copied or modified.
	plain := []byte(`{"a":[1,2,3],"b":"NaN"}`)
	got := sanitizeJSONSpecialFloats(plain)
	if &got[0] != &plain[0] {
		t.Fatal("expected plain JSON to be returned without copying")
	}
}

func TestJSONSpecialFloatModel(t *testing.T) {
	modelJSON := func(cond string) []byte {
		return []byte(fmt.Sprintf(`{
			"version":[1,7,0],
			"learner":{
				"learner_model_param":{"base_score":"0","num_feature":"1","num_class":"0"},
				"objective":{"name":"reg:squarederror"},
				"gradient_booster":{"name":"gbtree","model":{
					"gbtree_model_param":{"num_trees":"1","num_parallel_tree":"1"},
					"tree_info":[0],
					"iteration_indptr":[0,1],
					"trees":[{
						"tree_param":{"num_nodes":"3","num_roots":"1","size_leaf_vector":"1"},
						"left_children":[1,-1,-1],
						"right_children":[2,-1,-1],
						"split_indices":[0,0,0],
						"split_conditions":[%s,1.25,-1.25],
						"default_left":[0,0,0],
						"split_type":[0,0,0]
					}]
				}} ,
			"attributes":{},
			"feature_names":["NaN"]
		}
	}`, cond))
	}
	for _, tc := range []struct {
		cond string
		want float32
	}{
		{"Infinity", 1.25},
		{"-Infinity", -1.25},
	} {
		m, err := LoadBytes(modelJSON(tc.cond))
		if err != nil {
			t.Fatalf("cond %s: %v", tc.cond, err)
		}
		if got := m.FeatureNames(); len(got) != 1 || got[0] != "NaN" {
			t.Fatalf("feature names corrupted: %v", got)
		}
		out := make([]float32, 1)
		if err := m.PredictRaw([]float32{0}, 1, 1, out, PredictOptions{}); err != nil {
			t.Fatal(err)
		}
		if out[0] != tc.want {
			t.Fatalf("cond %s: got %v want %v", tc.cond, out[0], tc.want)
		}
	}
}

func makeObjectiveTestModel(t *testing.T, spec treeSpec, extraObjective map[string]any) ([]byte, map[string]any) {
	t.Helper()
	modelMap := makeTreeModelMap(t, spec)
	obj := modelMap["learner"].(map[string]any)["objective"].(map[string]any)
	for k, v := range extraObjective {
		obj[k] = v
	}
	data, err := json.Marshal(modelMap)
	if err != nil {
		t.Fatal(err)
	}
	return data, modelMap
}

func TestQuantileObjectiveValidation(t *testing.T) {
	baseSpec := func() treeSpec {
		return treeSpec{
			numFeature: 1,
			numTarget:  3,
			objective:  "reg:quantileerror",
			baseScore:  "0",
			trees: []map[string]any{
				constantTree(1), constantTree(1), constantTree(1),
			},
			treeInfo: i32s(0, 1, 2),
			indptr:   i32s(0, 3),
		}
	}
	cases := map[string]map[string]any{
		"missing_param": nil,
		"missing_alpha": {"quantile_loss_param": map[string]any{}},
		"empty_alpha":   {"quantile_loss_param": map[string]any{"quantile_alpha": "[]"}},
		"out_of_range":  {"quantile_loss_param": map[string]any{"quantile_alpha": "[-1E-1]"}},
		"unsorted":      {"quantile_loss_param": map[string]any{"quantile_alpha": "[9E-1,1E-1,5E-1]"}},
	}
	for name, params := range cases {
		t.Run(name, func(t *testing.T) {
			data, _ := makeObjectiveTestModel(t, baseSpec(), params)
			if _, err := LoadBytes(data); err == nil {
				t.Fatalf("expected error for %s", name)
			}
		})
	}
	// alpha count must match num_target.
	spec := baseSpec()
	data, _ := makeObjectiveTestModel(t, spec, map[string]any{
		"quantile_loss_param": map[string]any{"quantile_alpha": "[1E-1,5E-1]"},
	})
	if _, err := LoadBytes(data); err == nil {
		t.Fatal("expected alpha/num_target mismatch error")
	}
}

func TestExpectileObjectiveSynthetic(t *testing.T) {
	spec := treeSpec{
		numFeature: 1,
		numTarget:  3,
		objective:  "reg:expectileerror",
		baseScore:  "[0.1,0.2,0.3]",
		trees: []map[string]any{
			constantTree(1), constantTree(2), constantTree(3),
		},
		treeInfo: i32s(0, 1, 2),
		indptr:   i32s(0, 3),
	}
	params := map[string]any{
		"expectile_loss_param": map[string]any{"expectile_alpha": "[2E-1,5E-1,8E-1]"},
	}
	jsonData, modelMap := makeObjectiveTestModel(t, spec, params)
	ubjData, err := encodeTestUBJ(modelMap)
	if err != nil {
		t.Fatal(err)
	}
	const eps = 1e-6
	softplus := func(x float64) float64 {
		if x > 0 {
			return x + math.Log1p(math.Exp(-x))
		}
		return math.Log1p(math.Exp(x))
	}
	softplusinv := func(x float64) float64 {
		if x < eps {
			x = eps
		}
		return x + math.Log(-math.Expm1(-x))
	}
	margins := []float64{0.1, 0.2, 0.3}
	for j := len(margins) - 1; j > 0; j-- {
		margins[j] = softplusinv(margins[j] - margins[j-1] - eps)
	}
	wantRaw := []float64{margins[0] + 1, margins[1] + 2, margins[2] + 3}
	wantPred := []float64{wantRaw[0], 0, 0}
	pred := wantRaw[0]
	for j := 1; j < 3; j++ {
		pred += eps + softplus(wantRaw[j])
		wantPred[j] = pred
	}
	for name, data := range map[string][]byte{"json": jsonData, "ubj": ubjData} {
		m, err := LoadBytes(data)
		if err != nil {
			t.Fatalf("%s load: %v", name, err)
		}
		if m.OutputGroups() != 3 {
			t.Fatalf("%s output groups=%d", name, m.OutputGroups())
		}
		raw := make([]float32, 3)
		if err := m.PredictRaw([]float32{0}, 1, 1, raw, PredictOptions{}); err != nil {
			t.Fatalf("%s raw: %v", name, err)
		}
		for i := range raw {
			approx(t, float64(raw[i]), wantRaw[i], 2e-5, fmt.Sprintf("%s raw[%d]", name, i))
		}
		out := make([]float32, 3)
		if err := m.Predict([]float32{0}, 1, 1, out, PredictOptions{}); err != nil {
			t.Fatalf("%s pred: %v", name, err)
		}
		for i := range out {
			approx(t, float64(out[i]), wantPred[i], 2e-5, fmt.Sprintf("%s pred[%d]", name, i))
		}
	}
}

func TestVectorLeaf35LeafWeightsFormat(t *testing.T) {
	modelMap := map[string]any{
		"version": toAnySlice([]int{3, 5, 0}),
		"learner": map[string]any{
			"learner_model_param": map[string]any{
				"base_score":  "0",
				"num_feature": "1",
				"num_class":   "0",
				"num_target":  "2",
			},
			"objective": map[string]any{"name": "reg:squarederror"},
			"gradient_booster": map[string]any{
				"name": "gbtree",
				"model": map[string]any{
					"gbtree_model_param": map[string]any{"num_trees": "1", "num_parallel_tree": "1"},
					"tree_info":          toAnySlice([]int{0}),
					"iteration_indptr":   toAnySlice([]int{0, 1}),
					"trees": []any{map[string]any{
						"id":               0,
						"tree_param":       map[string]any{"num_nodes": "3", "num_roots": "1", "size_leaf_vector": "2"},
						"left_children":    toAnySlice([]int{1, -1, -1}),
						"right_children":   toAnySlice([]int{2, 1, 0}), // leaves map to reversed leaf indices
						"split_indices":    toAnySlice([]int{0, 0, 0}),
						"split_conditions": toAnySlice([]float64{0.5, 0, 0}),
						"default_left":     toAnySlice([]int{0, 0, 0}),
						"split_type":       toAnySlice([]int{0, 0, 0}),
						"base_weights":     toAnySlice([]float64{0, 0, 0, 0, 0, 0}),
						// leaf 0 = [10,20], leaf 1 = [30,40]
						"leaf_weights": toAnySlice([]float64{10, 20, 30, 40}),
					}},
				},
			},
		},
		"attributes": map[string]any{},
	}
	data, err := json.Marshal(modelMap)
	if err != nil {
		t.Fatal(err)
	}
	m, err := LoadBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	if !m.HasVectorLeaf() || m.OutputGroups() != 2 {
		t.Fatalf("expected vector-leaf model with 2 outputs")
	}
	input := []float32{0, 1}
	out := make([]float32, 4)
	if err := m.PredictRaw(input, 2, 1, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	// input 0.0 < 0.5 -> node1 -> right mapping 1 -> leaf_weights[1] = [30,40]
	// input 1.0 >= 0.5 -> node2 -> right mapping 0 -> leaf_weights[0] = [10,20]
	compareFloatSlices(t, out, []float32{30, 40, 10, 20}, 0, "3.5 leaf_weights format")
}

func TestVectorLeafDenseCSRParallelAndMargins(t *testing.T) {
	path := filepath.Join("testdata", "xgb21", "multiout.json")
	m, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	cases := loadXGB21Cases(t)
	baseInput, rows, cols := decodeFeatureMatrix(t, cases.Features)
	_ = baseInput
	// Build a larger batch for parallel + CSR checks.
	const bigRows = 600
	input := make([]float32, bigRows*cols)
	for r := 0; r < bigRows; r++ {
		copy(input[r*cols:(r+1)*cols], baseInput[(r%rows)*cols:(r%rows+1)*cols])
	}
	want := make([]float32, bigRows*m.OutputGroups())
	if err := m.PredictRaw(input, bigRows, cols, want, PredictOptions{Workers: 1}); err != nil {
		t.Fatal(err)
	}
	for _, workers := range []int{0, 4} {
		got := make([]float32, bigRows*m.OutputGroups())
		if err := m.PredictRaw(input, bigRows, cols, got, PredictOptions{Workers: workers}); err != nil {
			t.Fatal(err)
		}
		compareFloatSlices(t, got, want, 1e-5, fmt.Sprintf("vector leaf workers=%d", workers))
	}
	indptr, indices, vals, denseMissing := denseToCSR(input, bigRows, cols)
	wantCSR := make([]float32, bigRows*m.OutputGroups())
	if err := m.PredictRaw(denseMissing, bigRows, cols, wantCSR, PredictOptions{Workers: 1}); err != nil {
		t.Fatal(err)
	}
	gotCSR := make([]float32, bigRows*m.OutputGroups())
	if err := m.PredictRawCSR(indptr, indices, vals, bigRows, cols, gotCSR, PredictOptions{Workers: 4}); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, gotCSR, wantCSR, 1e-4, "vector leaf CSR")

	// BaseMargin overrides base_score per row/group.
	bm := make([]float32, bigRows)
	for i := range bm {
		bm[i] = 1.25
	}
	gotBM := make([]float32, bigRows*m.OutputGroups())
	if err := m.PredictRaw(input, bigRows, cols, gotBM, PredictOptions{BaseMargin: bm, Workers: 1}); err != nil {
		t.Fatal(err)
	}
	delta := float32(1.25) - m.BaseScore[0]
	for i := range want {
		wantBM := want[i] + delta
		if math.Abs(float64(gotBM[i]-wantBM)) > 1e-5 {
			t.Fatalf("base margin index %d got %v want %v", i, gotBM[i], wantBM)
		}
	}

	// Leaf indices must be valid node ids and JSON/UBJ must agree.
	ubj, err := Load(filepath.Join("testdata", "xgb21", "multiout.ubj"))
	if err != nil {
		t.Fatal(err)
	}
	nTrees := m.NumTrees()
	leafJ := make([]float32, rows*nTrees)
	leafU := make([]float32, rows*nTrees)
	if err := m.PredictLeafIndices(baseInput, rows, cols, leafJ); err != nil {
		t.Fatal(err)
	}
	if err := ubj.PredictLeafIndices(baseInput, rows, cols, leafU); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, leafJ, leafU, 0, "vector leaf leaf indices json/ubj")
	for i, v := range leafJ {
		if v < 0 || int(v) >= len(m.Trees[i%nTrees].Left) {
			t.Fatalf("leaf index %d out of range: %v", i, v)
		}
	}

	// SHAP and approximate contributions reject vector-leaf trees.
	contrib := make([]float32, rows*m.OutputGroups()*(cols+1))
	if err := m.PredictContribs(baseInput, rows, cols, contrib, PredictOptions{}); err == nil {
		t.Fatal("expected vector-leaf PredictContribs error")
	}
	if err := m.ApproxContribs(baseInput, rows, cols, contrib, PredictOptions{}); err == nil {
		t.Fatal("expected vector-leaf ApproxContribs error")
	}
}

func TestVectorLeafDARTWeightDrop(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("testdata", "xgb21", "multiout.json"))
	if err != nil {
		t.Fatal(err)
	}
	sanitized := sanitizeJSONSpecialFloats(data)
	var modelMap map[string]any
	if err := json.Unmarshal(sanitized, &modelMap); err != nil {
		t.Fatal(err)
	}
	learner := modelMap["learner"].(map[string]any)
	gb := learner["gradient_booster"].(map[string]any)
	gb["name"] = "dart"
	payload := gb["model"].(map[string]any)
	payload["weight_drop"] = toAnySlice([]float32{0.5, 0.5})
	dartData, err := json.Marshal(modelMap)
	if err != nil {
		t.Fatal(err)
	}
	normal, err := Load(filepath.Join("testdata", "xgb21", "multiout.json"))
	if err != nil {
		t.Fatal(err)
	}
	dart, err := LoadBytes(dartData)
	if err != nil {
		t.Fatal(err)
	}
	if dart.BoosterName != "dart" {
		t.Fatalf("expected dart booster, got %s", dart.BoosterName)
	}
	cases := loadXGB21Cases(t)
	input, rows, cols := decodeFeatureMatrix(t, cases.Features)
	groups := normal.OutputGroups()
	wantNormal := make([]float32, rows*groups)
	wantDart := make([]float32, rows*groups)
	gotDart := make([]float32, rows*groups)
	if err := normal.PredictRaw(input, rows, cols, wantNormal, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	if err := dart.PredictRaw(input, rows, cols, gotDart, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	base := normal.BaseScore[0]
	for i := range wantDart {
		wantDart[i] = base + 0.5*(wantNormal[i]-base)
	}
	compareFloatSlices(t, gotDart, wantDart, 1e-5, "vector leaf DART weight_drop")
}

func TestPropertySingleRowLockstepMultiGroup(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	for iter := 0; iter < 8; iter++ {
		cols := 1 + rng.Intn(6)
		numTrees := 3 * (1 + rng.Intn(4))
		maxDepth := 1 + rng.Intn(6)
		data := randomModelJSON(t, rng, cols, numTrees, 3, maxDepth, nil)
		m := mustLoad(t, data)
		groups := m.OutputGroups()
		for rows := 1; rows <= 15; rows++ {
			input := randomInput(rng, rows, cols)
			want, err := scalarReferenceRaw(m, input, rows, cols, PredictOptions{})
			if err != nil {
				t.Fatal(err)
			}
			got := make([]float32, rows*groups)
			if err := m.PredictRaw(input, rows, cols, got, PredictOptions{Workers: 1}); err != nil {
				t.Fatalf("iter %d rows %d: %v", iter, rows, err)
			}
			compareFloatSlices(t, got, want, 1e-4, fmt.Sprintf("iter %d rows %d", iter, rows))
		}
	}
}

func TestCSRWideResetTouchedColumns(t *testing.T) {
	cols := maxDensifyCols + 5
	// Root splits on the last feature: left if value < 1, right otherwise.
	tree := testTree(
		i32s(1, -1, -1),
		i32s(2, -1, -1),
		i32s(cols-1, 0, 0),
		f64s(1.0, -2.0, 3.0),
		i32s(1, 0, 0), // missing -> left (-2)
		nil,
	)
	m := mustLoad(t, makeTreeModel(t, treeSpec{
		numFeature: cols,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{tree},
		treeInfo:   i32s(0),
		indptr:     i32s(0, 1),
	}))
	// Row 0 goes right (3); row 1 has no entries and must be missing (left -2),
	// row 2 explicitly carries NaN (also left -2), row 3 has duplicate columns
	// where the first occurrence wins (0.2 -> left -2).
	indptr := []int{0, 1, 1, 2, 4}
	indices := []int{cols - 1, cols - 1, cols - 1, cols - 1}
	vals := []float32{2.5, float32(math.NaN()), 0.2, 5}
	out := make([]float32, 4)
	if err := m.PredictRawCSR(indptr, indices, vals, 4, cols, out, PredictOptions{Workers: 1}); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, out, []float32{3, -2, -2, -2}, 0, "wide CSR reset")
	// A second call with a different block must not observe stale columns.
	out2 := make([]float32, 4)
	indptr2 := []int{0, 0, 1, 1, 1}
	indices2 := []int{cols - 1}
	vals2 := []float32{0.5}
	if err := m.PredictRawCSR(indptr2, indices2, vals2, 4, cols, out2, PredictOptions{Workers: 1}); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, out2, []float32{-2, -2, -2, -2}, 0, "wide CSR second call")
}

func TestObjectiveTransformParallelEquivalence(t *testing.T) {
	rng := rand.New(rand.NewSource(1234))
	alphas := []float32{0.1, 0.5, 0.9}
	cases := []struct {
		name  string
		obj   Objective
		rows  int
		width int
	}{
		{"logistic", Objective{Name: "binary:logistic", kind: objectiveLogistic}, 10000, 1},
		{"exponential", Objective{Name: "count:poisson", kind: objectiveExponential}, 10000, 1},
		{"hinge", Objective{Name: "binary:hinge", kind: objectiveHinge}, 10000, 1},
		{"squaredlog1p", Objective{Name: "reg:squaredlog1perror", kind: objectiveSquaredLog1p}, 10000, 1},
		{"softmax", Objective{Name: "multi:softprob", kind: objectiveSoftmax, numClasses: 5}, 300, 5},
		{"softmax_class", Objective{Name: "multi:softmax", kind: objectiveSoftmaxClass, numClasses: 5}, 300, 5},
		{"quantile", Objective{Name: "reg:quantileerror", kind: objectiveQuantile, alphas: alphas}, 300, 3},
		{"expectile", Objective{Name: "reg:expectileerror", kind: objectiveExpectile, alphas: alphas}, 300, 3},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			raw := make([]float32, tc.rows*tc.width)
			for i := range raw {
				raw[i] = float32(rng.NormFloat64() * 2)
			}
			outLen := len(raw)
			if tc.obj.kind == objectiveSoftmaxClass {
				outLen = tc.rows
			}
			serial := make([]float32, outLen)
			if err := tc.obj.transform(raw, tc.rows, serial, 1); err != nil {
				t.Fatal(err)
			}
			par := make([]float32, outLen)
			if err := tc.obj.transform(raw, tc.rows, par, 4); err != nil {
				t.Fatal(err)
			}
			compareFloatSlices(t, par, serial, 1e-6, tc.name+" parallel vs serial")
			// In-place transform must match as well (except for shape-changing
			// multi:softmax).
			if tc.obj.kind != objectiveSoftmaxClass {
				inplace := append([]float32(nil), raw...)
				if err := tc.obj.transform(inplace, tc.rows, inplace, 4); err != nil {
					t.Fatal(err)
				}
				compareFloatSlices(t, inplace, serial, 1e-6, tc.name+" in-place parallel")
			}
			if tc.name == "quantile" {
				for r := 0; r < tc.rows; r++ {
					row := serial[r*tc.width : (r+1)*tc.width]
					for j := 1; j < len(row); j++ {
						if row[j] < row[j-1] {
							t.Fatalf("quantile row %d not sorted: %v", r, row)
						}
					}
				}
			}
		})
	}
}

func TestApproxContribsAdditivity(t *testing.T) {
	rng := rand.New(rand.NewSource(4242))
	cols := 4
	numTrees := 6
	trees := make([]map[string]any, numTrees)
	for i := range trees {
		trees[i] = randomStatsTree(rng, cols, 4)
	}
	indptr := make([]int, numTrees+1)
	for i := 1; i <= numTrees; i++ {
		indptr[i] = i
	}
	data := makeTreeModel(t, treeSpec{
		numFeature: cols,
		objective:  "reg:squarederror",
		baseScore:  "0.3",
		trees:      trees,
		treeInfo:   make([]int, numTrees),
		indptr:     indptr,
	})
	m, err := LoadBytesWithOptions(data, LoadOptions{KeepStats: true})
	if err != nil {
		t.Fatal(err)
	}
	rows := 33
	input := randomInput(rng, rows, cols)
	width := cols + 1
	out := make([]float32, rows*width)
	if err := m.ApproxContribs(input, rows, cols, out, PredictOptions{Workers: 1}); err != nil {
		t.Fatal(err)
	}
	raw := make([]float32, rows)
	if err := m.PredictRaw(input, rows, cols, raw, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	for r := 0; r < rows; r++ {
		sum := 0.0
		for j := 0; j < width; j++ {
			sum += float64(out[r*width+j])
		}
		if math.Abs(sum-float64(raw[r])) > 1e-4 {
			t.Fatalf("row %d additivity: got %v want %v", r, sum, raw[r])
		}
	}
	// Parallel execution must match serial output.
	par := make([]float32, rows*width)
	if err := m.ApproxContribs(input, rows, cols, par, PredictOptions{Workers: 4}); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, par, out, 1e-6, "approx contribs parallel")
}

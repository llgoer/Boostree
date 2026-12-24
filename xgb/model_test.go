package xgb

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
)

func i32s(vals ...int) []int         { return vals }
func f64s(vals ...float64) []float64 { return vals }

func testTree(left, right []int, splitIdx []int, cond []float64, defLeft []int, splitType []int) map[string]any {
	n := len(left)
	if splitIdx == nil {
		splitIdx = make([]int, n)
	}
	if defLeft == nil {
		defLeft = make([]int, n)
	}
	if splitType == nil {
		splitType = make([]int, n)
	}
	parents := make([]int, n)
	for i := range parents {
		parents[i] = -1
	}
	zeros := make([]float64, n)
	return map[string]any{
		"tree_param": map[string]any{
			"num_nodes":        strconv.Itoa(n),
			"num_roots":        "1",
			"size_leaf_vector": "0",
		},
		"left_children":    toAnySlice(left),
		"right_children":   toAnySlice(right),
		"parents":          toAnySlice(parents),
		"split_indices":    toAnySlice(splitIdx),
		"split_conditions": toAnySlice(cond),
		"default_left":     toAnySlice(defLeft),
		"base_weights":     toAnySlice(zeros),
		"loss_changes":     toAnySlice(zeros),
		"sum_hessian":      toAnySlice(zeros),
		"split_type":       toAnySlice(splitType),
	}
}

func constantTree(v float64) map[string]any {
	return testTree(i32s(-1), i32s(-1), i32s(0), f64s(v), i32s(0), i32s(0))
}

func toAnySlice(vals any) []any {
	rv := reflect.ValueOf(vals)
	out := make([]any, rv.Len())
	for i := 0; i < rv.Len(); i++ {
		out[i] = rv.Index(i).Interface()
	}
	return out
}

func encodeTreeModel(t testing.TB, spec map[string]any) []byte {
	t.Helper()
	data, err := json.Marshal(spec)
	if err != nil {
		t.Fatalf("marshal model: %v", err)
	}
	return data
}

type treeSpec struct {
	version      []int
	numFeature   int
	numClass     int
	numTarget    int
	baseScore    any
	objective    string
	trees        []map[string]any
	treeInfo     []int
	indptr       []int
	omitIndptr   bool
	numParallel  int
	weightDrop   []float32
	attributes   map[string]string
	featureNames []string
	featureTypes []string
	legacyDART   bool
}

func makeTreeModel(t testing.TB, s treeSpec) []byte {
	t.Helper()
	return encodeTreeModel(t, makeTreeModelMap(t, s))
}

func makeTreeModelMap(t testing.TB, s treeSpec) map[string]any {
	t.Helper()
	if len(s.version) == 0 {
		s.version = []int{1, 7, 0}
	}
	if s.numTarget == 0 {
		s.numTarget = 1
	}
	if s.baseScore == nil {
		s.baseScore = "0.5"
	}
	if s.objective == "" {
		s.objective = "reg:squarederror"
	}
	if s.numParallel == 0 {
		s.numParallel = 1
	}
	if s.treeInfo == nil {
		s.treeInfo = make([]int, len(s.trees))
		for i := range s.treeInfo {
			groups := s.numClass
			if s.numTarget > groups {
				groups = s.numTarget
			}
			if groups < 1 {
				groups = 1
			}
			s.treeInfo[i] = i % groups
		}
	}
	if s.indptr == nil && !s.omitIndptr {
		layerTrees := s.numParallel
		groups := s.numClass
		if s.numTarget > groups {
			groups = s.numTarget
		}
		if groups < 1 {
			groups = 1
		}
		layerTrees *= groups
		if layerTrees < 1 {
			layerTrees = 1
		}
		layers := len(s.trees) / layerTrees
		s.indptr = make([]int, layers+1)
		for i := 1; i <= layers; i++ {
			s.indptr[i] = i * layerTrees
		}
	}
	payload := map[string]any{
		"gbtree_model_param": map[string]any{
			"num_trees":         strconv.Itoa(len(s.trees)),
			"num_parallel_tree": strconv.Itoa(s.numParallel),
		},
		"trees":     toAnySlice(s.trees),
		"tree_info": toAnySlice(s.treeInfo),
	}
	if !s.omitIndptr {
		payload["iteration_indptr"] = toAnySlice(s.indptr)
	}
	if s.weightDrop != nil {
		payload["weight_drop"] = toAnySlice(s.weightDrop)
	}
	var booster map[string]any
	if s.legacyDART {
		inner := map[string]any{"name": "gbtree", "model": payload}
		booster = map[string]any{"name": "dart", "gbtree": inner}
		if s.weightDrop != nil {
			delete(payload, "weight_drop")
			booster["weight_drop"] = toAnySlice(s.weightDrop)
		}
	} else {
		booster = map[string]any{"name": "gbtree", "model": payload}
	}
	lmp := map[string]any{
		"base_score":  s.baseScore,
		"num_feature": strconv.Itoa(s.numFeature),
		"num_class":   strconv.Itoa(s.numClass),
		"num_target":  strconv.Itoa(s.numTarget),
	}
	learner := map[string]any{
		"learner_model_param": lmp,
		"objective":           map[string]any{"name": s.objective},
		"gradient_booster":    booster,
		"attributes":          map[string]any{},
	}
	if len(s.attributes) > 0 {
		attrs := map[string]any{}
		for k, v := range s.attributes {
			attrs[k] = v
		}
		learner["attributes"] = attrs
	}
	if len(s.featureNames) > 0 {
		learner["feature_names"] = toAnySlice(s.featureNames)
	}
	if len(s.featureTypes) > 0 {
		learner["feature_types"] = toAnySlice(s.featureTypes)
	}
	return map[string]any{
		"version": toAnySlice(s.version),
		"learner": learner,
	}
}

func makeLinearModel(t *testing.T, baseScore any, objective string, numClass, numTarget, numFeature int, weights []float32) []byte {
	t.Helper()
	if numTarget == 0 {
		numTarget = 1
	}
	if objective == "" {
		objective = "reg:squarederror"
	}
	if baseScore == nil {
		baseScore = "0"
	}
	spec := map[string]any{
		"version": toAnySlice([]int{1, 7, 0}),
		"learner": map[string]any{
			"learner_model_param": map[string]any{
				"base_score":  baseScore,
				"num_feature": strconv.Itoa(numFeature),
				"num_class":   strconv.Itoa(numClass),
				"num_target":  strconv.Itoa(numTarget),
			},
			"objective": map[string]any{"name": objective},
			"gradient_booster": map[string]any{
				"name": "gblinear",
				"model": map[string]any{
					"weights":        toAnySlice(weights),
					"boosted_rounds": 1,
				},
			},
		},
	}
	return encodeTreeModel(t, spec)
}

func mustLoad(t *testing.T, data []byte) *Model {
	t.Helper()
	m, err := LoadBytes(data)
	if err != nil {
		t.Fatalf("LoadBytes failed: %v", err)
	}
	return m
}

func approx(t *testing.T, got, want, tol float64, msg string) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Fatalf("%s: got %v want %v (tol %v)", msg, got, want, tol)
	}
}

func sigmoid64(x float64) float64 { return 1.0 / (1.0 + math.Exp(-x)) }
func logit64(p float64) float64   { return -math.Log(1.0/p - 1.0) }

func TestNumericSplitStrictLessAndMissing(t *testing.T) {
	tree := testTree(
		i32s(1, -1, -1),
		i32s(2, -1, -1),
		i32s(0, 0, 0),
		f64s(1.5, 0.2, 0.8),
		i32s(1, 0, 0),
		nil,
	)
	data := makeTreeModel(t, treeSpec{
		numFeature: 1,
		objective:  "binary:logistic",
		baseScore:  "0.5",
		trees:      []map[string]any{tree},
		treeInfo:   i32s(0),
		indptr:     i32s(0, 1),
	})
	m := mustLoad(t, data)
	if m.NumFeatures() != 1 || m.OutputGroups() != 1 || m.BoosterName != "gbtree" {
		t.Fatalf("unexpected metadata: %+v", m)
	}

	input := []float32{1.499, 1.5, 1.501, float32(math.NaN())}
	raw := make([]float32, 4)
	if err := m.PredictRaw(input, 4, 1, raw, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	wantRaw := []float32{0.2, 0.8, 0.8, 0.2}
	for i := range wantRaw {
		approx(t, float64(raw[i]), float64(wantRaw[i]), 1e-6, fmt.Sprintf("raw[%d]", i))
	}

	prob := make([]float32, 4)
	if err := m.Predict(input, 4, 1, prob, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	for i, r := range raw {
		approx(t, float64(prob[i]), sigmoid64(float64(r)), 1e-6, fmt.Sprintf("prob[%d]", i))
	}

	// default_left=0 sends NaN to the right child.
	tree["default_left"] = toAnySlice(i32s(0, 0, 0))
	data = makeTreeModel(t, treeSpec{
		numFeature: 1,
		objective:  "binary:logistic",
		baseScore:  "0.5",
		trees:      []map[string]any{tree},
		treeInfo:   i32s(0),
		indptr:     i32s(0, 1),
	})
	m = mustLoad(t, data)
	raw = make([]float32, 1)
	if err := m.PredictRaw([]float32{float32(math.NaN())}, 1, 1, raw, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(raw[0]), 0.8, 1e-6, "NaN default right")
}

func TestBaseScoreMarginConversion(t *testing.T) {
	tree := constantTree(0.5)
	for _, baseScore := range []any{"0.2", "[0.2]"} {
		data := makeTreeModel(t, treeSpec{
			numFeature: 1,
			objective:  "binary:logistic",
			baseScore:  baseScore,
			trees:      []map[string]any{tree},
			treeInfo:   i32s(0),
			indptr:     i32s(0, 1),
		})
		m := mustLoad(t, data)
		raw := make([]float32, 1)
		if err := m.PredictRaw([]float32{0}, 1, 1, raw, PredictOptions{}); err != nil {
			t.Fatal(err)
		}
		wantRaw := logit64(0.2) + 0.5
		approx(t, float64(raw[0]), wantRaw, 1e-5, fmt.Sprintf("raw base_score=%v", baseScore))
		prob := make([]float32, 1)
		if err := m.Predict([]float32{0}, 1, 1, prob, PredictOptions{}); err != nil {
			t.Fatal(err)
		}
		approx(t, float64(prob[0]), sigmoid64(wantRaw), 1e-6, "logistic prob")
		if m.BaseScore[0] == 0.2 {
			t.Fatalf("BaseScore must be converted to margin space")
		}
	}

	// binary:logitraw keeps base_score as a raw margin.
	data := makeTreeModel(t, treeSpec{
		numFeature: 1,
		objective:  "binary:logitraw",
		baseScore:  "0.3",
		trees:      []map[string]any{constantTree(0.2)},
		treeInfo:   i32s(0),
		indptr:     i32s(0, 1),
	})
	m := mustLoad(t, data)
	raw := make([]float32, 1)
	if err := m.PredictRaw([]float32{0}, 1, 1, raw, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(raw[0]), 0.5, 1e-6, "logitraw raw margin")
	out := make([]float32, 1)
	if err := m.Predict([]float32{0}, 1, 1, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(out[0]), 0.5, 1e-6, "logitraw identity transform")
}

func TestBestIterationAndIterationRange(t *testing.T) {
	data := makeTreeModel(t, treeSpec{
		numFeature: 1,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{constantTree(1.0), constantTree(2.0)},
		treeInfo:   i32s(0, 0),
		indptr:     i32s(0, 1, 2),
		attributes: map[string]string{"best_iteration": "0"},
	})
	m := mustLoad(t, data)
	if m.NumIterations() != 2 {
		t.Fatalf("NumIterations=%d", m.NumIterations())
	}
	if best, ok := m.BestIteration(); !ok || best != 0 {
		t.Fatalf("BestIteration=(%d,%v)", best, ok)
	}
	if m.DefaultIterationEnd() != 1 {
		t.Fatalf("DefaultIterationEnd=%d", m.DefaultIterationEnd())
	}

	out := make([]float32, 1)
	if err := m.Predict([]float32{0}, 1, 1, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(out[0]), 1.0, 1e-6, "default best_iteration truncation")

	if err := m.Predict([]float32{0}, 1, 1, out, PredictOptions{AllIterations: true}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(out[0]), 3.0, 1e-6, "AllIterations")

	if err := m.Predict([]float32{0}, 1, 1, out, PredictOptions{IterationEnd: 2}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(out[0]), 3.0, 1e-6, "explicit IterationEnd")

	if err := m.Predict([]float32{0}, 1, 1, out, PredictOptions{IterationBegin: 1, IterationEnd: 2}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(out[0]), 2.0, 1e-6, "IterationBegin=1")

	// Leaf indices follow the same default truncation and range override.
	leaf := make([]float32, 1)
	if err := m.PredictLeafIndices([]float32{0}, 1, 1, leaf); err != nil {
		t.Fatal(err)
	}
	if len(m.Trees) != 2 || leaf[0] != 0 {
		t.Fatalf("unexpected leaf prediction %v", leaf)
	}
	leafAll := make([]float32, 2)
	if err := m.PredictLeafIndicesWithOptions([]float32{0}, 1, 1, leafAll, PredictOptions{AllIterations: true}); err != nil {
		t.Fatal(err)
	}
	if len(leafAll) != 2 || leafAll[0] != 0 || leafAll[1] != 0 {
		t.Fatalf("unexpected leaf predictions %v", leafAll)
	}

	// best_iteration outside the layer range is rejected.
	bad := makeTreeModel(t, treeSpec{
		numFeature: 1,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{constantTree(1.0)},
		treeInfo:   i32s(0),
		indptr:     i32s(0, 1),
		attributes: map[string]string{"best_iteration": "3"},
	})
	if _, err := LoadBytes(bad); err == nil {
		t.Fatal("expected out-of-range best_iteration to fail")
	}

	// LoadOptions.IgnoreBestIteration forces default predictions to use all
	// layers while still exposing the attribute via BestIteration().
	mIgnore, err := LoadBytesWithOptions(data, LoadOptions{IgnoreBestIteration: true})
	if err != nil {
		t.Fatal(err)
	}
	if best, ok := mIgnore.BestIteration(); !ok || best != 0 {
		t.Fatalf("IgnoreBestIteration BestIteration=(%d,%v)", best, ok)
	}
	if mIgnore.DefaultIterationEnd() != 2 {
		t.Fatalf("IgnoreBestIteration DefaultIterationEnd=%d", mIgnore.DefaultIterationEnd())
	}
	outIgnore := make([]float32, 1)
	if err := mIgnore.PredictOne([]float32{0}, outIgnore, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(outIgnore[0]), 3.0, 1e-6, "IgnoreBestIteration all layers")
}

func TestPredictOneAndValidateFeatureCount(t *testing.T) {
	m := mustLoad(t, makeTreeModel(t, treeSpec{
		numFeature: 2,
		objective:  "binary:logistic",
		baseScore:  "0.2",
		trees:      []map[string]any{constantTree(0.5)},
		treeInfo:   i32s(0),
		indptr:     i32s(0, 1),
	}))
	if err := m.ValidateFeatureCount(2); err != nil {
		t.Fatal(err)
	}
	if err := m.ValidateFeatureCount(3); err == nil {
		t.Fatal("expected ValidateFeatureCount mismatch")
	}
	in := []float32{1, 2}
	out := make([]float32, 1)
	if err := m.PredictOne(in, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	want := make([]float32, 1)
	if err := m.Predict(in, 1, 2, want, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(out[0]), float64(want[0]), 1e-7, "PredictOne")
	raw := make([]float32, 1)
	if err := m.PredictOne(in, raw, PredictOptions{OutputMargin: true}); err != nil {
		t.Fatal(err)
	}
	wantRaw := make([]float32, 1)
	if err := m.PredictRaw(in, 1, 2, wantRaw, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(raw[0]), float64(wantRaw[0]), 1e-7, "PredictOne raw")
	if err := m.PredictOne([]float32{1}, out, PredictOptions{}); err == nil {
		t.Fatal("expected PredictOne feature count mismatch")
	}
}

func TestParallelTreesAndDerivedIterationIndptr(t *testing.T) {
	// 2 groups, 2 parallel trees, 2 layers = 8 trees. group-major within a layer.
	trees := []map[string]any{
		constantTree(1), constantTree(1), constantTree(10), constantTree(10),
		constantTree(2), constantTree(2), constantTree(20), constantTree(20),
	}
	data := makeTreeModel(t, treeSpec{
		numFeature:  1,
		numClass:    2,
		objective:   "multi:softprob",
		baseScore:   "0",
		trees:       trees,
		treeInfo:    i32s(0, 0, 1, 1, 0, 0, 1, 1),
		omitIndptr:  true,
		numParallel: 2,
	})
	m := mustLoad(t, data)
	if m.OutputGroups() != 2 || m.NumIterations() != 2 {
		t.Fatalf("groups=%d iterations=%d", m.OutputGroups(), m.NumIterations())
	}
	raw := make([]float32, 2)
	if err := m.PredictRaw([]float32{0}, 1, 1, raw, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(raw[0]), 6, 1e-6, "group0")
	approx(t, float64(raw[1]), 60, 1e-6, "group1")
}

func TestMultiClassObjectives(t *testing.T) {
	trees := []map[string]any{constantTree(1), constantTree(2), constantTree(0)}
	data := makeTreeModel(t, treeSpec{
		numFeature: 1,
		numClass:   3,
		objective:  "multi:softprob",
		baseScore:  "0",
		trees:      trees,
		treeInfo:   i32s(0, 1, 2),
		indptr:     i32s(0, 3),
	})
	m := mustLoad(t, data)
	if m.OutputGroups() != 3 || m.TransformedOutputGroups() != 3 {
		t.Fatalf("groups=%d transformed=%d", m.OutputGroups(), m.TransformedOutputGroups())
	}
	prob := make([]float32, 3)
	if err := m.Predict([]float32{0}, 1, 1, prob, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	e := []float64{math.Exp(1), math.Exp(2), math.Exp(0)}
	sum := e[0] + e[1] + e[2]
	for i := range prob {
		approx(t, float64(prob[i]), e[i]/sum, 1e-6, fmt.Sprintf("softmax[%d]", i))
	}
	if math.Abs(float64(prob[0]+prob[1]+prob[2])-1) > 1e-6 {
		t.Fatalf("probabilities do not sum to 1: %v", prob)
	}

	data = makeTreeModel(t, treeSpec{
		numFeature: 1,
		numClass:   3,
		objective:  "multi:softmax",
		baseScore:  "0",
		trees:      trees,
		treeInfo:   i32s(0, 1, 2),
		indptr:     i32s(0, 3),
	})
	m = mustLoad(t, data)
	if m.TransformedOutputGroups() != 1 {
		t.Fatalf("softmax transformed groups=%d", m.TransformedOutputGroups())
	}
	cls := make([]float32, 1)
	if err := m.Predict([]float32{0}, 1, 1, cls, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(cls[0]), 1, 0, "softmax class")
}

func TestExponentialAndOtherObjectives(t *testing.T) {
	cases := []struct {
		name       string
		objective  string
		baseScore  string
		leaf       float64
		wantRaw    float64
		wantOutput float64
	}{
		{"poisson", "count:poisson", "2.5", 0.5, math.Log(2.5) + 0.5, 2.5 * math.Exp(0.5)},
		{"gamma", "reg:gamma", "3", 0.25, math.Log(3) + 0.25, 3 * math.Exp(0.25)},
		{"tweedie", "reg:tweedie", "1.5", 0.5, math.Log(1.5) + 0.5, 1.5 * math.Exp(0.5)},
		{"aft", "survival:aft", "2", 0.1, math.Log(2) + 0.1, 2 * math.Exp(0.1)},
		{"cox", "survival:cox", "2", 0.1, math.Log(2) + 0.1, 2 * math.Exp(0.1)},
		{"hinge_pos", "binary:hinge", "0", 0.1, 0.1, 1},
		{"hinge_neg", "binary:hinge", "0", -0.1, -0.1, 0},
		{"squaredlog1p", "reg:squaredlog1perror", "3", 0.5, math.Log1p(3) + 0.5, math.Expm1(math.Log1p(3) + 0.5)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			data := makeTreeModel(t, treeSpec{
				numFeature: 1,
				objective:  tc.objective,
				baseScore:  tc.baseScore,
				trees:      []map[string]any{constantTree(tc.leaf)},
				treeInfo:   i32s(0),
				indptr:     i32s(0, 1),
			})
			m := mustLoad(t, data)
			raw := make([]float32, 1)
			if err := m.PredictRaw([]float32{0}, 1, 1, raw, PredictOptions{}); err != nil {
				t.Fatal(err)
			}
			approx(t, float64(raw[0]), tc.wantRaw, 2e-5, "raw")
			out := make([]float32, 1)
			if err := m.Predict([]float32{0}, 1, 1, out, PredictOptions{}); err != nil {
				t.Fatal(err)
			}
			approx(t, float64(out[0]), tc.wantOutput, 2e-5, "output")
		})
	}
}

func TestCategoricalSplit(t *testing.T) {
	tree := testTree(
		i32s(1, -1, -1),
		i32s(2, -1, -1),
		i32s(0, 0, 0),
		f64s(0, 1, 2),
		i32s(1, 0, 0),
		i32s(1, 0, 0),
	)
	tree["categories_nodes"] = toAnySlice(i32s(0))
	tree["categories_segments"] = toAnySlice(i32s(0))
	tree["categories_sizes"] = toAnySlice(i32s(3))
	tree["categories"] = toAnySlice(i32s(0, 2, 4))
	data := makeTreeModel(t, treeSpec{
		numFeature:   1,
		objective:    "reg:squarederror",
		baseScore:    "0",
		trees:        []map[string]any{tree},
		treeInfo:     i32s(0),
		indptr:       i32s(0, 1),
		featureTypes: []string{"c"},
	})
	m := mustLoad(t, data)
	inputs := []float32{0, 2, 4, 1, 3, -1, 16777216, 2.9, float32(math.NaN())}
	want := []float32{2, 2, 2, 1, 1, 1, 1, 2, 1}
	for i, x := range inputs {
		out := make([]float32, 1)
		if err := m.Predict([]float32{x}, 1, 1, out, PredictOptions{}); err != nil {
			t.Fatal(err)
		}
		approx(t, float64(out[0]), float64(want[i]), 1e-6, fmt.Sprintf("cat input %v", x))
	}

	// NaN follows default_left=false to the right.
	tree["default_left"] = toAnySlice(i32s(0, 0, 0))
	data = makeTreeModel(t, treeSpec{
		numFeature: 1,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{tree},
		treeInfo:   i32s(0),
		indptr:     i32s(0, 1),
	})
	m = mustLoad(t, data)
	out := make([]float32, 1)
	if err := m.Predict([]float32{float32(math.NaN())}, 1, 1, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(out[0]), 2, 1e-6, "cat NaN default right")
}

func TestDARTWeightDrop(t *testing.T) {
	spec := treeSpec{
		numFeature: 1,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{constantTree(2), constantTree(3)},
		treeInfo:   i32s(0, 0),
		indptr:     i32s(0, 1, 2),
		weightDrop: []float32{0.5, 2.0},
	}
	m := mustLoad(t, makeTreeModel(t, spec))
	if m.BoosterName != "dart" {
		t.Fatalf("BoosterName=%q", m.BoosterName)
	}
	out := make([]float32, 1)
	if err := m.Predict([]float32{0}, 1, 1, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(out[0]), 2*0.5+3*2.0, 1e-6, "dart weight_drop")

	// Legacy dart wrapper carries weight_drop next to gbtree.
	legacy := spec
	legacy.legacyDART = true
	m2 := mustLoad(t, makeTreeModel(t, legacy))
	if m2.BoosterName != "dart" {
		t.Fatalf("legacy BoosterName=%q", m2.BoosterName)
	}
	out2 := make([]float32, 1)
	if err := m2.Predict([]float32{0}, 1, 1, out2, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(out2[0]), 7, 1e-6, "legacy dart weight_drop")
}

func TestGBLinear(t *testing.T) {
	data := makeLinearModel(t, "2", "reg:squarederror", 0, 1, 2, []float32{1.5, -2, 0.5})
	m := mustLoad(t, data)
	if m.BoosterName != "gblinear" || m.NumIterations() != 1 || m.NumFeatures() != 2 {
		t.Fatalf("unexpected metadata: %+v", m)
	}
	out := make([]float32, 1)
	if err := m.Predict([]float32{2, 3}, 1, 2, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(out[0]), 2+1.5*2-2*3+0.5, 1e-5, "gblinear")

	// Multi-output layout: feature-major weights, bias at the end, base_score(0)
	// used for every group as in XGBoost's gblinear predictor.
	data = makeLinearModel(t, "1", "multi:softprob", 2, 1, 2, []float32{1, 2, 3, 4, 5, 6})
	m = mustLoad(t, data)
	raw := make([]float32, 2)
	if err := m.PredictRaw([]float32{10, 20}, 1, 2, raw, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(raw[0]), 1+10*1+20*3+5, 1e-5, "gblinear group0")
	approx(t, float64(raw[1]), 1+10*2+20*4+6, 1e-5, "gblinear group1")
	if err := m.PredictLeafIndices([]float32{10, 20}, 1, 2, make([]float32, 1)); err == nil {
		t.Fatal("expected gblinear leaf prediction to fail")
	}
}

func TestUBJSONLoadMatchesJSON(t *testing.T) {
	tree := testTree(
		i32s(1, -1, -1),
		i32s(2, -1, -1),
		i32s(0, 0, 0),
		f64s(1.5, 0.2, 0.8),
		i32s(1, 0, 0),
		nil,
	)
	spec := treeSpec{
		numFeature: 1,
		objective:  "binary:logistic",
		baseScore:  "0.2",
		trees:      []map[string]any{tree},
		treeInfo:   i32s(0),
		indptr:     i32s(0, 1),
	}
	modelMap := makeTreeModelMap(t, spec)
	data := encodeTreeModel(t, modelMap)
	jsonModel := mustLoad(t, data)

	ubj, err := encodeTestUBJ(modelMap)
	if err != nil {
		t.Fatal(err)
	}
	format, err := DetectFormat(ubj)
	if err != nil || format != FormatUBJ {
		t.Fatalf("DetectFormat=%v err=%v", format, err)
	}
	ubjModel := mustLoad(t, ubj)
	if ubjModel.NumFeatures() != jsonModel.NumFeatures() || ubjModel.ObjectiveName() != jsonModel.ObjectiveName() {
		t.Fatalf("metadata mismatch: %+v vs %+v", ubjModel, jsonModel)
	}
	inputs := []float32{1.499, 1.5, float32(math.NaN())}
	jp := make([]float32, 3)
	up := make([]float32, 3)
	if err := jsonModel.Predict(inputs, 3, 1, jp, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	if err := ubjModel.Predict(inputs, 3, 1, up, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	for i := range jp {
		approx(t, float64(up[i]), float64(jp[i]), 1e-6, fmt.Sprintf("ubj prob[%d]", i))
	}

	// LoadReader honors an explicit format.
	m, err := LoadReader(strings.NewReader(string(ubj)), FormatUBJ)
	if err != nil {
		t.Fatal(err)
	}
	if m.NumFeatures() != 1 {
		t.Fatalf("LoadReader features=%d", m.NumFeatures())
	}
}

func TestMalformedModels(t *testing.T) {
	baseSpec := func() treeSpec {
		return treeSpec{
			numFeature: 1,
			objective:  "reg:squarederror",
			baseScore:  "0",
			trees:      []map[string]any{constantTree(1)},
			treeInfo:   i32s(0),
			indptr:     i32s(0, 1),
		}
	}
	rawCases := map[string][]byte{
		"empty":       {},
		"old_binary":  {'b', 'i', 'n', 'f', 0, 1, 2, 3},
		"invalid":     []byte(`{`),
		"not_object":  []byte(`[1,2,3]`),
		"bad_version": []byte(`{"version":[1,7,0],"learner":{}}`),
	}
	for name, data := range rawCases {
		t.Run(name, func(t *testing.T) {
			if _, err := LoadBytes(data); err == nil {
				t.Fatalf("expected error for %s", name)
			}
		})
	}

	mutate := map[string]func(s *treeSpec){
		"no_objective":     func(s *treeSpec) { s.objective = "   " },
		"bad_objective":    func(s *treeSpec) { s.objective = "reg:madeup" },
		"quantile":         func(s *treeSpec) { s.objective = "reg:quantileerror" },
		"bad_base_score":   func(s *treeSpec) { s.baseScore = "NaN" },
		"bad_tree_info":    func(s *treeSpec) { s.treeInfo = i32s(0, 1) },
		"tree_info_range":  func(s *treeSpec) { s.treeInfo = i32s(3) },
		"bad_indptr":       func(s *treeSpec) { s.indptr = i32s(0, 2) },
		"bad_indptr_start": func(s *treeSpec) { s.indptr = i32s(1, 1) },
		"bad_indptr_order": func(s *treeSpec) { s.indptr = i32s(0, 1, 0) },
		"bad_best_iter":    func(s *treeSpec) { s.attributes = map[string]string{"best_iteration": "-1"} },
		"features_mismatch": func(s *treeSpec) {
			s.featureNames = []string{"a", "b"}
		},
	}
	for name, fn := range mutate {
		t.Run(name, func(t *testing.T) {
			s := baseSpec()
			fn(&s)
			data := makeTreeModel(t, s)
			if _, err := LoadBytes(data); err == nil {
				t.Fatalf("expected error for %s", name)
			}
		})
	}

	// Tree-level structural failures.
	badTrees := map[string]func(tree map[string]any){
		"bad_child": func(tree map[string]any) {
			tree["left_children"] = toAnySlice(i32s(9, -1, -1))
		},
		"bad_split_index": func(tree map[string]any) {
			tree["split_indices"] = toAnySlice(i32s(5, 0, 0))
		},
		"short_conditions": func(tree map[string]any) {
			tree["split_conditions"] = toAnySlice(f64s(0, 1))
		},
		"vector_leaf": func(tree map[string]any) {
			tree["leaf_weights"] = toAnySlice(f64s(0, 0, 0))
		},
		"bad_num_nodes": func(tree map[string]any) {
			tree["tree_param"] = map[string]any{"num_nodes": "99", "num_roots": "1", "size_leaf_vector": "0"}
		},
		"bad_categories_len": func(tree map[string]any) {
			tree["split_type"] = toAnySlice(i32s(1, 0, 0))
			tree["categories_nodes"] = toAnySlice(i32s(0))
			tree["categories_segments"] = toAnySlice(i32s(0))
			tree["categories_sizes"] = toAnySlice(i32s(2))
			tree["categories"] = toAnySlice(i32s(0))
		},
		"bad_category_value": func(tree map[string]any) {
			tree["split_type"] = toAnySlice(i32s(1, 0, 0))
			tree["categories_nodes"] = toAnySlice(i32s(0))
			tree["categories_segments"] = toAnySlice(i32s(0))
			tree["categories_sizes"] = toAnySlice(i32s(1))
			tree["categories"] = toAnySlice(i32s(-1))
		},
	}
	for name, fn := range badTrees {
		t.Run("tree_"+name, func(t *testing.T) {
			tree := testTree(i32s(1, -1, -1), i32s(2, -1, -1), i32s(0, 0, 0), f64s(0, 1, 2), nil, nil)
			fn(tree)
			s := baseSpec()
			s.trees = []map[string]any{tree}
			if _, err := LoadBytes(makeTreeModel(t, s)); err == nil {
				t.Fatalf("expected tree error for %s", name)
			}
		})
	}

	// gblinear weight length must match (num_feature+1)*output_groups.
	badLinear := makeLinearModel(t, "0", "reg:squarederror", 0, 1, 2, []float32{1, 2})
	if _, err := LoadBytes(badLinear); err == nil {
		t.Fatal("expected gblinear weight length error")
	}
}

func TestPredictValidationAndConcurrency(t *testing.T) {
	data := makeTreeModel(t, treeSpec{
		numFeature: 2,
		objective:  "binary:logistic",
		baseScore:  "0.5",
		trees:      []map[string]any{constantTree(0.3)},
		treeInfo:   i32s(0),
		indptr:     i32s(0, 1),
	})
	m := mustLoad(t, data)
	out := make([]float32, 1)
	if err := m.Predict([]float32{0}, 1, 2, out, PredictOptions{}); err == nil {
		t.Fatal("expected input length error")
	}
	if err := m.Predict([]float32{0, 0}, 1, 1, out, PredictOptions{}); err == nil {
		t.Fatal("expected feature count error")
	}
	if err := m.Predict([]float32{0, 0}, 1, 2, nil, PredictOptions{}); err == nil {
		t.Fatal("expected short output error")
	}
	if _, err := m.PredictSingleOutput(make([]float32, 4), 2, 2); err != nil {
		t.Fatal(err)
	}

	// Concurrent reads of an immutable model must be race-free.
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			buf := make([]float32, 10)
			for j := 0; j < 50; j++ {
				if err := m.Predict([]float32{float32(j), 1}, 1, 2, buf[:1], PredictOptions{}); err != nil {
					errs <- err
					return
				}
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
}

// encodeTestUBJ encodes a JSON-like value tree using the same subset of UBJSON
// that XGBoost's writer emits (big-endian, 'L' strings, length-optimized
// arrays, typed numeric arrays).
func encodeTestUBJ(v any) ([]byte, error) {
	var out []byte
	if err := appendTestUBJ(&out, reflect.ValueOf(v)); err != nil {
		return nil, err
	}
	return out, nil
}

func appendUBJInt64(out *[]byte, n int64) {
	var buf [8]byte
	binary.BigEndian.PutUint64(buf[:], uint64(n))
	*out = append(*out, buf[:]...)
}

func appendTestUBJString(out *[]byte, s string) {
	*out = append(*out, 'L')
	appendUBJInt64(out, int64(len(s)))
	*out = append(*out, s...)
}

func appendTestUBJ(out *[]byte, rv reflect.Value) error {
	if !rv.IsValid() {
		*out = append(*out, 'Z')
		return nil
	}
	if rv.Kind() == reflect.Interface {
		return appendTestUBJ(out, rv.Elem())
	}
	if rv.Kind() == reflect.Ptr {
		if rv.IsNil() {
			*out = append(*out, 'Z')
			return nil
		}
		return appendTestUBJ(out, rv.Elem())
	}
	switch rv.Kind() {
	case reflect.Map:
		if rv.Type().Key().Kind() != reflect.String {
			return fmt.Errorf("unsupported map key type %s", rv.Type().Key())
		}
		*out = append(*out, '{')
		keys := make([]string, 0, rv.Len())
		for _, k := range rv.MapKeys() {
			keys = append(keys, k.String())
		}
		sort.Strings(keys)
		for _, k := range keys {
			appendTestUBJString(out, k)
			if err := appendTestUBJ(out, rv.MapIndex(reflect.ValueOf(k))); err != nil {
				return err
			}
		}
		*out = append(*out, '}')
		return nil
	case reflect.Slice, reflect.Array:
		// Typed numeric arrays (unwrap interface elements).
		if rv.Len() > 0 {
			unwrap := func(i int) reflect.Value {
				v := rv.Index(i)
				if v.Kind() == reflect.Interface {
					v = v.Elem()
				}
				return v
			}
			first := unwrap(0)
			kind := first.Kind()
			homogeneous := kind == reflect.Float32 || kind == reflect.Float64 ||
				kind == reflect.Int || kind == reflect.Int32 || kind == reflect.Int64
			for i := 1; homogeneous && i < rv.Len(); i++ {
				if unwrap(i).Kind() != kind {
					homogeneous = false
				}
			}
			if homogeneous {
				switch kind {
				case reflect.Float32:
					*out = append(*out, '[', '$', 'd', '#', 'L')
					appendUBJInt64(out, int64(rv.Len()))
					for i := 0; i < rv.Len(); i++ {
						var b [4]byte
						binary.BigEndian.PutUint32(b[:], math.Float32bits(float32(unwrap(i).Float())))
						*out = append(*out, b[:]...)
					}
					return nil
				case reflect.Float64:
					*out = append(*out, '[', '$', 'D', '#', 'L')
					appendUBJInt64(out, int64(rv.Len()))
					for i := 0; i < rv.Len(); i++ {
						var b [8]byte
						binary.BigEndian.PutUint64(b[:], math.Float64bits(unwrap(i).Float()))
						*out = append(*out, b[:]...)
					}
					return nil
				default:
					*out = append(*out, '[', '$', 'l', '#', 'L')
					appendUBJInt64(out, int64(rv.Len()))
					for i := 0; i < rv.Len(); i++ {
						var b [4]byte
						binary.BigEndian.PutUint32(b[:], uint32(int32(unwrap(i).Int())))
						*out = append(*out, b[:]...)
					}
					return nil
				}
			}
		}
		*out = append(*out, '[', '#', 'L')
		appendUBJInt64(out, int64(rv.Len()))
		for i := 0; i < rv.Len(); i++ {
			if err := appendTestUBJ(out, rv.Index(i)); err != nil {
				return err
			}
		}
		return nil
	case reflect.String:
		*out = append(*out, 'S')
		appendTestUBJString(out, rv.String())
		return nil
	case reflect.Bool:
		if rv.Bool() {
			*out = append(*out, 'T')
		} else {
			*out = append(*out, 'F')
		}
		return nil
	case reflect.Float32, reflect.Float64:
		*out = append(*out, 'D')
		var b [8]byte
		binary.BigEndian.PutUint64(b[:], math.Float64bits(rv.Float()))
		*out = append(*out, b[:]...)
		return nil
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		*out = append(*out, 'L')
		appendUBJInt64(out, rv.Int())
		return nil
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		*out = append(*out, 'L')
		appendUBJInt64(out, int64(rv.Uint()))
		return nil
	default:
		return fmt.Errorf("unsupported UBJSON test value kind %s", rv.Kind())
	}
}

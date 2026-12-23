package xgb

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sync"
	"testing"
)

// --- helpers ---------------------------------------------------------------

func scalarReferenceRaw(m *Model, input []float32, rows, cols int, opt PredictOptions) ([]float32, error) {
	if m.BoosterName == "gblinear" {
		return nil, fmt.Errorf("not a tree model")
	}
	treeBegin, treeEnd, err := m.resolveTreeRange(opt)
	if err != nil {
		return nil, err
	}
	out := make([]float32, rows*m.outputGroups)
	if err := m.initMargins(out, rows, opt.BaseMargin, m.outputGroups, false); err != nil {
		return nil, err
	}
	hasWeightDrop := len(m.WeightDrop) > 0
	for row := 0; row < rows; row++ {
		fvals := input[row*cols : (row+1)*cols]
		for ti := treeBegin; ti < treeEnd; ti++ {
			gid := 0
			if m.outputGroups > 1 {
				gid = int(m.TreeInfo[ti])
			}
			out[row*m.outputGroups+gid] += m.treeWeight(ti, hasWeightDrop) * m.Trees[ti].predictValue(fvals)
		}
	}
	return out, nil
}

func compareFloatSlices(t *testing.T, got, want []float32, tol float64, msg string) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length mismatch got %d want %d", msg, len(got), len(want))
	}
	for i := range got {
		if math.IsNaN(float64(got[i])) && math.IsNaN(float64(want[i])) {
			continue
		}
		if math.Abs(float64(got[i])-float64(want[i])) > tol {
			t.Fatalf("%s: index %d got %v want %v (tol %v)", msg, i, got[i], want[i], tol)
		}
	}
}

func randomTreeMap(rng *rand.Rand, numFeatures, maxDepth int, leafCounter *int) map[string]any {
	nodes := 1
	for d := 0; d < maxDepth; d++ {
		nodes = nodes*2 + 1
	}
	// Randomly choose a smaller full tree depth half the time.
	depth := 1 + rng.Intn(maxDepth)
	nodes = (1 << (depth + 1)) - 1
	internal := (1 << depth) - 1
	left := make([]int, nodes)
	right := make([]int, nodes)
	splitIdx := make([]int, nodes)
	cond := make([]float64, nodes)
	defLeft := make([]int, nodes)
	splitType := make([]int, nodes)
	thresholds := []float64{-2.0, -0.5, 0.0, 0.5, 1.0, 2.5, 10.0, 1e30, -1e30}
	for i := 0; i < nodes; i++ {
		if i < internal {
			left[i] = 2*i + 1
			right[i] = 2*i + 2
			splitIdx[i] = rng.Intn(numFeatures)
			cond[i] = thresholds[rng.Intn(len(thresholds))]
			defLeft[i] = rng.Intn(2)
		} else {
			left[i] = -1
			right[i] = -1
			*leafCounter = *leafCounter + 1
			cond[i] = float64(*leafCounter)*0.137 - 3.1
		}
	}
	return testTree(left, right, splitIdx, cond, defLeft, splitType)
}

func randomInput(rng *rand.Rand, rows, cols int) []float32 {
	vals := []float32{-3, -2.5, -2, -1, -0.5, -0.0, 0, 0.5, 1, 2, 2.5, 10, 1e9, float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN())}
	in := make([]float32, rows*cols)
	for i := range in {
		if rng.Intn(5) == 0 {
			in[i] = vals[rng.Intn(len(vals))]
		} else {
			in[i] = float32(rng.NormFloat64() * 2)
		}
	}
	return in
}

func randomModelJSON(t *testing.T, rng *rand.Rand, numFeatures, numTrees, numClass, maxDepth int, weightDrop []float32) []byte {
	t.Helper()
	leaves := 0
	trees := make([]map[string]any, numTrees)
	for i := 0; i < numTrees; i++ {
		trees[i] = randomTreeMap(rng, numFeatures, maxDepth, &leaves)
	}
	groups := numClass
	if groups < 1 {
		groups = 1
	}
	treeInfo := make([]int, numTrees)
	for i := range treeInfo {
		treeInfo[i] = i % groups
	}
	layerTrees := groups
	if layerTrees < 1 {
		layerTrees = 1
	}
	layers := numTrees / layerTrees
	indptr := make([]int, layers+1)
	for i := 1; i <= layers; i++ {
		indptr[i] = i * layerTrees
	}
	baseScore := "0.25"
	objective := "binary:logistic"
	if numClass > 1 {
		objective = "multi:softprob"
	}
	spec := treeSpec{
		numFeature: numFeatures,
		numClass:   numClass,
		objective:  objective,
		baseScore:  baseScore,
		trees:      trees,
		treeInfo:   treeInfo,
		indptr:     indptr,
		weightDrop: weightDrop,
	}
	return encodeTreeModel(t, makeTreeModelMap(t, spec))
}

// --- compact layout --------------------------------------------------------

func TestCompactMatchesScalarReference(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	for tc := 0; tc < 12; tc++ {
		numFeatures := 1 + rng.Intn(8)
		numTrees := 1 + rng.Intn(12)
		maxDepth := 1 + rng.Intn(6)
		var wd []float32
		if tc%4 == 3 {
			wd = make([]float32, numTrees)
			for i := range wd {
				wd[i] = 0.25 + float32(i%3)*0.3
			}
		}
		data := randomModelJSON(t, rng, numFeatures, numTrees, 1, maxDepth, wd)
		m := mustLoad(t, data)

		rowCounts := []int{1, 7, 15, 16, 17, 63, 64, 257, 600}
		for _, rows := range rowCounts {
			input := randomInput(rng, rows, numFeatures)
			want, err := scalarReferenceRaw(m, input, rows, numFeatures, PredictOptions{})
			if err != nil {
				t.Fatal(err)
			}
			for _, workers := range []int{1, 3} {
				if workers > 1 && rows < predictBlockRows {
					continue
				}
				got := make([]float32, rows)
				opt := PredictOptions{Workers: workers}
				if err := m.PredictRaw(input, rows, numFeatures, got, opt); err != nil {
					t.Fatalf("case %d rows %d workers %d: %v", tc, rows, workers, err)
				}
				compareFloatSlices(t, got, want, 1e-4, fmt.Sprintf("case %d rows %d workers %d", tc, rows, workers))
			}
		}

		// Leaf ids must match the original node ids, serial and parallel.
		rows := 300
		input := randomInput(rng, rows, numFeatures)
		nTrees := m.NumTrees()
		wantLeaf := make([]float32, rows*nTrees)
		for r := 0; r < rows; r++ {
			row := input[r*numFeatures : (r+1)*numFeatures]
			for ti := 0; ti < nTrees; ti++ {
				_, leaf := m.Trees[ti].predict(row)
				wantLeaf[r*nTrees+ti] = float32(leaf)
			}
		}
		for _, workers := range []int{1, 3} {
			gotLeaf := make([]float32, rows*nTrees)
			if err := m.PredictLeafIndicesWithOptions(input, rows, numFeatures, gotLeaf, PredictOptions{Workers: workers}); err != nil {
				t.Fatal(err)
			}
			compareFloatSlices(t, gotLeaf, wantLeaf, 0, fmt.Sprintf("leaf case %d workers %d", tc, workers))
		}
	}
}

func TestCompactCategoricalFallback(t *testing.T) {
	// A tree with a categorical split must still produce identical results
	// through the model API (scalar fallback) at all batch sizes.
	tree := map[string]any{
		"tree_param": map[string]any{
			"num_nodes": "3", "num_roots": "1", "size_leaf_vector": "0",
		},
		"left_children":       toAnySlice(i32s(1, -1, -1)),
		"right_children":      toAnySlice(i32s(2, -1, -1)),
		"split_indices":       toAnySlice(i32s(0, 0, 0)),
		"split_conditions":    toAnySlice(f64s(0, 0.25, 0.75)),
		"default_left":        toAnySlice(i32s(1, 0, 0)),
		"split_type":          toAnySlice(i32s(1, 0, 0)),
		"categories_nodes":    toAnySlice(i32s(0)),
		"categories_segments": toAnySlice(i32s(0)),
		"categories_sizes":    toAnySlice(i32s(2)),
		"categories":          toAnySlice(i32s(2, 5)),
	}
	data := makeTreeModel(t, treeSpec{
		numFeature: 2,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{tree},
		treeInfo:   i32s(0),
		indptr:     i32s(0, 1),
	})
	m := mustLoad(t, data)
	rng := rand.New(rand.NewSource(7))
	for _, rows := range []int{1, 16, 300} {
		input := randomInput(rng, rows, 2)
		want, err := scalarReferenceRaw(m, input, rows, 2, PredictOptions{})
		if err != nil {
			t.Fatal(err)
		}
		got := make([]float32, rows)
		if err := m.PredictRaw(input, rows, 2, got, PredictOptions{}); err != nil {
			t.Fatal(err)
		}
		compareFloatSlices(t, got, want, 1e-6, fmt.Sprintf("categorical rows %d", rows))
	}
}

// --- CSR / base margin / parallel ------------------------------------------

func denseToCSR(input []float32, rows, cols int) (indptr, indices []int, vals []float32, denseMissing []float32) {
	indptr = make([]int, rows+1)
	denseMissing = make([]float32, len(input))
	for r := 0; r < rows; r++ {
		indptr[r] = len(indices)
		for c := 0; c < cols; c++ {
			v := input[r*cols+c]
			if v != v {
				denseMissing[r*cols+c] = float32(math.NaN())
				continue
			}
			indices = append(indices, c)
			vals = append(vals, v)
			denseMissing[r*cols+c] = v
		}
	}
	indptr[rows] = len(indices)
	return
}

func TestCSRPredictionMatchesDense(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	data := randomModelJSON(t, rng, 6, 9, 1, 4, nil)
	m := mustLoad(t, data)
	for _, rows := range []int{1, 17, 300} {
		dense := randomInput(rng, rows, 6)
		// Introduce some explicit NaNs that the CSR path will omit.
		for r := 0; r < rows; r++ {
			if r%3 == 0 {
				dense[r*6] = float32(math.NaN())
			}
		}
		indptr, indices, vals, denseMissing := denseToCSR(dense, rows, 6)
		want := make([]float32, rows)
		if err := m.PredictRaw(denseMissing, rows, 6, want, PredictOptions{Workers: 1}); err != nil {
			t.Fatal(err)
		}
		for _, workers := range []int{1, 2} {
			got := make([]float32, rows)
			if err := m.PredictRawCSR(indptr, indices, vals, rows, 6, got, PredictOptions{Workers: workers}); err != nil {
				t.Fatal(err)
			}
			compareFloatSlices(t, got, want, 1e-5, fmt.Sprintf("csr rows %d workers %d", rows, workers))
			// Transformed prediction should match too.
			gotP := make([]float32, rows)
			wantP := make([]float32, rows)
			if err := m.PredictCSR(indptr, indices, vals, rows, 6, gotP, PredictOptions{Workers: workers}); err != nil {
				t.Fatal(err)
			}
			if err := m.Predict(denseMissing, rows, 6, wantP, PredictOptions{}); err != nil {
				t.Fatal(err)
			}
			compareFloatSlices(t, gotP, wantP, 1e-5, fmt.Sprintf("csr predict rows %d", rows))
		}
	}

	// Validation errors.
	got := make([]float32, 1)
	badIndptr := []int{1, 1}
	if err := m.PredictRawCSR(badIndptr, nil, nil, 1, 6, got, PredictOptions{}); err == nil {
		t.Fatal("expected indptr[0] error")
	}
	if err := m.PredictRawCSR([]int{0, 1}, []int{6}, []float32{1}, 1, 6, got, PredictOptions{}); err == nil {
		t.Fatal("expected column index error")
	}
	if err := m.PredictRawCSR([]int{0, 1}, []int{0}, []float32{1}, 1, 5, got, PredictOptions{}); err == nil {
		t.Fatal("expected feature count error")
	}
	if err := m.PredictRawCSR([]int{0, 2}, []int{0}, []float32{1}, 1, 6, got, PredictOptions{}); err == nil {
		t.Fatal("expected bounds error")
	}
}

func TestCSRWidePath(t *testing.T) {
	// Exceed maxDensifyCols to exercise the wide sparse path.
	cols := maxDensifyCols + 3
	tree := testTree(
		i32s(1, -1, -1),
		i32s(2, -1, -1),
		i32s(cols-1, 0, 0),
		f64s(1.0, -2.0, 3.0),
		i32s(1, 0, 0),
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
	indptr := []int{0, 1, 2, 2}
	indices := []int{cols - 1, 0}
	vals := []float32{0.5, 5}
	out := make([]float32, 3)
	if err := m.PredictRawCSR(indptr, indices, vals, 3, cols, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(out[0]), -2, 1e-5, "wide row0")
	approx(t, float64(out[1]), -2, 1e-5, "wide row1 (feature0 = 5 => left)")
	approx(t, float64(out[2]), -2, 1e-5, "wide row2 (missing default left)")
}

func TestBaseMargin(t *testing.T) {
	tree := testTree(
		i32s(1, -1, -1),
		i32s(2, -1, -1),
		i32s(0, 0, 0),
		f64s(1.5, 0.2, 0.8),
		i32s(1, 0, 0),
		nil,
	)
	m := mustLoad(t, makeTreeModel(t, treeSpec{
		numFeature: 1,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{tree},
		treeInfo:   i32s(0),
		indptr:     i32s(0, 1),
	}))
	out := make([]float32, 3)
	if err := m.PredictRaw([]float32{0, 2, float32(math.NaN())}, 3, 1, out, PredictOptions{BaseMargin: []float32{10, 20, 30}}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(out[0]), 10.2, 1e-5, "base margin row0")
	approx(t, float64(out[1]), 20.8, 1e-5, "base margin row1")
	approx(t, float64(out[2]), 30.2, 1e-5, "base margin row2")

	if err := m.PredictRaw([]float32{0, 2}, 2, 1, out, PredictOptions{BaseMargin: []float32{1, 2, 3}}); err == nil {
		t.Fatal("expected base_margin length error")
	}
	if err := m.PredictRaw([]float32{0}, 1, 1, out, PredictOptions{Workers: -1}); err == nil {
		t.Fatal("expected workers error")
	}

	// gblinear honors per-row base margin.
	lin := mustLoad(t, makeLinearModel(t, "2", "reg:squarederror", 0, 1, 2, []float32{1.5, -2, 0.5}))
	if err := lin.PredictRaw([]float32{2, 3}, 1, 2, out[:1], PredictOptions{BaseMargin: []float32{5}}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(out[0]), 5+1.5*2-2*3+0.5, 1e-5, "gblinear base margin")

	// Multiclass base margin accepts rows*output_groups values.
	mc := mustLoad(t, makeTreeModel(t, treeSpec{
		numFeature: 1,
		numClass:   2,
		objective:  "multi:softprob",
		baseScore:  "0",
		trees:      []map[string]any{constantTree(1), constantTree(2)},
		treeInfo:   i32s(0, 1),
		indptr:     i32s(0, 2),
	}))
	mcOut := make([]float32, 4)
	bm := []float32{10, 20, 30, 40}
	if err := mc.PredictRaw([]float32{0, 0}, 2, 1, mcOut, PredictOptions{BaseMargin: bm}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(mcOut[0]), 11, 1e-5, "mc bm 0")
	approx(t, float64(mcOut[1]), 22, 1e-5, "mc bm 1")
	approx(t, float64(mcOut[2]), 31, 1e-5, "mc bm 2")
	approx(t, float64(mcOut[3]), 42, 1e-5, "mc bm 3")
}

func TestParallelDeterminism(t *testing.T) {
	rng := rand.New(rand.NewSource(123))
	data := randomModelJSON(t, rng, 5, 20, 1, 4, nil)
	m := mustLoad(t, data)
	rows := 2048
	input := randomInput(rng, rows, 5)
	base := make([]float32, rows)
	if err := m.PredictRaw(input, rows, 5, base, PredictOptions{Workers: 1}); err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			goOut := make([]float32, rows)
			if err := m.PredictRaw(input, rows, 5, goOut, PredictOptions{Workers: 4}); err != nil {
				errs <- err
				return
			}
			for j := range goOut {
				if goOut[j] != base[j] {
					errs <- fmt.Errorf("row %d got %v want %v", j, goOut[j], base[j])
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

// --- stats / SHAP / importance --------------------------------------------

func shapTestModel(t *testing.T, withStats bool, weightDrop []float32) (*Model, []byte) {
	t.Helper()
	tree := testTree(
		i32s(1, -1, -1),
		i32s(2, -1, -1),
		i32s(0, 0, 0),
		f64s(1.0, 0.2, 0.8),
		i32s(1, 0, 0),
		nil,
	)
	tree["sum_hessian"] = toAnySlice(f64s(10, 4, 6))
	tree["loss_changes"] = toAnySlice(f64s(1.5, 0, 0))
	spec := treeSpec{
		numFeature: 1,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{tree},
		treeInfo:   i32s(0),
		indptr:     i32s(0, 1),
		weightDrop: weightDrop,
	}
	data := makeTreeModel(t, spec)
	opts := LoadOptions{}
	if withStats {
		opts.KeepStats = true
	}
	m, err := LoadBytesWithOptions(data, opts)
	if err != nil {
		t.Fatal(err)
	}
	return m, data
}

func TestStatsLoadingAndFeatureImportance(t *testing.T) {
	m, data := shapTestModel(t, false, nil)
	if m.HasStats() || m.HasLossChanges() {
		t.Fatal("default load must not retain stats")
	}
	if _, err := m.FeatureImportance(ImportanceTotalGain); err == nil {
		t.Fatal("expected gain importance to require stats")
	}
	if err := m.PredictContribs([]float32{0.5}, 1, 1, make([]float32, 2), PredictOptions{}); err == nil {
		t.Fatal("expected contribs to require stats")
	}
	if imp, err := m.FeatureImportance(ImportanceWeight); err != nil || len(imp) != 1 || imp[0] != 1 {
		t.Fatalf("weight importance without stats: %v err=%v", imp, err)
	}

	ms, _ := shapTestModel(t, true, nil)
	if !ms.HasStats() || !ms.HasLossChanges() {
		t.Fatal("expected stats to be loaded")
	}
	cases := []struct {
		kind ImportanceType
		want float64
	}{
		{ImportanceWeight, 1},
		{ImportanceTotalGain, 1.5},
		{ImportanceGain, 1.5},
		{ImportanceTotalCover, 10},
		{ImportanceCover, 10},
	}
	for _, tc := range cases {
		imp, err := ms.FeatureImportance(tc.kind)
		if err != nil {
			t.Fatal(err)
		}
		approx(t, imp[0], tc.want, 1e-6, fmt.Sprintf("importance kind %d", tc.kind))
	}

	// Two trees using the same feature: Gain/Cover average over splits.
	t1 := testTree(i32s(1, -1, -1), i32s(2, -1, -1), i32s(0, 0, 0), f64s(1, 0.1, 0.9), i32s(0, 0, 0), nil)
	t1["sum_hessian"] = toAnySlice(f64s(5, 2, 3))
	t1["loss_changes"] = toAnySlice(f64s(1.5, 0, 0))
	root := testTree(i32s(1, -1, -1), i32s(2, -1, -1), i32s(0, 0, 0), f64s(1, 0.2, 0.8), i32s(1, 0, 0), nil)
	root["sum_hessian"] = toAnySlice(f64s(10, 4, 6))
	root["loss_changes"] = toAnySlice(f64s(3, 0, 0))
	data2 := makeTreeModel(t, treeSpec{
		numFeature: 1,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{root, t1},
		treeInfo:   i32s(0, 0),
		indptr:     i32s(0, 1, 2),
	})
	m2, err := LoadBytesWithOptions(data2, LoadOptions{KeepStats: true})
	if err != nil {
		t.Fatal(err)
	}
	gain, _ := m2.FeatureImportance(ImportanceTotalGain)
	gainAvg, _ := m2.FeatureImportance(ImportanceGain)
	cover, _ := m2.FeatureImportance(ImportanceTotalCover)
	coverAvg, _ := m2.FeatureImportance(ImportanceCover)
	approx(t, gain[0], 4.5, 1e-6, "total gain two trees")
	approx(t, gainAvg[0], 2.25, 1e-6, "avg gain two trees")
	approx(t, cover[0], 15, 1e-6, "total cover two trees")
	approx(t, coverAvg[0], 7.5, 1e-6, "avg cover two trees")

	// UBJSON stats loading must match JSON.
	spec := treeSpec{
		numFeature: 1,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{root, t1},
		treeInfo:   i32s(0, 0),
		indptr:     i32s(0, 1, 2),
	}
	modelMap := makeTreeModelMap(t, spec)
	ubj, err := encodeTestUBJ(modelMap)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := LoadBytes(ubj); err != nil {
		t.Fatal(err)
	}
	mu, err := LoadBytesWithOptions(ubj, LoadOptions{KeepStats: true})
	if err != nil {
		t.Fatal(err)
	}
	ubjGain, err := mu.FeatureImportance(ImportanceTotalGain)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, ubjGain[0], 4.5, 1e-6, "ubj stats total gain")
	_ = data
}

func TestTreeSHAPAdditivityAndValues(t *testing.T) {
	m, _ := shapTestModel(t, true, nil)
	inputs := []float32{0.5, 2.0, float32(math.NaN())}
	wantContrib := []float64{0.2 - 0.56, 0.8 - 0.56, 0.2 - 0.56}
	wantBias := 0.56
	for i, x := range inputs {
		raw := make([]float32, 1)
		if err := m.PredictRaw([]float32{x}, 1, 1, raw, PredictOptions{}); err != nil {
			t.Fatal(err)
		}
		out := make([]float32, 2)
		if err := m.PredictContribs([]float32{x}, 1, 1, out, PredictOptions{}); err != nil {
			t.Fatal(err)
		}
		approx(t, float64(out[0]), wantContrib[i], 1e-6, fmt.Sprintf("contrib x=%v", x))
		approx(t, float64(out[1]), wantBias, 1e-6, fmt.Sprintf("bias x=%v", x))
		sum := float64(out[0]) + float64(out[1])
		approx(t, sum, float64(raw[0]), 1e-5, fmt.Sprintf("additivity x=%v", x))
	}

	// DART weights scale both contributions and bias.
	md, _ := shapTestModel(t, true, []float32{0.5})
	raw := make([]float32, 1)
	if err := md.PredictRaw([]float32{2.0}, 1, 1, raw, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	out := make([]float32, 2)
	if err := md.PredictContribs([]float32{2.0}, 1, 1, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	sum := float64(out[0]) + float64(out[1])
	approx(t, sum, float64(raw[0]), 1e-5, "dart additivity")
	approx(t, float64(out[1]), 0.56*0.5, 1e-6, "dart bias")
}

func TestTreeSHAPMulticlassAndParallel(t *testing.T) {
	leafTree0 := testTree(i32s(1, -1, -1), i32s(2, -1, -1), i32s(0, 0, 0), f64s(1.0, 0.1, 0.4), i32s(1, 0, 0), nil)
	leafTree0["sum_hessian"] = toAnySlice(f64s(8, 3, 5))
	leafTree0["loss_changes"] = toAnySlice(f64s(1.0, 0, 0))
	leafTree1 := testTree(i32s(1, -1, -1), i32s(2, -1, -1), i32s(1, 0, 0), f64s(0.5, -0.3, 0.7), i32s(0, 1, 0), nil)
	leafTree1["sum_hessian"] = toAnySlice(f64s(6, 2, 4))
	leafTree1["loss_changes"] = toAnySlice(f64s(2.0, 0, 0))
	data := makeTreeModel(t, treeSpec{
		numFeature: 2,
		numClass:   2,
		objective:  "multi:softprob",
		baseScore:  "0.5",
		trees:      []map[string]any{leafTree0, leafTree1},
		treeInfo:   i32s(0, 1),
		indptr:     i32s(0, 2),
	})
	m, err := LoadBytesWithOptions(data, LoadOptions{KeepStats: true})
	if err != nil {
		t.Fatal(err)
	}
	rows := 300
	rng := rand.New(rand.NewSource(11))
	input := randomInput(rng, rows, 2)
	width := 3
	out := make([]float32, rows*2*width)
	if err := m.PredictContribs(input, rows, 2, out, PredictOptions{Workers: 3}); err != nil {
		t.Fatal(err)
	}
	raw := make([]float32, rows*2)
	if err := m.PredictRaw(input, rows, 2, raw, PredictOptions{Workers: 1}); err != nil {
		t.Fatal(err)
	}
	for r := 0; r < rows; r++ {
		for g := 0; g < 2; g++ {
			base := (r*2 + g) * width
			sum := float64(out[base]) + float64(out[base+1]) + float64(out[base+2])
			approx(t, sum, float64(raw[r*2+g]), 1e-4, fmt.Sprintf("mc shap row %d group %d", r, g))
		}
	}
	// Serial and parallel must be identical.
	serial := make([]float32, len(out))
	if err := m.PredictContribs(input, rows, 2, serial, PredictOptions{Workers: 1}); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, serial, out, 1e-7, "shap parallel determinism")
}

func TestTreeSHAPInteractions(t *testing.T) {
	// Tree: split f0, left splits f1, right leaf.
	tree := testTree(
		i32s(1, 3, -1, -1, -1),
		i32s(2, 4, -1, -1, -1),
		i32s(0, 1, 0, 0, 0),
		f64s(1.0, 0.5, 0.9, 0.2, 0.6),
		i32s(1, 1, 0, 0, 0),
		nil,
	)
	tree["sum_hessian"] = toAnySlice(f64s(10, 6, 4, 3, 3))
	tree["loss_changes"] = toAnySlice(f64s(2.0, 1.0, 0, 0, 0))
	data := makeTreeModel(t, treeSpec{
		numFeature: 2,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{tree},
		treeInfo:   i32s(0),
		indptr:     i32s(0, 1),
	})
	m, err := LoadBytesWithOptions(data, LoadOptions{KeepStats: true})
	if err != nil {
		t.Fatal(err)
	}
	inputs := []float32{0.5, 0.2} // goes root left, then left (f1=0.2<0.5) leaf 0.2
	raw := make([]float32, 1)
	if err := m.PredictRaw(inputs, 1, 2, raw, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	width := 3
	inter := make([]float32, width*width)
	if err := m.PredictInteractions(inputs, 1, 2, inter, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	contrib := make([]float32, width)
	if err := m.PredictContribs(inputs, 1, 2, contrib, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	var total float64
	for i := 0; i < width; i++ {
		for j := 0; j < width; j++ {
			total += float64(inter[i*width+j])
		}
		if i < 2 {
			rowSum := 0.0
			for j := 0; j < width; j++ {
				rowSum += float64(inter[i*width+j])
			}
			approx(t, rowSum, float64(contrib[i]), 1e-5, fmt.Sprintf("interaction row %d", i))
		}
		if i < 3 && i != 2 {
			approx(t, float64(inter[i*width+1]), float64(inter[1*width+i]), 1e-6, "interaction symmetry")
		}
	}
	approx(t, total, float64(raw[0]), 1e-5, "interaction total")
	approx(t, float64(inter[2*width+2]), float64(contrib[2]), 1e-6, "interaction bias cell")
}

func TestGBLinearContribsAndInteractions(t *testing.T) {
	m := mustLoad(t, makeLinearModel(t, "2", "reg:squarederror", 0, 1, 3, []float32{1.5, -2, 0.5, 3}))
	inputs := []float32{2, float32(math.NaN()), 4}
	raw := make([]float32, 1)
	if err := m.PredictRaw(inputs, 1, 3, raw, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	if math.IsNaN(float64(raw[0])) {
		t.Fatal("gblinear raw margin is NaN; missing features should contribute 0")
	}
	width := 4
	contrib := make([]float32, width)
	if err := m.PredictContribs(inputs, 1, 3, contrib, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(contrib[0]), 1.5*2, 1e-6, "linear contrib f0")
	approx(t, float64(contrib[1]), 0, 1e-6, "linear contrib missing f1")
	approx(t, float64(contrib[2]), 0.5*4, 1e-6, "linear contrib f2")
	approx(t, float64(contrib[3]), 2+3, 1e-6, "linear bias")
	sum := 0.0
	for _, v := range contrib {
		sum += float64(v)
	}
	approx(t, sum, float64(raw[0]), 1e-5, "linear contrib additivity")

	inter := make([]float32, width*width)
	if err := m.PredictInteractions(inputs, 1, 3, inter, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	total := 0.0
	for i := 0; i < width; i++ {
		total += float64(inter[i*width+i])
		for j := 0; j < width; j++ {
			if i != j && inter[i*width+j] != 0 {
				t.Fatalf("expected zero off-diagonal interaction at %d,%d: %v", i, j, inter[i*width+j])
			}
		}
	}
	approx(t, total, float64(raw[0]), 1e-5, "linear interactions total")
}

func TestStatsRequiredForONNXSHAP(t *testing.T) {
	model, err := LoadONNXBytes(onnxBinaryFixture(t))
	if err != nil {
		t.Fatal(err)
	}
	if model.HasStats() {
		t.Fatal("ONNX model should not report stats")
	}
	out := make([]float32, model.NumFeatures()+1)
	if err := model.PredictContribs(make([]float32, model.NumFeatures()), 1, model.NumFeatures(), out, PredictOptions{}); err == nil {
		t.Fatal("expected ONNX contribs to fail for missing stats")
	}
	if _, err := model.FeatureImportance(ImportanceWeight); err != nil {
		t.Fatalf("weight importance should work without stats: %v", err)
	}
	if _, err := model.FeatureImportance(ImportanceCover); err == nil {
		t.Fatal("expected cover importance to fail for missing stats")
	}
}

func onnxBinaryFixture(t *testing.T) []byte {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "onnx_binary.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	return data
}

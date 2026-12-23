package xgb

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

func TestPropertyDenseCSRAndWorkersEquivalence(t *testing.T) {
	rng := rand.New(rand.NewSource(2024))
	for iter := 0; iter < 15; iter++ {
		rows := 1 + rng.Intn(400)
		cols := 1 + rng.Intn(10)
		numTrees := 1 + rng.Intn(10)
		data := randomModelJSON(t, rng, cols, numTrees, 1, 1+rng.Intn(4), nil)
		m := mustLoad(t, data)
		dense := randomInput(rng, rows, cols)
		var bm []float32
		if iter%3 != 0 {
			bm = make([]float32, rows)
			for i := range bm {
				bm[i] = float32(rng.NormFloat64())
			}
		}
		opt := PredictOptions{BaseMargin: bm}
		base := make([]float32, rows*m.OutputGroups())
		if err := m.PredictRaw(dense, rows, cols, base, opt); err != nil {
			t.Fatal(err)
		}
		// Serial vs auto/requested workers.
		serial := make([]float32, rows*m.OutputGroups())
		optSerial := opt
		optSerial.Workers = 1
		if err := m.PredictRaw(dense, rows, cols, serial, optSerial); err != nil {
			t.Fatal(err)
		}
		compareFloatSlices(t, base, serial, 1e-6, fmt.Sprintf("dense serial iter %d", iter))
		if rows >= predictBlockRows {
			par := make([]float32, rows*m.OutputGroups())
			optPar := opt
			optPar.Workers = 4
			if err := m.PredictRaw(dense, rows, cols, par, optPar); err != nil {
				t.Fatal(err)
			}
			compareFloatSlices(t, base, par, 1e-6, fmt.Sprintf("dense parallel iter %d", iter))
		}

		// Dense vs CSR with NaN entries omitted.
		indptr, indices, vals, denseMissing := denseToCSR(dense, rows, cols)
		want := make([]float32, rows*m.OutputGroups())
		if err := m.PredictRaw(denseMissing, rows, cols, want, PredictOptions{BaseMargin: bm, Workers: 1}); err != nil {
			t.Fatal(err)
		}
		got := make([]float32, rows*m.OutputGroups())
		if err := m.PredictRawCSR(indptr, indices, vals, rows, cols, got, PredictOptions{BaseMargin: bm}); err != nil {
			t.Fatal(err)
		}
		compareFloatSlices(t, got, want, 1e-5, fmt.Sprintf("csr iter %d", iter))
	}
}

func TestPropertyIterationRangeAdditive(t *testing.T) {
	rng := rand.New(rand.NewSource(77))
	cols := 4
	numLayers := 8
	leaves := 0
	trees := make([]map[string]any, numLayers)
	for i := range trees {
		trees[i] = randomTreeMap(rng, cols, 4, &leaves)
	}
	indptr := make([]int, numLayers+1)
	for i := 1; i <= numLayers; i++ {
		indptr[i] = i
	}
	m := mustLoad(t, makeTreeModel(t, treeSpec{
		numFeature: cols,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      trees,
		treeInfo:   make([]int, numLayers),
		indptr:     indptr,
	}))
	rows := 37
	input := randomInput(rng, rows, cols)
	rawRange := func(begin, end int) []float32 {
		out := make([]float32, rows)
		if err := m.PredictRaw(input, rows, cols, out, PredictOptions{
			IterationBegin: begin,
			IterationEnd:   end,
		}); err != nil {
			t.Fatal(err)
		}
		return out
	}
	for _, split := range [][2]int{{0, 3}, {3, 8}, {2, 6}, {5, 5}} {
		left := make([]float32, rows) // base score is 0 for the empty range
		if split[0] > 0 {
			left = rawRange(0, split[0])
		}
		right := rawRange(split[0], split[1])
		target := rawRange(0, split[1])
		for r := 0; r < rows; r++ {
			// With base_score 0, range predictions are additive.
			want := left[r] + right[r]
			if math.Abs(float64(want-target[r])) > 1e-4 {
				t.Fatalf("range split %v row %d: got %v want %v", split, r, want, target[r])
			}
		}
	}
}

// randomStatsTree builds a random numeric tree with consistent sum_hessian:
// every internal node's cover equals the sum of its two children's covers.
func randomStatsTree(rng *rand.Rand, numFeatures, maxDepth int) map[string]any {
	depth := 1 + rng.Intn(maxDepth)
	nodes := (1 << (depth + 1)) - 1
	internal := (1 << depth) - 1
	left := make([]int, nodes)
	right := make([]int, nodes)
	splitIdx := make([]int, nodes)
	cond := make([]float64, nodes)
	defLeft := make([]int, nodes)
	hess := make([]float64, nodes)
	loss := make([]float64, nodes)
	for i := 0; i < nodes; i++ {
		if i < internal {
			left[i] = 2*i + 1
			right[i] = 2*i + 2
			splitIdx[i] = rng.Intn(numFeatures)
			cond[i] = float64(rng.Intn(200)-100) / 100.0
			defLeft[i] = rng.Intn(2)
			loss[i] = rng.Float64() * 3
		} else {
			left[i] = -1
			right[i] = -1
			hess[i] = 1 + rng.Float64()*10
			cond[i] = float64(rng.Intn(200)-100) / 50.0
		}
	}
	for i := internal - 1; i >= 0; i-- {
		hess[i] = hess[left[i]] + hess[right[i]]
	}
	tree := testTree(left, right, splitIdx, cond, defLeft, nil)
	tree["sum_hessian"] = toAnySlice(hess)
	tree["loss_changes"] = toAnySlice(loss)
	return tree
}

func TestPropertySHAPAdditivityRandomModels(t *testing.T) {
	rng := rand.New(rand.NewSource(555))
	for iter := 0; iter < 8; iter++ {
		cols := 1 + rng.Intn(5)
		numTrees := 1 + rng.Intn(5)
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
		rows := 25
		input := randomInput(rng, rows, cols)
		width := cols + 1
		contrib := make([]float32, rows*width)
		if err := m.PredictContribs(input, rows, cols, contrib, PredictOptions{Workers: 1}); err != nil {
			t.Fatalf("iter %d: %v", iter, err)
		}
		raw := make([]float32, rows)
		if err := m.PredictRaw(input, rows, cols, raw, PredictOptions{}); err != nil {
			t.Fatal(err)
		}
		for r := 0; r < rows; r++ {
			sum := 0.0
			for j := 0; j < width; j++ {
				sum += float64(contrib[r*width+j])
			}
			// float32 output accumulation tolerance for deeper trees.
			if math.Abs(sum-float64(raw[r])) > 1e-3 {
				t.Fatalf("iter %d row %d additivity: got %v want %v", iter, r, sum, raw[r])
			}
		}
	}
}

package xgb

import (
	"fmt"
	"math"
	"testing"
)

func TestCompactBoundaryValues(t *testing.T) {
	thresholds := []float32{
		float32(math.Inf(-1)),
		-math.MaxFloat32,
		-1.5,
		-math.SmallestNonzeroFloat32,
		0,
		math.SmallestNonzeroFloat32,
		-math.Float32frombits(1), // -tiny subnormal
		2.0,
		math.MaxFloat32,
		float32(math.Inf(1)),
	}
	probes := []float32{
		float32(math.Inf(-1)),
		-math.MaxFloat32,
		-1.5,
		-math.SmallestNonzeroFloat32,
		-0.0,
		0.0,
		math.SmallestNonzeroFloat32,
		1.5,
		math.MaxFloat32,
		float32(math.Inf(1)),
		float32(math.NaN()),
	}
	for ti, cond := range thresholds {
		for _, defaultLeft := range []bool{true, false} {
			tree := &Tree{
				Left:        []int32{1, -1, -1},
				Right:       []int32{2, -1, -1},
				SplitIndex:  []uint32{0, 0, 0},
				Value:       []float32{cond, -1, 1},
				DefaultLeft: []bool{defaultLeft, false, false},
			}
			m := &Model{
				Version:         [3]int{1, 7, 0},
				numFeatures:     1,
				numTargets:      1,
				outputGroups:    1,
				BoosterName:     "gbtree",
				Trees:           []*Tree{tree},
				TreeInfo:        []int32{0},
				IterationIndptr: []int32{0, 1},
				BaseScore:       []float32{0},
				bestIteration:   -1,
			}
			input := make([]float32, 0, len(probes)*2)
			for _, p := range probes {
				input = append(input, p, -p)
			}
			rows := len(input)
			want, err := scalarReferenceRaw(m, input, rows, 1, PredictOptions{})
			if err != nil {
				t.Fatal(err)
			}
			for _, workers := range []int{1, 2} {
				got := make([]float32, rows)
				if err := m.PredictRaw(input, rows, 1, got, PredictOptions{Workers: workers}); err != nil {
					t.Fatal(err)
				}
				compareFloatSlices(t, got, want, 0,
					fmt.Sprintf("boundary threshold %d cond=%v defaultLeft=%v workers=%d", ti, cond, defaultLeft, workers))
			}
			// Leaf ids must also match.
			wantLeaf := make([]float32, rows)
			for r := 0; r < rows; r++ {
				_, leaf := m.Trees[0].predict(input[r : r+1])
				wantLeaf[r] = float32(leaf)
			}
			gotLeaf := make([]float32, rows)
			if err := m.PredictLeafIndices(input, rows, 1, gotLeaf); err != nil {
				t.Fatal(err)
			}
			compareFloatSlices(t, gotLeaf, wantLeaf, 0,
				fmt.Sprintf("boundary leaf threshold %d cond=%v defaultLeft=%v", ti, cond, defaultLeft))
		}
	}
}

func TestCompactDeepTreeFallback(t *testing.T) {
	depth := 20 // deeper than maxFixedDepth: compact early-exit path
	nodes := 2*depth + 1
	left := make([]int, nodes)
	right := make([]int, nodes)
	splitIdx := make([]int, nodes)
	cond := make([]float64, nodes)
	defLeft := make([]int, nodes)
	for i := 0; i < nodes; i++ {
		if i < depth {
			left[i] = i + 1
			right[i] = depth + 1 + i
			splitIdx[i] = i % 2
			cond[i] = float64(i%4) - 1.5
			defLeft[i] = i % 2
		} else {
			left[i] = -1
			right[i] = -1
			cond[i] = float64(i)*0.1 - 2.0
		}
	}
	tree := testTree(left, right, splitIdx, cond, defLeft, nil)
	m := mustLoad(t, makeTreeModel(t, treeSpec{
		numFeature: 2,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{tree},
		treeInfo:   i32s(0),
		indptr:     i32s(0, 1),
	}))
	inputs := []float32{
		0, 0, -2, -2, 2, 2, float32(math.NaN()), 0, 0, float32(math.NaN()),
		0.5, 0.5, -1, 3, 1, 1, -3, 0, 0, 4,
	}
	rows := len(inputs) / 2
	want, err := scalarReferenceRaw(m, inputs, rows, 2, PredictOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for _, workers := range []int{1, 2} {
		got := make([]float32, rows)
		if err := m.PredictRaw(inputs, rows, 2, got, PredictOptions{Workers: workers}); err != nil {
			t.Fatal(err)
		}
		compareFloatSlices(t, got, want, 1e-6, fmt.Sprintf("deep tree workers=%d", workers))
	}
}

func TestCategoricalTreeSHAPAdditivity(t *testing.T) {
	tree := map[string]any{
		"tree_param": map[string]any{
			"num_nodes": "3", "num_roots": "1", "size_leaf_vector": "0",
		},
		"left_children":       toAnySlice(i32s(1, -1, -1)),
		"right_children":      toAnySlice(i32s(2, -1, -1)),
		"split_indices":       toAnySlice(i32s(0, 0, 0)),
		"split_conditions":    toAnySlice(f64s(0, 0.2, 0.8)),
		"default_left":        toAnySlice(i32s(1, 0, 0)),
		"split_type":          toAnySlice(i32s(1, 0, 0)),
		"categories_nodes":    toAnySlice(i32s(0)),
		"categories_segments": toAnySlice(i32s(0)),
		"categories_sizes":    toAnySlice(i32s(2)),
		"categories":          toAnySlice(i32s(2, 5)),
		"sum_hessian":         toAnySlice(f64s(10, 4, 6)),
		"loss_changes":        toAnySlice(f64s(1, 0, 0)),
	}
	data := makeTreeModel(t, treeSpec{
		numFeature: 1,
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
	cases := []struct {
		x    float32
		leaf float64
	}{
		{2, 0.8},
		{3, 0.2},
		{float32(math.NaN()), 0.2},
	}
	for _, tc := range cases {
		raw := make([]float32, 1)
		if err := m.PredictRaw([]float32{tc.x}, 1, 1, raw, PredictOptions{}); err != nil {
			t.Fatal(err)
		}
		out := make([]float32, 2)
		if err := m.PredictContribs([]float32{tc.x}, 1, 1, out, PredictOptions{}); err != nil {
			t.Fatal(err)
		}
		approx(t, float64(out[1]), 0.56, 1e-6, fmt.Sprintf("cat shap bias x=%v", tc.x))
		approx(t, float64(out[0]), tc.leaf-0.56, 1e-6, fmt.Sprintf("cat shap contrib x=%v", tc.x))
		approx(t, float64(out[0]+out[1]), float64(raw[0]), 1e-5, fmt.Sprintf("cat shap additivity x=%v", tc.x))
	}
}

func TestCSRDuplicateColumnFirstWins(t *testing.T) {
	tree := testTree(
		i32s(1, -1, -1),
		i32s(2, -1, -1),
		i32s(0, 0, 0),
		f64s(0.5, -1, 1),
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
	// First occurrence wins: 2.0 > 0.5 -> right leaf 1.
	out := make([]float32, 1)
	if err := m.PredictRawCSR([]int{0, 2}, []int{0, 0}, []float32{2.0, 0.1}, 1, 1, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	approx(t, float64(out[0]), 1, 1e-6, "csr duplicate first wins")
}

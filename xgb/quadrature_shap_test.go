package xgb

import (
	"encoding/json"
	"math"
	"testing"
)

func makeVectorLeafSHAPModel() map[string]any {
	// Tree structure:
	//   node0: split f0 < 1.0 -> node1 else node2
	//   node1: split f1 < 0.5 -> node3(leaf idx 1) else node4(leaf idx 2)
	//   node2: leaf idx 0
	// leaves: [10,20], [30,40], [50,60]
	return map[string]any{
		"version": toAnySlice([]int{3, 5, 0}),
		"learner": map[string]any{
			"learner_model_param": map[string]any{
				"base_score":  "0",
				"num_feature": "2",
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
						"tree_param":       map[string]any{"num_nodes": "5", "num_roots": "1", "size_leaf_vector": "2"},
						"left_children":    toAnySlice([]int{1, 3, -1, -1, -1}),
						"right_children":   toAnySlice([]int{2, 4, 0, 1, 2}),
						"split_indices":    toAnySlice([]int{0, 1, 0, 0, 0}),
						"split_conditions": toAnySlice([]float64{1.0, 0.5, 0, 0, 0}),
						"default_left":     toAnySlice([]int{0, 0, 0, 0, 0}),
						"split_type":       toAnySlice([]int{0, 0, 0, 0, 0}),
						"base_weights":     toAnySlice([]float64{0, 0, 0, 0, 0, 0, 0, 0, 0, 0}),
						"leaf_weights":     toAnySlice([]float64{10, 20, 30, 40, 50, 60}),
						"sum_hessian":      toAnySlice([]float64{10, 6, 4, 3, 3}),
						"loss_changes":     toAnySlice([]float64{1.0, 0.5, 0, 0, 0}),
					}},
				},
			},
		},
		"attributes": map[string]any{},
	}
}

func makeScalarEquivalentSHAPModel(t *testing.T) *Model {
	t.Helper()
	t0 := testTree(
		i32s(1, 3, -1, -1, -1),
		i32s(2, 4, -1, -1, -1),
		i32s(0, 1, 0, 0, 0),
		f64s(1.0, 0.5, 10, 30, 50),
		i32s(0, 0, 0, 0, 0),
		nil,
	)
	t0["sum_hessian"] = toAnySlice(f64s(10, 6, 4, 3, 3))
	t0["loss_changes"] = toAnySlice(f64s(1.0, 0.5, 0, 0, 0))
	t1 := testTree(
		i32s(1, 3, -1, -1, -1),
		i32s(2, 4, -1, -1, -1),
		i32s(0, 1, 0, 0, 0),
		f64s(1.0, 0.5, 20, 40, 60),
		i32s(0, 0, 0, 0, 0),
		nil,
	)
	t1["sum_hessian"] = toAnySlice(f64s(10, 6, 4, 3, 3))
	t1["loss_changes"] = toAnySlice(f64s(1.0, 0.5, 0, 0, 0))
	data := makeTreeModel(t, treeSpec{
		numFeature: 2,
		numTarget:  2,
		baseScore:  "0",
		objective:  "reg:squarederror",
		trees:      []map[string]any{t0, t1},
		treeInfo:   i32s(0, 1),
		indptr:     i32s(0, 2),
	})
	m, err := LoadBytesWithOptions(data, LoadOptions{KeepStats: true})
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestVectorLeafQuadratureSHAP(t *testing.T) {
	modelMap := makeVectorLeafSHAPModel()
	data, err := json.Marshal(modelMap)
	if err != nil {
		t.Fatal(err)
	}
	m, err := LoadBytesWithOptions(data, LoadOptions{KeepStats: true})
	if err != nil {
		t.Fatal(err)
	}
	scalar := makeScalarEquivalentSHAPModel(t)

	input := []float32{
		0.5, 0.2,
		0.5, 0.8,
		1.5, 0.2,
		float32(math.NaN()), float32(math.NaN()),
	}
	const rows, cols = 4, 2
	groups := m.OutputGroups()
	width := cols + 1

	raw := make([]float32, rows*groups)
	if err := m.PredictRaw(input, rows, cols, raw, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	scalarRaw := make([]float32, rows*groups)
	if err := scalar.PredictRaw(input, rows, cols, scalarRaw, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, raw, scalarRaw, 1e-6, "vector-leaf scalar raw equivalence")

	contrib := make([]float32, rows*groups*width)
	if err := m.PredictContribs(input, rows, cols, contrib, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	scalarContrib := make([]float32, rows*groups*width)
	if err := scalar.PredictContribs(input, rows, cols, scalarContrib, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, contrib, scalarContrib, 1e-5, "vector-leaf scalar contrib equivalence")
	for r := 0; r < rows; r++ {
		for g := 0; g < groups; g++ {
			base := (r*groups + g) * width
			sum := 0.0
			for j := 0; j < width; j++ {
				sum += float64(contrib[base+j])
			}
			approx(t, sum, float64(raw[r*groups+g]), 1e-5, "vector-leaf contrib additivity")
		}
	}

	mwidth := width * width
	inter := make([]float32, rows*groups*mwidth)
	if err := m.PredictInteractions(input, rows, cols, inter, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	scalarInter := make([]float32, rows*groups*mwidth)
	if err := scalar.PredictInteractions(input, rows, cols, scalarInter, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, inter, scalarInter, 1e-5, "vector-leaf scalar interaction equivalence")
	for r := 0; r < rows; r++ {
		for g := 0; g < groups; g++ {
			contribBase := (r*groups + g) * width
			matrixBase := (r*groups + g) * mwidth
			total := 0.0
			for i := 0; i < width; i++ {
				rowSum := 0.0
				for j := 0; j < width; j++ {
					v := float64(inter[matrixBase+i*width+j])
					rowSum += v
					total += v
					if i < cols && i != j {
						approx(t, v, float64(inter[matrixBase+j*width+i]), 1e-6, "vector-leaf interaction symmetry")
					}
				}
				if i < cols {
					approx(t, rowSum, float64(contrib[contribBase+i]), 1e-5, "vector-leaf interaction row sum")
				}
			}
			approx(t, total, float64(raw[r*groups+g]), 1e-5, "vector-leaf interaction total")
			approx(t, float64(inter[matrixBase+cols*width+cols]), float64(contrib[contribBase+cols]), 1e-6, "vector-leaf interaction bias")
		}
	}

	// ApproxContribs remains unsupported for vector-leaf trees, matching XGBoost 3.5.
	out := make([]float32, rows*groups*width)
	if err := m.ApproxContribs(input, rows, cols, out, PredictOptions{}); err == nil {
		t.Fatal("expected vector-leaf ApproxContribs error")
	}
}

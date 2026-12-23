package xgb

import (
	"encoding/json"
	"math"
	"testing"
)

func TestBaseScoreValidation(t *testing.T) {
	cases := []struct {
		name      string
		objective string
		baseScore string
		wantErr   bool
	}{
		{"gamma_zero", "reg:gamma", "0", true},
		{"gamma_negative", "reg:gamma", "-2", true},
		{"gamma_valid", "reg:gamma", "2", false},
		{"squaredlog1p_minus1", "reg:squaredlog1perror", "-1", true},
		{"squaredlog1p_valid", "reg:squaredlog1perror", "-0.5", false},
		{"logistic_gt1", "binary:logistic", "1.5", true},
		{"logistic_lt0", "binary:logistic", "-0.1", true},
		{"logistic_boundary", "binary:logistic", "1", false},
		{"aft_zero", "survival:aft", "0", true},
		{"cox_zero", "survival:cox", "0", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			data := makeTreeModel(t, treeSpec{
				numFeature: 1,
				objective:  tc.objective,
				baseScore:  tc.baseScore,
				trees:      []map[string]any{constantTree(0.1)},
				treeInfo:   i32s(0),
				indptr:     i32s(0, 1),
			})
			m, err := LoadBytes(data)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected base_score validation error for %s=%q", tc.objective, tc.baseScore)
				}
				return
			}
			if err != nil {
				t.Fatalf("load %s base_score=%q: %v", tc.objective, tc.baseScore, err)
			}
			for i, v := range m.BaseScore {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatalf("base margin[%d] is non-finite: %v", i, v)
				}
			}
		})
	}
}

func normalVectorLeafModelMap(t *testing.T, numTarget string) map[string]any {
	t.Helper()
	return map[string]any{
		"version": toAnySlice([]int{3, 5, 0}),
		"learner": map[string]any{
			"learner_model_param": map[string]any{
				"base_score":  "[2.5E-1,-5E-1]",
				"num_feature": "1",
				"num_class":   "0",
				"num_target":  numTarget,
			},
			"objective": map[string]any{"name": "reg:normal"},
			"gradient_booster": map[string]any{
				"name": "gbtree",
				"model": map[string]any{
					"gbtree_model_param": map[string]any{"num_trees": "1", "num_parallel_tree": "1"},
					"tree_info":          toAnySlice([]int{0}),
					"iteration_indptr":   toAnySlice([]int{0, 1}),
					"trees": []any{map[string]any{
						"id": 0,
						"tree_param": map[string]any{
							"num_nodes": "3", "num_roots": "1", "num_deleted": "0",
							"size_leaf_vector": "2",
						},
						"left_children":    toAnySlice([]int{1, -1, -1}),
						"right_children":   toAnySlice([]int{2, -1, -1}),
						"split_indices":    toAnySlice([]int{0, 0, 0}),
						"split_conditions": toAnySlice([]float64{0.5, 0, 0}),
						"default_left":     toAnySlice([]int{0, 0, 0}),
						"split_type":       toAnySlice([]int{0, 0, 0}),
						// node 1 leaf = [1.5, -2.5], node 2 leaf = [3.5, -4.5]
						"base_weights": toAnySlice([]float64{0, 0, 1.5, -2.5, 3.5, -4.5}),
					}},
				},
			},
		},
		"attributes": map[string]any{},
	}
}

func TestNormalObjectiveModels(t *testing.T) {
	data, err := json.Marshal(normalVectorLeafModelMap(t, "2"))
	if err != nil {
		t.Fatal(err)
	}
	m, err := LoadBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	if !m.HasVectorLeaf() || m.NumTargets() != 2 || m.OutputGroups() != 2 {
		t.Fatalf("unexpected normal model metadata: vector=%v targets=%d groups=%d",
			m.HasVectorLeaf(), m.NumTargets(), m.OutputGroups())
	}
	input := []float32{0, 1}
	raw := make([]float32, 4)
	if err := m.PredictRaw(input, 2, 1, raw, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	wantRaw := []float32{1.75, -3, 3.75, -5}
	compareFloatSlices(t, raw, wantRaw, 1e-6, "normal vector-leaf raw")
	out := make([]float32, 4)
	if err := m.Predict(input, 2, 1, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, out, wantRaw, 1e-6, "normal vector-leaf predict (identity transform)")

	// reg:normal requires exactly two targets.
	badData, err := json.Marshal(normalVectorLeafModelMap(t, "1"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := LoadBytes(badData); err == nil {
		t.Fatal("expected reg:normal num_target validation error")
	}

	// Scalar one-output-per-tree normal model also works through the same checks.
	scalarData := makeTreeModel(t, treeSpec{
		numFeature: 1,
		numTarget:  2,
		objective:  "reg:normal",
		baseScore:  "[2.5E-1,-5E-1]",
		trees:      []map[string]any{constantTree(1), constantTree(2)},
		treeInfo:   i32s(0, 1),
		indptr:     i32s(0, 2),
	})
	sm := mustLoad(t, scalarData)
	scalarOut := make([]float32, 2)
	if err := sm.PredictRaw([]float32{0}, 1, 1, scalarOut, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, scalarOut, []float32{1.25, 1.5}, 1e-6, "normal scalar multi-target")
}

func TestDeletedNodesExcludedFromLeaves(t *testing.T) {
	makeDeletedTree := func(reachableDeleted bool) map[string]any {
		rightChild := 2
		if reachableDeleted {
			rightChild = 3
		}
		tree := testTree(
			i32s(1, -1, -1, -1),
			i32s(rightChild, -1, -1, -1),
			i32s(0, 0, 0, 0x7fffffff),
			f64s(0.5, 10, 20, 30),
			i32s(0, 0, 0, 1),
			nil,
		)
		tree["tree_param"] = map[string]any{
			"num_nodes": "4", "num_roots": "1", "size_leaf_vector": "0", "num_deleted": "1",
		}
		return tree
	}

	data := makeTreeModel(t, treeSpec{
		numFeature: 1,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{makeDeletedTree(false)},
		treeInfo:   i32s(0),
		indptr:     i32s(0, 1),
	})
	m := mustLoad(t, data)
	if got := m.NLeaves(); len(got) != 1 || got[0] != 2 {
		t.Fatalf("NLeaves=%v, want [2] (deleted node must not count)", got)
	}
	out := make([]float32, 2)
	if err := m.PredictRaw([]float32{0, 1}, 2, 1, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	compareFloatSlices(t, out, []float32{10, 20}, 0, "deleted node detached prediction")

	// num_deleted must match the detected deleted nodes.
	mismatchTree := makeDeletedTree(false)
	mismatchTree["tree_param"].(map[string]any)["num_deleted"] = "2"
	mismatchData := makeTreeModel(t, treeSpec{
		numFeature: 1,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{mismatchTree},
		treeInfo:   i32s(0),
		indptr:     i32s(0, 1),
	})
	if _, err := LoadBytes(mismatchData); err == nil {
		t.Fatal("expected num_deleted mismatch error")
	}

	// A deleted node reachable from the root must be rejected.
	reachableData := makeTreeModel(t, treeSpec{
		numFeature: 1,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{makeDeletedTree(true)},
		treeInfo:   i32s(0),
		indptr:     i32s(0, 1),
	})
	if _, err := LoadBytes(reachableData); err == nil {
		t.Fatal("expected reachable deleted node error")
	}
}

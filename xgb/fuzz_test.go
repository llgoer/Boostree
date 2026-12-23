package xgb

import (
	"encoding/json"
	"testing"
)

func FuzzJSONNumericSlices(f *testing.F) {
	f.Add([]byte(`[1,2,3]`))
	f.Add([]byte(`[1.5,-2.5,3e38]`))
	f.Add([]byte(`[]`))
	f.Add([]byte(`[18446744073709551615]`))
	f.Fuzz(func(t *testing.T, data []byte) {
		var fi jsonIntSlice
		_ = json.Unmarshal(data, &fi)
		var i32 jsonInt32Slice
		_ = json.Unmarshal(data, &i32)
		var i64 jsonInt64Slice
		_ = json.Unmarshal(data, &i64)
		var f32 jsonFloat32Slice
		_ = json.Unmarshal(data, &f32)
	})
}

func FuzzParseUBJ(f *testing.F) {
	valid := []byte{'L', 0, 0, 0, 2, 'a', 'b', '{', 'L', 0, 0, 0, 1, 'x', 'i', 1, '}'}
	f.Add(valid)
	f.Add([]byte(`{}`))
	f.Add([]byte{})
	f.Fuzz(func(t *testing.T, data []byte) {
		_, _ = parseUBJ(data)
	})
}

func FuzzParseONNX(f *testing.F) {
	f.Add([]byte{0x08, 0x01})
	f.Add([]byte{})
	f.Fuzz(func(t *testing.T, data []byte) {
		_, _ = parseONNXModel(data)
	})
}

func FuzzLoadBytes(f *testing.F) {
	valid := makeTreeModel(f, treeSpec{
		numFeature: 1,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{constantTree(1)},
		treeInfo:   i32s(0),
		indptr:     i32s(0, 1),
	})
	f.Add(valid)
	f.Add([]byte(`{"version":[1,7,0]}`))
	f.Add([]byte{0x08})
	f.Add([]byte(`{"version":[1,7,0],"learner":{"learner_model_param":{"base_score":"0","num_feature":"1","num_class":"0"},"objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gbtree","model":{"gbtree_model_param":{"num_trees":"1","num_parallel_tree":"1"},"tree_info":[0],"iteration_indptr":[0,1],"trees":[{"tree_param":{"num_nodes":"1","num_roots":"1","size_leaf_vector":"1"},"left_children":[-1],"right_children":[-1],"split_indices":[0],"split_conditions":[NaN],"default_left":[0],"split_type":[0]}]}}},"attributes":{}}}`))
	f.Fuzz(func(t *testing.T, data []byte) {
		m, err := LoadBytes(data)
		if err == nil {
			_ = m.NumFeatures()
			_ = m.NumTrees()
			_ = m.HasStats()
		}
		m2, err2 := LoadBytesWithOptions(data, LoadOptions{KeepStats: true})
		if err2 == nil {
			_ = m2.HasStats()
			_ = m2.HasLossChanges()
		}
	})
}

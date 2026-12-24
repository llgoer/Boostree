package main

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/llgoer/boostree/xgb"
)

func TestLoadDatasetHeaderAndLabelColumn(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "data.csv")
	content := "f0,f1,label\n0.1,1.0,1\n0.9,2.0,0\n"
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	ds, err := loadDataset(path, "", "", false, 0)
	if err != nil {
		t.Fatal(err)
	}
	if ds.rows != 2 || ds.cols != 2 {
		t.Fatalf("rows=%d cols=%d", ds.rows, ds.cols)
	}
	if ds.labels[0] != 1 || ds.labels[1] != 0 {
		t.Fatalf("labels=%v", ds.labels)
	}
	if ds.features[0] != 0.1 || ds.features[2] != 0.9 {
		t.Fatalf("features=%v", ds.features)
	}

	// Explicit label column by name.
	content2 := "label,f0,f1\n1,0.1,1.0\n0,0.9,2.0\n"
	if err := os.WriteFile(path, []byte(content2), 0o644); err != nil {
		t.Fatal(err)
	}
	ds, err = loadDataset(path, "label", "", false, 0)
	if err != nil {
		t.Fatal(err)
	}
	if ds.rows != 2 || ds.cols != 2 || ds.labels[0] != 1 || ds.features[0] != 0.1 {
		t.Fatalf("unexpected dataset: %+v", ds)
	}
}

func TestLoadDatasetMissingFeatureBecomesNaN(t *testing.T) {
	path := filepath.Join(t.TempDir(), "data.csv")
	if err := os.WriteFile(path, []byte("0.5,0.2,1\n1.5,,0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	ds, err := loadDataset(path, "", "", false, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsNaN(float64(ds.features[3])) {
		t.Fatalf("expected NaN for empty feature, got %v", ds.features[3])
	}
}

func TestBuildSeriesAndSoftmax(t *testing.T) {
	modelDoc := map[string]any{
		"version": []int{1, 7, 0},
		"learner": map[string]any{
			"learner_model_param": map[string]string{
				"base_score": "5E-1", "num_feature": "1", "num_class": "0", "num_target": "1",
			},
			"objective": map[string]any{"name": "binary:logistic"},
			"gradient_booster": map[string]any{
				"name": "gbtree",
				"model": map[string]any{
					"gbtree_model_param": map[string]string{"num_trees": "1", "num_parallel_tree": "1"},
					"trees": []any{map[string]any{
						"id": 0,
						"tree_param": map[string]string{
							"num_nodes": "1", "num_feature": "1", "num_deleted": "0", "size_leaf_vector": "1",
						},
						"left_children": []int{-1}, "right_children": []int{-1},
						"split_indices": []int{0}, "split_conditions": []float64{0.0},
						"default_left": []int{0}, "split_type": []int{0},
					}},
					"tree_info": []int{0}, "iteration_indptr": []int{0, 1},
				},
			},
		},
	}
	raw, err := json.Marshal(modelDoc)
	if err != nil {
		t.Fatal(err)
	}
	m, err := xgb.LoadBytes(raw)
	if err != nil {
		t.Fatal(err)
	}
	ds := dataset{
		features: []float32{0.1, 0.9},
		labels:   []float64{0, 1},
		rows:     2,
		cols:     1,
	}
	s, err := buildSeries(m, ds, "logloss", 1)
	if err != nil {
		t.Fatal(err)
	}
	if s.Width != 1 || len(s.Preds) != 2 {
		t.Fatalf("unexpected series: %+v", s)
	}
	// Constant raw margin 0 -> sigmoid 0.5.
	for _, p := range s.Preds {
		if math.Abs(p-0.5) > 1e-6 {
			t.Fatalf("pred=%v want 0.5", p)
		}
	}

	out := make([]float32, 3)
	softmaxRow([]float32{1, 2, 3}, out)
	var sum float32
	for _, v := range out {
		sum += v
	}
	if math.Abs(float64(sum-1)) > 1e-6 {
		t.Fatalf("softmax sum=%v", sum)
	}
}

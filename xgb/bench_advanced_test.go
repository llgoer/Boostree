package xgb

import (
	"encoding/json"
	"fmt"
	"math/rand"
	"sync"
	"testing"
)

func BenchmarkXGBPredictWorkers(b *testing.B) {
	f := getXGBBenchFixture(b)
	cols := f.model.NumFeatures()
	rows := 1000
	input := f.input1000[:rows*cols]
	out := make([]float32, rows)
	for _, workers := range []int{1, 2, 4, 0} {
		b.Run(fmt.Sprintf("workers=%d", workers), func(b *testing.B) {
			opt := PredictOptions{Workers: workers}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := f.model.PredictRaw(input, rows, cols, out, opt); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkXGBPredictCSR(b *testing.B) {
	f := getXGBBenchFixture(b)
	cols := f.model.NumFeatures()
	rows := 1000
	input := f.input1000[:rows*cols]
	indptr := make([]int, rows+1)
	indices := make([]int, 0, rows*cols)
	vals := make([]float32, 0, rows*cols)
	for r := 0; r < rows; r++ {
		indptr[r] = len(indices)
		for c := 0; c < cols; c++ {
			indices = append(indices, c)
			vals = append(vals, input[r*cols+c])
		}
	}
	indptr[rows] = len(indices)
	out := make([]float32, rows)
	for _, workers := range []int{1, 4} {
		b.Run(fmt.Sprintf("workers=%d", workers), func(b *testing.B) {
			opt := PredictOptions{Workers: workers}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := f.model.PredictRawCSR(indptr, indices, vals, rows, cols, out, opt); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

type shapBenchFixture struct {
	model *Model
	cols  int
	json  []byte
}

var (
	shapBenchOnce sync.Once
	shapBench     *shapBenchFixture
	shapBenchErr  error
)

func makeStatsBenchFixture(tb testing.TB, cols, trees, depth, rows int) *shapBenchFixture {
	rng := rand.New(rand.NewSource(9))
	treeMaps := make([]map[string]any, trees)
	for i := range treeMaps {
		treeMaps[i] = randomStatsTree(rng, cols, depth)
	}
	indptr := make([]int, trees+1)
	for i := 1; i <= trees; i++ {
		indptr[i] = i
	}
	data := makeTreeModel(tb, treeSpec{
		numFeature: cols,
		objective:  "reg:squarederror",
		baseScore:  "0.3",
		trees:      treeMaps,
		treeInfo:   make([]int, trees),
		indptr:     indptr,
	})
	m, err := LoadBytesWithOptions(data, LoadOptions{KeepStats: true})
	if err != nil {
		return &shapBenchFixture{json: data}
	}
	return &shapBenchFixture{model: m, cols: cols, json: data}
}

func getShapBenchFixture(tb testing.TB) *shapBenchFixture {
	tb.Helper()
	shapBenchOnce.Do(func() {
		shapBench = makeStatsBenchFixture(tb, 17, 50, 5, 64)
		if shapBench.model == nil {
			shapBenchErr = fmt.Errorf("failed to build shap benchmark model")
		}
	})
	if shapBenchErr != nil {
		tb.Fatal(shapBenchErr)
	}
	return shapBench
}

func BenchmarkXGBPredictContribs(b *testing.B) {
	f := getShapBenchFixture(b)
	cols := f.cols
	for _, rows := range []int{1, 64} {
		input := randomInput(rand.New(rand.NewSource(4)), rows, cols)
		out := make([]float32, rows*(cols+1))
		for _, workers := range []int{1, 4} {
			if workers > 1 && rows < predictBlockRows {
				continue
			}
			b.Run(fmt.Sprintf("rows=%d/workers=%d", rows, workers), func(b *testing.B) {
				opt := PredictOptions{Workers: workers}
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if err := f.model.PredictContribs(input, rows, cols, out, opt); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

func BenchmarkXGBPredictInteractions(b *testing.B) {
	f := makeStatsBenchFixture(b, 8, 20, 3, 1)
	cols := f.cols
	input := randomInput(rand.New(rand.NewSource(5)), 1, cols)
	width := cols + 1
	out := make([]float32, width*width)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := f.model.PredictInteractions(input, 1, cols, out, PredictOptions{}); err != nil {
			b.Fatal(err)
		}
	}
}

func makeVectorLeafBenchModel(b *testing.B, cols, trees, depth, targets int) *Model {
	b.Helper()
	nInternal := (1 << depth) - 1
	nNodes := (1 << (depth + 1)) - 1
	nLeaves := 1 << depth
	treeMaps := make([]any, trees)
	indptr := make([]int, trees+1)
	for ti := 0; ti < trees; ti++ {
		left := make([]int, nNodes)
		right := make([]int, nNodes)
		splitIdx := make([]int, nNodes)
		cond := make([]float64, nNodes)
		for i := 0; i < nNodes; i++ {
			if i < nInternal {
				left[i] = 2*i + 1
				right[i] = 2*i + 2
				splitIdx[i] = (i*7 + ti) % cols
				cond[i] = float64(i%5-2) + 0.5
			} else {
				left[i] = -1
				right[i] = i - nInternal
			}
		}
		leafWeights := make([]float64, nLeaves*targets)
		for l := 0; l < nLeaves; l++ {
			for t := 0; t < targets; t++ {
				leafWeights[l*targets+t] = float64((l+t+ti)%11) - 5
			}
		}
		treeMaps[ti] = map[string]any{
			"id":               ti,
			"tree_param":       map[string]any{"num_nodes": fmt.Sprint(nNodes), "num_roots": "1", "size_leaf_vector": fmt.Sprint(targets)},
			"left_children":    toAnySlice(left),
			"right_children":   toAnySlice(right),
			"split_indices":    toAnySlice(splitIdx),
			"split_conditions": toAnySlice(cond),
			"default_left":     toAnySlice(make([]int, nNodes)),
			"split_type":       toAnySlice(make([]int, nNodes)),
			"base_weights":     toAnySlice(make([]float64, nNodes*targets)),
			"leaf_weights":     toAnySlice(leafWeights),
		}
		indptr[ti+1] = ti + 1
	}
	modelMap := map[string]any{
		"version": toAnySlice([]int{3, 5, 0}),
		"learner": map[string]any{
			"learner_model_param": map[string]any{
				"base_score":  "0",
				"num_feature": fmt.Sprint(cols),
				"num_class":   "0",
				"num_target":  fmt.Sprint(targets),
			},
			"objective": map[string]any{"name": "reg:squarederror"},
			"gradient_booster": map[string]any{
				"name": "gbtree",
				"model": map[string]any{
					"gbtree_model_param": map[string]any{"num_trees": fmt.Sprint(trees), "num_parallel_tree": "1"},
					"tree_info":          toAnySlice(make([]int, trees)),
					"iteration_indptr":   toAnySlice(indptr),
					"trees":              treeMaps,
				},
			},
		},
		"attributes": map[string]any{},
	}
	data, err := json.Marshal(modelMap)
	if err != nil {
		b.Fatal(err)
	}
	m, err := LoadBytes(data)
	if err != nil {
		b.Fatal(err)
	}
	return m
}

func BenchmarkXGBPredictVectorLeaf(b *testing.B) {
	const (
		cols    = 17
		rows    = 1000
		trees   = 50
		depth   = 5
		targets = 2
	)
	m := makeVectorLeafBenchModel(b, cols, trees, depth, targets)
	input := randomInput(rand.New(rand.NewSource(6)), rows, cols)
	out := make([]float32, rows*targets)
	for _, workers := range []int{1, 4} {
		b.Run(fmt.Sprintf("workers=%d", workers), func(b *testing.B) {
			opt := PredictOptions{Workers: workers}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := m.PredictRaw(input, rows, cols, out, opt); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkXGBLoadKeepStats(b *testing.B) {
	f := getShapBenchFixture(b)
	b.Run("default", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if _, err := LoadBytes(f.json); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("keep_stats", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if _, err := LoadBytesWithOptions(f.json, LoadOptions{KeepStats: true}); err != nil {
				b.Fatal(err)
			}
		}
	})
}

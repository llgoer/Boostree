package xgb

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"testing"
)

const benchNumFeatures = 17
const benchNumTrees = 100
const benchTreeDepth = 6

type xgbBenchFixture struct {
	model     *Model
	input1000 []float32
	jsonData  []byte
	ubjData   []byte
	onnxData  []byte
}

var (
	benchFixtureOnce sync.Once
	benchFixture     *xgbBenchFixture
	benchFixtureErr  error
)

func benchTree(index, depth, numFeatures int) map[string]any {
	n := (1 << (depth + 1)) - 1
	internal := (1 << depth) - 1
	left := make([]int, n)
	right := make([]int, n)
	splitIdx := make([]int, n)
	defaultLeft := make([]int, n)
	splitType := make([]int, n)
	cond := make([]float64, n)
	for i := 0; i < n; i++ {
		if i < internal {
			left[i] = 2*i + 1
			right[i] = 2*i + 2
			splitIdx[i] = (i*7 + index*3) % numFeatures
			cond[i] = float64((i+index)%17+1) * 0.25
			if (i+index)%3 == 0 {
				defaultLeft[i] = 1
			}
		} else {
			left[i] = -1
			right[i] = -1
			cond[i] = float64((i+index)%23-11) * 0.01
		}
	}
	return testTree(left, right, splitIdx, cond, defaultLeft, splitType)
}

func getXGBBenchFixture(tb testing.TB) *xgbBenchFixture {
	tb.Helper()
	benchFixtureOnce.Do(func() {
		trees := make([]map[string]any, benchNumTrees)
		for i := range trees {
			trees[i] = benchTree(i, benchTreeDepth, benchNumFeatures)
		}
		spec := treeSpec{
			numFeature: benchNumFeatures,
			objective:  "binary:logistic",
			baseScore:  "0.3",
			trees:      trees,
		}
		modelMap := makeTreeModelMap(tb, spec)
		jsonData, err := marshalJSON(modelMap)
		if err != nil {
			benchFixtureErr = err
			return
		}
		ubjData, err := encodeTestUBJ(modelMap)
		if err != nil {
			benchFixtureErr = err
			return
		}
		model, err := LoadBytes(jsonData)
		if err != nil {
			benchFixtureErr = err
			return
		}
		input := make([]float32, 1000*benchNumFeatures)
		for i := range input {
			input[i] = float32((i*37)%101) * 0.05
		}
		onnxData, err := os.ReadFile(filepath.Join("testdata", "onnx_binary.onnx"))
		if err != nil {
			benchFixtureErr = err
			return
		}
		benchFixture = &xgbBenchFixture{
			model:     model,
			input1000: input,
			jsonData:  jsonData,
			ubjData:   ubjData,
			onnxData:  onnxData,
		}
	})
	if benchFixtureErr != nil {
		tb.Fatal(benchFixtureErr)
	}
	return benchFixture
}

func marshalJSON(v any) ([]byte, error) {
	return json.Marshal(v)
}

func BenchmarkXGBPredictSingleRow(b *testing.B) {
	f := getXGBBenchFixture(b)
	cols := f.model.NumFeatures()
	out := make([]float32, 1)
	input := f.input1000[:cols]
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := f.model.Predict(input, 1, cols, out, PredictOptions{}); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkXGBPredictOne(b *testing.B) {
	f := getXGBBenchFixture(b)
	cols := f.model.NumFeatures()
	input := f.input1000[:cols]
	out := make([]float32, 1)
	// Warm the scratch pool so reported allocations reflect steady state.
	if err := f.model.PredictOne(input, out, PredictOptions{}); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := f.model.PredictOne(input, out, PredictOptions{}); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkXGBPredictOneParallel(b *testing.B) {
	f := getXGBBenchFixture(b)
	cols := f.model.NumFeatures()
	input := f.input1000[:cols]
	b.ReportAllocs()
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		out := make([]float32, 1)
		for pb.Next() {
			if err := f.model.PredictOne(input, out, PredictOptions{}); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func BenchmarkXGBPredictBatch(b *testing.B) {
	f := getXGBBenchFixture(b)
	cols := f.model.NumFeatures()
	for _, rows := range []int{1, 16, 1000} {
		b.Run(fmt.Sprintf("rows=%d", rows), func(b *testing.B) {
			input := f.input1000[:rows*cols]
			out := make([]float32, rows)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := f.model.Predict(input, rows, cols, out, PredictOptions{}); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkXGBPredictRawBatch(b *testing.B) {
	f := getXGBBenchFixture(b)
	cols := f.model.NumFeatures()
	for _, rows := range []int{1, 16, 1000} {
		b.Run(fmt.Sprintf("rows=%d", rows), func(b *testing.B) {
			input := f.input1000[:rows*cols]
			out := make([]float32, rows)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := f.model.PredictRaw(input, rows, cols, out, PredictOptions{}); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkXGBLoad(b *testing.B) {
	f := getXGBBenchFixture(b)
	b.Run("json", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if _, err := LoadBytes(f.jsonData); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("ubj", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if _, err := LoadBytes(f.ubjData); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("onnx_fixture", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if _, err := LoadBytes(f.onnxData); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func BenchmarkXGBLoadONNXExternal(b *testing.B) {
	path := os.Getenv("GOXGBOOST_ONNX_MODEL")
	if path == "" {
		b.Skip("set GOXGBOOST_ONNX_MODEL to run external ONNX load benchmark")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := LoadONNXBytes(data); err != nil {
			b.Fatal(err)
		}
	}
}

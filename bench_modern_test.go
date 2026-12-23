package boostree

import (
	"fmt"
	"path/filepath"
	"testing"
)

func benchInputFloat64(rows, cols int) []float64 {
	in := make([]float64, rows*cols)
	for i := range in {
		in[i] = float64((i*37)%101) * 0.05
	}
	return in
}

func BenchmarkEnsembleModernONNXDense(b *testing.B) {
	model, err := XGEnsembleFromFile(filepath.Join("xgb", "testdata", "onnx_binary.onnx"), true)
	if err != nil {
		b.Fatal(err)
	}
	cols := model.NFeatures()
	for _, rows := range []int{1, 16, 1000} {
		b.Run(fmt.Sprintf("rows=%d", rows), func(b *testing.B) {
			input := benchInputFloat64(rows, cols)
			out := make([]float64, rows*model.NOutputGroups())
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := model.PredictDense(input, rows, cols, out, 0, 1); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkEnsembleModernONNXSingle(b *testing.B) {
	model, err := XGEnsembleFromFile(filepath.Join("xgb", "testdata", "onnx_binary.onnx"), true)
	if err != nil {
		b.Fatal(err)
	}
	cols := model.NFeatures()
	input := benchInputFloat64(1, cols)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = model.PredictSingle(input, 0)
	}
}

func BenchmarkEnsembleModernONNXCSR(b *testing.B) {
	model, err := XGEnsembleFromFile(filepath.Join("xgb", "testdata", "onnx_binary.onnx"), true)
	if err != nil {
		b.Fatal(err)
	}
	cols := model.NFeatures()
	const rows = 1000
	indptr := make([]int, rows+1)
	colIdx := make([]int, 0, rows*cols)
	vals := make([]float64, 0, rows*cols)
	for r := 0; r < rows; r++ {
		indptr[r] = len(colIdx)
		for c := 0; c < cols; c++ {
			colIdx = append(colIdx, c)
			vals = append(vals, float64((r*cols+c)%101)*0.05)
		}
	}
	indptr[rows] = len(colIdx)
	out := make([]float64, rows*model.NOutputGroups())

	for _, threads := range []int{1, 4} {
		b.Run(fmt.Sprintf("rows=%d/threads=%d", rows, threads), func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := model.PredictCSR(indptr, colIdx, vals, out, 0, threads); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkEnsembleModernONNXMultiDense(b *testing.B) {
	model, err := XGEnsembleFromFile(filepath.Join("xgb", "testdata", "onnx_multiclass.onnx"), true)
	if err != nil {
		b.Fatal(err)
	}
	cols := model.NFeatures()
	const rows = 16
	input := benchInputFloat64(rows, cols)
	out := make([]float64, rows*model.NOutputGroups())
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := model.PredictDense(input, rows, cols, out, 0, 1); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkEnsembleLegacyXGAgaricusSingle(b *testing.B) {
	model, err := XGEnsembleFromFile(filepath.Join("testdata", "xgagaricus.model"), true)
	if err != nil {
		b.Fatal(err)
	}
	cols := model.NFeatures()
	input := benchInputFloat64(1, cols)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = model.PredictSingle(input, 0)
	}
}

func BenchmarkEnsembleLegacyXGAgaricusDense(b *testing.B) {
	model, err := XGEnsembleFromFile(filepath.Join("testdata", "xgagaricus.model"), true)
	if err != nil {
		b.Fatal(err)
	}
	cols := model.NFeatures()
	for _, rows := range []int{1, 16, 1000} {
		b.Run(fmt.Sprintf("rows=%d", rows), func(b *testing.B) {
			input := benchInputFloat64(rows, cols)
			out := make([]float64, rows*model.NOutputGroups())
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := model.PredictDense(input, rows, cols, out, 0, 1); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkEnsembleModernLoaderONNX(b *testing.B) {
	path := filepath.Join("xgb", "testdata", "onnx_binary.onnx")
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := XGEnsembleFromFile(path, true); err != nil {
			b.Fatal(err)
		}
	}
}

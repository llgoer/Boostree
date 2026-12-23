package boostree

import (
	"fmt"
	"path/filepath"
	"testing"
)

func benchSklearnModelPath(name string) string {
	return filepath.Join("testdata", "sklearn110", name)
}

func BenchmarkSklearn110LoadGBDT(b *testing.B) {
	path := benchSklearnModelPath("bench_gbdt.model")
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := SKEnsembleFromFile(path, true); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkSklearn110LoadHGB(b *testing.B) {
	path := benchSklearnModelPath("bench_hgb.model")
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := SKEnsembleFromFile(path, true); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkSklearn110GBDTPredictDense(b *testing.B) {
	model, err := SKEnsembleFromFile(benchSklearnModelPath("bench_gbdt.model"), false)
	if err != nil {
		b.Fatal(err)
	}
	cols := model.NFeatures()
	for _, rows := range []int{1, 16, 1000} {
		b.Run(fmt.Sprintf("rows=%d", rows), func(b *testing.B) {
			input := benchInputFloat64(rows, cols)
			out := make([]float64, rows*model.NOutputGroups())
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := model.PredictDense(input, rows, cols, out, 0, 1); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkSklearn110GBDTPredictDenseParallel(b *testing.B) {
	model, err := SKEnsembleFromFile(benchSklearnModelPath("bench_gbdt.model"), false)
	if err != nil {
		b.Fatal(err)
	}
	cols := model.NFeatures()
	const rows = 1000
	input := benchInputFloat64(rows, cols)
	out := make([]float64, rows*model.NOutputGroups())
	for _, workers := range []int{1, 4} {
		b.Run(fmt.Sprintf("workers=%d", workers), func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := model.PredictDense(input, rows, cols, out, 0, workers); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkSklearn110HGBPredictDense(b *testing.B) {
	model, err := SKEnsembleFromFile(benchSklearnModelPath("bench_hgb.model"), false)
	if err != nil {
		b.Fatal(err)
	}
	cols := model.NFeatures()
	for _, rows := range []int{1, 16, 1000} {
		b.Run(fmt.Sprintf("rows=%d", rows), func(b *testing.B) {
			input := benchInputFloat64(rows, cols)
			out := make([]float64, rows*model.NOutputGroups())
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := model.PredictDense(input, rows, cols, out, 0, 1); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkSklearn110ForestPredictDense(b *testing.B) {
	model, err := SKEnsembleFromFile(benchSklearnModelPath("bench_rf.model"), false)
	if err != nil {
		b.Fatal(err)
	}
	cols := model.NFeatures()
	const rows = 1000
	input := benchInputFloat64(rows, cols)
	out := make([]float64, rows*model.NOutputGroups())
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := model.PredictDense(input, rows, cols, out, 0, 1); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkSklearn110GBDTPredictCSR(b *testing.B) {
	model, err := SKEnsembleFromFile(benchSklearnModelPath("bench_gbdt.model"), false)
	if err != nil {
		b.Fatal(err)
	}
	cols := model.NFeatures()
	const rows = 1000
	indptr := make([]int, rows+1)
	indices := make([]int, 0, rows*cols)
	values := make([]float64, 0, rows*cols)
	for r := 0; r < rows; r++ {
		indptr[r] = len(indices)
		for c := 0; c < cols; c++ {
			indices = append(indices, c)
			values = append(values, float64((r*cols+c)%101)*0.05)
		}
	}
	indptr[rows] = len(indices)
	out := make([]float64, rows*model.NOutputGroups())
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := model.PredictCSR(indptr, indices, values, out, 0, 1); err != nil {
			b.Fatal(err)
		}
	}
}

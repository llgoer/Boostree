package deepfm

import (
	"os"
	"path/filepath"
	"testing"
)

func benchSetup(b *testing.B) (*Model, []Tensor, []float32) {
	b.Helper()
	fixtures := loadFixtures(b)
	fx := fixtures["app_bn"]
	m, err := Load(filepath.Join("testdata", fx.TwoFile), LoadOptions{})
	if err != nil {
		b.Fatal(err)
	}
	rows := fx.CatShape[0]
	catCols := fx.CatShape[1]
	numCols := fx.NumShape[1]
	feeds := []Tensor{
		Int64Tensor(toInt64(fx.Cat), rows, catCols),
		Float32Tensor(toFloat32(fx.Num), rows, numCols),
	}
	return m, feeds, make([]float32, rows)
}

func BenchmarkDeepFMPredictOne(b *testing.B) {
	m, feeds, out := benchSetup(b)
	one := []Tensor{
		{DType: feeds[0].DType, Shape: feeds[0].Shape[1:], I64: feeds[0].I64[:feeds[0].Shape[1]]},
		{DType: feeds[1].DType, Shape: feeds[1].Shape[1:], F32: feeds[1].F32[:feeds[1].Shape[1]]},
	}
	_ = out
	oneOut := make([]float32, 1)
	// Warm the workspace and feed scratch pools so reported allocations
	// reflect steady state.
	if err := m.PredictOne(one, oneOut, PredictOptions{}); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := m.PredictOne(one, oneOut, PredictOptions{}); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkDeepFMPredictOneParallel(b *testing.B) {
	m, feeds, out := benchSetup(b)
	_ = out
	one := []Tensor{
		{DType: feeds[0].DType, Shape: feeds[0].Shape[1:], I64: feeds[0].I64[:feeds[0].Shape[1]]},
		{DType: feeds[1].DType, Shape: feeds[1].Shape[1:], F32: feeds[1].F32[:feeds[1].Shape[1]]},
	}
	b.ReportAllocs()
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		localOut := make([]float32, 1)
		for pb.Next() {
			if err := m.PredictOne(one, localOut, PredictOptions{}); err != nil {
				b.Error(err)
				return
			}
		}
	})
}

func BenchmarkDeepFMPredictBatch(b *testing.B) {
	m, feeds, out := benchSetup(b)
	if err := m.Predict(feeds, out, PredictOptions{}); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := m.Predict(feeds, out, PredictOptions{}); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkDeepFMPredictBatchParallel(b *testing.B) {
	fixtures := loadFixtures(b)
	fx := fixtures["app_bn"]
	m, err := Load(filepath.Join("testdata", fx.TwoFile), LoadOptions{})
	if err != nil {
		b.Fatal(err)
	}
	const rows = 64
	cat, num, catCols, numCols := repeatTwoInputFixture(fx, rows)
	feeds := []Tensor{
		Int64Tensor(cat, rows, catCols),
		Float32Tensor(num, rows, numCols),
	}
	out := make([]float32, rows)
	opt := PredictOptions{Workers: 4}
	if err := m.Predict(feeds, out, opt); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := m.Predict(feeds, out, opt); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkDeepFMLoad(b *testing.B) {
	data, err := os.ReadFile(filepath.Join("testdata", "fixture_app_bn.onnx"))
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := LoadBytes(data, LoadOptions{}); err != nil {
			b.Fatal(err)
		}
	}
}

package deepfm

import (
	"path/filepath"
	"runtime/debug"
	"testing"
)

func TestDeepFMPredictOneZeroAllocs(t *testing.T) {
	fixtures := loadFixtures(t)
	fx := fixtures["app_bn"]
	m, err := Load(filepath.Join("testdata", fx.TwoFile), LoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	catCols := fx.CatShape[1]
	numCols := fx.NumShape[1]
	one := []Tensor{
		{DType: Int64, Shape: []int{catCols}, I64: toInt64(fx.Cat[:catCols])},
		{DType: Float32, Shape: []int{numCols}, F32: toFloat32(fx.Num[:numCols])},
	}
	out := make([]float32, 1)

	// Warm the workspace and feed scratch pools.
	if err := m.PredictOne(one, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	oldGC := debug.SetGCPercent(-1)
	defer debug.SetGCPercent(oldGC)
	var callErr error
	allocs := testing.AllocsPerRun(100, func() {
		if err := m.PredictOne(one, out, PredictOptions{}); err != nil {
			callErr = err
		}
	})
	if callErr != nil {
		t.Fatal(callErr)
	}
	if allocs != 0 {
		t.Fatalf("PredictOne allocations = %v, want 0", allocs)
	}
}

func TestDeepFMPredictOneZeroAllocsSingleInput(t *testing.T) {
	fixtures := loadFixtures(t)
	fx := fixtures["base_no_bn"]
	m, err := Load(filepath.Join("testdata", fx.SingleFile), LoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	total := fx.CatShape[1] + fx.NumShape[1]
	vals := make([]float32, total)
	for i, v := range fx.Cat[:fx.CatShape[1]] {
		vals[i] = float32(v)
	}
	for i, v := range fx.Num[:fx.NumShape[1]] {
		vals[fx.CatShape[1]+i] = float32(v)
	}
	feed := []Tensor{Float32Tensor(vals, total)}
	out := make([]float32, 1)
	if err := m.PredictOne(feed, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	oldGC := debug.SetGCPercent(-1)
	defer debug.SetGCPercent(oldGC)
	var callErr error
	allocs := testing.AllocsPerRun(100, func() {
		if err := m.PredictOne(feed, out, PredictOptions{}); err != nil {
			callErr = err
		}
	})
	if callErr != nil {
		t.Fatal(callErr)
	}
	if allocs != 0 {
		t.Fatalf("single-input PredictOne allocations = %v, want 0", allocs)
	}
}

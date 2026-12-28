package deepfm

import (
	"path/filepath"
	"testing"
)

func repeatTwoInputFixture(fx fixtureSpec, rows int) ([]int64, []float32, int, int) {
	catCols := fx.CatShape[1]
	numCols := fx.NumShape[1]
	srcRows := fx.CatShape[0]
	cat := make([]int64, rows*catCols)
	num := make([]float32, rows*numCols)
	for r := 0; r < rows; r++ {
		sr := r % srcRows
		for c := 0; c < catCols; c++ {
			cat[r*catCols+c] = int64(fx.Cat[sr*catCols+c])
		}
		for c := 0; c < numCols; c++ {
			num[r*numCols+c] = float32(fx.Num[sr*numCols+c])
		}
	}
	return cat, num, catCols, numCols
}

func TestDeepFMPredictBatchWorkersMatchSingle(t *testing.T) {
	fixtures := loadFixtures(t)
	fx := fixtures["app_bn"]
	m, err := Load(filepath.Join("testdata", fx.TwoFile), LoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	const rows = 96
	cat, num, catCols, numCols := repeatTwoInputFixture(fx, rows)
	feeds := []Tensor{
		Int64Tensor(cat, rows, catCols),
		Float32Tensor(num, rows, numCols),
	}
	want := make([]float32, rows)
	if err := m.Predict(feeds, want, PredictOptions{Workers: 1}); err != nil {
		t.Fatal(err)
	}
	for _, workers := range []int{0, 2, 3, 4, 8} {
		got := make([]float32, rows)
		if err := m.Predict(feeds, got, PredictOptions{Workers: workers}); err != nil {
			t.Fatalf("workers=%d: %v", workers, err)
		}
		if d := maxDiff(got, want); d != 0 {
			t.Fatalf("workers=%d: diff %.6g != 0", workers, d)
		}
	}
	// Output slice validation happens before launching parallel workers.
	short := make([]float32, rows-1)
	if err := m.Predict(feeds, short, PredictOptions{Workers: 4}); err == nil {
		t.Fatal("expected output slice too short error")
	}
}

func TestDeepFMPredictBatchWorkersSingleInput(t *testing.T) {
	fixtures := loadFixtures(t)
	fx := fixtures["base_no_bn"]
	m, err := Load(filepath.Join("testdata", fx.SingleFile), LoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	const rows = 64
	cat, num, catCols, numCols := repeatTwoInputFixture(fx, rows)
	merged := make([]float32, rows*(catCols+numCols))
	for r := 0; r < rows; r++ {
		for c := 0; c < catCols; c++ {
			merged[r*(catCols+numCols)+c] = float32(cat[r*catCols+c])
		}
		copy(merged[r*(catCols+numCols)+catCols:(r+1)*(catCols+numCols)], num[r*numCols:(r+1)*numCols])
	}
	feeds := []Tensor{Float32Tensor(merged, rows, catCols+numCols)}
	want := make([]float32, rows)
	if err := m.Predict(feeds, want, PredictOptions{Workers: 1}); err != nil {
		t.Fatal(err)
	}
	for _, workers := range []int{0, 2, 4} {
		got := make([]float32, rows)
		if err := m.Predict(feeds, got, PredictOptions{Workers: workers}); err != nil {
			t.Fatalf("workers=%d: %v", workers, err)
		}
		if d := maxDiff(got, want); d != 0 {
			t.Fatalf("workers=%d: diff %.6g != 0", workers, d)
		}
	}
}

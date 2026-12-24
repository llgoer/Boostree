package deepfm

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

type fixtureSpec struct {
	TwoFile         string    `json:"two_file"`
	SingleFile      string    `json:"single_file"`
	InputNames      []string  `json:"input_names"`
	SingleInputName string    `json:"single_input_name"`
	CatShape        []int     `json:"cat_shape"`
	NumShape        []int     `json:"num_shape"`
	Cat             []float64 `json:"cat"`
	Num             []float64 `json:"num"`
	Expected        []float64 `json:"expected"`
}

func loadFixtures(t testing.TB) map[string]fixtureSpec {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "fixtures.json"))
	if err != nil {
		t.Fatal(err)
	}
	var out map[string]fixtureSpec
	if err := json.Unmarshal(data, &out); err != nil {
		t.Fatal(err)
	}
	return out
}

func toInt64(vals []float64) []int64 {
	out := make([]int64, len(vals))
	for i, v := range vals {
		out[i] = int64(v)
	}
	return out
}

func toFloat32(vals []float64) []float32 {
	out := make([]float32, len(vals))
	for i, v := range vals {
		out[i] = float32(v)
	}
	return out
}

func maxDiff(got, want []float32) float64 {
	if len(got) != len(want) {
		return math.Inf(1)
	}
	var max float64
	for i := range got {
		d := math.Abs(float64(got[i]) - float64(want[i]))
		if d > max {
			max = d
		}
	}
	return max
}

func TestDeepFMFixturesTwoAndSingle(t *testing.T) {
	fixtures := loadFixtures(t)
	if len(fixtures) == 0 {
		t.Fatal("no fixtures")
	}
	for name, fx := range fixtures {
		t.Run(name, func(t *testing.T) {
			two, err := Load(filepath.Join("testdata", fx.TwoFile), LoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			info := two.Info()
			if info.Opset != 17 || info.NodeCount == 0 {
				t.Fatalf("unexpected info: %+v", info)
			}
			if len(info.Inputs) != 2 || info.Inputs[0].Name != "x_cat" || info.Inputs[1].Name != "x_num" {
				t.Fatalf("unexpected inputs: %+v", info.Inputs)
			}
			if info.Inputs[0].Kind != InputSparseField || info.Inputs[0].DType != Int64 {
				t.Fatalf("unexpected x_cat info: %+v", info.Inputs[0])
			}
			if info.Inputs[1].Kind != InputDenseFloat || info.Inputs[1].DType != Float32 {
				t.Fatalf("unexpected x_num info: %+v", info.Inputs[1])
			}
			if info.Inputs[0].Shape[0] != -1 || info.Inputs[1].Shape[0] != -1 {
				t.Fatalf("expected dynamic batch, got %+v", info.Inputs)
			}
			if len(info.Outputs) != 1 || info.Outputs[0].DType != Float32 {
				t.Fatalf("unexpected outputs: %+v", info.Outputs)
			}
			rows := fx.CatShape[0]
			catCols := fx.CatShape[1]
			numCols := fx.NumShape[1]
			feeds := []Tensor{
				Int64Tensor(toInt64(fx.Cat), rows, catCols),
				Float32Tensor(toFloat32(fx.Num), rows, numCols),
			}
			if err := two.ValidateInputs(feeds); err != nil {
				t.Fatal(err)
			}
			shape, err := two.OutputShape(feeds)
			if err != nil {
				t.Fatal(err)
			}
			if len(shape) != 2 || shape[0] != rows || shape[1] != 1 {
				t.Fatalf("unexpected output shape %v", shape)
			}
			got := make([]float32, rows)
			if err := two.Predict(feeds, got, PredictOptions{}); err != nil {
				t.Fatal(err)
			}
			want := toFloat32(fx.Expected)
			if d := maxDiff(got, want); d > 1e-4 {
				t.Fatalf("two-input max diff %.3g > 1e-4", d)
			}

			// Single input layout.
			single, err := Load(filepath.Join("testdata", fx.SingleFile), LoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			sinfo := single.Info()
			if len(sinfo.Inputs) != 1 || sinfo.Inputs[0].Name != fx.SingleInputName || sinfo.Inputs[0].DType != Float32 {
				t.Fatalf("unexpected single input info: %+v", sinfo.Inputs)
			}
			dense := make([]float32, 0, rows*(catCols+numCols))
			for r := 0; r < rows; r++ {
				for c := 0; c < catCols; c++ {
					dense = append(dense, float32(fx.Cat[r*catCols+c]))
				}
				dense = append(dense, toFloat32(fx.Num[r*numCols:(r+1)*numCols])...)
			}
			sfeeds := []Tensor{Float32Tensor(dense, rows, catCols+numCols)}
			sgot := make([]float32, rows)
			if err := single.Predict(sfeeds, sgot, PredictOptions{}); err != nil {
				t.Fatal(err)
			}
			if d := maxDiff(sgot, want); d > 1e-4 {
				t.Fatalf("single-input max diff %.3g > 1e-4", d)
			}

			// Empty batch should return zero rows without executing dynamic-shape ops.
			empty := []Tensor{
				Int64Tensor(nil, 0, catCols),
				Float32Tensor(nil, 0, numCols),
			}
			eshape, err := two.OutputShape(empty)
			if err != nil || len(eshape) != 2 || eshape[0] != 0 || eshape[1] != 1 {
				t.Fatalf("empty batch shape=%v err=%v", eshape, err)
			}
			if err := two.Predict(empty, nil, PredictOptions{}); err != nil {
				t.Fatalf("empty batch predict: %v", err)
			}

			// PredictOne: batched [1, ...] and unbatched [...] forms.
			one := make([]float32, 1)
			for r := 0; r < rows; r++ {
				catRow := toInt64(fx.Cat[r*catCols : (r+1)*catCols])
				numRow := toFloat32(fx.Num[r*numCols : (r+1)*numCols])
				if err := two.PredictOne([]Tensor{
					Int64Tensor(catRow, 1, catCols),
					Float32Tensor(numRow, 1, numCols),
				}, one, PredictOptions{}); err != nil {
					t.Fatal(err)
				}
				if d := math.Abs(float64(one[0] - want[r])); d > 1e-4 {
					t.Fatalf("row %d PredictOne batched diff %.3g", r, d)
				}
				if err := two.PredictOne([]Tensor{
					Int64Tensor(catRow, catCols),
					Float32Tensor(numRow, numCols),
				}, one, PredictOptions{}); err != nil {
					t.Fatal(err)
				}
				if d := math.Abs(float64(one[0] - want[r])); d > 1e-4 {
					t.Fatalf("row %d PredictOne unbatched diff %.3g", r, d)
				}
				denseRow := make([]float32, 0, catCols+numCols)
				for _, v := range catRow {
					denseRow = append(denseRow, float32(v))
				}
				denseRow = append(denseRow, numRow...)
				if err := single.PredictOne([]Tensor{Float32Tensor(denseRow, len(denseRow))}, one, PredictOptions{}); err != nil {
					t.Fatal(err)
				}
				if d := math.Abs(float64(one[0] - want[r])); d > 1e-4 {
					t.Fatalf("row %d single PredictOne unbatched diff %.3g", r, d)
				}
			}
		})
	}
}

func TestDeepFMLoadErrors(t *testing.T) {
	cases := []struct {
		file string
		want []string
	}{
		{"bad_op.onnx", []string{"Sin", "bad_sin"}},
		{"training_bn.onnx", []string{"BatchNormalization", "training_mode"}},
		{"training_dropout.onnx", []string{"Dropout", "training_mode"}},
		{"bad_gemm_shape.onnx", []string{"Gemm", "inner dimension mismatch"}},
	}
	for _, tc := range cases {
		_, err := Load(filepath.Join("testdata", tc.file), LoadOptions{})
		if err == nil {
			t.Fatalf("%s: expected load error", tc.file)
		}
		for _, w := range tc.want {
			if !strings.Contains(err.Error(), w) {
				t.Fatalf("%s: error %q does not contain %q", tc.file, err.Error(), w)
			}
		}
	}
	if _, err := Load(filepath.Join("testdata", "fixture_app_bn.onnx"), LoadOptions{MaxModelBytes: 16}); err == nil {
		t.Fatal("expected MaxModelBytes error")
	}
	if _, err := LoadBytes([]byte("not an onnx model"), LoadOptions{}); err == nil {
		t.Fatal("expected malformed ONNX error")
	}
}

func TestDeepFMErrorsAndConcurrency(t *testing.T) {
	fixtures := loadFixtures(t)
	fx := fixtures["base_no_bn"]
	m, err := Load(filepath.Join("testdata", fx.TwoFile), LoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	rows := fx.CatShape[0]
	catCols := fx.CatShape[1]
	numCols := fx.NumShape[1]
	feeds := []Tensor{
		Int64Tensor(toInt64(fx.Cat), rows, catCols),
		Float32Tensor(toFloat32(fx.Num), rows, numCols),
	}
	out := make([]float32, rows)
	if err := m.Predict(feeds, out, PredictOptions{Workers: -1}); err == nil {
		t.Fatal("expected workers error")
	}
	if err := m.Predict(feeds, out[:rows-1], PredictOptions{}); err == nil {
		t.Fatal("expected short output error")
	}
	if err := m.Predict([]Tensor{feeds[0]}, out, PredictOptions{}); err == nil {
		t.Fatal("expected input count error")
	}
	badNum := Float32Tensor(toFloat32(fx.Num), rows, numCols+1)
	if err := m.ValidateInputs([]Tensor{feeds[0], badNum}); err == nil {
		t.Fatal("expected feature count validation error")
	}
	if err := m.Predict([]Tensor{Int32Tensor(make([]int32, rows*catCols), rows, catCols), feeds[1]}, out, PredictOptions{}); err == nil {
		t.Fatal("expected dtype error")
	}

	// Concurrent calls on the immutable model.
	want := make([]float32, rows)
	if err := m.Predict(feeds, want, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	errCh := make(chan error, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			buf := make([]float32, rows)
			if err := m.Predict(feeds, buf, PredictOptions{}); err != nil {
				errCh <- err
				return
			}
			if d := maxDiff(buf, want); d > 1e-6 {
				errCh <- err
			}
		}()
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		if err != nil {
			t.Fatal(err)
		}
	}

	// Platt helper matches the training script formula.
	p := []float32{0.1, 0.5, 0.9}
	cal := ApplyPlatt(p, 0.5, -0.2)
	if len(cal) != 3 || cal[1] <= 0 || cal[1] >= 1 {
		t.Fatalf("unexpected Platt output %v", cal)
	}
	if math.Abs(float64(cal[1])-0.45016602) > 1e-6 {
		t.Fatalf("Platt(0.5, 0.5, -0.2) should be ~0.450166, got %v", cal[1])
	}

	// LoadBytes / LoadReader / InputIndex helpers.
	data, err := os.ReadFile(filepath.Join("testdata", fx.SingleFile))
	if err != nil {
		t.Fatal(err)
	}
	m2, err := LoadBytes(data, LoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	m3, err := LoadReader(bytes.NewReader(data), LoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := m2.InputIndex(fx.SingleInputName); !ok {
		t.Fatal("InputIndex failed")
	}
	if len(m3.Info().Inputs) != 1 {
		t.Fatal("LoadReader input count")
	}
	if _, err := Load("does-not-exist.onnx", LoadOptions{}); err == nil {
		t.Fatal("expected missing file error")
	}
}

package deepfm

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

type extraInputJSON struct {
	Name  string    `json:"name"`
	DType string    `json:"dtype"`
	Shape []int     `json:"shape"`
	Data  []float64 `json:"data"`
}

type extraCaseJSON struct {
	File     string           `json:"file"`
	Inputs   []extraInputJSON `json:"inputs"`
	Expected []float64        `json:"expected"`
}

func prodShape(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

func testDataPath() string { return filepath.Join("testdata", "extra_ops.json") }

func TestDeepFMExtraOpsMatchORT(t *testing.T) {
	raw, err := os.ReadFile(testDataPath())
	if err != nil {
		t.Fatal(err)
	}
	var cases map[string]extraCaseJSON
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	if len(cases) == 0 {
		t.Fatal("no extra op cases")
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			m, err := Load(filepath.Join("testdata", tc.File), LoadOptions{})
			if err != nil {
				t.Fatalf("load %s: %v", tc.File, err)
			}
			infos := m.Inputs()
			if len(infos) != len(tc.Inputs) {
				t.Fatalf("model inputs %d != fixture inputs %d", len(infos), len(tc.Inputs))
			}
			byName := make(map[string]extraInputJSON, len(tc.Inputs))
			for _, in := range tc.Inputs {
				byName[in.Name] = in
			}
			rows := 0
			feeds := make([]Tensor, len(infos))
			for i, info := range infos {
				in, ok := byName[info.Name]
				if !ok {
					t.Fatalf("fixture missing input %q", info.Name)
				}
				if rows == 0 {
					rows = in.Shape[0]
				}
				feeds[i] = extraTensorFromJSON(in)
			}
			out := make([]float32, len(tc.Expected))
			if err := m.Predict(feeds, out, PredictOptions{}); err != nil {
				t.Fatalf("Predict: %v", err)
			}
			want := make([]float32, len(tc.Expected))
			for i := range tc.Expected {
				want[i] = float32(tc.Expected[i])
			}
			if d := maxDiff(out, want); d > 1e-4 {
				t.Fatalf("batch max diff %.6g > 1e-4\n got=%v\nwant=%v", d, out, want)
			}
			// Explicit workers must produce the same result. Row-parallel graphs
			// use the parallel path; batch-axis reductions must stay sequential.
			outW := make([]float32, len(tc.Expected))
			if err := m.Predict(feeds, outW, PredictOptions{Workers: 4}); err != nil {
				t.Fatalf("Predict Workers=4: %v", err)
			}
			if d := maxDiff(outW, want); d > 1e-4 {
				t.Fatalf("workers max diff %.6g > 1e-4\n got=%v\nwant=%v", d, outW, want)
			}

			// PredictOne per row using unbatched input shapes.
			shape := m.Outputs()[0].Shape
			if len(shape) > 1 && shape[0] > 0 {
				// Output batch is fixed (for example a batch-axis reduction), so
				// per-row PredictOne is not equivalent to one output row.
				return
			}
			perRow := 1
			if len(shape) > 1 && shape[len(shape)-1] > 0 {
				perRow = shape[len(shape)-1]
			} else {
				// Derive the row width from the full output.
				if rows > 0 && len(tc.Expected)%rows == 0 {
					perRow = len(tc.Expected) / rows
				}
			}
			for r := 0; r < rows; r++ {
				one := make([]Tensor, len(infos))
				for i, info := range infos {
					in := byName[info.Name]
					inner := prodShape(in.Shape[1:])
					start := r * inner
					end := start + inner
					oneIn := in
					oneIn.Shape = append([]int(nil), in.Shape[1:]...)
					oneIn.Data = in.Data[start:end]
					one[i] = extraTensorFromJSON(oneIn)
				}
				oneOut := make([]float32, perRow)
				if err := m.PredictOne(one, oneOut, PredictOptions{}); err != nil {
					t.Fatalf("row %d PredictOne: %v", r, err)
				}
				for c := 0; c < perRow; c++ {
					wantV := want[r*perRow+c]
					if d := math.Abs(float64(oneOut[c] - wantV)); d > 1e-4 {
						t.Fatalf("row %d col %d PredictOne diff %.6g > 1e-4 (got %v want %v)", r, c, d, oneOut[c], wantV)
					}
				}
			}
		})
	}
}

func extraTensorFromJSON(in extraInputJSON) Tensor {
	if in.DType == "int64" {
		vals := make([]int64, len(in.Data))
		for i, v := range in.Data {
			vals[i] = int64(v)
		}
		return Tensor{DType: Int64, Shape: in.Shape, I64: vals}
	}
	vals := make([]float32, len(in.Data))
	for i, v := range in.Data {
		vals[i] = float32(v)
	}
	return Tensor{DType: Float32, Shape: in.Shape, F32: vals}
}

package boostree

import (
	"bufio"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/llgoer/boostree/util"
)

type lgb4Cases struct {
	Features [][]*float64 `json:"features"`
	Models   map[string]struct {
		Raw         interface{} `json:"raw"`
		Transformed interface{} `json:"transformed"`
	} `json:"models"`
}

func flattenPred(v interface{}) []float64 {
	switch x := v.(type) {
	case []interface{}:
		out := make([]float64, 0, len(x))
		for _, e := range x {
			out = append(out, flattenPred(e)...)
		}
		return out
	case float64:
		return []float64{x}
	default:
		return nil
	}
}

func TestLightGBMV4Models(t *testing.T) {
	dir := filepath.Join("testdata", "lgb4")
	casesData, err := os.ReadFile(filepath.Join(dir, "cases.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cases lgb4Cases
	if err := json.Unmarshal(casesData, &cases); err != nil {
		t.Fatal(err)
	}
	rows := len(cases.Features)
	cols := len(cases.Features[0])
	dense := make([]float64, 0, rows*cols)
	for _, row := range cases.Features {
		for _, v := range row {
			if v == nil {
				dense = append(dense, math.NaN())
			} else {
				dense = append(dense, *v)
			}
		}
	}

	for name, tc := range cases.Models {
		t.Run(name, func(t *testing.T) {
			wantRaw := flattenPred(tc.Raw)
			wantTransformed := flattenPred(tc.Transformed)
			for _, ext := range []string{"txt", "json"} {
				modelPath := filepath.Join(dir, name+"."+ext)
				load := func(transform bool) *Ensemble {
					t.Helper()
					if ext == "json" {
						f, err := os.Open(modelPath)
						if err != nil {
							t.Fatal(err)
						}
						defer f.Close()
						m, err := LGEnsembleFromJSON(f, transform)
						if err != nil {
							t.Fatalf("load %s json transform=%v: %v", name, transform, err)
						}
						return m
					}
					m, err := LGEnsembleFromFile(modelPath, transform)
					if err != nil {
						t.Fatalf("load %s text transform=%v: %v", name, transform, err)
					}
					return m
				}

				for _, loadTransform := range []bool{false, true} {
					m := load(loadTransform)
					if m.NFeatures() != cols {
						t.Fatalf("%s (%s) NFeatures=%d want %d", name, ext, m.NFeatures(), cols)
					}
					want := wantRaw
					if loadTransform {
						want = wantTransformed
					}
					if len(want) != rows*m.NOutputGroups() {
						t.Fatalf("%s (%s) expected output size %d != rows*groups %d", name, ext, len(want), rows*m.NOutputGroups())
					}
					got := make([]float64, len(want))
					if err := m.PredictDense(dense, rows, cols, got, 0, 1); err != nil {
						t.Fatal(err)
					}
					for i := range want {
						if math.IsNaN(got[i]) && math.IsNaN(want[i]) {
							continue
						}
						if math.Abs(got[i]-want[i]) > 1e-6 {
							t.Fatalf("%s (%s) transform=%v index %d: got %v want %v", name, ext, loadTransform, i, got[i], want[i])
						}
					}
				}
			}
		})
	}
}

// TestLightGBMV4TextLinearStump covers a 1-leaf linear tree (is_linear=1 with
// num_leaves=1), which has no split arrays at all.
func TestLightGBMV4TextLinearStump(t *testing.T) {
	modelText := `tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=0
objective=regression
feature_names=f0
feature_infos=[0:10]
tree_sizes=100

Tree=0
num_leaves=1
num_cat=0
leaf_value=0.25
is_linear=1
leaf_const=1.0
num_features=1
leaf_features=0
leaf_coeff=2
shrinkage=1

`
	m, err := LGEnsembleFromReader(bufio.NewReader(strings.NewReader(modelText)), true)
	if err != nil {
		t.Fatal(err)
	}
	if m.NEstimators() != 1 || m.NFeatures() != 1 {
		t.Fatalf("unexpected metadata: estimators=%d features=%d", m.NEstimators(), m.NFeatures())
	}
	out := make([]float64, 3)
	inputs := []float64{3.0, math.NaN(), -1.0}
	for i, x := range inputs {
		v := m.PredictSingle([]float64{x}, 0)
		out[i] = v
	}
	if !util.AlmostEqualFloat64(out[0], 1.0+2*3.0, 1e-9) {
		t.Fatalf("linear stump x=3 got %v", out[0])
	}
	if !util.AlmostEqualFloat64(out[1], 0.25, 1e-9) {
		t.Fatalf("linear stump NaN fallback got %v", out[1])
	}
	if !util.AlmostEqualFloat64(out[2], 1.0+2*(-1.0), 1e-9) {
		t.Fatalf("linear stump x=-1 got %v", out[2])
	}
}

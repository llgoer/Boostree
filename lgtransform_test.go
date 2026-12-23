package boostree

import (
	"bufio"
	"math"
	"strings"
	"testing"

	"github.com/llgoer/boostree/transformation"
)

func sigmoidF(x float64) float64 {
	return 1.0 / (1.0 + math.Exp(-x))
}

func softmaxF(vals []float64) []float64 {
	sum := 0.0
	out := make([]float64, len(vals))
	for i, v := range vals {
		out[i] = math.Exp(v)
		sum += out[i]
	}
	for i := range out {
		out[i] /= sum
	}
	return out
}

func TestLGTransformBuilder(t *testing.T) {
	cases := []struct {
		name      string
		objective string
		groups    int
		raw       []float64
		want      []float64
	}{
		{"regression", "regression", 1, []float64{2}, []float64{2}},
		{"regression_sqrt_pos", "regression sqrt", 1, []float64{2}, []float64{4}},
		{"regression_sqrt_neg", "regression sqrt", 1, []float64{-2}, []float64{-4}},
		{"regression_l1", "regression_l1", 1, []float64{1.5}, []float64{1.5}},
		{"regression_l1_sqrt", "regression_l1 sqrt", 1, []float64{1.5}, []float64{2.25}},
		{"huber", "huber", 1, []float64{1.5}, []float64{1.5}},
		{"fair", "fair", 1, []float64{1.5}, []float64{1.5}},
		{"mape", "mape", 1, []float64{1.5}, []float64{1.5}},
		{"quantile", "quantile alpha:0.9", 1, []float64{1.5}, []float64{1.5}},
		{"poisson", "poisson", 1, []float64{0.5}, []float64{math.Exp(0.5)}},
		{"gamma", "gamma", 1, []float64{0.5}, []float64{math.Exp(0.5)}},
		{"tweedie", "tweedie", 1, []float64{0.5}, []float64{math.Exp(0.5)}},
		{"binary_sigmoid1", "binary sigmoid:1", 1, []float64{1}, []float64{sigmoidF(1)}},
		{"binary_sigmoid2", "binary sigmoid:2", 1, []float64{1}, []float64{sigmoidF(2)}},
		{"cross_entropy", "cross_entropy", 1, []float64{0.5}, []float64{sigmoidF(0.5)}},
		{"cross_entropy_lambda", "cross_entropy_lambda", 1, []float64{0.5}, []float64{math.Log1p(math.Exp(0.5))}},
		{"lambdarank", "lambdarank", 1, []float64{1.2}, []float64{1.2}},
		{"rank_xendcg", "rank_xendcg", 1, []float64{1.2}, []float64{1.2}},
		{"custom", "custom", 1, []float64{1.2}, []float64{1.2}},
		{"alias_mse", "mse", 1, []float64{1.2}, []float64{1.2}},
		{"alias_l1", "l1", 1, []float64{1.2}, []float64{1.2}},
		{"alias_mae", "mae", 1, []float64{1.2}, []float64{1.2}},
		{"alias_xentropy", "xentropy", 1, []float64{0.5}, []float64{sigmoidF(0.5)}},
		{"alias_xentlambda", "xentlambda", 1, []float64{0.5}, []float64{math.Log1p(math.Exp(0.5))}},
		{"multiclass", "multiclass num_class:2", 2, []float64{1, 2}, softmaxF([]float64{1, 2})},
		{"alias_softmax", "softmax num_class:2", 2, []float64{1, 2}, softmaxF([]float64{1, 2})},
		{"multiclassova", "multiclassova num_class:2 sigmoid:2", 2, []float64{1, 2},
			[]float64{sigmoidF(2), sigmoidF(4)}},
		{"alias_ova", "ova num_class:2 sigmoid:1", 2, []float64{1, 2},
			[]float64{sigmoidF(1), sigmoidF(2)}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			tr, err := buildLGTransform(tc.objective, tc.groups, false, true)
			if err != nil {
				t.Fatalf("build transform: %v", err)
			}
			if tr.NOutputGroups() != len(tc.want) {
				t.Fatalf("NOutputGroups=%d want %d", tr.NOutputGroups(), len(tc.want))
			}
			out := make([]float64, len(tc.want))
			if err := tr.Transform(tc.raw, out, 0); err != nil {
				t.Fatalf("transform: %v", err)
			}
			for i := range tc.want {
				if math.Abs(out[i]-tc.want[i]) > 1e-9 {
					t.Fatalf("output[%d]=%v want %v", i, out[i], tc.want[i])
				}
			}
		})
	}

	// Raw selection for disabled transform and random-forest average_output.
	for _, tc := range []struct {
		load, avg bool
	}{{false, false}, {true, true}} {
		tr, err := buildLGTransform("binary sigmoid:1", 1, tc.avg, tc.load)
		if err != nil {
			t.Fatal(err)
		}
		if tr.Type() != transformation.Raw {
			t.Fatalf("expected raw transform (load=%v avg=%v), got %s", tc.load, tc.avg, tr.Name())
		}
	}
	if _, err := buildLGTransform("", 1, false, true); err == nil {
		t.Fatal("expected empty objective error")
	}
	if _, err := buildLGTransform("multiclass num_class:3", 2, false, true); err == nil {
		t.Fatal("expected multiclass num_class mismatch error")
	}
	if _, err := buildLGTransform("not_a_real_objective", 1, false, true); err == nil {
		t.Fatal("expected unknown objective error")
	}
}

func TestLightGBMV4VersionGate(t *testing.T) {
	modelText := `tree
version=v5
num_class=1
num_tree_per_iteration=1
max_feature_idx=0
objective=regression
tree_sizes=1
`
	if _, err := LGEnsembleFromReader(bufio.NewReader(strings.NewReader(modelText)), false); err == nil {
		t.Fatal("expected unsupported v5 error")
	}
}

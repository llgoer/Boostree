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
		{"alias_l2_root", "l2_root", 1, []float64{1.2}, []float64{1.2}},
		{"alias_root_mse", "root_mean_squared_error", 1, []float64{1.2}, []float64{1.2}},
		{"alias_rmse", "rmse", 1, []float64{1.2}, []float64{1.2}},
		{"alias_mean_absolute_error", "mean_absolute_error", 1, []float64{1.2}, []float64{1.2}},
		{"alias_mean_absolute_percentage_error", "mean_absolute_percentage_error", 1, []float64{1.2}, []float64{1.2}},
		{"alias_ovr", "ovr num_class:2 sigmoid:1", 2, []float64{1, 2},
			[]float64{sigmoidF(1), sigmoidF(2)}},
		{"alias_xe_ndcg", "xe_ndcg", 1, []float64{1.2}, []float64{1.2}},
		{"alias_xe_ndcg_mart", "xe_ndcg_mart", 1, []float64{1.2}, []float64{1.2}},
		{"alias_xendcg_mart", "xendcg_mart", 1, []float64{1.2}, []float64{1.2}},
		{"alias_none", "none", 1, []float64{1.2}, []float64{1.2}},
		{"alias_null", "null", 1, []float64{1.2}, []float64{1.2}},
		{"alias_na", "na", 1, []float64{1.2}, []float64{1.2}},
		{"uppercase", "  BINARY  Sigmoid:2  ", 1, []float64{1}, []float64{sigmoidF(2)}},
		{"sqrt_ignored_huber", "huber sqrt", 1, []float64{2}, []float64{2}},
		{"sqrt_ignored_poisson", "poisson sqrt", 1, []float64{0.5}, []float64{math.Exp(0.5)}},
		{"sqrt_ignored_gamma", "gamma sqrt", 1, []float64{0.5}, []float64{math.Exp(0.5)}},
		{"sqrt_ignored_tweedie", "tweedie sqrt", 1, []float64{0.5}, []float64{math.Exp(0.5)}},
		{"fair_sqrt", "fair sqrt", 1, []float64{2}, []float64{4}},
		{"quantile_sqrt", "quantile sqrt alpha:0.5", 1, []float64{2}, []float64{4}},
		{"mape_sqrt", "mape sqrt", 1, []float64{2}, []float64{4}},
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
	for _, tc := range []struct {
		name      string
		objective string
		groups    int
	}{
		{"sigmoid_zero", "binary sigmoid:0", 1},
		{"sigmoid_negative", "binary sigmoid:-1", 1},
		{"ova_sigmoid_zero", "multiclassova num_class:2 sigmoid:0", 2},
		{"sigmoid_nan", "binary sigmoid:NaN", 1},
		{"num_class_zero", "multiclass num_class:0", 1},
		{"num_class_negative", "multiclass num_class:-2", 1},
		{"num_class_fractional", "multiclass num_class:2.5", 2},
		{"ova_num_class_mismatch", "multiclassova num_class:3", 2},
		{"unknown_flag", "regression sqrt_bad", 1},
		{"unknown_param", "binary sig:1", 1},
		{"unknown_huber_flag", "huber alpha_bad:1", 1},
	} {
		t.Run("error_"+tc.name, func(t *testing.T) {
			if _, err := buildLGTransform(tc.objective, tc.groups, false, true); err == nil {
				t.Fatalf("expected error for %q", tc.objective)
			}
		})
	}
}

func TestResolveLGObjectiveString(t *testing.T) {
	cases := []struct {
		name      string
		objective string
		regSqrt   bool
		want      string
	}{
		{"no_reg_sqrt", "regression", false, "regression"},
		{"reg_sqrt", "regression", true, "regression sqrt"},
		{"already_sqrt", "regression sqrt", true, "regression sqrt"},
		{"alias", "mse", true, "mse sqrt"},
		{"non_regression", "binary", true, "binary"},
		{"empty", "", true, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := resolveLGObjectiveString(tc.objective, tc.regSqrt); got != tc.want {
				t.Fatalf("resolve=%q want %q", got, tc.want)
			}
		})
	}
}

func TestLightGBMV4ObjectiveMetadataFallback(t *testing.T) {
	modelText := `tree
version=v4
num_class=1
num_tree_per_iteration=1
max_feature_idx=0
objective=regression
reg_sqrt=true
tree_sizes=100

Tree=0
num_leaves=1
num_cat=0
leaf_value=2
is_linear=0
shrinkage=1

`
	m, err := LGEnsembleFromReader(bufio.NewReader(strings.NewReader(modelText)), true)
	if err != nil {
		t.Fatal(err)
	}
	got := m.PredictSingle([]float64{0}, 0)
	if math.Abs(got-4) > 1e-9 {
		t.Fatalf("reg_sqrt transform got %v want 4", got)
	}

	jsonModel := `{
  "name": "tree",
  "version": "v4",
  "num_class": 1,
  "num_tree_per_iteration": 1,
  "max_feature_idx": 0,
  "objective": "regression",
  "reg_sqrt": true,
  "tree_info": [{
    "num_leaves": 1,
    "num_cat": 0,
    "tree_structure": {"leaf_value": 2, "leaf_count": 1}
  }]
}`
	jm, err := LGEnsembleFromJSON(strings.NewReader(jsonModel), true)
	if err != nil {
		t.Fatal(err)
	}
	got = jm.PredictSingle([]float64{0}, 0)
	if math.Abs(got-4) > 1e-9 {
		t.Fatalf("json reg_sqrt transform got %v want 4", got)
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

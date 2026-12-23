package boostree

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/llgoer/boostree/transformation"
)

// lgObjectiveSpec is the parsed form of LightGBM's model `objective` field,
// e.g. "binary sigmoid:1", "multiclass num_class:5", "regression sqrt".
type lgObjectiveSpec struct {
	name   string
	params map[string]string
	flags  map[string]bool
}

func normalizeLGObjectiveAlias(name string) string {
	switch name {
	case "regression", "regression_l2", "mean_squared_error", "mse", "l2",
		"l2_root", "root_mean_squared_error", "rmse":
		return "regression"
	case "regression_l1", "mean_absolute_error", "l1", "mae":
		return "regression_l1"
	case "multiclass", "softmax":
		return "multiclass"
	case "multiclassova", "multiclass_ova", "ova", "ovr":
		return "multiclassova"
	case "xentropy", "cross_entropy":
		return "cross_entropy"
	case "xentlambda", "cross_entropy_lambda":
		return "cross_entropy_lambda"
	case "mean_absolute_percentage_error", "mape":
		return "mape"
	case "rank_xendcg", "xendcg", "xe_ndcg", "xe_ndcg_mart", "xendcg_mart":
		return "rank_xendcg"
	case "none", "null", "custom", "na":
		return "custom"
	}
	return name
}

func parseLGObjective(s string) (lgObjectiveSpec, error) {
	spec := lgObjectiveSpec{
		params: map[string]string{},
		flags:  map[string]bool{},
	}
	fields := strings.Fields(s)
	if len(fields) == 0 {
		return spec, fmt.Errorf("empty objective field")
	}
	spec.name = normalizeLGObjectiveAlias(fields[0])
	for _, tok := range fields[1:] {
		if k, v, ok := strings.Cut(tok, ":"); ok {
			spec.params[k] = v
		} else {
			spec.flags[tok] = true
		}
	}
	return spec, nil
}

func (s lgObjectiveSpec) floatParam(name string, def float64) (float64, error) {
	raw, ok := s.params[name]
	if !ok || raw == "" {
		return def, nil
	}
	v, err := strconv.ParseFloat(raw, 64)
	if err != nil {
		return 0, fmt.Errorf("objective %q parameter %s=%q: %w", s.name, name, raw, err)
	}
	return v, nil
}

func (s lgObjectiveSpec) intParam(name string, def int) (int, error) {
	raw, ok := s.params[name]
	if !ok || raw == "" {
		return def, nil
	}
	v, err := strconv.Atoi(raw)
	if err != nil {
		fv, ferr := strconv.ParseFloat(raw, 64)
		if ferr != nil {
			return 0, fmt.Errorf("objective %q parameter %s=%q: %w", s.name, name, raw, err)
		}
		return int(fv), nil
	}
	return v, nil
}

// buildLGTransform builds the prediction transform for a LightGBM model.
// averageOutput (random forest) and loadTransformation=false both select Raw.
func buildLGTransform(objectiveStr string, nRawGroups int, averageOutput, loadTransformation bool) (transformation.Transform, error) {
	if !loadTransformation || averageOutput {
		return &transformation.TransformRaw{NumOutputGroups: nRawGroups}, nil
	}
	if strings.TrimSpace(objectiveStr) == "" {
		return nil, fmt.Errorf("no objective field")
	}
	spec, err := parseLGObjective(objectiveStr)
	if err != nil {
		return nil, err
	}
	raw := &transformation.TransformRaw{NumOutputGroups: nRawGroups}
	sqrtTransform := func() transformation.Transform {
		if spec.flags["sqrt"] {
			return &transformation.TransformSqrt{}
		}
		return raw
	}
	switch spec.name {
	case "regression", "regression_l1", "fair", "quantile", "mape":
		return sqrtTransform(), nil
	case "huber", "poisson", "gamma", "tweedie":
		// Huber/Poisson disable sqrt; Gamma/Tweedie inherit Poisson.
		if spec.name == "huber" {
			return raw, nil
		}
		return &transformation.TransformExponential{}, nil
	case "lambdarank", "rank_xendcg", "custom":
		return raw, nil
	case "binary":
		sig, err := spec.floatParam("sigmoid", 1)
		if err != nil {
			return nil, err
		}
		return &transformation.TransformLogistic{Sigmoid: sig}, nil
	case "cross_entropy":
		return &transformation.TransformLogistic{Sigmoid: 1}, nil
	case "cross_entropy_lambda":
		return &transformation.TransformLog1pExp{}, nil
	case "multiclass":
		n, err := spec.intParam("num_class", nRawGroups)
		if err != nil {
			return nil, err
		}
		if n != nRawGroups {
			return nil, fmt.Errorf("got multiclass num_class != %d (got %d)", nRawGroups, n)
		}
		if n <= 0 {
			return nil, fmt.Errorf("multiclass num_class (%d) should be > 0", n)
		}
		return &transformation.TransformSoftmax{NClasses: n}, nil
	case "multiclassova":
		n, err := spec.intParam("num_class", nRawGroups)
		if err != nil {
			return nil, err
		}
		if n != nRawGroups {
			return nil, fmt.Errorf("got multiclassova num_class != %d (got %d)", nRawGroups, n)
		}
		if n <= 0 {
			return nil, fmt.Errorf("multiclassova num_class (%d) should be > 0", n)
		}
		sig, err := spec.floatParam("sigmoid", 1)
		if err != nil {
			return nil, err
		}
		return &transformation.TransformMulticlassOVA{NClasses: n, Sigmoid: sig}, nil
	default:
		return nil, fmt.Errorf("unknown transformation function '%s'", objectiveStr)
	}
}

func isSupportedLGVersion(v string) bool {
	switch strings.TrimSpace(v) {
	case "v2", "v3", "v4":
		return true
	}
	return false
}

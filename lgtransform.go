package boostree

import (
	"fmt"
	"math"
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
	name = strings.ToLower(strings.TrimSpace(name))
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
	fields := strings.Fields(strings.ToLower(strings.TrimSpace(s)))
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
	if err := spec.validate(); err != nil {
		return spec, err
	}
	return spec, nil
}

// validate rejects unexpected tokens in an objective model string. Training-only
// parameters that LightGBM may serialize are accepted; unknown names are not.
func (s lgObjectiveSpec) validate() error {
	var allowedParams, allowedFlags map[string]bool
	switch s.name {
	case "regression", "regression_l1", "mape":
		allowedFlags = map[string]bool{"sqrt": true}
	case "huber":
		allowedParams = map[string]bool{"alpha": true}
		allowedFlags = map[string]bool{"sqrt": true}
	case "fair":
		allowedParams = map[string]bool{"fair_c": true}
		allowedFlags = map[string]bool{"sqrt": true}
	case "poisson":
		allowedParams = map[string]bool{"poisson_max_delta_step": true}
		allowedFlags = map[string]bool{"sqrt": true}
	case "quantile":
		allowedParams = map[string]bool{"alpha": true}
		allowedFlags = map[string]bool{"sqrt": true}
	case "gamma":
		allowedFlags = map[string]bool{"sqrt": true}
	case "tweedie":
		allowedParams = map[string]bool{"tweedie_variance_power": true}
		allowedFlags = map[string]bool{"sqrt": true}
	case "binary":
		allowedParams = map[string]bool{"sigmoid": true}
	case "multiclass":
		allowedParams = map[string]bool{"num_class": true}
	case "multiclassova":
		allowedParams = map[string]bool{"num_class": true, "sigmoid": true}
	case "cross_entropy", "cross_entropy_lambda", "lambdarank", "rank_xendcg", "custom":
	default:
		// Unknown objective names are rejected by buildLGTransform.
		return nil
	}
	for k := range s.params {
		if !allowedParams[k] {
			return fmt.Errorf("objective %q: unknown parameter %q", s.name, k)
		}
	}
	for f := range s.flags {
		if !allowedFlags[f] {
			return fmt.Errorf("objective %q: unknown flag %q", s.name, f)
		}
	}
	return nil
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
		return 0, fmt.Errorf("objective %q parameter %s=%q: %w", s.name, name, raw, err)
	}
	return v, nil
}

func (s lgObjectiveSpec) sigmoidParam() (float64, error) {
	sig, err := s.floatParam("sigmoid", 1)
	if err != nil {
		return 0, err
	}
	if math.IsNaN(sig) || math.IsInf(sig, 0) || sig <= 0 {
		return 0, fmt.Errorf("objective %q: sigmoid (%v) should be > 0", s.name, sig)
	}
	return sig, nil
}

// resolveLGObjectiveString applies the legacy top-level `reg_sqrt` parameter
// when the model header does not already carry the `sqrt` objective flag.
func resolveLGObjectiveString(objective string, regSqrt bool) string {
	s := strings.TrimSpace(objective)
	if s == "" || !regSqrt {
		return s
	}
	fields := strings.Fields(strings.ToLower(s))
	if len(fields) == 0 {
		return s
	}
	if normalizeLGObjectiveAlias(fields[0]) != "regression" {
		return s
	}
	for _, f := range fields[1:] {
		if f == "sqrt" {
			return s
		}
	}
	return s + " sqrt"
}

func parseBoolParam(v string) bool {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "1", "true", "yes", "on":
		return true
	}
	return false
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
		sig, err := spec.sigmoidParam()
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
		if n <= 0 {
			return nil, fmt.Errorf("objective %q: num_class (%d) should be > 0", objectiveStr, n)
		}
		if n != nRawGroups {
			return nil, fmt.Errorf("objective %q: num_class (%d) != output groups (%d)", objectiveStr, n, nRawGroups)
		}
		return &transformation.TransformSoftmax{NClasses: n}, nil
	case "multiclassova":
		n, err := spec.intParam("num_class", nRawGroups)
		if err != nil {
			return nil, err
		}
		if n <= 0 {
			return nil, fmt.Errorf("objective %q: num_class (%d) should be > 0", objectiveStr, n)
		}
		if n != nRawGroups {
			return nil, fmt.Errorf("objective %q: num_class (%d) != output groups (%d)", objectiveStr, n, nRawGroups)
		}
		sig, err := spec.sigmoidParam()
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

package xgb

import (
	"encoding/json"
	"fmt"
	"strconv"
)

// wireModelFromUBJ converts the generic value tree produced by parseUBJ into
// the typed wire schema without an intermediate JSON encoding/decoding step.
func wireModelFromUBJ(v any, keepStats bool) (wireModel, error) {
	var w wireModel
	root, ok := v.(map[string]any)
	if !ok {
		return w, fmt.Errorf("invalid UBJSON model: top-level value is not an object")
	}
	if raw, ok := root["version"]; ok {
		version, err := asIntSlice(raw)
		if err != nil {
			return w, fmt.Errorf("invalid UBJSON model version: %w", err)
		}
		w.Version = version
	}
	if raw, ok := root["learner"]; ok {
		learnerMap, ok := raw.(map[string]any)
		if !ok {
			return w, fmt.Errorf("invalid UBJSON learner: not an object")
		}
		learner, err := wireLearnerFromUBJ(learnerMap, keepStats)
		if err != nil {
			return w, err
		}
		w.Learner = learner
	}
	return w, nil
}

func wireLearnerFromUBJ(m map[string]any, keepStats bool) (wireLearner, error) {
	var l wireLearner
	var err error
	if raw, ok := m["learner_model_param"]; ok {
		params, ok := raw.(map[string]any)
		if !ok {
			return l, fmt.Errorf("invalid UBJSON learner_model_param: not an object")
		}
		l.LearnerModelParam, err = rawMessageMapFromUBJ(params)
		if err != nil {
			return l, fmt.Errorf("invalid UBJSON learner_model_param: %w", err)
		}
	}
	if raw, ok := m["objective"]; ok {
		objMap, ok := raw.(map[string]any)
		if !ok {
			return l, fmt.Errorf("invalid UBJSON objective: not an object")
		}
		if name, ok := objMap["name"]; ok {
			l.Objective.Name = asString(name)
		}
		if rawParams, ok := objMap["softmax_multiclass_param"]; ok {
			params, ok := rawParams.(map[string]any)
			if !ok {
				return l, fmt.Errorf("invalid UBJSON softmax_multiclass_param: not an object")
			}
			l.Objective.SoftmaxMulticlassParam, err = rawMessageMapFromUBJ(params)
			if err != nil {
				return l, fmt.Errorf("invalid UBJSON softmax_multiclass_param: %w", err)
			}
		}
		if rawParams, ok := objMap["quantile_loss_param"]; ok {
			params, ok := rawParams.(map[string]any)
			if !ok {
				return l, fmt.Errorf("invalid UBJSON quantile_loss_param: not an object")
			}
			l.Objective.QuantileLossParam, err = rawMessageMapFromUBJ(params)
			if err != nil {
				return l, fmt.Errorf("invalid UBJSON quantile_loss_param: %w", err)
			}
		}
		if rawParams, ok := objMap["expectile_loss_param"]; ok {
			params, ok := rawParams.(map[string]any)
			if !ok {
				return l, fmt.Errorf("invalid UBJSON expectile_loss_param: not an object")
			}
			l.Objective.ExpectileLossParam, err = rawMessageMapFromUBJ(params)
			if err != nil {
				return l, fmt.Errorf("invalid UBJSON expectile_loss_param: %w", err)
			}
		}
	}
	if raw, ok := m["gradient_booster"]; ok {
		gbMap, ok := raw.(map[string]any)
		if !ok {
			return l, fmt.Errorf("invalid UBJSON gradient_booster: not an object")
		}
		l.GradientBooster, err = wireBoosterFromUBJ(gbMap, keepStats)
		if err != nil {
			return l, err
		}
	}
	if raw, ok := m["attributes"]; ok {
		attrs, ok := raw.(map[string]any)
		if !ok {
			return l, fmt.Errorf("invalid UBJSON attributes: not an object")
		}
		l.Attributes, err = rawMessageMapFromUBJ(attrs)
		if err != nil {
			return l, fmt.Errorf("invalid UBJSON attributes: %w", err)
		}
	}
	if raw, ok := m["feature_names"]; ok {
		names, err := asStringSlice(raw)
		if err != nil {
			return l, fmt.Errorf("invalid UBJSON feature_names: %w", err)
		}
		l.FeatureNames = names
	}
	if raw, ok := m["feature_types"]; ok {
		types, err := asStringSlice(raw)
		if err != nil {
			return l, fmt.Errorf("invalid UBJSON feature_types: %w", err)
		}
		l.FeatureTypes = types
	}
	return l, nil
}

func wireBoosterFromUBJ(m map[string]any, keepStats bool) (wireGradientBooster, error) {
	var b wireGradientBooster
	if raw, ok := m["name"]; ok {
		b.Name = asString(raw)
	}
	if raw, ok := m["model"]; ok {
		payloadMap, ok := raw.(map[string]any)
		if !ok {
			return b, fmt.Errorf("invalid UBJSON gradient_booster.model: not an object")
		}
		payload, err := wirePayloadFromUBJ(payloadMap, keepStats)
		if err != nil {
			return b, err
		}
		b.Model = &payload
	}
	if raw, ok := m["gbtree"]; ok {
		gbMap, ok := raw.(map[string]any)
		if !ok {
			return b, fmt.Errorf("invalid UBJSON gradient_booster.gbtree: not an object")
		}
		gb, err := wireBoosterFromUBJ(gbMap, keepStats)
		if err != nil {
			return b, err
		}
		b.GBTree = &gb
	}
	if raw, ok := m["weight_drop"]; ok {
		weights, err := asFloat32Slice(raw)
		if err != nil {
			return b, fmt.Errorf("invalid UBJSON weight_drop: %w", err)
		}
		b.WeightDrop = weights
	}
	return b, nil
}

func wirePayloadFromUBJ(m map[string]any, keepStats bool) (wireBoosterPayload, error) {
	var p wireBoosterPayload
	var err error
	if raw, ok := m["gbtree_model_param"]; ok {
		params, ok := raw.(map[string]any)
		if !ok {
			return p, fmt.Errorf("invalid UBJSON gbtree_model_param: not an object")
		}
		p.GBTReeModelParam, err = rawMessageMapFromUBJ(params)
		if err != nil {
			return p, fmt.Errorf("invalid UBJSON gbtree_model_param: %w", err)
		}
	}
	if raw, ok := m["trees"]; ok {
		treesAny, err := asAnySlice(raw)
		if err != nil {
			return p, fmt.Errorf("invalid UBJSON trees: %w", err)
		}
		p.Trees = make([]wireTree, len(treesAny))
		for i, treeRaw := range treesAny {
			treeMap, ok := treeRaw.(map[string]any)
			if !ok {
				return p, fmt.Errorf("invalid UBJSON tree %d: not an object", i)
			}
			tree, err := wireTreeFromUBJ(treeMap, keepStats)
			if err != nil {
				return p, fmt.Errorf("invalid UBJSON tree %d: %w", i, err)
			}
			p.Trees[i] = tree
		}
	}
	if raw, ok := m["tree_info"]; ok {
		info, err := asInt32Slice(raw)
		if err != nil {
			return p, fmt.Errorf("invalid UBJSON tree_info: %w", err)
		}
		p.TreeInfo = info
	}
	if raw, ok := m["iteration_indptr"]; ok {
		indptr, err := asInt64Slice(raw)
		if err != nil {
			return p, fmt.Errorf("invalid UBJSON iteration_indptr: %w", err)
		}
		p.IterationIndptr = indptr
	}
	if raw, ok := m["weight_drop"]; ok {
		weights, err := asFloat32Slice(raw)
		if err != nil {
			return p, fmt.Errorf("invalid UBJSON weight_drop: %w", err)
		}
		p.WeightDrop = weights
	}
	if raw, ok := m["weights"]; ok {
		weights, err := asFloat32Slice(raw)
		if err != nil {
			return p, fmt.Errorf("invalid UBJSON weights: %w", err)
		}
		p.Weights = weights
	}
	if raw, ok := m["boosted_rounds"]; ok {
		p.BoostedRounds = json.RawMessage(strconv.FormatInt(int64(asInt(raw)), 10))
	}
	return p, nil
}

func wireTreeFromUBJ(m map[string]any, keepStats bool) (wireTree, error) {
	var t wireTree
	if raw, ok := m["id"]; ok {
		t.ID = asInt(raw)
	}
	if raw, ok := m["tree_param"]; ok {
		params, ok := raw.(map[string]any)
		if !ok {
			return t, fmt.Errorf("tree_param is not an object")
		}
		rawParams, err := rawMessageMapFromUBJ(params)
		if err != nil {
			return t, fmt.Errorf("tree_param: %w", err)
		}
		t.TreeParam = rawParams
	}
	var err error
	if raw, ok := m["left_children"]; ok {
		if t.LeftChildren, err = asInt32Slice(raw); err != nil {
			return t, fmt.Errorf("left_children: %w", err)
		}
	}
	if raw, ok := m["right_children"]; ok {
		if t.RightChildren, err = asInt32Slice(raw); err != nil {
			return t, fmt.Errorf("right_children: %w", err)
		}
	}
	if raw, ok := m["split_indices"]; ok {
		if t.SplitIndices, err = asInt64Slice(raw); err != nil {
			return t, fmt.Errorf("split_indices: %w", err)
		}
	}
	if raw, ok := m["split_conditions"]; ok {
		if t.SplitConditions, err = asFloat32Slice(raw); err != nil {
			return t, fmt.Errorf("split_conditions: %w", err)
		}
	}
	if raw, ok := m["default_left"]; ok {
		if t.DefaultLeft, err = asInt32Slice(raw); err != nil {
			return t, fmt.Errorf("default_left: %w", err)
		}
	}
	if raw, ok := m["split_type"]; ok {
		if t.SplitType, err = asInt32Slice(raw); err != nil {
			return t, fmt.Errorf("split_type: %w", err)
		}
	}
	if raw, ok := m["categories_segments"]; ok {
		if t.CategoriesSegments, err = asInt64Slice(raw); err != nil {
			return t, fmt.Errorf("categories_segments: %w", err)
		}
	}
	if raw, ok := m["categories_sizes"]; ok {
		if t.CategoriesSizes, err = asInt64Slice(raw); err != nil {
			return t, fmt.Errorf("categories_sizes: %w", err)
		}
	}
	if raw, ok := m["categories_nodes"]; ok {
		if t.CategoriesNodes, err = asInt64Slice(raw); err != nil {
			return t, fmt.Errorf("categories_nodes: %w", err)
		}
	}
	if raw, ok := m["categories"]; ok {
		if t.Categories, err = asInt32Slice(raw); err != nil {
			return t, fmt.Errorf("categories: %w", err)
		}
	}
	isVectorLeaf := false
	if t.TreeParam != nil {
		if n, ok, err := optionalParamIntFromMap(t.TreeParam, "size_leaf_vector"); err != nil {
			return t, fmt.Errorf("tree_param: %w", err)
		} else if ok && n > 1 {
			isVectorLeaf = true
		}
	}
	// Scalar models carry base_weights for every node but never read them.
	if raw, ok := m["base_weights"]; ok && isVectorLeaf {
		weights, err := asFloat32Slice(raw)
		if err != nil {
			return t, fmt.Errorf("base_weights: %w", err)
		}
		t.BaseWeights.setValues(weights)
	}
	if raw, ok := m["leaf_weights"]; ok {
		if t.LeafWeights, err = asFloat32Slice(raw); err != nil {
			return t, fmt.Errorf("leaf_weights: %w", err)
		}
	}
	if keepStats {
		if raw, ok := m["sum_hessian"]; ok {
			values, err := asFloat32Slice(raw)
			if err != nil {
				return t, fmt.Errorf("sum_hessian: %w", err)
			}
			t.SumHessian.setValues(values)
		}
		if raw, ok := m["loss_changes"]; ok {
			values, err := asFloat32Slice(raw)
			if err != nil {
				return t, fmt.Errorf("loss_changes: %w", err)
			}
			t.LossChanges.setValues(values)
		}
	}
	return t, nil
}

func rawMessageMapFromUBJ(m map[string]any) (map[string]json.RawMessage, error) {
	out := make(map[string]json.RawMessage, len(m))
	for k, v := range m {
		switch x := v.(type) {
		case string:
			out[k] = json.RawMessage(x)
		case bool:
			out[k] = json.RawMessage(strconv.FormatBool(x))
		case int32:
			out[k] = json.RawMessage(strconv.FormatInt(int64(x), 10))
		case int64:
			out[k] = json.RawMessage(strconv.FormatInt(x, 10))
		case float32:
			out[k] = json.RawMessage(strconv.FormatFloat(float64(x), 'g', -1, 32))
		case float64:
			out[k] = json.RawMessage(strconv.FormatFloat(x, 'g', -1, 64))
		case nil:
			out[k] = json.RawMessage("null")
		default:
			b, err := json.Marshal(x)
			if err != nil {
				return nil, fmt.Errorf("parameter %s: %w", k, err)
			}
			out[k] = json.RawMessage(b)
		}
	}
	return out, nil
}

func asString(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	return ""
}

func asInt(v any) int {
	switch x := v.(type) {
	case int32:
		return int(x)
	case int64:
		return int(x)
	case float32:
		return int(x)
	case float64:
		return int(x)
	case int:
		return x
	default:
		return 0
	}
}

func asIntSlice(v any) ([]int, error) {
	switch x := v.(type) {
	case []any:
		out := make([]int, len(x))
		for i, e := range x {
			switch e.(type) {
			case int32, int64, float32, float64, int:
				out[i] = asInt(e)
			default:
				return nil, fmt.Errorf("element %d is not an integer", i)
			}
		}
		return out, nil
	case []int32:
		out := make([]int, len(x))
		for i, e := range x {
			out[i] = int(e)
		}
		return out, nil
	case []int64:
		out := make([]int, len(x))
		for i, e := range x {
			out[i] = int(e)
		}
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported array type %T", v)
	}
}

func asInt32Slice(v any) ([]int32, error) {
	switch x := v.(type) {
	case []int32:
		return x, nil
	case []int64:
		out := make([]int32, len(x))
		for i, e := range x {
			out[i] = int32(e)
		}
		return out, nil
	case []float32:
		out := make([]int32, len(x))
		for i, e := range x {
			out[i] = int32(e)
		}
		return out, nil
	case []float64:
		out := make([]int32, len(x))
		for i, e := range x {
			out[i] = int32(e)
		}
		return out, nil
	case []any:
		out := make([]int32, len(x))
		for i, e := range x {
			switch e.(type) {
			case int32, int64, float32, float64, int:
				out[i] = int32(asInt(e))
			default:
				return nil, fmt.Errorf("element %d is not an integer", i)
			}
		}
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported array type %T", v)
	}
}

func asInt64Slice(v any) ([]int64, error) {
	switch x := v.(type) {
	case []int64:
		return x, nil
	case []int32:
		out := make([]int64, len(x))
		for i, e := range x {
			out[i] = int64(e)
		}
		return out, nil
	case []float32:
		out := make([]int64, len(x))
		for i, e := range x {
			out[i] = int64(e)
		}
		return out, nil
	case []float64:
		out := make([]int64, len(x))
		for i, e := range x {
			out[i] = int64(e)
		}
		return out, nil
	case []any:
		out := make([]int64, len(x))
		for i, e := range x {
			switch e.(type) {
			case int32, int64, float32, float64, int:
				out[i] = int64(asInt(e))
			default:
				return nil, fmt.Errorf("element %d is not an integer", i)
			}
		}
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported array type %T", v)
	}
}

func asFloat32Slice(v any) ([]float32, error) {
	switch x := v.(type) {
	case []float32:
		return x, nil
	case []float64:
		out := make([]float32, len(x))
		for i, e := range x {
			out[i] = float32(e)
		}
		return out, nil
	case []int32:
		out := make([]float32, len(x))
		for i, e := range x {
			out[i] = float32(e)
		}
		return out, nil
	case []int64:
		out := make([]float32, len(x))
		for i, e := range x {
			out[i] = float32(e)
		}
		return out, nil
	case []any:
		out := make([]float32, len(x))
		for i, e := range x {
			switch n := e.(type) {
			case float32:
				out[i] = n
			case float64:
				out[i] = float32(n)
			case int32:
				out[i] = float32(n)
			case int64:
				out[i] = float32(n)
			case int:
				out[i] = float32(n)
			default:
				return nil, fmt.Errorf("element %d is not numeric", i)
			}
		}
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported array type %T", v)
	}
}

func asAnySlice(v any) ([]any, error) {
	switch x := v.(type) {
	case []any:
		return x, nil
	default:
		return nil, fmt.Errorf("unsupported object array type %T", v)
	}
}

func asStringSlice(v any) ([]string, error) {
	switch x := v.(type) {
	case []string:
		return x, nil
	case []any:
		out := make([]string, len(x))
		for i, e := range x {
			s, ok := e.(string)
			if !ok {
				return nil, fmt.Errorf("element %d is not a string", i)
			}
			out[i] = s
		}
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported string array type %T", v)
	}
}

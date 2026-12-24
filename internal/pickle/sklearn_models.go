package pickle

import (
	"fmt"
	"strings"
)

// ParseListAny converts a decoded Python list/tuple/object ndarray into []any.
func ParseListAny(obj interface{}) ([]interface{}, error) {
	if obj == nil {
		return nil, fmt.Errorf("nil list")
	}
	if _, ok := obj.(None); ok {
		return nil, nil
	}
	switch x := obj.(type) {
	case List:
		return []interface{}(x), nil
	case Tuple:
		return []interface{}(x), nil
	case Set:
		return []interface{}(x), nil
	case Build, Reduce:
		arr, err := parseNumpyArrayAny(obj)
		if err != nil {
			return nil, err
		}
		if arr.DataList != nil {
			return arr.DataList, nil
		}
		return nil, fmt.Errorf("numpy array is not an object array")
	default:
		return nil, fmt.Errorf("expected list/tuple (got %T)", obj)
	}
}

func stateDictOf(obj interface{}) (Dict, error) {
	switch x := obj.(type) {
	case Build:
		return toDict(x.Args)
	case *Build:
		return toDict(x.Args)
	case Reduce:
		if x.ref != nil && x.ref.built != nil {
			return toDict(x.ref.built.Args)
		}
		return toDict(x.Args)
	case *Reduce:
		if x.ref != nil && x.ref.built != nil {
			return toDict(x.ref.built.Args)
		}
		return toDict(x.Args)
	case Dict:
		return x, nil
	default:
		return nil, fmt.Errorf("expected object state (got %T)", obj)
	}
}

func classGlobalOf(obj interface{}) (Global, error) {
	switch x := obj.(type) {
	case Global:
		return x, nil
	case Build:
		return classGlobalOf(x.Object)
	case Reduce:
		return resolveClassFromCallable(x.Callable)
	default:
		return Global{}, fmt.Errorf("cannot determine class of %T", obj)
	}
}

// SklearnForest represents RandomForest* / ExtraTrees* models.
type SklearnForest struct {
	ClassName    string
	Module       string
	IsClassifier bool
	NOutputs     int
	NClasses     []int
	NFeatures    int
	Estimators   []SklearnDecisionTreeRegressor
	Categories   [][]float64
	CatFeatures  []int
}

func (t *SklearnForest) Reduce(reduce Reduce) (err error) {
	global, err := resolveClassFromCallable(reduce.Callable)
	if err != nil {
		return err
	}
	if isOldReconstructor(global) {
		if len(reduce.Args) < 1 {
			return fmt.Errorf("not expected tuple: %#v", reduce.Args)
		}
		global, err = resolveClassFromCallable(reduce.Args[0])
		if err != nil {
			return err
		}
	}
	if global.Module != "sklearn.ensemble.forest" && global.Module != "sklearn.ensemble._forest" {
		return fmt.Errorf("unexpected forest module %q", global.Module)
	}
	switch global.Name {
	case "RandomForestClassifier", "RandomForestRegressor",
		"ExtraTreesClassifier", "ExtraTreesRegressor":
	default:
		return fmt.Errorf("unsupported forest class %s.%s", global.Module, global.Name)
	}
	t.ClassName = global.Name
	t.Module = global.Module
	t.IsClassifier = strings.Contains(global.Name, "Classifier")
	return nil
}

func (t *SklearnForest) Build(build Build) (err error) {
	dict, err := toDict(build.Args)
	if err != nil {
		return
	}
	if v, ok := dict["n_outputs_"]; ok {
		t.NOutputs, err = valueToInt(v)
		if err != nil {
			return fmt.Errorf("n_outputs_: %w", err)
		}
	}
	if t.NOutputs <= 0 {
		t.NOutputs = 1
	}
	if v, ok := dict["n_features_in_"]; ok {
		t.NFeatures, err = valueToInt(v)
		if err != nil {
			return fmt.Errorf("n_features_in_: %w", err)
		}
	}
	if t.IsClassifier {
		if v, ok := dict["n_classes_"]; ok {
			classes, err := parseIntVectorAny(v)
			if err != nil {
				return fmt.Errorf("n_classes_: %w", err)
			}
			t.NClasses = classes
		}
	}
	if v, ok := dict["is_categorical_"]; ok {
		if arr, e := parseBoolArray(v); e == nil {
			for i, b := range arr {
				if b {
					t.CatFeatures = append(t.CatFeatures, i)
				}
			}
		}
	}
	if v, ok := dict["_categorical_encoder"]; ok {
		if enc, e := parseOrdinalEncoder(v); e == nil && enc != nil {
			t.Categories = enc.Categories
		}
	}
	estObj, ok := dict["estimators_"]
	if !ok {
		return fmt.Errorf("estimators_ not found")
	}
	items, err := ParseListAny(estObj)
	if err != nil {
		return fmt.Errorf("estimators_: %w", err)
	}
	t.Estimators = make([]SklearnDecisionTreeRegressor, len(items))
	for i, item := range items {
		if err := ParseClass(&t.Estimators[i], item); err != nil {
			return fmt.Errorf("estimator %d: %w", i, err)
		}
	}
	if t.NFeatures == 0 && len(t.Estimators) > 0 {
		t.NFeatures = t.Estimators[0].NFeatures
	}
	if len(t.NClasses) == 0 && len(t.Estimators) > 0 {
		t.NClasses = append([]int(nil), t.Estimators[0].Tree.Classes...)
	}
	for len(t.NClasses) < t.NOutputs {
		t.NClasses = append(t.NClasses, 1)
	}
	return
}

func parseIntVectorAny(obj interface{}) ([]int, error) {
	switch x := obj.(type) {
	case int:
		return []int{x}, nil
	case List:
		out := make([]int, 0, len(x))
		for _, el := range x {
			v, err := valueToInt(el)
			if err != nil {
				return nil, err
			}
			out = append(out, v)
		}
		return out, nil
	case Tuple:
		out := make([]int, 0, len(x))
		for _, el := range x {
			v, err := valueToInt(el)
			if err != nil {
				return nil, err
			}
			out = append(out, v)
		}
		return out, nil
	default:
		if n, err := valueToInt(obj); err == nil {
			return []int{n}, nil
		}
		arr, err := parseNumpyArrayAny(obj)
		if err != nil {
			return nil, err
		}
		return numericIntSlice(arr)
	}
}

// SklearnPreprocessor describes the ColumnTransformer/OrdinalEncoder pipeline
// used by sklearn 1.10 categorical features.
type SklearnPreprocessor struct {
	// Categories per categorical input feature in transform order.
	Categories [][]float64
	// OutputSource maps output column index -> original input feature index.
	OutputSource []int
	// OutputIsCategorical indicates whether output column is an encoded category.
	OutputIsCategorical []bool
	// OutputCategoryIndex indexes Categories for categorical output columns.
	OutputCategoryIndex []int
	NFeaturesIn         int
}

func parsePreprocessor(obj interface{}) (*SklearnPreprocessor, error) {
	if obj == nil {
		return nil, nil
	}
	if _, ok := obj.(None); ok {
		return nil, nil
	}
	state, err := stateDictOf(obj)
	if err != nil {
		return nil, err
	}
	trObj, ok := state["transformers_"]
	if !ok {
		// Older sklearn may store transformers under "transformers"
		trObj, ok = state["transformers"]
		if !ok {
			return nil, nil
		}
	}
	items, err := ParseListAny(trObj)
	if err != nil {
		return nil, err
	}
	out := &SklearnPreprocessor{}
	if v, ok := state["n_features_in_"]; ok {
		if n, e := valueToInt(v); e == nil {
			out.NFeaturesIn = n
		}
	}
	appendPassthrough := func(cols []int) {
		for _, col := range cols {
			out.OutputSource = append(out.OutputSource, col)
			out.OutputIsCategorical = append(out.OutputIsCategorical, false)
			out.OutputCategoryIndex = append(out.OutputCategoryIndex, -1)
		}
	}
	for _, item := range items {
		tuple, ok := item.(Tuple)
		if !ok || len(tuple) < 3 {
			return nil, fmt.Errorf("invalid sklearn ColumnTransformer entry %T", item)
		}
		name, _ := toString(tuple[0])
		transformer := tuple[1]
		if transformer == nil {
			continue
		}
		if _, isNone := transformer.(None); isNone {
			continue
		}
		if selector, err := toString(transformer); err == nil {
			switch strings.ToLower(strings.TrimSpace(selector)) {
			case "", "drop":
				continue
			case "passthrough":
				cols, err := parseColumnSelector(tuple[2])
				if err != nil {
					return nil, fmt.Errorf("transformer %q columns: %w", name, err)
				}
				appendPassthrough(cols)
				continue
			default:
				return nil, fmt.Errorf("unsupported sklearn preprocessor transformer %q selector %q (supported: drop, passthrough, OrdinalEncoder, check_array FunctionTransformer)", name, selector)
			}
		}
		cls, err := sklearnTransformerClassName(transformer)
		if err != nil {
			return nil, fmt.Errorf("transformer %q: %w", name, err)
		}
		cols, err := parseColumnSelector(tuple[2])
		if err != nil {
			return nil, fmt.Errorf("transformer %q (%s) columns: %w", name, cls, err)
		}
		switch cls {
		case "OrdinalEncoder":
			enc, err := parseOrdinalEncoder(transformer)
			if err != nil {
				return nil, fmt.Errorf("transformer %q (%s): %w", name, cls, err)
			}
			if enc == nil || len(enc.Categories) == 0 {
				return nil, fmt.Errorf("transformer %q (%s): no categories_", name, cls)
			}
			if len(enc.Categories) != len(cols) {
				return nil, fmt.Errorf("transformer %q (%s): categories length %d != selected columns %d", name, cls, len(enc.Categories), len(cols))
			}
			for i, col := range cols {
				catIdx := len(out.Categories)
				out.Categories = append(out.Categories, enc.Categories[i])
				out.OutputSource = append(out.OutputSource, col)
				out.OutputIsCategorical = append(out.OutputIsCategorical, true)
				out.OutputCategoryIndex = append(out.OutputCategoryIndex, catIdx)
			}
		case "FunctionTransformer":
			ok, err := isNoopCheckArrayTransformer(transformer)
			if err != nil {
				return nil, fmt.Errorf("transformer %q (%s): %w", name, cls, err)
			}
			if !ok {
				return nil, fmt.Errorf("unsupported sklearn preprocessor transformer %q (%s): only no-op/check_array FunctionTransformer is supported", name, cls)
			}
			appendPassthrough(cols)
		default:
			return nil, fmt.Errorf("unsupported sklearn preprocessor transformer %q (%s): only OrdinalEncoder, passthrough/drop and check_array FunctionTransformer are supported", name, cls)
		}
	}
	return out, nil
}

func sklearnTransformerClassName(obj interface{}) (string, error) {
	g, err := classGlobalOf(obj)
	if err != nil {
		return "", err
	}
	return g.Name, nil
}

// isNoopCheckArrayTransformer allows the FunctionTransformer emitted by
// scikit-learn's HistGradientBoosting categorical pipeline (and equivalent
// no-op transformers) while rejecting scaling/encoding callables that would
// silently change feature values.
func isNoopCheckArrayTransformer(obj interface{}) (bool, error) {
	state, err := stateDictOf(obj)
	if err != nil {
		return false, err
	}
	if !isEmptyPickleValue(state["kw_args"]) || !isEmptyPickleValue(state["inv_kw_args"]) {
		return false, nil
	}
	if !isEmptyPickleValue(state["inverse_func"]) {
		return false, nil
	}
	funcObj, ok := state["func"]
	if !ok || isEmptyPickleValue(funcObj) {
		return true, nil
	}
	foundCheckArray := false
	var walk func(interface{}) error
	walk = func(x interface{}) error {
		switch v := x.(type) {
		case Global:
			if v.Module == "functools" && v.Name == "partial" {
				return nil
			}
			if v.Module == "sklearn.utils.validation" && v.Name == "check_array" {
				foundCheckArray = true
				return nil
			}
			if v.Module == "numpy" && (strings.HasPrefix(v.Name, "float") || strings.HasPrefix(v.Name, "int") || v.Name == "bool_" || v.Name == "dtype") {
				return nil
			}
			return fmt.Errorf("unsupported FunctionTransformer callable %s.%s", v.Module, v.Name)
		case Build:
			if err := walk(v.Object); err != nil {
				return err
			}
			return walk(v.Args)
		case *Build:
			if err := walk(v.Object); err != nil {
				return err
			}
			return walk(v.Args)
		case Reduce:
			if err := walk(v.Callable); err != nil {
				return err
			}
			for _, a := range v.Args {
				if err := walk(a); err != nil {
					return err
				}
			}
			return nil
		case *Reduce:
			return walk(*v)
		case Tuple:
			for _, a := range v {
				if err := walk(a); err != nil {
					return err
				}
			}
			return nil
		case List:
			for _, a := range v {
				if err := walk(a); err != nil {
					return err
				}
			}
			return nil
		case Dict:
			for k, val := range v {
				if err := walk(val); err != nil {
					return err
				}
				_ = k
			}
			return nil
		default:
			return nil
		}
	}
	if err := walk(funcObj); err != nil {
		return false, err
	}
	if !foundCheckArray {
		return false, fmt.Errorf("FunctionTransformer func must be check_array or None")
	}
	return true, nil
}

func isEmptyPickleValue(v interface{}) bool {
	if v == nil {
		return true
	}
	switch x := v.(type) {
	case None:
		return true
	case Dict:
		return len(x) == 0
	case string:
		return x == ""
	case Unicode:
		return len(x) == 0
	}
	return false
}

func parseColumnSelector(obj interface{}) ([]int, error) {
	if list, ok := obj.(List); ok {
		out := make([]int, 0, len(list))
		for _, v := range list {
			n, err := toInt(v)
			if err != nil {
				return nil, err
			}
			out = append(out, n)
		}
		return out, nil
	}
	if tuple, ok := obj.(Tuple); ok {
		out := make([]int, 0, len(tuple))
		for _, v := range tuple {
			n, err := toInt(v)
			if err != nil {
				return nil, err
			}
			out = append(out, n)
		}
		return out, nil
	}
	arr, err := parseNumpyArrayAny(obj)
	if err != nil {
		return nil, err
	}
	if arr.Type.IsObject() {
		out := make([]int, 0, len(arr.DataList))
		for _, v := range arr.DataList {
			n, err := toInt(v)
			if err != nil {
				return nil, err
			}
			out = append(out, n)
		}
		return out, nil
	}
	vals, err := numericFloatSlice(arr)
	if err != nil {
		return nil, err
	}
	// Boolean mask if length equals nFeatures or values are 0/1? ColumnTransformer
	// stores boolean masks as uint8/bool arrays, integer selectors as int arrays.
	base := arr.Type.BaseType()
	isBoolMask := base == "b1" || base == "?" || base == "bool"
	if isBoolMask {
		out := make([]int, 0, len(vals))
		for i, v := range vals {
			if v != 0 {
				out = append(out, i)
			}
		}
		return out, nil
	}
	out := make([]int, len(vals))
	for i, v := range vals {
		out[i] = int(v)
	}
	return out, nil
}

// SklearnBinMapper represents the state needed for HGB categorical prediction.
type SklearnBinMapper struct {
	IsCategorical []bool
	BinThresholds [][]float64
	KnownBitsets  [][8]uint32 // indexed by transformed feature index
}

func parseBinMapper(obj interface{}) (*SklearnBinMapper, error) {
	if obj == nil {
		return nil, nil
	}
	if _, ok := obj.(None); ok {
		return nil, nil
	}
	state, err := stateDictOf(obj)
	if err != nil {
		return nil, err
	}
	bm := &SklearnBinMapper{}
	if v, ok := state["is_categorical_"]; ok {
		arr, err := parseBoolArray(v)
		if err != nil {
			return nil, fmt.Errorf("is_categorical_: %w", err)
		}
		bm.IsCategorical = arr
	} else if v, ok := state["is_categorical"]; ok {
		arr, err := parseBoolArray(v)
		if err == nil {
			bm.IsCategorical = arr
		}
	}
	thObj, ok := state["bin_thresholds_"]
	if !ok {
		return bm, nil
	}
	items, err := ParseListAny(thObj)
	if err != nil {
		return nil, fmt.Errorf("bin_thresholds_: %w", err)
	}
	for _, item := range items {
		if item == nil {
			bm.BinThresholds = append(bm.BinThresholds, nil)
			continue
		}
		if _, isNone := item.(None); isNone {
			bm.BinThresholds = append(bm.BinThresholds, nil)
			continue
		}
		arr, err := parseNumpyArrayAny(item)
		if err != nil {
			return nil, err
		}
		vals, err := numericFloatSlice(arr)
		if err != nil {
			return nil, err
		}
		bm.BinThresholds = append(bm.BinThresholds, vals)
	}
	bm.KnownBitsets = make([][8]uint32, len(bm.IsCategorical))
	for f, isCat := range bm.IsCategorical {
		if !isCat || f >= len(bm.BinThresholds) {
			continue
		}
		for _, v := range bm.BinThresholds[f] {
			iv := int32(v)
			if iv >= 0 && iv < 256 {
				bm.KnownBitsets[f][iv/32] |= uint32(1) << uint(iv%32)
			}
		}
	}
	return bm, nil
}

// HGBNode is a compiled HistGradientBoosting predictor node.
type HGBNode struct {
	Value         float64
	Feature       int
	Threshold     float64
	MissingLeft   bool
	Left, Right   int
	IsLeaf        bool
	IsCategorical bool
	BitsetIdx     int
	BinThreshold  int
	Depth         int
}

type HGBTree struct {
	Nodes         []HGBNode
	RawCatBitsets [][8]uint32
}

func parseHGBTreePredictor(obj interface{}) (*HGBTree, error) {
	state, err := stateDictOf(obj)
	if err != nil {
		return nil, err
	}
	nodesObj, ok := state["nodes"]
	if !ok {
		return nil, fmt.Errorf("TreePredictor missing nodes")
	}
	arr, err := parseNumpyArrayAny(nodesObj)
	if err != nil {
		return nil, err
	}
	if len(arr.Shape) != 1 {
		return nil, fmt.Errorf("unexpected predictor nodes shape %v", arr.Shape)
	}
	nNodes := arr.Shape[0]
	itemSize := arr.Type.Size()
	if itemSize <= 0 {
		return nil, fmt.Errorf("invalid predictor node itemsize")
	}
	tree := &HGBTree{Nodes: make([]HGBNode, nNodes)}
	for i := 0; i < nNodes; i++ {
		base := i * itemSize
		if base+itemSize > len(arr.Data) {
			return nil, fmt.Errorf("predictor node %d out of bounds", i)
		}
		raw := arr.Data[base : base+itemSize]
		node := HGBNode{}
		fieldF := func(name string) (float64, error) {
			f, ok := arr.Type.Field(name)
			if !ok {
				return 0, nil
			}
			return readFloat64(raw, f.Offset, f.Type)
		}
		fieldI := func(name string) (int, error) {
			f, ok := arr.Type.Field(name)
			if !ok {
				return 0, nil
			}
			v, err := readSignedInt(raw, f.Offset, f.Type)
			return int(v), err
		}
		fieldB := func(name string) (bool, error) {
			f, ok := arr.Type.Field(name)
			if !ok {
				return false, nil
			}
			if f.Offset < 0 || f.Offset >= len(raw) {
				return false, fmt.Errorf("field %s out of bounds", name)
			}
			return raw[f.Offset] != 0, nil
		}
		if node.Value, err = fieldF("value"); err != nil {
			return nil, err
		}
		if node.Feature, err = fieldI("feature_idx"); err != nil {
			return nil, err
		}
		if node.Threshold, err = fieldF("num_threshold"); err != nil {
			return nil, err
		}
		if node.MissingLeft, err = fieldB("missing_go_to_left"); err != nil {
			return nil, err
		}
		if node.Left, err = fieldI("left"); err != nil {
			return nil, err
		}
		if node.Right, err = fieldI("right"); err != nil {
			return nil, err
		}
		if node.IsLeaf, err = fieldB("is_leaf"); err != nil {
			return nil, err
		}
		if node.IsCategorical, err = fieldB("is_categorical"); err != nil {
			return nil, err
		}
		if node.BitsetIdx, err = fieldI("bitset_idx"); err != nil {
			return nil, err
		}
		if node.BinThreshold, err = fieldI("bin_threshold"); err != nil {
			return nil, err
		}
		if node.Depth, err = fieldI("depth"); err != nil {
			return nil, err
		}
		tree.Nodes[i] = node
	}
	if catsObj, ok := state["raw_left_cat_bitsets"]; ok {
		cats, err := parseBitset2D(catsObj)
		if err != nil {
			return nil, fmt.Errorf("raw_left_cat_bitsets: %w", err)
		}
		tree.RawCatBitsets = cats
	}
	return tree, nil
}

func parseBitset2D(obj interface{}) ([][8]uint32, error) {
	arr, err := parseNumpyArrayAny(obj)
	if err != nil {
		return nil, err
	}
	if len(arr.Shape) != 2 || arr.Shape[1] != 8 {
		return nil, fmt.Errorf("expected bitset shape (n, 8), got %v", arr.Shape)
	}
	rowSize := 32
	if arr.Type.Size() > 0 && arr.Shape[0] > 0 {
		// Sanity check using actual data size.
		if arr.Type.Size()*8 != rowSize {
			rowSize = arr.Type.Size() * 8
		}
	}
	out := make([][8]uint32, arr.Shape[0])
	base := 0
	for i := 0; i < arr.Shape[0]; i++ {
		if base+32 > len(arr.Data) {
			return nil, fmt.Errorf("bitset row %d out of bounds", i)
		}
		for j := 0; j < 8; j++ {
			out[i][j] = binaryUint32(arr.Data[base+j*4:base+j*4+4], arr.Type.LittleEndinan)
		}
		base += rowSize
	}
	return out, nil
}

// SklearnHistGradientBoosting represents HistGradientBoosting* models.
type SklearnHistGradientBoosting struct {
	ClassName          string
	Module             string
	IsClassifier       bool
	NClasses           int
	NTreesPerIteration int
	NFeatures          int
	Baseline           []float64
	Trees              []HGBTree
	LossName           string
	LossClass          string
	LinkClass          string
	Preprocessor       *SklearnPreprocessor
	BinMapper          *SklearnBinMapper
	IsCategorical      []bool
}

func (t *SklearnHistGradientBoosting) Reduce(reduce Reduce) (err error) {
	global, err := resolveClassFromCallable(reduce.Callable)
	if err != nil {
		return err
	}
	if isOldReconstructor(global) {
		if len(reduce.Args) < 1 {
			return fmt.Errorf("not expected tuple: %#v", reduce.Args)
		}
		global, err = resolveClassFromCallable(reduce.Args[0])
		if err != nil {
			return err
		}
	}
	if !strings.HasPrefix(global.Module, "sklearn.ensemble._hist_gradient_boosting") {
		return fmt.Errorf("unexpected HGB module %q", global.Module)
	}
	if global.Name != "HistGradientBoostingClassifier" && global.Name != "HistGradientBoostingRegressor" {
		return fmt.Errorf("unexpected HGB class %s.%s", global.Module, global.Name)
	}
	t.ClassName = global.Name
	t.Module = global.Module
	t.IsClassifier = global.Name == "HistGradientBoostingClassifier"
	return nil
}

func (t *SklearnHistGradientBoosting) Build(build Build) (err error) {
	dict, err := toDict(build.Args)
	if err != nil {
		return
	}
	if v, ok := dict["n_features_in_"]; ok {
		t.NFeatures, err = valueToInt(v)
		if err != nil {
			return fmt.Errorf("n_features_in_: %w", err)
		}
	}
	if t.IsClassifier {
		if v, ok := dict["classes_"]; ok {
			if arr, e := parseNumpyArrayAny(v); e == nil {
				t.NClasses = arr.Len()
			}
			if t.NClasses == 0 {
				if ints, e := parseIntVectorAny(v); e == nil {
					t.NClasses = len(ints)
				}
			}
		}
	}
	if v, ok := dict["n_trees_per_iteration_"]; ok {
		t.NTreesPerIteration, err = valueToInt(v)
		if err != nil {
			return fmt.Errorf("n_trees_per_iteration_: %w", err)
		}
	}
	if t.NTreesPerIteration == 0 {
		if t.IsClassifier && t.NClasses > 2 {
			t.NTreesPerIteration = t.NClasses
		} else {
			t.NTreesPerIteration = 1
		}
	}
	if v, ok := dict["loss"]; ok {
		if s, e := toString(v); e == nil {
			t.LossName = s
		}
	}
	if v, ok := dict["_loss"]; ok {
		if cls, link, nCls, e := parseLossObject(v); e == nil {
			t.LossClass = cls
			t.LinkClass = link
			if t.NClasses == 0 && nCls > 0 {
				t.NClasses = nCls
			}
		}
	}
	if v, ok := dict["_baseline_prediction"]; ok {
		vals, err := valueToFloatSlice(v)
		if err != nil {
			return fmt.Errorf("_baseline_prediction: %w", err)
		}
		t.Baseline = vals
	}
	if v, ok := dict["_preprocessor"]; ok {
		if _, isNone := v.(None); !isNone {
			pre, e := parsePreprocessor(v)
			if e != nil {
				return fmt.Errorf("_preprocessor: %w", e)
			}
			t.Preprocessor = pre
		}
	}
	if v, ok := dict["_bin_mapper"]; ok {
		if _, isNone := v.(None); !isNone {
			bm, e := parseBinMapper(v)
			if e != nil {
				return fmt.Errorf("_bin_mapper: %w", e)
			}
			t.BinMapper = bm
		}
	}
	if v, ok := dict["is_categorical_"]; ok {
		if arr, e := parseBoolArray(v); e == nil {
			t.IsCategorical = arr
		}
	}
	predsObj, ok := dict["_predictors"]
	if !ok {
		return fmt.Errorf("_predictors not found")
	}
	iters, err := ParseListAny(predsObj)
	if err != nil {
		return fmt.Errorf("_predictors: %w", err)
	}
	for i, iter := range iters {
		outputs, err := ParseListAny(iter)
		if err != nil {
			return fmt.Errorf("_predictors[%d]: %w", i, err)
		}
		for j, pred := range outputs {
			tree, err := parseHGBTreePredictor(pred)
			if err != nil {
				return fmt.Errorf("_predictors[%d][%d]: %w", i, j, err)
			}
			t.Trees = append(t.Trees, *tree)
		}
	}
	return
}

// ParseForestModel parses a decoded RandomForest*/ExtraTrees* object.
func ParseForestModel(obj interface{}) (*SklearnForest, error) {
	t := &SklearnForest{}
	if err := ParseClass(t, obj); err != nil {
		return nil, err
	}
	return t, nil
}

// ParseHistGradientBoostingModel parses a decoded HistGradientBoosting* object.
func ParseHistGradientBoostingModel(obj interface{}) (*SklearnHistGradientBoosting, error) {
	t := &SklearnHistGradientBoosting{}
	if err := ParseClass(t, obj); err != nil {
		return nil, err
	}
	return t, nil
}

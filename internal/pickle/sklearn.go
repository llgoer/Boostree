package pickle

import (
	"encoding/binary"
	"fmt"
	"math"
	"strings"
)

// SklearnNode represents tree node data structure.
//
// Old scikit-learn node layouts (56 bytes) only had the first seven fields.
// scikit-learn 1.10 added left_cat_bitset, missing_go_to_left and split_kind
// (96 bytes total on 64-bit platforms).
type SklearnNode struct {
	LeftChild            int
	RightChild           int
	Feature              int
	Threshold            float64
	Impurity             float64
	NNodeSamples         int
	WeightedNNodeSamples float64

	LeftCatBitset   [8]uint32
	MissingGoToLeft bool
	SplitKind       int8
}

// SklearnNodeFromBytes converts legacy 56 raw bytes into SklearnNode struct.
// Kept for backward compatibility and tests; modern nodes are decoded using
// their structured dtype field offsets.
func SklearnNodeFromBytes(bytes []byte) SklearnNode {
	offset := 0
	size := 8
	node := SklearnNode{}
	node.LeftChild = int(binary.LittleEndian.Uint64(bytes[offset : offset+size]))
	offset += size
	node.RightChild = int(binary.LittleEndian.Uint64(bytes[offset : offset+size]))
	offset += size
	node.Feature = int(binary.LittleEndian.Uint64(bytes[offset : offset+size]))
	offset += size
	node.Threshold = math.Float64frombits(binary.LittleEndian.Uint64(bytes[offset : offset+size]))
	offset += size
	node.Impurity = math.Float64frombits(binary.LittleEndian.Uint64(bytes[offset : offset+size]))
	offset += size
	node.NNodeSamples = int(binary.LittleEndian.Uint64(bytes[offset : offset+size]))
	offset += size
	node.WeightedNNodeSamples = math.Float64frombits(binary.LittleEndian.Uint64(bytes[offset : offset+size]))
	return node
}

// SklearnTree represents parsed tree struct
type SklearnTree struct {
	NFeatures   int
	NOutputs    int
	Classes     []int
	NCategories []int
	MaxDepth    int
	NNodes      int
	Nodes       []SklearnNode
	Values      []float64
	ValuesShape []int
	ValueStride int
}

func (t *SklearnTree) Reduce(reduce Reduce) (err error) {
	if _, err = toGlobal(reduce.Callable, "sklearn.tree._tree", "Tree"); err != nil {
		return
	}
	if len(reduce.Args) != 3 && len(reduce.Args) != 4 {
		return fmt.Errorf("expected len(reduce.Args) = 3 or 4 (got %d)", len(reduce.Args))
	}
	t.NFeatures, err = toInt(reduce.Args[0])
	if err != nil {
		return fmt.Errorf("tree n_features: %w", err)
	}
	t.NOutputs, err = toInt(reduce.Args[2])
	if err != nil {
		return fmt.Errorf("tree n_outputs: %w", err)
	}

	arr := NumpyArrayRaw{}
	err = ParseClass(&arr, reduce.Args[1])
	if err != nil {
		return fmt.Errorf("tree n_classes array: %w", err)
	}
	t.Classes, err = numericIntSlice(&arr)
	if err != nil {
		return fmt.Errorf("tree n_classes: %w", err)
	}
	if len(t.Classes) != t.NOutputs {
		return fmt.Errorf("expected %d n_classes values (got %d)", t.NOutputs, len(t.Classes))
	}
	if len(reduce.Args) == 4 {
		catArr := NumpyArrayRaw{}
		if err = ParseClass(&catArr, reduce.Args[3]); err != nil {
			return fmt.Errorf("tree n_categories array: %w", err)
		}
		t.NCategories, err = numericIntSlice(&catArr)
		if err != nil {
			return fmt.Errorf("tree n_categories: %w", err)
		}
		if len(t.NCategories) != t.NFeatures {
			return fmt.Errorf("expected %d n_categories values (got %d)", t.NFeatures, len(t.NCategories))
		}
	}
	return
}

func (t *SklearnTree) Build(build Build) (err error) {
	dict, err := toDict(build.Args)
	if err != nil {
		return
	}
	t.NNodes, err = dict.toInt("node_count")
	if err != nil {
		return
	}
	if t.NNodes < 0 {
		return fmt.Errorf("negative tree node_count %d", t.NNodes)
	}
	if v, ok := dict["max_depth"]; ok {
		if d, e := toInt(v); e == nil {
			t.MaxDepth = d
		}
	}
	nodesObj, err := dict.value("nodes")
	if err != nil {
		return
	}
	arr := NumpyArrayRaw{}
	err = ParseClass(&arr, nodesObj)
	if err != nil {
		return
	}
	if len(arr.Shape) != 1 {
		return fmt.Errorf("expected 1-dimensional tree nodes array (got shape %v)", arr.Shape)
	}
	if arr.Shape[0] < t.NNodes {
		return fmt.Errorf("tree nodes array shorter than node_count (%d < %d)", arr.Shape[0], t.NNodes)
	}
	if len(arr.Data) == 0 {
		return fmt.Errorf("tree nodes array has no raw data")
	}
	itemSize := arr.Type.Itemsize
	if itemSize <= 0 {
		if n := arr.Shape[0]; n > 0 {
			itemSize = len(arr.Data) / n
		}
	}
	if itemSize <= 0 {
		return fmt.Errorf("invalid tree node itemsize")
	}
	t.Nodes = make([]SklearnNode, t.NNodes)
	for i := 0; i < t.NNodes; i++ {
		offset := i * itemSize
		if offset+itemSize > len(arr.Data) {
			return fmt.Errorf("tree node %d out of bounds", i)
		}
		raw := arr.Data[offset : offset+itemSize]
		if itemSize >= 96 && hasField(arr.Type, "split_kind") {
			node, err := decodeModernNode(raw, arr.Type)
			if err != nil {
				return fmt.Errorf("tree node %d: %w", i, err)
			}
			t.Nodes[i] = node
		} else {
			if len(raw) < 56 {
				return fmt.Errorf("tree node %d raw size %d < 56", i, len(raw))
			}
			t.Nodes[i] = SklearnNodeFromBytes(raw[:56])
			// Legacy nodes did not have split_kind; leave the zero value so old
			// callers/tests comparing SklearnNode literals remain compatible.
			t.Nodes[i].SplitKind = 0
		}
	}

	valuesObj, err := dict.value("values")
	if err != nil {
		return
	}
	valuesArr := NumpyArrayRaw{}
	err = ParseClass(&valuesArr, valuesObj)
	if err != nil {
		return
	}
	t.ValuesShape = append([]int{}, valuesArr.Shape...)
	values, err := valuesArr.Float64Slice()
	if err != nil {
		return fmt.Errorf("tree values: %w", err)
	}
	t.Values = values
	if len(valuesArr.Shape) >= 2 {
		stride := 1
		for _, d := range valuesArr.Shape[1:] {
			stride *= d
		}
		t.ValueStride = stride
	} else {
		t.ValueStride = 1
	}
	if t.ValueStride <= 0 {
		t.ValueStride = 1
	}
	if len(t.Values) < t.NNodes*t.ValueStride {
		return fmt.Errorf("tree values too short: need %d, got %d", t.NNodes*t.ValueStride, len(t.Values))
	}
	return
}

func hasField(dt NumpyDType, name string) bool {
	_, ok := dt.Field(name)
	return ok
}

func decodeModernNode(raw []byte, dt NumpyDType) (SklearnNode, error) {
	node := SklearnNode{SplitKind: -1}
	getInt := func(name string) (int64, error) {
		f, ok := dt.Field(name)
		if !ok {
			return 0, nil
		}
		return readSignedInt(raw, f.Offset, f.Type)
	}
	getFloat := func(name string) (float64, error) {
		f, ok := dt.Field(name)
		if !ok {
			return 0, nil
		}
		return readFloat64(raw, f.Offset, f.Type)
	}
	v, err := getInt("left_child")
	if err != nil {
		return node, err
	}
	node.LeftChild = int(v)
	v, err = getInt("right_child")
	if err != nil {
		return node, err
	}
	node.RightChild = int(v)
	v, err = getInt("feature")
	if err != nil {
		return node, err
	}
	node.Feature = int(v)
	node.Threshold, err = getFloat("threshold")
	if err != nil {
		return node, err
	}
	node.Impurity, err = getFloat("impurity")
	if err != nil {
		return node, err
	}
	v, err = getInt("n_node_samples")
	if err != nil {
		return node, err
	}
	node.NNodeSamples = int(v)
	node.WeightedNNodeSamples, err = getFloat("weighted_n_node_samples")
	if err != nil {
		return node, err
	}
	if f, ok := dt.Field("missing_go_to_left"); ok {
		if f.Offset >= 0 && f.Offset < len(raw) {
			node.MissingGoToLeft = raw[f.Offset] != 0
		}
	}
	if f, ok := dt.Field("split_kind"); ok {
		if f.Offset >= 0 && f.Offset < len(raw) {
			node.SplitKind = int8(raw[f.Offset])
		}
	}
	if f, ok := dt.Field("left_cat_bitset"); ok {
		size := f.Type.Size()
		if size <= 0 {
			size = 32
		}
		if f.Offset >= 0 && f.Offset+size <= len(raw) {
			for i := 0; i < 8 && i*4+4 <= size; i++ {
				node.LeftCatBitset[i] = binaryUint32(raw[f.Offset+i*4:f.Offset+i*4+4], f.Type.LittleEndinan)
			}
		}
	}
	return node, nil
}

func numericIntSlice(arr *NumpyArrayRaw) ([]int, error) {
	n := arr.Len()
	if n == 0 {
		return nil, nil
	}
	vals, err := arr.Float64Slice()
	if err == nil {
		out := make([]int, n)
		for i, v := range vals {
			out[i] = int(v)
		}
		return out, nil
	}
	// Fallback: raw integer data.
	base := arr.Type.BaseType()
	size := arr.Type.Size()
	if size <= 0 {
		size = typeItemsize(base)
	}
	if size <= 0 || len(arr.Data) < n*size {
		return nil, fmt.Errorf("cannot convert numpy array dtype %s to ints", arr.Type.Type)
	}
	out := make([]int, n)
	for i := 0; i < n; i++ {
		v, err := readSignedInt(arr.Data, i*size, arr.Type)
		if err != nil {
			return nil, err
		}
		out[i] = int(v)
	}
	return out, nil
}

func numericFloatSlice(arr *NumpyArrayRaw) ([]float64, error) {
	n := arr.Len()
	if n == 0 {
		return nil, nil
	}
	if arr.Type.IsObject() {
		out := make([]float64, 0, len(arr.DataList))
		for _, v := range arr.DataList {
			f, err := toFloat(v)
			if err != nil {
				if iv, e2 := toInt(v); e2 == nil {
					out = append(out, float64(iv))
					continue
				}
				return nil, fmt.Errorf("non-numeric object array element %T", v)
			}
			out = append(out, f)
		}
		return out, nil
	}
	return arr.Float64Slice()
}

// resolveClassFromCallable extracts the target class Global from modern and
// legacy reduce/newobj callables.
func resolveClassFromCallable(callable interface{}) (Global, error) {
	if g, ok := callable.(Global); ok {
		return g, nil
	}
	if r, ok := callable.(Reduce); ok {
		// copy_reg._reconstructor / copyreg.__newobj__ wrappers
		if g, ok := r.Callable.(Global); ok {
			if g.Name == "_reconstructor" || g.Name == "__newobj__" {
				if len(r.Args) > 0 {
					if cg, ok := r.Args[0].(Global); ok {
						return cg, nil
					}
				}
			}
			return g, nil
		}
	}
	return Global{}, fmt.Errorf("cannot resolve class from %T", callable)
}

func isOldReconstructor(g Global) bool {
	return (g.Module == "copy_reg" || g.Module == "copyreg") &&
		(g.Name == "_reconstructor" || g.Name == "__newobj__")
}

// SklearnDecisionTreeRegressor represents a DecisionTreeRegressor (or
// DecisionTreeClassifier when reused by forest/generic tree models).
type SklearnDecisionTreeRegressor struct {
	Tree         SklearnTree
	NClasses     int
	MaxFeatures  int
	NFeatures    int
	NOutputs     int
	IsClassifier bool
	ClassName    string
	Module       string
	Categories   [][]float64
	CatFeatures  []int
}

func (t *SklearnDecisionTreeRegressor) Reduce(reduce Reduce) (err error) {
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
	if global.Module != "sklearn.tree.tree" && global.Module != "sklearn.tree._classes" {
		return fmt.Errorf("unexpected tree estimator module %q", global.Module)
	}
	if global.Name != "DecisionTreeRegressor" && global.Name != "DecisionTreeClassifier" &&
		global.Name != "ExtraTreeRegressor" && global.Name != "ExtraTreeClassifier" {
		return fmt.Errorf("unexpected tree estimator class %s.%s", global.Module, global.Name)
	}
	t.ClassName = global.Name
	t.Module = global.Module
	t.IsClassifier = strings.Contains(global.Name, "Classifier")
	return
}

func (t *SklearnDecisionTreeRegressor) Build(build Build) (err error) {
	dict, err := toDict(build.Args)
	if err != nil {
		return
	}
	t.MaxFeatures = 0
	if v, ok := dict["max_features_"]; ok {
		if n, e := toInt(v); e == nil {
			t.MaxFeatures = n
		}
	}
	if v, ok := dict["n_features_in_"]; ok {
		if n, e := toInt(v); e == nil {
			t.NFeatures = n
		}
	}
	if t.MaxFeatures == 0 {
		t.MaxFeatures = t.NFeatures
	}
	if v, ok := dict["n_classes_"]; ok {
		n, e := valueToInt(v)
		if e != nil {
			return fmt.Errorf("n_classes_: %w", e)
		}
		t.NClasses = n
	}
	if v, ok := dict["n_outputs_"]; ok {
		n, e := toInt(v)
		if e != nil {
			return fmt.Errorf("n_outputs_: %w", e)
		}
		t.NOutputs = n
	}
	treeObj, err := dict.value("tree_")
	if err != nil {
		return
	}
	if err = ParseClass(&t.Tree, treeObj); err != nil {
		return
	}
	if t.NFeatures == 0 {
		t.NFeatures = t.Tree.NFeatures
	}
	if t.NOutputs == 0 {
		t.NOutputs = t.Tree.NOutputs
	}
	if t.NClasses == 0 && len(t.Tree.Classes) > 0 {
		t.NClasses = t.Tree.Classes[0]
	}
	// Optional categorical encoder metadata (scikit-learn 1.10+)
	if encObj, ok := dict["_categorical_encoder"]; ok {
		if enc, err := parseOrdinalEncoder(encObj); err == nil && enc != nil {
			t.Categories = enc.Categories
		}
	}
	if catObj, ok := dict["is_categorical_"]; ok {
		if arr, err := parseBoolArray(catObj); err == nil {
			for i, v := range arr {
				if v {
					t.CatFeatures = append(t.CatFeatures, i)
				}
			}
		}
	}
	return
}

func valueToInt(obj interface{}) (int, error) {
	if obj == nil {
		return 0, fmt.Errorf("nil value")
	}
	if _, isNone := obj.(None); isNone {
		return 0, fmt.Errorf("value is None")
	}
	if n, err := toInt(obj); err == nil {
		return n, nil
	}
	if sc, ok := obj.(Build); ok {
		var raw NumpyScalarRaw
		if err := ParseClass(&raw, sc); err == nil {
			v, e := raw.Int64()
			return int(v), e
		}
	}
	if sc, ok := obj.(Reduce); ok {
		var raw NumpyScalarRaw
		if err := ParseClass(&raw, sc); err == nil {
			v, e := raw.Int64()
			return int(v), e
		}
	}
	// Fallback to a length-1 numpy array.
	var arr NumpyArrayRaw
	if err := ParseClass(&arr, obj); err == nil && arr.Len() == 1 {
		vals, err := numericIntSlice(&arr)
		if err == nil && len(vals) == 1 {
			return vals[0], nil
		}
	}
	return 0, fmt.Errorf("expected integer (got %T)", obj)
}

func parseBoolArray(obj interface{}) ([]bool, error) {
	var arr NumpyArrayRaw
	if err := ParseClass(&arr, obj); err != nil {
		return nil, err
	}
	if arr.Type.IsObject() {
		out := make([]bool, 0, len(arr.DataList))
		for _, v := range arr.DataList {
			b, err := toBool(v)
			if err != nil {
				return nil, err
			}
			out = append(out, b)
		}
		return out, nil
	}
	n := arr.Len()
	size := arr.Type.Size()
	if size <= 0 {
		size = 1
	}
	if len(arr.Data) < n*size {
		return nil, fmt.Errorf("bool array data too short")
	}
	out := make([]bool, n)
	for i := 0; i < n; i++ {
		out[i] = arr.Data[i*size] != 0
	}
	return out, nil
}

// SklearnOrdinalEncoder represents the categories learned by OrdinalEncoder.
type SklearnOrdinalEncoder struct {
	Categories [][]float64
}

func parseOrdinalEncoder(obj interface{}) (*SklearnOrdinalEncoder, error) {
	if obj == nil {
		return nil, nil
	}
	if _, isNone := obj.(None); isNone {
		return nil, nil
	}
	dict, err := stateDictOf(obj)
	if err != nil {
		return nil, err
	}
	catsObj, ok := dict["categories_"]
	if !ok {
		return nil, fmt.Errorf("OrdinalEncoder missing categories_")
	}
	var out SklearnOrdinalEncoder
	switch x := catsObj.(type) {
	case List:
		for _, item := range x {
			arr := NumpyArrayRaw{}
			if err := ParseClass(&arr, item); err != nil {
				return nil, err
			}
			vals, err := numericFloatSlice(&arr)
			if err != nil {
				return nil, fmt.Errorf("categorical values must be numeric for Go inference: %w", err)
			}
			out.Categories = append(out.Categories, vals)
		}
	case Tuple:
		for _, item := range x {
			arr := NumpyArrayRaw{}
			if err := ParseClass(&arr, item); err != nil {
				return nil, err
			}
			vals, err := numericFloatSlice(&arr)
			if err != nil {
				return nil, err
			}
			out.Categories = append(out.Categories, vals)
		}
	default:
		return nil, fmt.Errorf("unexpected categories_ type %T", catsObj)
	}
	return &out, nil
}

// SklearnGradientBoosting represents a GradientBoostingClassifier/Regressor.
type SklearnGradientBoosting struct {
	ClassName          string
	Module             string
	IsClassifier       bool
	NClasses           int
	Classes            []int
	NEstimators        int
	NTreesPerIteration int
	MaxFeatures        int
	NFeatures          int
	Estimators         []SklearnDecisionTreeRegressor
	LearningRate       float64
	LossName           string
	LossClass          string
	LinkClass          string
	InitEstimator      SKlearnInitEstimator
}

func (t *SklearnGradientBoosting) Reduce(reduce Reduce) (err error) {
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
	if global.Module != "sklearn.ensemble.gradient_boosting" && global.Module != "sklearn.ensemble._gb" {
		return fmt.Errorf("unexpected gradient boosting module %q", global.Module)
	}
	if global.Name != "GradientBoostingClassifier" && global.Name != "GradientBoostingRegressor" {
		return fmt.Errorf("unexpected gradient boosting class %s.%s", global.Module, global.Name)
	}
	t.ClassName = global.Name
	t.Module = global.Module
	t.IsClassifier = global.Name == "GradientBoostingClassifier"
	return
}

func (t *SklearnGradientBoosting) Build(build Build) (err error) {
	dict, err := toDict(build.Args)
	if err != nil {
		return
	}
	if t.IsClassifier {
		if v, ok := dict["n_classes_"]; ok {
			t.NClasses, err = valueToInt(v)
			if err != nil {
				return fmt.Errorf("n_classes_: %w", err)
			}
		}
		if len(t.Classes) == 0 {
			if v, ok := dict["classes_"]; ok {
				if arr, e := parseNumpyArrayAny(v); e == nil {
					t.Classes, _ = numericIntSlice(arr)
					if t.NClasses == 0 {
						t.NClasses = arr.Len()
					}
				}
			}
		}
		if t.NClasses == 0 {
			t.NClasses = len(t.Classes)
		}
	}
	if v, ok := dict["n_trees_per_iteration_"]; ok {
		t.NTreesPerIteration, err = valueToInt(v)
		if err != nil {
			return fmt.Errorf("n_trees_per_iteration_: %w", err)
		}
	}
	if t.NTreesPerIteration == 0 {
		if t.IsClassifier {
			if t.NClasses == 2 {
				t.NTreesPerIteration = 1
			} else {
				t.NTreesPerIteration = t.NClasses
			}
		} else {
			t.NTreesPerIteration = 1
		}
	}
	if v, ok := dict["learning_rate"]; ok {
		t.LearningRate, err = toFloat(v)
		if err != nil {
			return fmt.Errorf("learning_rate: %w", err)
		}
	} else {
		return fmt.Errorf("learning_rate not found")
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
	if t.NFeatures == 0 {
		if v, ok := dict["n_features_in_"]; ok {
			if n, e := valueToInt(v); e == nil {
				t.NFeatures = n
			}
		}
	}
	if v, ok := dict["max_features_"]; ok {
		if n, e := valueToInt(v); e == nil {
			t.MaxFeatures = n
		}
	}
	if t.NFeatures == 0 {
		t.NFeatures = t.MaxFeatures
	}

	if v, ok := dict["init_"]; ok {
		if err := t.parseInit(v); err != nil {
			return fmt.Errorf("init_: %w", err)
		}
	}

	estObj, ok := dict["estimators_"]
	if !ok {
		return fmt.Errorf("estimators_ not found")
	}
	arr, err := parseNumpyArrayAny(estObj)
	if err != nil {
		return fmt.Errorf("estimators_: %w", err)
	}
	if len(arr.Shape) != 2 {
		return fmt.Errorf("unexpected estimators_ shape: %v", arr.Shape)
	}
	nEstimators := arr.Shape[0]
	if t.IsClassifier && arr.Shape[1] != t.NTreesPerIteration {
		// Keep metadata authoritative if mismatch is surprising, but accept
		// older layouts where binary used 1 tree per iteration.
		if !(t.NClasses == 2 && arr.Shape[1] == 1) {
			return fmt.Errorf("unexpected estimators_ shape %v (n_classes=%d, n_trees_per_iteration=%d)", arr.Shape, t.NClasses, t.NTreesPerIteration)
		}
	}
	t.NEstimators = nEstimators
	if t.NTreesPerIteration > 0 && arr.Shape[1] != t.NTreesPerIteration {
		t.NTreesPerIteration = arr.Shape[1]
	}
	total := nEstimators * arr.Shape[1]
	if len(arr.DataList) != total {
		return fmt.Errorf("unexpected estimators_ data length %d (want %d)", len(arr.DataList), total)
	}
	t.Estimators = make([]SklearnDecisionTreeRegressor, total)
	for i := range arr.DataList {
		if err := ParseClass(&t.Estimators[i], arr.DataList[i]); err != nil {
			return fmt.Errorf("estimator %d: %w", i, err)
		}
	}
	if t.NFeatures == 0 && len(t.Estimators) > 0 {
		t.NFeatures = t.Estimators[0].NFeatures
	}
	if t.NFeatures == 0 && len(t.Estimators) > 0 {
		t.NFeatures = t.Estimators[0].Tree.NFeatures
	}
	return
}

func (t *SklearnGradientBoosting) parseInit(obj interface{}) error {
	if obj == nil {
		return fmt.Errorf("nil init_")
	}
	if s, err := toString(obj); err == nil {
		t.InitEstimator = SKlearnInitEstimator{Name: s, ClassName: s}
		return nil
	}
	if _, isNone := obj.(None); isNone {
		t.InitEstimator = SKlearnInitEstimator{Name: "none", ClassName: "none"}
		return nil
	}
	return ParseClass(&t.InitEstimator, obj)
}

func parseNumpyArrayAny(obj interface{}) (*NumpyArrayRaw, error) {
	arr := &NumpyArrayRaw{}
	if err := ParseClass(arr, obj); err != nil {
		return nil, err
	}
	return arr, nil
}

// SKlearnInitEstimator represents either legacy LogOdds/PriorProbability
// estimators or modern DummyClassifier/DummyRegressor / "zero".
type SKlearnInitEstimator struct {
	Name      string
	Module    string
	ClassName string
	Strategy  string
	Prior     []float64
	Constant  []float64
	Classes   []float64
}

func (e *SKlearnInitEstimator) Reduce(reduce Reduce) (err error) {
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
	e.Module = global.Module
	e.ClassName = global.Name
	e.Name = global.Name
	return nil
}

func (e *SKlearnInitEstimator) Build(build Build) (err error) {
	dict, err := toDict(build.Args)
	if err != nil {
		return
	}
	switch e.Name {
	case "LogOddsEstimator":
		priorObj, err := dict.value("prior")
		if err != nil {
			return err
		}
		v, err := valueToFloat(priorObj)
		if err != nil {
			return err
		}
		e.Prior = []float64{v}
	case "PriorProbabilityEstimator":
		priorObj, err := dict.value("priors")
		if err != nil {
			priorObj, err = dict.value("prior")
			if err != nil {
				return err
			}
		}
		vals, err := valueToFloatSlice(priorObj)
		if err != nil {
			return err
		}
		e.Prior = vals
	case "DummyClassifier":
		e.Strategy = "prior"
		if v, ok := dict["_strategy"]; ok {
			if s, err := toString(v); err == nil {
				e.Strategy = s
			}
		}
		if v, ok := dict["strategy"]; ok {
			if s, err := toString(v); err == nil && e.Strategy == "" {
				e.Strategy = s
			}
		}
		if v, ok := dict["class_prior_"]; ok {
			vals, err := valueToFloatSlice(v)
			if err != nil {
				return fmt.Errorf("class_prior_: %w", err)
			}
			e.Prior = vals
		}
		if v, ok := dict["classes_"]; ok {
			vals, _ := valueToFloatSlice(v)
			e.Classes = vals
		}
		if v, ok := dict["constant"]; ok {
			if f, err := valueToFloat(v); err == nil {
				e.Constant = []float64{f}
			}
		}
	case "DummyRegressor":
		if v, ok := dict["strategy"]; ok {
			if s, err := toString(v); err == nil {
				e.Strategy = s
			}
		}
		v, ok := dict["constant_"]
		if !ok {
			return fmt.Errorf("DummyRegressor missing constant_")
		}
		vals, err := valueToFloatSlice(v)
		if err != nil {
			return fmt.Errorf("constant_: %w", err)
		}
		e.Constant = vals
	default:
		return fmt.Errorf("unsupported sklearn init estimator %s.%s", e.Module, e.Name)
	}
	return
}

func valueToFloat(obj interface{}) (float64, error) {
	if obj == nil {
		return 0, fmt.Errorf("nil value")
	}
	if _, isNone := obj.(None); isNone {
		return 0, fmt.Errorf("value is None")
	}
	if f, err := toFloat(obj); err == nil {
		return f, nil
	}
	if f, err := toInt(obj); err == nil {
		return float64(f), nil
	}
	var scalar NumpyScalarRaw
	if err := ParseClass(&scalar, obj); err == nil {
		return scalar.Float64()
	}
	arr, err := parseNumpyArrayAny(obj)
	if err == nil && arr.Len() == 1 {
		vals, err := numericFloatSlice(arr)
		if err == nil && len(vals) == 1 {
			return vals[0], nil
		}
	}
	return 0, fmt.Errorf("expected float (got %T)", obj)
}

func valueToFloatSlice(obj interface{}) ([]float64, error) {
	if obj == nil {
		return nil, fmt.Errorf("nil value")
	}
	if _, isNone := obj.(None); isNone {
		return nil, fmt.Errorf("value is None")
	}
	arr, err := parseNumpyArrayAny(obj)
	if err != nil {
		return nil, err
	}
	return numericFloatSlice(arr)
}

// parseLossObject extracts loss class, link class and n_classes from a pickled
// sklearn loss instance. Failures are non-fatal for callers that can infer the
// link from the loss name string.
func parseLossObject(obj interface{}) (lossClass, linkClass string, nClasses int, err error) {
	if obj == nil {
		return "", "", 0, fmt.Errorf("nil loss")
	}
	if _, isNone := obj.(None); isNone {
		return "", "", 0, fmt.Errorf("loss is None")
	}
	var state interface{}
	classObj := interface{}(nil)
	switch x := obj.(type) {
	case Build:
		classObj = x.Object
		state = x.Args
	case Reduce:
		classObj = x.Callable
		state = x.Args
		if x.ref != nil && x.ref.built != nil {
			state = x.ref.built.Args
		}
	default:
		return "", "", 0, fmt.Errorf("unexpected loss object %T", obj)
	}
	if r, ok := classObj.(Reduce); ok {
		classObj = r.Callable
	}
	if g, ok := classObj.(Global); ok {
		lossClass = g.Name
		// If the object was constructed with a callable class in an unusual
		// wrapper, fall back to searching state.
	} else {
		if r, ok := classObj.(Reduce); ok {
			if g, ok := r.Callable.(Global); ok {
				lossClass = g.Name
			}
		}
	}
	if classObj == nil {
		if r, ok := obj.(Reduce); ok {
			if g, ok := r.Callable.(Global); ok {
				lossClass = g.Name
			}
		}
	}
	dict, err := toDict(state)
	if err != nil {
		// Some losses are reduced with args tuple; class name is still useful.
		return lossClass, "", 0, nil
	}
	if v, ok := dict["n_classes"]; ok {
		if n, e := valueToInt(v); e == nil {
			nClasses = n
		}
	}
	if v, ok := dict["link"]; ok {
		linkClass = objectClassName(v)
	}
	return lossClass, linkClass, nClasses, nil
}

func objectClassName(obj interface{}) string {
	switch x := obj.(type) {
	case Build:
		return objectClassName(x.Object)
	case Reduce:
		if g, err := resolveClassFromCallable(x.Callable); err == nil {
			return g.Name
		}
		return ""
	case Global:
		return x.Name
	default:
		return ""
	}
}

// ParseDecisionTreeModel is a convenience parser for a decoded DecisionTree
// estimator object.
func ParseDecisionTreeModel(obj interface{}) (*SklearnDecisionTreeRegressor, error) {
	t := &SklearnDecisionTreeRegressor{}
	if err := ParseClass(t, obj); err != nil {
		return nil, err
	}
	return t, nil
}

// ParseGradientBoostingModel parses a decoded GradientBoosting* object.
func ParseGradientBoostingModel(obj interface{}) (*SklearnGradientBoosting, error) {
	t := &SklearnGradientBoosting{}
	if err := ParseClass(t, obj); err != nil {
		return nil, err
	}
	return t, nil
}

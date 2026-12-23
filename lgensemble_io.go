package boostree

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"

	"github.com/llgoer/boostree/util"
)

type lgEnsembleJSON struct {
	Name                 string            `json:"name"`
	Version              string            `json:"version"`
	NumClasses           int               `json:"num_class"`
	NumTreesPerIteration int               `json:"num_tree_per_iteration"`
	MaxFeatureIdx        int               `json:"max_feature_idx"`
	Objective            string            `json:"objective"`
	RegSqrt              bool              `json:"reg_sqrt"`
	AverageOutput        bool              `json:"average_output"`
	Trees                []json.RawMessage `json:"tree_info"`
}

type lgTreeJSON struct {
	NumLeaves int    `json:"num_leaves"`
	NumCat    uint32 `json:"num_cat"`
	// Unused fields:
	// TreeIndex uint32  `json:"tree_index"`
	// Shrinkage float64 `json:"shrinkage"`
	RootRaw json.RawMessage `json:"tree_structure"`
	Root    interface{}
}

type lgNodeJSON struct {
	SplitIndex   uint32 `json:"split_index"`
	SplitFeature uint32 `json:"split_feature"`
	// Threshold could be float64 (for numerical decision) or string (for categorical, example "10||100||400")
	Threshold     interface{}     `json:"threshold"`
	DecisionType  string          `json:"decision_type"`
	DefaultLeft   bool            `json:"default_left"`
	MissingType   string          `json:"missing_type"`
	LeftChildRaw  json.RawMessage `json:"left_child"`
	RightChildRaw json.RawMessage `json:"right_child"`
	LeftChild     interface{}
	RightChild    interface{}

	// Leaf fields (present when this JSON object is a leaf).
	LeafValue    *float64  `json:"leaf_value"`
	LeafConst    *float64  `json:"leaf_const"`
	LeafFeatures []uint32  `json:"leaf_features"`
	LeafCoeff    []float64 `json:"leaf_coeff"`
}

// lgLeafJSON is a parsed LightGBM JSON leaf, including optional linear-tree
// parameters (leaf_const/leaf_features/leaf_coeff).
type lgLeafJSON struct {
	LeafValue    float64
	LeafConst    *float64
	LeafFeatures []uint32
	LeafCoeff    []float64
}

func convertMissingType(decisionType uint32) (uint8, error) {
	missingTypeOrig := (decisionType >> 2) & 3
	missingType := uint8(0)
	if missingTypeOrig == 0 {
		// default value
	} else if missingTypeOrig == 1 {
		missingType = missingZero
	} else if missingTypeOrig == 2 {
		missingType = missingNan
	} else {
		return 0, fmt.Errorf("unknown missing type = %d", missingTypeOrig)
	}
	return missingType, nil
}

var stringToMissingType = map[string]uint8{
	"None": 0,
	"Zero": missingZero,
	"NaN":  missingNan,
}

// parseLGLinearLeaves parses LightGBM linear-tree fields (is_linear=1):
// leaf_const, num_features, leaf_features and leaf_coeff.
func parseLGLinearLeaves(params map[string]string, numLeaves int) ([]lgLinearLeaf, error) {
	leafConst := make([]float64, numLeaves)
	if raw, ok := params["leaf_const"]; ok && strings.TrimSpace(raw) != "" {
		fields := strings.Fields(raw)
		if len(fields) != numLeaves {
			return nil, fmt.Errorf("leaf_const length %d != num_leaves %d", len(fields), numLeaves)
		}
		for i, f := range fields {
			v, err := strconv.ParseFloat(f, 64)
			if err != nil {
				return nil, fmt.Errorf("can't convert leaf_const: %v", err)
			}
			leafConst[i] = v
		}
	}
	numFeat := make([]int, numLeaves)
	if raw, ok := params["num_features"]; ok && strings.TrimSpace(raw) != "" {
		fields := strings.Fields(raw)
		if len(fields) != numLeaves {
			return nil, fmt.Errorf("num_features length %d != num_leaves %d", len(fields), numLeaves)
		}
		for i, f := range fields {
			v, err := strconv.Atoi(f)
			if err != nil || v < 0 {
				return nil, fmt.Errorf("invalid num_features value %q", f)
			}
			numFeat[i] = v
		}
	}
	total := 0
	for _, n := range numFeat {
		total += n
	}
	var featVals []uint32
	var coeffVals []float64
	if total > 0 {
		raw, ok := params["leaf_features"]
		if !ok {
			return nil, fmt.Errorf("linear tree is missing leaf_features field")
		}
		fields := strings.Fields(raw)
		if len(fields) != total {
			return nil, fmt.Errorf("leaf_features length %d != total num_features %d", len(fields), total)
		}
		featVals = make([]uint32, total)
		for i, f := range fields {
			v, err := strconv.ParseUint(f, 10, 32)
			if err != nil {
				return nil, fmt.Errorf("invalid leaf feature %q", f)
			}
			featVals[i] = uint32(v)
		}
		raw, ok = params["leaf_coeff"]
		if !ok {
			return nil, fmt.Errorf("linear tree is missing leaf_coeff field")
		}
		fields = strings.Fields(raw)
		if len(fields) != total {
			return nil, fmt.Errorf("leaf_coeff length %d != total num_features %d", len(fields), total)
		}
		coeffVals = make([]float64, total)
		for i, f := range fields {
			v, err := strconv.ParseFloat(f, 64)
			if err != nil {
				return nil, fmt.Errorf("invalid leaf coefficient %q", f)
			}
			coeffVals[i] = v
		}
	}
	leaves := make([]lgLinearLeaf, numLeaves)
	pos := 0
	for i := 0; i < numLeaves; i++ {
		n := numFeat[i]
		ll := lgLinearLeaf{constValue: leafConst[i]}
		if n > 0 {
			ll.features = append([]uint32(nil), featVals[pos:pos+n]...)
			ll.coeffs = append([]float64(nil), coeffVals[pos:pos+n]...)
		}
		leaves[i] = ll
		pos += n
	}
	return leaves, nil
}

func lgTreeFromReader(reader *bufio.Reader) (lgTree, error) {
	t := lgTree{}
	params, err := util.ReadParamsUntilBlank(reader)
	if err != nil {
		return t, err
	}
	numCategorical, err := params.ToInt("num_cat")
	if err != nil {
		return t, err
	}
	t.nCategorical = uint32(numCategorical)

	numLeaves, err := params.ToInt("num_leaves")
	if err != nil {
		return t, err
	}
	if numLeaves < 1 {
		return t, fmt.Errorf("num_leaves < 1")
	}
	numNodes := numLeaves - 1

	leafValues, err := params.ToFloat64Slice("leaf_value")
	if err != nil {
		return t, err
	}
	t.leafValues = leafValues

	if params.Contains("is_linear") {
		v, err := params.ToInt("is_linear")
		if err != nil {
			return t, err
		}
		t.isLinear = v != 0
	}
	if t.isLinear {
		leaves, err := parseLGLinearLeaves(params, numLeaves)
		if err != nil {
			return t, err
		}
		t.linearLeaves = leaves
	}

	if numLeaves == 1 {
		// special case - constant value tree (or a 1-leaf linear tree)
		return t, nil
	}

	leftChilds, err := params.ToInt32Slice("left_child")
	if err != nil {
		return t, err
	}
	rightChilds, err := params.ToInt32Slice("right_child")
	if err != nil {
		return t, err
	}
	decisionTypes, err := params.ToUint32Slice("decision_type")
	if err != nil {
		return t, err
	}
	splitFeatures, err := params.ToUint32Slice("split_feature")
	if err != nil {
		return t, err
	}
	thresholds, err := params.ToFloat64Slice("threshold")
	if err != nil {
		return t, err
	}

	catThresholds := make([]uint32, 0)
	catBoundaries := make([]uint32, 0)
	if numCategorical > 0 {
		// first element set to zero for consistency
		t.catBoundaries = make([]uint32, 1)
		catThresholds, err = params.ToUint32Slice("cat_threshold")
		if err != nil {
			return t, err
		}
		catBoundaries, err = params.ToUint32Slice("cat_boundaries")
		if err != nil {
			return t, err
		}
	}

	createNumericalNode := func(idx int32) (lgNode, error) {
		node := lgNode{}
		missingType, err := convertMissingType(decisionTypes[idx])
		if err != nil {
			return node, err
		}
		defaultType := uint8(0)
		if decisionTypes[idx]&(1<<1) > 0 {
			defaultType = defaultLeft
		}
		node = numericalNode(splitFeatures[idx], missingType, thresholds[idx], defaultType)
		if leftChilds[idx] < 0 {
			node.Flags |= leftLeaf
			node.Left = uint32(^leftChilds[idx])
		}
		if rightChilds[idx] < 0 {
			node.Flags |= rightLeaf
			node.Right = uint32(^rightChilds[idx])
		}
		return node, nil
	}

	createCategoricalNode := func(idx int32) (lgNode, error) {
		node := lgNode{}
		missingType, err := convertMissingType(decisionTypes[idx])
		if err != nil {
			return node, err
		}

		catIdx := uint32(thresholds[idx])
		catType := uint8(0)
		bitsetSize := catBoundaries[catIdx+1] - catBoundaries[catIdx]
		thresholdSlice := catThresholds[catBoundaries[catIdx]:catBoundaries[catIdx+1]]
		nBits := util.NumberOfSetBits(thresholdSlice)
		if nBits == 0 {
			return node, fmt.Errorf("no bits set")
		} else if nBits == 1 {
			i, err := util.FirstNonZeroBit(thresholdSlice)
			if err != nil {
				return node, fmt.Errorf("not reached error")
			}
			catIdx = i
			catType = catOneHot
		} else if bitsetSize == 1 {
			catIdx = catThresholds[catBoundaries[catIdx]]
			catType = catSmall
		} else {
			// regular case with large bitset
			catIdx = uint32(len(t.catBoundaries) - 1)
			t.catThresholds = append(t.catThresholds, thresholdSlice...)
			t.catBoundaries = append(t.catBoundaries, uint32(len(t.catThresholds)))
		}

		node = categoricalNode(splitFeatures[idx], missingType, catIdx, catType)
		if leftChilds[idx] < 0 {
			node.Flags |= leftLeaf
			node.Left = uint32(^leftChilds[idx])
		}
		if rightChilds[idx] < 0 {
			node.Flags |= rightLeaf
			node.Right = uint32(^rightChilds[idx])
		}
		return node, nil
	}
	createNode := func(idx int32) (lgNode, error) {
		if decisionTypes[idx]&1 > 0 {
			return createCategoricalNode(idx)
		}
		return createNumericalNode(idx)
	}
	origNodeIdxStack := make([]uint32, 0, numNodes)
	convNodeIdxStack := make([]uint32, 0, numNodes)
	visited := make([]bool, numNodes)
	t.nodes = make([]lgNode, 0, numNodes)
	node, err := createNode(0)
	if err != nil {
		return t, err
	}
	t.nodes = append(t.nodes, node)
	origNodeIdxStack = append(origNodeIdxStack, 0)
	convNodeIdxStack = append(convNodeIdxStack, 0)
	for len(origNodeIdxStack) > 0 {
		convIdx := convNodeIdxStack[len(convNodeIdxStack)-1]
		if t.nodes[convIdx].Flags&rightLeaf == 0 {
			origIdx := rightChilds[origNodeIdxStack[len(origNodeIdxStack)-1]]
			if !visited[origIdx] {
				node, err := createNode(origIdx)
				if err != nil {
					return t, err
				}
				t.nodes = append(t.nodes, node)
				convNewIdx := len(t.nodes) - 1
				convNodeIdxStack = append(convNodeIdxStack, uint32(convNewIdx))
				origNodeIdxStack = append(origNodeIdxStack, uint32(origIdx))
				visited[origIdx] = true
				t.nodes[convIdx].Right = uint32(convNewIdx)
				continue
			}
		}
		if t.nodes[convIdx].Flags&leftLeaf == 0 {
			origIdx := leftChilds[origNodeIdxStack[len(origNodeIdxStack)-1]]
			if !visited[origIdx] {
				node, err := createNode(origIdx)
				if err != nil {
					return t, err
				}
				t.nodes = append(t.nodes, node)
				convNewIdx := len(t.nodes) - 1
				convNodeIdxStack = append(convNodeIdxStack, uint32(convNewIdx))
				origNodeIdxStack = append(origNodeIdxStack, uint32(origIdx))
				visited[origIdx] = true
				t.nodes[convIdx].Left = uint32(convNewIdx)
				continue
			}
		}
		origNodeIdxStack = origNodeIdxStack[:len(origNodeIdxStack)-1]
		convNodeIdxStack = convNodeIdxStack[:len(convNodeIdxStack)-1]
	}
	return t, nil
}

// LGEnsembleFromReader reads LightGBM model from `reader`
func LGEnsembleFromReader(reader *bufio.Reader, loadTransformation bool) (*Ensemble, error) {
	e := &lgEnsemble{name: "lightgbm.gbdt"}

	params, err := util.ReadParamsUntilBlank(reader)
	if err != nil {
		return nil, err
	}

	versionStr, err := params.ToString("version")
	if err != nil {
		return nil, err
	}
	if !isSupportedLGVersion(versionStr) {
		return nil, fmt.Errorf("unsupported lightgbm model version %q (supported: v2, v3, v4)", versionStr)
	}
	nClasses, err := params.ToInt("num_class")
	if err != nil {
		return nil, err
	}
	nTreePerIteration, err := params.ToInt("num_tree_per_iteration")
	if err != nil {
		return nil, err
	}
	if nClasses != nTreePerIteration {
		return nil, fmt.Errorf("meet case when num_class (%d) != num_tree_per_iteration (%d)", nClasses, nTreePerIteration)
	} else if nClasses < 1 {
		return nil, fmt.Errorf("num_class (%d) should be > 0", nClasses)
	} else if nTreePerIteration < 1 {
		return nil, fmt.Errorf("num_tree_per_iteration (%d) should be > 0", nTreePerIteration)
	}
	e.nRawOutputGroups = nClasses

	maxFeatureIdx, err := params.ToInt("max_feature_idx")
	if err != nil {
		return nil, err
	}
	e.MaxFeatureIdx = maxFeatureIdx
	e.nFeatures = maxFeatureIdx + 1

	if params.Contains("average_output") {
		e.name = "lightgbm.rf"
		e.averageOutput = true
	}

	treeSizesStr, isFound := params["tree_sizes"]
	if !isFound {
		return nil, fmt.Errorf("no tree_sizes field")
	}
	treeSizes := strings.Split(treeSizesStr, " ")

	// NOTE: we rely on the fact that size of tree_sizes data is equal to number of trees
	nTrees := len(treeSizes)
	if nTrees == 0 {
		return nil, fmt.Errorf("no trees in file (based on tree_sizes value)")
	} else if nTrees%e.nRawOutputGroups != 0 {
		return nil, fmt.Errorf("wrong number of trees (%d) for number of class (%d)", nTrees, e.nRawOutputGroups)
	}

	objectiveStr := resolveLGObjectiveString(params["objective"], parseBoolParam(params["reg_sqrt"]))
	transform, err := buildLGTransform(objectiveStr, e.nRawOutputGroups, e.averageOutput, loadTransformation)
	if err != nil {
		return nil, err
	}

	e.Trees = make([]lgTree, 0, nTrees)
	for i := 0; i < nTrees; i++ {
		tree, err := lgTreeFromReader(reader)
		if err != nil {
			return nil, fmt.Errorf("error while reading %d tree: %s", i, err.Error())
		}
		e.Trees = append(e.Trees, tree)
	}
	return &Ensemble{e, transform}, nil
}

// LGEnsembleFromFile reads LightGBM model from binary file
func LGEnsembleFromFile(filename string, loadTransformation bool) (*Ensemble, error) {
	reader, err := os.Open(filename)
	if err != nil {
		return nil, err
	}
	defer reader.Close()
	bufReader := bufio.NewReader(reader)
	return LGEnsembleFromReader(bufReader, loadTransformation)
}

// unmarshalNode recuirsively unmarshal nodes data in the tree from JSON raw data. Tree's node can be:
// 1. leaf node (contains field 'field_value')
// 2. node with decision rule (contains field from `lgNodeJSON` structure)
func unmarshalNode(raw []byte) (interface{}, error) {
	node := &lgNodeJSON{}
	if err := json.Unmarshal(raw, node); err != nil {
		return nil, err
	}
	if node.LeafValue != nil {
		return &lgLeafJSON{
			LeafValue:    *node.LeafValue,
			LeafConst:    node.LeafConst,
			LeafFeatures: node.LeafFeatures,
			LeafCoeff:    node.LeafCoeff,
		}, nil
	}
	if node.MissingType == "" {
		node.MissingType = "None"
	}
	var err error
	node.LeftChild, err = unmarshalNode(node.LeftChildRaw)
	if err != nil {
		return nil, err
	}
	node.RightChild, err = unmarshalNode(node.RightChildRaw)
	if err != nil {
		return nil, err
	}
	return node, nil
}

// appendJSONLeaf adds a leaf to t in traversal order, keeping linear-tree
// fields aligned with the leaf index used by node references.
func appendJSONLeaf(t *lgTree, leaf *lgLeafJSON) (uint32, error) {
	if len(leaf.LeafFeatures) != len(leaf.LeafCoeff) {
		return 0, fmt.Errorf("leaf_features length %d != leaf_coeff length %d", len(leaf.LeafFeatures), len(leaf.LeafCoeff))
	}
	idx := uint32(len(t.leafValues))
	t.leafValues = append(t.leafValues, leaf.LeafValue)
	hasLinear := leaf.LeafConst != nil || len(leaf.LeafFeatures) > 0 || len(leaf.LeafCoeff) > 0
	if hasLinear && !t.isLinear {
		t.isLinear = true
		t.linearLeaves = make([]lgLinearLeaf, idx)
		for i := uint32(0); i < idx; i++ {
			t.linearLeaves[i] = lgLinearLeaf{constValue: t.leafValues[i]}
		}
	}
	if t.isLinear {
		ll := lgLinearLeaf{
			constValue: leaf.LeafValue,
			features:   leaf.LeafFeatures,
			coeffs:     leaf.LeafCoeff,
		}
		if leaf.LeafConst != nil {
			ll.constValue = *leaf.LeafConst
		}
		t.linearLeaves = append(t.linearLeaves, ll)
	}
	return idx, nil
}

// unmarshalTree unmarshal tree data from JSON raw data and convert it to `lgTree` structure
func unmarshalTree(raw []byte) (lgTree, error) {
	t := lgTree{}

	treeJSON := &lgTreeJSON{}
	err := json.Unmarshal(raw, treeJSON)
	if err != nil {
		return t, err
	}

	t.nCategorical = treeJSON.NumCat
	if t.nCategorical > 0 {
		// first element set to zero for consistency
		t.catBoundaries = make([]uint32, 1)
	}

	if treeJSON.NumLeaves < 1 {
		return t, fmt.Errorf("num_leaves < 1")
	}
	numNodes := treeJSON.NumLeaves - 1

	treeJSON.Root, err = unmarshalNode(treeJSON.RootRaw)
	if err != nil {
		return t, err
	}

	if leaf, ok := treeJSON.Root.(*lgLeafJSON); ok {
		// special case - constant value tree (or 1-leaf linear tree)
		if _, err := appendJSONLeaf(&t, leaf); err != nil {
			return t, err
		}
		return t, nil
	}

	createNumericalNode := func(nodeJSON *lgNodeJSON) (lgNode, error) {
		node := lgNode{}
		missingType, isFound := stringToMissingType[nodeJSON.MissingType]
		if !isFound {
			return node, fmt.Errorf("unknown missing_type '%s'", nodeJSON.MissingType)
		}
		defaultType := uint8(0)
		if nodeJSON.DefaultLeft {
			defaultType = defaultLeft
		}
		threshold, ok := nodeJSON.Threshold.(float64)
		if !ok {
			return node, fmt.Errorf("unexpected Threshold type %T", nodeJSON.Threshold)
		}
		node = numericalNode(nodeJSON.SplitFeature, missingType, threshold, defaultType)
		if leaf, ok := nodeJSON.LeftChild.(*lgLeafJSON); ok {
			idx, err := appendJSONLeaf(&t, leaf)
			if err != nil {
				return node, err
			}
			node.Flags |= leftLeaf
			node.Left = idx
		}
		if leaf, ok := nodeJSON.RightChild.(*lgLeafJSON); ok {
			idx, err := appendJSONLeaf(&t, leaf)
			if err != nil {
				return node, err
			}
			node.Flags |= rightLeaf
			node.Right = idx
		}
		return node, nil
	}

	createCategoricalNode := func(nodeJSON *lgNodeJSON) (lgNode, error) {
		node := lgNode{}
		missingType, isFound := stringToMissingType[nodeJSON.MissingType]
		if !isFound {
			return node, fmt.Errorf("unknown missing_type '%s'", nodeJSON.MissingType)
		}

		thresholdString, ok := nodeJSON.Threshold.(string)
		if !ok {
			return node, fmt.Errorf("unexpected Threshold type %T", nodeJSON.Threshold)
		}
		tokens := strings.Split(thresholdString, "||")

		nBits := len(tokens)
		catIdx := uint32(0)
		catType := uint8(0)
		if nBits == 0 {
			return node, fmt.Errorf("no bits set")
		} else if nBits == 1 {
			value, err := strconv.Atoi(tokens[0])
			if err != nil {
				return node, fmt.Errorf("can't convert %s: %s", tokens[0], err.Error())
			}
			catIdx = uint32(value)
			catType = catOneHot
		} else {
			thresholdValues := make([]int, len(tokens))
			for i, valueStr := range tokens {
				value, err := strconv.Atoi(valueStr)
				if err != nil {
					return node, fmt.Errorf("can't convert %s: %s", valueStr, err.Error())
				}
				thresholdValues[i] = value
			}

			bitset := util.ConstructBitset(thresholdValues)
			if len(bitset) == 1 {
				catIdx = bitset[0]
				catType = catSmall
			} else {
				// regular case with large bitset
				catIdx = uint32(len(t.catBoundaries) - 1)
				t.catThresholds = append(t.catThresholds, bitset...)
				t.catBoundaries = append(t.catBoundaries, uint32(len(t.catThresholds)))
			}
		}

		node = categoricalNode(nodeJSON.SplitFeature, missingType, catIdx, catType)
		if leaf, ok := nodeJSON.LeftChild.(*lgLeafJSON); ok {
			idx, err := appendJSONLeaf(&t, leaf)
			if err != nil {
				return node, err
			}
			node.Flags |= leftLeaf
			node.Left = idx
		}
		if leaf, ok := nodeJSON.RightChild.(*lgLeafJSON); ok {
			idx, err := appendJSONLeaf(&t, leaf)
			if err != nil {
				return node, err
			}
			node.Flags |= rightLeaf
			node.Right = idx
		}
		return node, nil
	}
	createNode := func(nodeJSON *lgNodeJSON) (lgNode, error) {
		if nodeJSON.DecisionType == "==" {
			return createCategoricalNode(nodeJSON)
		} else if nodeJSON.DecisionType == "<=" {
			return createNumericalNode(nodeJSON)
		} else {
			return lgNode{}, fmt.Errorf("unknown decision type '%s'", nodeJSON.DecisionType)
		}
	}

	type StackData struct {
		// pointer to parent's Left/RightChild field
		parentPtr *uint32
		nodeJSON  *lgNodeJSON
	}
	stack := make([]StackData, 0, numNodes)
	if root, ok := treeJSON.Root.(*lgNodeJSON); ok {
		stack = append(stack, StackData{nil, root})
	} else {
		return t, fmt.Errorf("unexpected type of Root: %T", treeJSON.Root)
	}
	// NOTE: we rely on fact that t.nodes won't be reallocated (`parentPtr` points to its data)
	t.nodes = make([]lgNode, 0, numNodes)

	for len(stack) > 0 {
		stackData := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		node, err := createNode(stackData.nodeJSON)
		if err != nil {
			return t, err
		}
		if stackData.parentPtr != nil {
			*stackData.parentPtr = uint32(len(t.nodes))
		}
		t.nodes = append(t.nodes, node)
		if node.Flags&leftLeaf == 0 {
			if left, ok := stackData.nodeJSON.LeftChild.(*lgNodeJSON); ok {
				stack = append(stack, StackData{&t.nodes[len(t.nodes)-1].Left, left})
			} else if _, ok := stackData.nodeJSON.LeftChild.(*lgLeafJSON); ok {
			} else {
				return t, fmt.Errorf("unexpected left child type %T", stackData.nodeJSON.LeftChild)
			}
		}
		if node.Flags&rightLeaf == 0 {
			if right, ok := stackData.nodeJSON.RightChild.(*lgNodeJSON); ok {
				stack = append(stack, StackData{&t.nodes[len(t.nodes)-1].Right, right})
			} else if _, ok := stackData.nodeJSON.RightChild.(*lgLeafJSON); ok {
			} else {
				return t, fmt.Errorf("unexpected right child type %T", stackData.nodeJSON.RightChild)
			}
		}
	}
	return t, nil
}

// LGEnsembleFromJSON reads LightGBM model from stream with JSON data
func LGEnsembleFromJSON(reader io.Reader, loadTransformation bool) (*Ensemble, error) {
	data := &lgEnsembleJSON{}

	dec := json.NewDecoder(reader)

	err := dec.Decode(data)
	if err != nil {
		return nil, err
	}

	e := &lgEnsemble{name: "lightgbm.gbdt"}

	if data.Name != "tree" {
		return nil, fmt.Errorf("expected 'name' field = 'tree' (got: '%s')", data.Name)
	}

	if !isSupportedLGVersion(data.Version) {
		return nil, fmt.Errorf("unsupported lightgbm model version '%s' (supported: v2, v3, v4)", data.Version)
	}

	if data.NumClasses != data.NumTreesPerIteration {
		return nil, fmt.Errorf(
			"meet case when num_class (%d) != num_tree_per_iteration (%d)",
			data.NumClasses,
			data.NumTreesPerIteration,
		)
	} else if data.NumClasses < 1 {
		return nil, fmt.Errorf("num_class (%d) should be > 0", data.NumClasses)
	} else if data.NumTreesPerIteration < 1 {
		return nil, fmt.Errorf("num_tree_per_iteration (%d) should be > 0", data.NumTreesPerIteration)
	}
	e.nRawOutputGroups = data.NumClasses
	e.MaxFeatureIdx = data.MaxFeatureIdx
	e.nFeatures = data.MaxFeatureIdx + 1
	if data.AverageOutput {
		e.name = "lightgbm.rf"
		e.averageOutput = true
	}
	objectiveStr := resolveLGObjectiveString(data.Objective, data.RegSqrt)
	transform, err := buildLGTransform(objectiveStr, e.nRawOutputGroups, e.averageOutput, loadTransformation)
	if err != nil {
		return nil, err
	}

	nTrees := len(data.Trees)
	if nTrees == 0 {
		return nil, fmt.Errorf("no trees in file (based on tree_sizes value)")
	} else if nTrees%e.nRawOutputGroups != 0 {
		return nil, fmt.Errorf("wrong number of trees (%d) for number of class (%d)", nTrees, e.nRawOutputGroups)
	}

	e.Trees = make([]lgTree, 0, nTrees)
	for i := 0; i < nTrees; i++ {
		tree, err := unmarshalTree(data.Trees[i])
		if err != nil {
			return nil, fmt.Errorf("error while reading %d tree: %s", i, err.Error())
		}
		e.Trees = append(e.Trees, tree)
	}
	return &Ensemble{e, transform}, nil
}

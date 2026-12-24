package xgb

import (
	"encoding/binary"
	"fmt"
	"math"
)

// ExportONNX exports the model as an ai.onnx.ml TreeEnsembleRegressor or
// TreeEnsembleClassifier ModelProto. Numeric scalar trees are supported;
// gblinear models, vector-leaf trees, categorical/membership splits and
// nonlinear objective transforms other than logistic/softmax are rejected.
func (m *Model) ExportONNX() ([]byte, error) {
	if m == nil {
		return nil, fmt.Errorf("onnx export: nil model")
	}
	if m.BoosterName == "gblinear" {
		return nil, fmt.Errorf("onnx export: gblinear models are not supported")
	}
	if len(m.Trees) == 0 {
		return nil, fmt.Errorf("onnx export: model has no trees")
	}

	var (
		classifier bool
		post       string
		regPost    string
		nTargets   int
		nOut       int
		classMode  bool
	)
	switch m.Objective.kind {
	case objectiveLogistic:
		if m.Objective.Name == "binary:logistic" && m.OutputGroups() == 1 {
			classifier = true
			classMode = true
			post = "LOGISTIC"
			nOut = 2
		} else {
			regPost = "LOGISTIC"
			nTargets = m.OutputGroups()
			nOut = nTargets
		}
	case objectiveSoftmax, objectiveSoftmaxClass:
		classifier = true
		classMode = true
		post = "SOFTMAX"
		nTargets = 1
		nOut = m.OutputGroups()
		if nOut < 2 {
			return nil, fmt.Errorf("onnx export: softmax requires at least 2 classes, got %d", nOut)
		}
	case objectiveIdentity, objectiveLogitRaw:
		regPost = "NONE"
		nTargets = m.OutputGroups()
		nOut = nTargets
	default:
		return nil, fmt.Errorf("onnx export: objective %q transform is not representable in ONNX TreeEnsemble", m.Objective.Name)
	}
	groups := m.OutputGroups()
	if groups < 1 {
		groups = 1
	}
	if !classifier && nTargets != groups {
		nTargets = groups
	}

	b := &onnxTreeBuilder{}
	hasWeightDrop := len(m.WeightDrop) > 0

	// Base values.
	var baseValues []float64
	switch {
	case classifier && classMode && m.Objective.kind == objectiveLogistic:
		// ONNX Runtime's binary LOGISTIC classifier treats the single
		// base value plus class-0 weights as the positive-class logit and
		// emits [1-p, p].
		base := float64(0)
		if len(m.BaseScore) > 0 {
			base = float64(m.BaseScore[0])
		}
		baseValues = []float64{base}
	case classifier && classMode:
		baseValues = make([]float64, nOut)
		if len(m.BaseScore) == nOut {
			for i := range baseValues {
				baseValues[i] = float64(m.BaseScore[i])
			}
		} else if len(m.BaseScore) == 1 {
			for i := range baseValues {
				baseValues[i] = float64(m.BaseScore[0])
			}
		} else if len(m.BaseScore) > 0 {
			return nil, fmt.Errorf("onnx export: base_score length %d does not match %d classes", len(m.BaseScore), nOut)
		}
	default:
		baseValues = make([]float64, nTargets)
		if len(m.BaseScore) == nTargets {
			for i := range baseValues {
				baseValues[i] = float64(m.BaseScore[i])
			}
		} else if len(m.BaseScore) == 1 {
			for i := range baseValues {
				baseValues[i] = float64(m.BaseScore[0])
			}
		} else if len(m.BaseScore) > 0 {
			return nil, fmt.Errorf("onnx export: base_score length %d does not match %d targets", len(m.BaseScore), nTargets)
		}
	}

	if classifier && m.Objective.kind == objectiveSoftmax || classifier && m.Objective.kind == objectiveSoftmaxClass {
		if len(m.Trees)%nOut != 0 {
			return nil, fmt.Errorf("onnx export: %d trees not divisible by %d classes", len(m.Trees), nOut)
		}
	}

	for ti, t := range m.Trees {
		if t == nil {
			return nil, fmt.Errorf("onnx export: tree %d is nil", ti)
		}
		if t.isVectorLeaf() {
			return nil, fmt.Errorf("onnx export: tree %d uses vector leaves, not supported in ONNX export", ti)
		}
		group := 0
		if classifier && classMode && m.Objective.kind == objectiveLogistic {
			group = 0 // binary LOGISTIC layout: all weights in class 0, p1 = sigmoid(raw)
		} else if classifier && classMode {
			if ti < len(m.TreeInfo) {
				group = int(m.TreeInfo[ti])
			} else {
				group = ti % nOut
			}
			if group < 0 || group >= nOut {
				return nil, fmt.Errorf("onnx export: tree %d class id %d out of range [0,%d)", ti, group, nOut)
			}
		} else if groups > 1 {
			if ti < len(m.TreeInfo) {
				group = int(m.TreeInfo[ti])
			} else {
				group = ti % groups
			}
			if group < 0 || group >= nTargets {
				return nil, fmt.Errorf("onnx export: tree %d target id %d out of range [0,%d)", ti, group, nTargets)
			}
		}
		scale := m.treeWeight(ti, hasWeightDrop)
		if err := b.addTree(ti, t, group, scale, m.NumFeatures(), classifier, classMode); err != nil {
			return nil, fmt.Errorf("onnx export tree %d: %w", ti, err)
		}
	}

	var nodeBody []byte
	nodeBody = append(nodeBody, onnxWAttrInts("nodes_treeids", b.nodesTreeids)...)
	nodeBody = append(nodeBody, onnxWAttrInts("nodes_nodeids", b.nodesNodeids)...)
	nodeBody = append(nodeBody, onnxWAttrInts("nodes_featureids", b.nodesFeatureids)...)
	nodeBody = append(nodeBody, onnxWAttrFloats("nodes_values", b.nodesValues)...)
	nodeBody = append(nodeBody, onnxWAttrStrings("nodes_modes", b.nodesModes)...)
	nodeBody = append(nodeBody, onnxWAttrInts("nodes_truenodeids", b.nodesTruenodeids)...)
	nodeBody = append(nodeBody, onnxWAttrInts("nodes_falsenodeids", b.nodesFalsenodeids)...)
	nodeBody = append(nodeBody, onnxWAttrInts("nodes_missing_value_tracks_true", b.nodesMissing)...)

	opType := "TreeEnsembleRegressor"
	if classifier {
		opType = "TreeEnsembleClassifier"
		nodeBody = append(nodeBody, onnxWAttrInts("class_treeids", b.leafTreeids)...)
		nodeBody = append(nodeBody, onnxWAttrInts("class_nodeids", b.leafNodeids)...)
		nodeBody = append(nodeBody, onnxWAttrInts("class_ids", b.leafTargetIds)...)
		nodeBody = append(nodeBody, onnxWAttrFloats("class_weights", b.leafWeights)...)
		labels := make([]int64, nOut)
		for i := range labels {
			labels[i] = int64(i)
		}
		nodeBody = append(nodeBody, onnxWAttrInts("classlabels_int64s", labels)...)
		if len(baseValues) > 0 {
			nodeBody = append(nodeBody, onnxWAttrFloats("base_values", baseValues)...)
		}
		if post != "" {
			nodeBody = append(nodeBody, onnxWAttrString("post_transform", post)...)
		}
	} else {
		nodeBody = append(nodeBody, onnxWAttrInts("target_treeids", b.leafTreeids)...)
		nodeBody = append(nodeBody, onnxWAttrInts("target_nodeids", b.leafNodeids)...)
		nodeBody = append(nodeBody, onnxWAttrInts("target_ids", b.leafTargetIds)...)
		nodeBody = append(nodeBody, onnxWAttrFloats("target_weights", b.leafWeights)...)
		nodeBody = append(nodeBody, onnxWAttrInt("n_targets", int64(nTargets))...)
		if len(baseValues) > 0 {
			nodeBody = append(nodeBody, onnxWAttrFloats("base_values", baseValues)...)
		}
		agg := "SUM"
		pt := regPost
		if pt == "" {
			pt = "NONE"
		}
		nodeBody = append(nodeBody, onnxWAttrString("aggregate_function", agg)...)
		nodeBody = append(nodeBody, onnxWAttrString("post_transform", pt)...)
	}

	nodeBody = onnxAppendString(nodeBody, 1, "X")
	nodeBody = onnxAppendString(nodeBody, 2, "Y")
	if classifier {
		nodeBody = onnxAppendString(nodeBody, 2, "Z")
	}
	nodeBody = onnxAppendString(nodeBody, 4, opType)
	nodeBody = onnxAppendString(nodeBody, 7, "ai.onnx.ml")

	if classifier {
		// TreeEnsembleClassifier has two outputs: Y (predicted labels) and Z
		// (scores/probabilities).
		return wrapONNXModelWithOutputs(nodeBody, "boostree_tree_ensemble_classifier", m.NumFeatures(), []onnxGraphOutput{
			{name: "Y", elemType: 7, dims: []int64{-1}},              // int64 labels
			{name: "Z", elemType: 1, dims: []int64{-1, int64(nOut)}}, // float32 probs
		}), nil
	}
	return wrapONNXModel(nodeBody, "boostree_tree_ensemble_regressor", m.NumFeatures(), nOut), nil
}

// ExportONNXFile atomically writes the ONNX export to path.
func (m *Model) ExportONNXFile(path string) error {
	data, err := m.ExportONNX()
	if err != nil {
		return err
	}
	return writeFileAtomic(path, data, 0o644)
}

type onnxTreeBuilder struct {
	nodesTreeids      []int64
	nodesNodeids      []int64
	nodesFeatureids   []int64
	nodesValues       []float64
	nodesModes        []string
	nodesTruenodeids  []int64
	nodesFalsenodeids []int64
	nodesMissing      []int64

	leafTreeids   []int64
	leafNodeids   []int64
	leafTargetIds []int64
	leafWeights   []float64
}

func onnxModeForOp(op uint8) (string, error) {
	switch op {
	case splitOpLT:
		return "BRANCH_LT", nil
	case splitOpLE:
		return "BRANCH_LEQ", nil
	case splitOpGT:
		return "BRANCH_GT", nil
	case splitOpGE:
		return "BRANCH_GTE", nil
	case splitOpEQ:
		return "BRANCH_EQ", nil
	case splitOpNE:
		return "BRANCH_NEQ", nil
	default:
		return "", fmt.Errorf("unsupported split operator %d", op)
	}
}

func (b *onnxTreeBuilder) addTree(ti int, t *Tree, group int, scale float32, numFeature int, classifier, classMode bool) error {
	n := len(t.Left)
	if n == 0 {
		return fmt.Errorf("tree has no nodes")
	}
	visited := make([]bool, n)
	type nodeOut struct {
		nodeID  int64
		feature int64
		value   float64
		mode    string
		trueID  int64
		falseID int64
		missing int64
		isLeaf  bool
		leafVal float64
	}
	out := make([]nodeOut, 0, n)
	var build func(node int) (int64, error)
	build = func(node int) (int64, error) {
		if node < 0 || node >= n {
			return 0, fmt.Errorf("node %d out of range", node)
		}
		if t.isDeleted(node) {
			return 0, fmt.Errorf("reachable deleted node %d", node)
		}
		if visited[node] {
			return 0, fmt.Errorf("cycle detected at node %d", node)
		}
		visited[node] = true
		id := int64(len(out))
		rec := nodeOut{nodeID: id}
		out = append(out, rec)
		left := t.Left[node]
		if left == -1 {
			val := float64(t.Value[node])
			out[id].isLeaf = true
			out[id].mode = "LEAF"
			out[id].leafVal = val
			return id, nil
		}
		if len(t.SplitType) > 0 && t.SplitType[node] != 0 {
			return 0, fmt.Errorf("node %d uses split_type=%d; categorical/membership splits are not supported in ONNX export", node, t.SplitType[node])
		}
		feat := t.SplitIndex[node]
		if int(feat) >= numFeature {
			return 0, fmt.Errorf("node %d split feature %d >= num_feature %d", node, feat, numFeature)
		}
		if len(t.SplitOp) > 0 && t.SplitOp[node] != splitOpLT {
			mode, err := onnxModeForOp(t.SplitOp[node])
			if err != nil {
				return 0, fmt.Errorf("node %d: %w", node, err)
			}
			out[id].mode = mode
		} else {
			out[id].mode = "BRANCH_LT"
		}
		out[id].feature = int64(feat)
		out[id].value = float64(t.Value[node])
		if node < len(t.DefaultLeft) && t.DefaultLeft[node] {
			out[id].missing = 1
		}
		right := t.Right[node]
		if right == -1 {
			return 0, fmt.Errorf("node %d has left child but no right child", node)
		}
		lc, err := build(int(left))
		if err != nil {
			return 0, err
		}
		rc, err := build(int(right))
		if err != nil {
			return 0, err
		}
		out[id].trueID = lc
		out[id].falseID = rc
		return id, nil
	}
	if _, err := build(0); err != nil {
		return err
	}
	for i := range out {
		rec := &out[i]
		b.nodesTreeids = append(b.nodesTreeids, int64(ti))
		b.nodesNodeids = append(b.nodesNodeids, rec.nodeID)
		b.nodesModes = append(b.nodesModes, rec.mode)
		if rec.isLeaf {
			b.nodesFeatureids = append(b.nodesFeatureids, 0)
			b.nodesValues = append(b.nodesValues, 0)
			b.nodesTruenodeids = append(b.nodesTruenodeids, 0)
			b.nodesFalsenodeids = append(b.nodesFalsenodeids, 0)
			b.nodesMissing = append(b.nodesMissing, 0)
			weight := rec.leafVal * float64(scale)
			if math.IsNaN(weight) || math.IsInf(weight, 0) {
				return fmt.Errorf("tree %d leaf has non-finite weight %v", ti, weight)
			}
			b.leafTreeids = append(b.leafTreeids, int64(ti))
			b.leafNodeids = append(b.leafNodeids, rec.nodeID)
			b.leafTargetIds = append(b.leafTargetIds, int64(group))
			b.leafWeights = append(b.leafWeights, weight)
			continue
		}
		b.nodesFeatureids = append(b.nodesFeatureids, rec.feature)
		b.nodesValues = append(b.nodesValues, rec.value)
		b.nodesTruenodeids = append(b.nodesTruenodeids, rec.trueID)
		b.nodesFalsenodeids = append(b.nodesFalsenodeids, rec.falseID)
		b.nodesMissing = append(b.nodesMissing, rec.missing)
	}
	return nil
}

// ---- minimal protobuf writer for ONNX ModelProto ----

func onnxAppendVarint(b []byte, x uint64) []byte {
	for x >= 0x80 {
		b = append(b, byte(x)|0x80)
		x >>= 7
	}
	return append(b, byte(x))
}

func onnxAppendTag(b []byte, field, wire int) []byte {
	return onnxAppendVarint(b, uint64(field<<3|wire))
}

func onnxAppendBytes(b []byte, field int, data []byte) []byte {
	b = onnxAppendTag(b, field, 2)
	b = onnxAppendVarint(b, uint64(len(data)))
	return append(b, data...)
}

func onnxAppendString(b []byte, field int, s string) []byte {
	return onnxAppendBytes(b, field, []byte(s))
}

func onnxAppendInt64(b []byte, field int, v int64) []byte {
	b = onnxAppendTag(b, field, 0)
	return onnxAppendVarint(b, uint64(v))
}

func onnxAppendFloat32(b []byte, field int, v float32) []byte {
	b = onnxAppendTag(b, field, 5)
	var buf [4]byte
	binary.LittleEndian.PutUint32(buf[:], math.Float32bits(v))
	return append(b, buf[:]...)
}

func onnxWAttrFloats(name string, fs []float64) []byte {
	var ab []byte
	ab = onnxAppendString(ab, 1, name)
	ab = onnxAppendInt64(ab, 20, 6) // FLOATS
	for _, f := range fs {
		ab = onnxAppendFloat32(ab, 7, float32(f))
	}
	return onnxAppendBytes(nil, 5, ab)
}

func onnxWAttrInts(name string, xs []int64) []byte {
	var ab []byte
	ab = onnxAppendString(ab, 1, name)
	ab = onnxAppendInt64(ab, 20, 7) // INTS
	for _, x := range xs {
		ab = onnxAppendInt64(ab, 8, x)
	}
	return onnxAppendBytes(nil, 5, ab)
}

func onnxWAttrStrings(name string, ss []string) []byte {
	var ab []byte
	ab = onnxAppendString(ab, 1, name)
	ab = onnxAppendInt64(ab, 20, 8) // STRINGS
	for _, s := range ss {
		ab = onnxAppendString(ab, 9, s)
	}
	return onnxAppendBytes(nil, 5, ab)
}

func onnxWAttrString(name string, s string) []byte {
	var ab []byte
	ab = onnxAppendString(ab, 1, name)
	ab = onnxAppendInt64(ab, 20, 3) // STRING
	ab = onnxAppendString(ab, 4, s)
	return onnxAppendBytes(nil, 5, ab)
}

func onnxWAttrInt(name string, v int64) []byte {
	var ab []byte
	ab = onnxAppendString(ab, 1, name)
	ab = onnxAppendInt64(ab, 20, 2) // INT
	ab = onnxAppendInt64(ab, 3, v)
	return onnxAppendBytes(nil, 5, ab)
}

func onnxWValueInfo(name string, elemType int64, dims []int64) []byte {
	var shape []byte
	for _, d := range dims {
		var dim []byte
		if d < 0 {
			dim = onnxAppendString(dim, 2, "N") // dim_param
		} else {
			dim = onnxAppendInt64(dim, 1, d) // dim_value
		}
		shape = onnxAppendBytes(shape, 1, dim)
	}
	var tensor []byte
	tensor = onnxAppendInt64(tensor, 1, elemType)
	tensor = onnxAppendBytes(tensor, 2, shape)
	var typeProto []byte
	typeProto = onnxAppendBytes(typeProto, 1, tensor)
	var vi []byte
	vi = onnxAppendString(vi, 1, name)
	vi = onnxAppendBytes(vi, 2, typeProto)
	return vi
}

func onnxOpset(domain string, version int64) []byte {
	var b []byte
	b = onnxAppendString(b, 1, domain)
	b = onnxAppendInt64(b, 2, version)
	return b
}

type onnxGraphOutput struct {
	name     string
	elemType int64
	dims     []int64
}

func wrapONNXModel(nodeBody []byte, graphName string, numFeatures, numOut int) []byte {
	if numOut < 1 {
		numOut = 1
	}
	return wrapONNXModelWithOutputs(nodeBody, graphName, numFeatures, []onnxGraphOutput{
		{name: "Y", elemType: 1, dims: []int64{-1, int64(numOut)}},
	})
}

func wrapONNXModelWithOutputs(nodeBody []byte, graphName string, numFeatures int, outputs []onnxGraphOutput) []byte {
	if numFeatures < 1 {
		numFeatures = 1
	}
	var graph []byte
	graph = onnxAppendBytes(graph, 1, nodeBody)
	graph = onnxAppendString(graph, 2, graphName)
	graph = onnxAppendBytes(graph, 11, onnxWValueInfo("X", 1, []int64{-1, int64(numFeatures)}))
	for _, out := range outputs {
		graph = onnxAppendBytes(graph, 12, onnxWValueInfo(out.name, out.elemType, out.dims))
	}

	var model []byte
	model = onnxAppendInt64(model, 1, 8)
	model = onnxAppendString(model, 2, "boostree")
	model = onnxAppendBytes(model, 7, graph)
	model = onnxAppendBytes(model, 8, onnxOpset("", 15))
	model = onnxAppendBytes(model, 8, onnxOpset("ai.onnx.ml", 3))
	return model
}

package xgb

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// ExportXGBoostJSON writes the model in XGBoost 3.x JSON format. Vector-leaf
// trees, exact-membership splits and non-ordered comparison operators that
// cannot be represented in the native JSON format are rejected with an error.
func (m *Model) ExportXGBoostJSON(w io.Writer) error {
	if m == nil {
		return fmt.Errorf("xgb export: nil model")
	}
	doc, err := m.xgbExportDoc()
	if err != nil {
		return err
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(doc)
}

// ExportXGBoostJSONFile atomically writes the XGBoost JSON export to path.
func (m *Model) ExportXGBoostJSONFile(path string) error {
	var buf bytes.Buffer
	if err := m.ExportXGBoostJSON(&buf); err != nil {
		return err
	}
	return writeFileAtomic(path, buf.Bytes(), 0o644)
}

func (m *Model) xgbExportDoc() (map[string]any, error) {
	boosterName := m.BoosterName
	if boosterName == "" {
		boosterName = "gbtree"
	}
	if boosterName == "gblinear" {
		return m.xgbExportLinearDoc(), nil
	}
	// XGBoost 3.x stores DART as a gbtree model payload with weight_drop.
	if boosterName == "dart" {
		boosterName = "gbtree"
	}
	if len(m.Trees) == 0 {
		return nil, fmt.Errorf("xgb export: model has no trees")
	}
	trees := make([]any, len(m.Trees))
	for i, t := range m.Trees {
		if t == nil {
			return nil, fmt.Errorf("xgb export: tree %d is nil", i)
		}
		if t.isVectorLeaf() {
			return nil, fmt.Errorf("xgb export: tree %d uses vector leaves (size %d), not supported by XGBoost JSON export", i, t.LeafVectorSize)
		}
		et, err := exportXGBTree(t, i, m.NumFeatures())
		if err != nil {
			return nil, fmt.Errorf("xgb export tree %d: %w", i, err)
		}
		trees[i] = et
	}
	modelObj := map[string]any{
		"cats": map[string]any{
			"enc":              []int32{},
			"feature_segments": []int64{},
			"sorted_idx":       []int32{},
		},
		"gbtree_model_param": map[string]string{
			"num_trees":         strconv.Itoa(len(trees)),
			"num_parallel_tree": strconv.Itoa(maxInt(1, m.NumParallelTree)),
		},
		"iteration_indptr": m.IterationIndptr,
		"tree_info":        m.TreeInfo,
		"trees":            trees,
	}
	if len(m.WeightDrop) > 0 {
		modelObj["weight_drop"] = exportFloats(m.WeightDrop)
	}
	baseScore, err := m.exportBaseScoreString()
	if err != nil {
		return nil, err
	}
	names := append([]string{}, m.featureNames...)
	types := append([]string{}, m.featureTypes...)
	if len(types) == 0 {
		types = make([]string, len(names))
		for i := range types {
			types[i] = "float"
		}
	}
	attrs := make(map[string]string, len(m.Attributes))
	for k, v := range m.Attributes {
		if k == "best_iteration" || k == "onnx_post_transform" {
			continue
		}
		attrs[k] = v
	}
	if m.bestIteration >= 0 {
		attrs["best_iteration"] = strconv.Itoa(m.bestIteration)
	}
	objective := objectiveNameForExport(m.Objective)
	numClass := m.numClasses
	if (m.Objective.kind == objectiveSoftmax || m.Objective.kind == objectiveSoftmaxClass) && numClass <= 0 {
		numClass = m.outputGroups
	}
	objDoc := map[string]any{"name": objective}
	switch m.Objective.kind {
	case objectiveSoftmax, objectiveSoftmaxClass:
		objDoc["softmax_multiclass_param"] = map[string]any{"num_class": strconv.Itoa(numClass)}
	case objectiveQuantile:
		objDoc["quantile_loss_param"] = map[string]any{
			"quantile_alpha": formatFloatListString(m.Objective.alphas),
		}
	case objectiveExpectile:
		objDoc["expectile_loss_param"] = map[string]any{
			"expectile_alpha": formatFloatListString(m.Objective.alphas),
		}
	}
	version := m.Version
	if version[0] < 1 {
		version = [3]int{3, 2, 0}
	}
	return map[string]any{
		"version": []int{version[0], version[1], version[2]},
		"learner": map[string]any{
			"attributes":    attrs,
			"feature_names": names,
			"feature_types": types,
			"gradient_booster": map[string]any{
				"name":  boosterName,
				"model": modelObj,
			},
			"learner_model_param": map[string]string{
				"base_score":         baseScore,
				"boost_from_average": "0",
				"num_class":          strconv.Itoa(numClass),
				"num_feature":        strconv.Itoa(m.NumFeatures()),
				"num_target":         strconv.Itoa(maxInt(1, m.numTargets)),
			},
			"objective": objDoc,
		},
	}, nil
}

func (m *Model) xgbExportLinearDoc() map[string]any {
	baseScore, _ := m.exportBaseScoreString()
	if baseScore == "" {
		baseScore = "0"
	}
	attrs := make(map[string]string, len(m.Attributes))
	for k, v := range m.Attributes {
		if k == "best_iteration" || k == "onnx_post_transform" {
			continue
		}
		attrs[k] = v
	}
	if m.bestIteration >= 0 {
		attrs["best_iteration"] = strconv.Itoa(m.bestIteration)
	}
	names := append([]string{}, m.featureNames...)
	types := append([]string{}, m.featureTypes...)
	if len(types) == 0 {
		types = make([]string, len(names))
		for i := range types {
			types[i] = "float"
		}
	}
	version := m.Version
	if version[0] < 1 {
		version = [3]int{3, 2, 0}
	}
	return map[string]any{
		"version": []int{version[0], version[1], version[2]},
		"learner": map[string]any{
			"attributes":    attrs,
			"feature_names": names,
			"feature_types": types,
			"gradient_booster": map[string]any{
				"name": "gblinear",
				"model": map[string]any{
					"weights":        exportFloats(m.Weights),
					"boosted_rounds": maxInt(1, m.NumIterations()),
				},
			},
			"learner_model_param": map[string]string{
				"base_score":         baseScore,
				"boost_from_average": "0",
				"num_class":          strconv.Itoa(m.numClasses),
				"num_feature":        strconv.Itoa(m.NumFeatures()),
				"num_target":         strconv.Itoa(maxInt(1, m.numTargets)),
			},
			"objective": map[string]any{"name": objectiveNameForExport(m.Objective)},
		},
	}
}

func objectiveNameForExport(o Objective) string {
	if o.Name == "identity" || o.Name == "" {
		return "reg:squarederror"
	}
	return o.Name
}

func (m *Model) exportBaseScoreString() (string, error) {
	stored, err := m.objectiveStoredBaseScores()
	if err != nil {
		return "", err
	}
	if len(stored) == 1 {
		return formatFloatSci(float64(stored[0])), nil
	}
	parts := make([]string, len(stored))
	for i, v := range stored {
		parts[i] = formatFloatSci(float64(v))
	}
	return "[" + strings.Join(parts, ",") + "]", nil
}

// objectiveStoredBaseScores converts margin-space BaseScore back to the
// stored base_score representation expected in XGBoost JSON.
func (m *Model) objectiveStoredBaseScores() ([]float32, error) {
	o := m.Objective
	if len(m.BaseScore) == 0 {
		return []float32{0}, nil
	}
	out := make([]float32, len(m.BaseScore))
	switch o.kind {
	case objectiveLogistic:
		for i, v := range m.BaseScore {
			out[i] = float32(exportSigmoid64(float64(v)))
		}
	case objectiveExponential:
		for i, v := range m.BaseScore {
			e := math.Exp(float64(v))
			if !isFinite64(e) {
				return nil, fmt.Errorf("xgb export: base_score[%d]=%v overflows exponential inverse", i, v)
			}
			out[i] = float32(e)
		}
	case objectiveSquaredLog1p:
		for i, v := range m.BaseScore {
			e := math.Expm1(float64(v))
			if !isFinite64(e) {
				return nil, fmt.Errorf("xgb export: base_score[%d]=%v overflows expm1 inverse", i, v)
			}
			out[i] = float32(e)
		}
	case objectiveExpectile:
		out[0] = m.BaseScore[0]
		for j := 1; j < len(out); j++ {
			out[j] = softPlus32(m.BaseScore[j]) + out[j-1] + kRtEps
		}
	default:
		copy(out, m.BaseScore)
	}
	return out, nil
}

func exportSigmoid64(x float64) float64 {
	if x >= 0 {
		return 1.0 / (1.0 + math.Exp(-x))
	}
	e := math.Exp(x)
	return e / (1.0 + e)
}

func formatFloatSci(v float64) string {
	return strconv.FormatFloat(v, 'E', -1, 64)
}

func formatFloatListString(vals []float32) string {
	parts := make([]string, len(vals))
	for i, v := range vals {
		parts[i] = formatFloatSci(float64(v))
	}
	return "[" + strings.Join(parts, ",") + "]"
}

// exportFloats marshals float slices with an explicit decimal/exponent so
// XGBoost's type-sensitive JSON loader sees numbers (not integers).
type exportFloats []float32

func (fs exportFloats) MarshalJSON() ([]byte, error) {
	var b bytes.Buffer
	b.WriteByte('[')
	for i, v := range fs {
		if i > 0 {
			b.WriteByte(',')
		}
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("xgb export: non-finite float %v in JSON array", v)
		}
		text := strconv.FormatFloat(float64(v), 'g', -1, 32)
		if !strings.ContainsAny(text, ".eE") {
			text += ".0"
		}
		b.WriteString(text)
	}
	b.WriteByte(']')
	return b.Bytes(), nil
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

type xgbTreeExport struct {
	left, right     []int32
	parents         []int32
	splitIdx        []int32
	splitCond       exportFloats
	defaultLeft     []int
	splitType       []int
	baseWeights     exportFloats
	sumHessian      exportFloats
	lossChanges     exportFloats
	categories      []int32
	categoriesNodes []int32
	categoriesSegs  []int64
	categoriesSizes []int64
}

func exportXGBTree(t *Tree, id, numFeature int) (map[string]any, error) {
	n := len(t.Left)
	if n == 0 {
		return nil, fmt.Errorf("tree has no nodes")
	}
	// Emit reachable nodes in breadth-first order so node ids match XGBoost's
	// expected tree layout (its loader/predictor can depend on BFS ordering).
	newID := make([]int32, n)
	for i := range newID {
		newID[i] = -1
	}
	order := make([]int, 0, n)
	queue := []int{0}
	seen := make([]bool, n)
	newID[0] = 0
	order = append(order, 0)
	seen[0] = true
	for qi := 0; qi < len(queue); qi++ {
		node := queue[qi]
		if node < 0 || node >= n {
			return nil, fmt.Errorf("node %d out of range", node)
		}
		if t.isDeleted(node) {
			return nil, fmt.Errorf("reachable deleted node %d", node)
		}
		left := t.Left[node]
		if left == -1 {
			continue
		}
		right := t.Right[node]
		if right == -1 {
			return nil, fmt.Errorf("node %d has left child but no right child", node)
		}
		for _, child := range []int32{left, right} {
			ci := int(child)
			if ci < 0 || ci >= n {
				return nil, fmt.Errorf("node %d has invalid child %d", node, child)
			}
			if t.isDeleted(ci) {
				return nil, fmt.Errorf("node %d reaches deleted child %d", node, child)
			}
			if seen[ci] {
				return nil, fmt.Errorf("cycle detected at node %d", ci)
			}
			seen[ci] = true
			newID[ci] = int32(len(order))
			order = append(order, ci)
			queue = append(queue, ci)
		}
	}
	out := xgbTreeExport{
		left:            make([]int32, len(order)),
		right:           make([]int32, len(order)),
		parents:         make([]int32, len(order)),
		splitIdx:        make([]int32, len(order)),
		splitCond:       make(exportFloats, len(order)),
		defaultLeft:     make([]int, len(order)),
		splitType:       make([]int, len(order)),
		baseWeights:     make(exportFloats, len(order)),
		sumHessian:      make(exportFloats, len(order)),
		lossChanges:     make(exportFloats, len(order)),
		categories:      []int32{},
		categoriesNodes: []int32{},
		categoriesSegs:  []int64{},
		categoriesSizes: []int64{},
	}
	for _, old := range order {
		idx := newID[old]
		out.parents[idx] = 0
		out.left[idx] = -1
		out.right[idx] = -1
		if old < len(t.SumHessian) {
			out.sumHessian[idx] = t.SumHessian[old]
		}
		if old < len(t.LossChanges) {
			out.lossChanges[idx] = t.LossChanges[old]
		}
		left := t.Left[old]
		if left == -1 {
			val := t.Value[old]
			out.splitCond[idx] = val
			out.baseWeights[idx] = val
			continue
		}
		splitType := 0
		if len(t.SplitType) > 0 {
			switch t.SplitType[old] {
			case 0:
			case 1:
				splitType = 1
			default:
				return nil, fmt.Errorf("node %d has non-XGBoost split_type=%d", old, t.SplitType[old])
			}
		}
		if len(t.SplitOp) > 0 {
			switch t.SplitOp[old] {
			case splitOpLT:
			case splitOpLE:
				if splitType != 0 {
					return nil, fmt.Errorf("node %d combines categorical split with <= operator", old)
				}
			default:
				return nil, fmt.Errorf("node %d uses comparison operator %d that XGBoost JSON cannot represent", old, t.SplitOp[old])
			}
		}
		feat := t.SplitIndex[old]
		if int(feat) >= numFeature {
			return nil, fmt.Errorf("node %d split feature %d >= num_feature %d", old, feat, numFeature)
		}
		cond := float64(t.Value[old])
		if splitType == 1 {
			cond = 1e-45
			catStart, catEnd := int(t.CatStart[old]), int(t.CatEnd[old])
			if catEnd <= catStart || catStart < 0 || catEnd > len(t.Categories) {
				return nil, fmt.Errorf("node %d has empty categories", old)
			}
			out.categoriesNodes = append(out.categoriesNodes, idx)
			out.categoriesSegs = append(out.categoriesSegs, int64(len(out.categories)))
			vals := t.Categories[catStart:catEnd]
			out.categories = append(out.categories, vals...)
			out.categoriesSizes = append(out.categoriesSizes, int64(len(vals)))
		} else if len(t.SplitOp) > 0 && t.SplitOp[old] == splitOpLE {
			if math.IsNaN(cond) || math.IsInf(cond, 0) {
				return nil, fmt.Errorf("node %d has non-finite threshold for <= export", old)
			}
			cond = float64(math.Nextafter32(float32(cond), float32(math.Inf(1))))
			if math.IsInf(cond, 0) {
				return nil, fmt.Errorf("node %d threshold overflows strict-< conversion", old)
			}
		}
		out.splitIdx[idx] = int32(feat)
		out.splitCond[idx] = float32(cond)
		if old < len(t.DefaultLeft) && t.DefaultLeft[old] {
			out.defaultLeft[idx] = 1
		}
		out.splitType[idx] = splitType
		right := t.Right[old]
		out.left[idx] = newID[left]
		out.right[idx] = newID[right]
		out.parents[newID[left]] = idx
		out.parents[newID[right]] = idx
	}
	if len(out.parents) > 0 {
		out.parents[0] = 2147483647
	}
	numNodes := len(order)
	return map[string]any{
		"id": id,
		"tree_param": map[string]string{
			"num_nodes":        strconv.Itoa(numNodes),
			"num_feature":      strconv.Itoa(numFeature),
			"num_deleted":      "0",
			"size_leaf_vector": "1",
		},
		"left_children":       out.left,
		"right_children":      out.right,
		"parents":             out.parents,
		"split_indices":       out.splitIdx,
		"split_conditions":    out.splitCond,
		"split_type":          out.splitType,
		"default_left":        out.defaultLeft,
		"base_weights":        out.baseWeights,
		"sum_hessian":         out.sumHessian,
		"loss_changes":        out.lossChanges,
		"categories":          out.categories,
		"categories_nodes":    out.categoriesNodes,
		"categories_segments": out.categoriesSegs,
		"categories_sizes":    out.categoriesSizes,
	}, nil
}

func writeFileAtomic(path string, data []byte, mode os.FileMode) error {
	dir := filepath.Dir(path)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	tmp, err := os.CreateTemp(dir, ".boostree-export-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpName)
		}
	}()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Chmod(mode); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		return err
	}
	cleanup = false
	return nil
}

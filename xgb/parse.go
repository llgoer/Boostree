package xgb

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"unicode"
	"unsafe"
)

// wireModel mirrors the parts of the XGBoost JSON/UBJSON model schema needed
// for inference. XGBoost writes DMLC parameters as strings and tree arrays as
// JSON numbers (JSON) or typed arrays (UBJSON; normalized to JSON numbers
// before unmarshalling).
type wireModel struct {
	Version jsonIntSlice `json:"version"`
	Learner wireLearner  `json:"learner"`
}

// The numeric array types below parse XGBoost JSON arrays into exactly-sized
// slices. encoding/json grows slices via reflection (doubling repeatedly for
// model trees with hundreds of nodes), which dominates load allocations.
type jsonIntSlice []int
type jsonInt32Slice []int32
type jsonInt64Slice []int64
type jsonFloat32Slice []float32

func jsonArrayBounds(data []byte) (start, end int, isNull bool, err error) {
	trimmed := bytes.TrimSpace(data)
	if bytes.Equal(trimmed, []byte("null")) {
		return 0, 0, true, nil
	}
	if len(trimmed) < 2 || trimmed[0] != '[' || trimmed[len(trimmed)-1] != ']' {
		return 0, 0, false, fmt.Errorf("expected JSON array, got %q", shortJSONPreview(trimmed))
	}
	return 1, len(trimmed) - 1, false, nil
}

func shortJSONPreview(b []byte) string {
	if len(b) > 32 {
		return string(b[:32]) + "..."
	}
	return string(b)
}

func jsonArrayCount(data []byte, start, end int) int {
	if end <= start {
		return 0
	}
	hasToken := false
	for i := start; i < end; i++ {
		switch data[i] {
		case ' ', '\t', '\r', '\n':
		default:
			hasToken = true
		}
		if hasToken {
			break
		}
	}
	if !hasToken {
		return 0
	}
	n := 1
	for i := start; i < end; i++ {
		if data[i] == ',' {
			n++
		}
	}
	return n
}

func jsonNextToken(data []byte, pos, end int) (tokStart, tokEnd, next int, err error) {
	for pos < end && (data[pos] == ' ' || data[pos] == '\t' || data[pos] == '\r' || data[pos] == '\n') {
		pos++
	}
	if pos >= end {
		return 0, 0, pos, fmt.Errorf("unexpected end of JSON array")
	}
	start := pos
	for pos < end && data[pos] != ',' {
		pos++
	}
	tokEnd = pos
	for tokEnd > start && (data[tokEnd-1] == ' ' || data[tokEnd-1] == '\t' || data[tokEnd-1] == '\r' || data[tokEnd-1] == '\n') {
		tokEnd--
	}
	if tokEnd <= start {
		return 0, 0, pos, fmt.Errorf("empty token in JSON array")
	}
	next = pos
	if next < end && data[next] == ',' {
		next++
	}
	return start, tokEnd, next, nil
}

func parseJSONInt64Token(b []byte) (int64, error) {
	if len(b) == 0 {
		return 0, fmt.Errorf("empty integer token")
	}
	i := 0
	neg := false
	if b[0] == '-' {
		neg = true
		i++
	}
	if i >= len(b) {
		return 0, fmt.Errorf("invalid integer token %q", b)
	}
	var v uint64
	for ; i < len(b); i++ {
		c := b[i]
		if c < '0' || c > '9' {
			// Fall back to strconv for non-plain integer tokens.
			n, err := strconv.ParseInt(string(b), 10, 64)
			return n, err
		}
		v = v*10 + uint64(c-'0')
	}
	if neg {
		return -int64(v), nil
	}
	return int64(v), nil
}

func parseJSONFloat32Token(b []byte) (float32, error) {
	if len(b) == 0 {
		return 0, fmt.Errorf("empty float token")
	}
	if b[0] == '"' {
		u, err := strconv.Unquote(string(b))
		if err != nil {
			return 0, fmt.Errorf("invalid float token %q: %w", b, err)
		}
		v, err := strconv.ParseFloat(u, 32)
		if err != nil {
			return 0, err
		}
		return float32(v), nil
	}
	s := unsafe.String(&b[0], len(b))
	v, err := strconv.ParseFloat(s, 32)
	if err != nil {
		return 0, err
	}
	return float32(v), nil
}

// sanitizeJSONSpecialFloats rewrites bare NaN / Infinity / -Infinity value
// tokens (accepted by XGBoost's JSON reader and emitted by its writer) into
// JSON strings so encoding/json can parse the document. String contents are
// left untouched.
func sanitizeJSONSpecialFloats(data []byte) []byte {
	var out []byte
	last := 0
	inString := false
	escaped := false
	for i := 0; i < len(data); i++ {
		c := data[i]
		if inString {
			if escaped {
				escaped = false
			} else if c == '\\' {
				escaped = true
			} else if c == '"' {
				inString = false
			}
			continue
		}
		if c == '"' {
			inString = true
			continue
		}
		var tok []byte
		switch c {
		case 'N':
			if hasSpecialTokenAt(data, i, "NaN") {
				tok = []byte("NaN")
			}
		case 'I':
			if hasSpecialTokenAt(data, i, "Infinity") {
				tok = []byte("Infinity")
			}
		case '-', '+':
			if hasSpecialTokenAt(data, i+1, "Infinity") {
				if c == '-' {
					tok = []byte("-Infinity")
				} else {
					tok = []byte("+Infinity")
				}
			}
		}
		if tok == nil {
			continue
		}
		if !isJSONValueBoundaryBefore(data, i) || !isJSONValueBoundaryAfter(data, i+len(tok)) {
			continue
		}
		if out == nil {
			out = make([]byte, 0, len(data)+16)
		}
		out = append(out, data[last:i]...)
		out = append(out, '"')
		out = append(out, tok...)
		out = append(out, '"')
		i += len(tok) - 1
		last = i + 1
	}
	if out == nil {
		return data
	}
	return append(out, data[last:]...)
}

func hasSpecialTokenAt(data []byte, i int, token string) bool {
	if i < 0 || i+len(token) > len(data) {
		return false
	}
	return string(data[i:i+len(token)]) == token
}

func isJSONValueBoundaryBefore(data []byte, i int) bool {
	if i == 0 {
		return true
	}
	switch data[i-1] {
	case ' ', '\t', '\r', '\n', '[', '{', ',', ':':
		return true
	}
	return false
}

func isJSONValueBoundaryAfter(data []byte, i int) bool {
	if i >= len(data) {
		return true
	}
	switch data[i] {
	case ' ', '\t', '\r', '\n', ']', '}', ',':
		return true
	}
	return false
}

func (s *jsonIntSlice) UnmarshalJSON(data []byte) error {
	start, end, isNull, err := jsonArrayBounds(data)
	if err != nil {
		return err
	}
	if isNull {
		*s = nil
		return nil
	}
	n := jsonArrayCount(data, start, end)
	if n == 0 {
		*s = nil
		return nil
	}
	out := make(jsonIntSlice, n)
	pos := start
	for i := 0; i < n; i++ {
		ts, te, next, err := jsonNextToken(data, pos, end)
		if err != nil {
			return err
		}
		v, err := parseJSONInt64Token(data[ts:te])
		if err != nil {
			return err
		}
		out[i] = int(v)
		pos = next
	}
	*s = out
	return nil
}

func (s *jsonInt32Slice) UnmarshalJSON(data []byte) error {
	start, end, isNull, err := jsonArrayBounds(data)
	if err != nil {
		return err
	}
	if isNull {
		*s = nil
		return nil
	}
	n := jsonArrayCount(data, start, end)
	if n == 0 {
		*s = nil
		return nil
	}
	out := make(jsonInt32Slice, n)
	pos := start
	for i := 0; i < n; i++ {
		ts, te, next, err := jsonNextToken(data, pos, end)
		if err != nil {
			return err
		}
		v, err := parseJSONInt64Token(data[ts:te])
		if err != nil {
			return err
		}
		out[i] = int32(v)
		pos = next
	}
	*s = out
	return nil
}

func (s *jsonInt64Slice) UnmarshalJSON(data []byte) error {
	start, end, isNull, err := jsonArrayBounds(data)
	if err != nil {
		return err
	}
	if isNull {
		*s = nil
		return nil
	}
	n := jsonArrayCount(data, start, end)
	if n == 0 {
		*s = nil
		return nil
	}
	out := make(jsonInt64Slice, n)
	pos := start
	for i := 0; i < n; i++ {
		ts, te, next, err := jsonNextToken(data, pos, end)
		if err != nil {
			return err
		}
		v, err := parseJSONInt64Token(data[ts:te])
		if err != nil {
			return err
		}
		out[i] = v
		pos = next
	}
	*s = out
	return nil
}

func (s *jsonFloat32Slice) UnmarshalJSON(data []byte) error {
	start, end, isNull, err := jsonArrayBounds(data)
	if err != nil {
		return err
	}
	if isNull {
		*s = nil
		return nil
	}
	n := jsonArrayCount(data, start, end)
	if n == 0 {
		*s = nil
		return nil
	}
	out := make(jsonFloat32Slice, n)
	pos := start
	for i := 0; i < n; i++ {
		ts, te, next, err := jsonNextToken(data, pos, end)
		if err != nil {
			return err
		}
		v, err := parseJSONFloat32Token(data[ts:te])
		if err != nil {
			return err
		}
		out[i] = v
		pos = next
	}
	*s = out
	return nil
}

type wireLearner struct {
	LearnerModelParam map[string]json.RawMessage `json:"learner_model_param"`
	Objective         wireObjective              `json:"objective"`
	GradientBooster   wireGradientBooster        `json:"gradient_booster"`
	Attributes        map[string]json.RawMessage `json:"attributes"`
	FeatureNames      []string                   `json:"feature_names"`
	FeatureTypes      []string                   `json:"feature_types"`
}

type wireObjective struct {
	Name                   string                     `json:"name"`
	SoftmaxMulticlassParam map[string]json.RawMessage `json:"softmax_multiclass_param"`
	QuantileLossParam      map[string]json.RawMessage `json:"quantile_loss_param"`
	ExpectileLossParam     map[string]json.RawMessage `json:"expectile_loss_param"`
}

type wireGradientBooster struct {
	Name       string               `json:"name"`
	Model      *wireBoosterPayload  `json:"model"`
	GBTree     *wireGradientBooster `json:"gbtree"` // legacy DART wrapper
	WeightDrop jsonFloat32Slice     `json:"weight_drop"`
}

type wireBoosterPayload struct {
	GBTReeModelParam map[string]json.RawMessage `json:"gbtree_model_param"`
	Trees            []wireTree                 `json:"trees"`
	TreeInfo         jsonInt32Slice             `json:"tree_info"`
	IterationIndptr  jsonInt64Slice             `json:"iteration_indptr"`
	WeightDrop       jsonFloat32Slice           `json:"weight_drop"`
	Weights          jsonFloat32Slice           `json:"weights"`
	BoostedRounds    json.RawMessage            `json:"boosted_rounds"`
}

// wireFloatArray defers decoding of large JSON float arrays until model
// construction actually needs them. encoding/json hands UnmarshalJSON a
// subslice of the already decoded input buffer, so storing it does not copy or
// allocate. Scalar trees never decode base_weights, and prediction-only loads
// never decode sum_hessian/loss_changes.
type wireFloatArray struct {
	raw     []byte
	values  []float32
	decoded bool
	isNull  bool
}

func (a *wireFloatArray) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		a.raw = nil
		a.isNull = true
		return nil
	}
	a.raw = data
	return nil
}

func (a *wireFloatArray) setValues(v []float32) {
	a.values = v
	a.decoded = true
}

func (a *wireFloatArray) decode() ([]float32, error) {
	if a.decoded {
		return a.values, nil
	}
	if a.isNull || len(a.raw) == 0 {
		a.decoded = true
		return nil, nil
	}
	var s jsonFloat32Slice
	if err := s.UnmarshalJSON(a.raw); err != nil {
		return nil, err
	}
	a.values = []float32(s)
	a.decoded = true
	return a.values, nil
}

func (a *wireFloatArray) decodedLen() int {
	if !a.decoded {
		return 0
	}
	return len(a.values)
}

type wireTree struct {
	ID                 int                        `json:"id"`
	TreeParam          map[string]json.RawMessage `json:"tree_param"`
	LeftChildren       jsonInt32Slice             `json:"left_children"`
	RightChildren      jsonInt32Slice             `json:"right_children"`
	SplitIndices       jsonInt64Slice             `json:"split_indices"`
	SplitConditions    jsonFloat32Slice           `json:"split_conditions"`
	DefaultLeft        jsonInt32Slice             `json:"default_left"`
	SplitType          jsonInt32Slice             `json:"split_type"`
	CategoriesSegments jsonInt64Slice             `json:"categories_segments"`
	CategoriesSizes    jsonInt64Slice             `json:"categories_sizes"`
	CategoriesNodes    jsonInt64Slice             `json:"categories_nodes"`
	Categories         jsonInt32Slice             `json:"categories"`
	BaseWeights        wireFloatArray             `json:"base_weights"`
	LeafWeights        jsonFloat32Slice           `json:"leaf_weights"`

	// Optional training statistics are retained only when
	// LoadOptions.KeepStats is set. JSON decoding captures the raw array
	// references and decodes them in place; UBJSON conversion fills them directly.
	SumHessian  wireFloatArray `json:"sum_hessian"`
	LossChanges wireFloatArray `json:"loss_changes"`
}

// decodeJSONTreeStats decodes per-tree sum_hessian/loss_changes raw arrays in
// place after the single main JSON pass. It mirrors the booster payload
// selection in modelFromWire.
func decodeJSONTreeStats(w *wireModel) error {
	booster := w.Learner.GradientBooster
	if booster.Name != "gbtree" && booster.Name != "dart" {
		return nil
	}
	useGBTree := booster.Name == "dart" && booster.GBTree != nil && booster.GBTree.Model != nil
	var trees []wireTree
	if useGBTree {
		if booster.GBTree != nil && booster.GBTree.Model != nil {
			trees = booster.GBTree.Model.Trees
		}
	} else if booster.Model != nil {
		trees = booster.Model.Trees
	}
	if len(trees) == 0 {
		return nil
	}
	for i := range trees {
		if _, err := trees[i].SumHessian.decode(); err != nil {
			return fmt.Errorf("tree %d sum_hessian: %w", i, err)
		}
		if _, err := trees[i].LossChanges.decode(); err != nil {
			return fmt.Errorf("tree %d loss_changes: %w", i, err)
		}
	}
	return nil
}

func modelFromWire(w wireModel) (*Model, error) {
	if len(w.Version) < 2 {
		return nil, fmt.Errorf("invalid xgboost model: missing version")
	}
	var version [3]int
	copy(version[:], []int(w.Version))
	if len(w.Version) > 3 {
		return nil, fmt.Errorf("invalid xgboost model version length %d", len(w.Version))
	}
	if version[0] < 1 {
		return nil, fmt.Errorf("unsupported xgboost model version %d.%d.%d", version[0], version[1], version[2])
	}

	lmp := w.Learner.LearnerModelParam
	numFeature, err := requiredParamInt(lmp, "num_feature")
	if err != nil {
		return nil, err
	}
	if numFeature <= 0 {
		return nil, fmt.Errorf("invalid xgboost model: num_feature must be > 0 (got %d)", numFeature)
	}
	numClass := optionalParamInt(lmp, "num_class", 0)
	if numClass == 0 {
		if n, ok, err := optionalParamIntFromMap(w.Learner.Objective.SoftmaxMulticlassParam, "num_class"); err != nil {
			return nil, fmt.Errorf("invalid xgboost objective num_class: %w", err)
		} else if ok {
			numClass = n
		}
	}
	if numClass < 0 {
		return nil, fmt.Errorf("invalid xgboost model: num_class < 0 (%d)", numClass)
	}
	numTarget := optionalParamInt(lmp, "num_target", 1)
	if numTarget < 1 {
		return nil, fmt.Errorf("invalid xgboost model: num_target must be >= 1 (got %d)", numTarget)
	}
	outputGroups := numClass
	if numTarget > outputGroups {
		outputGroups = numTarget
	}
	if outputGroups < 1 {
		outputGroups = 1
	}

	objectiveName := strings.TrimSpace(w.Learner.Objective.Name)
	if objectiveName == "" {
		return nil, fmt.Errorf("invalid xgboost model: missing objective name")
	}
	alphas, err := objectiveAlphasFromWire(w.Learner.Objective)
	if err != nil {
		return nil, err
	}
	objective, err := newObjective(objectiveName, numClass, alphas)
	if err != nil {
		return nil, err
	}
	if (objective.kind == objectiveSoftmax || objective.kind == objectiveSoftmaxClass) && numClass <= 0 {
		return nil, fmt.Errorf("invalid xgboost model: objective %q requires num_class > 0", objectiveName)
	}
	if objective.hasAlphas() && len(objective.alphas) != numTarget {
		return nil, fmt.Errorf("invalid xgboost model: objective %q has %d alphas but num_target=%d", objectiveName, len(objective.alphas), numTarget)
	}
	if objective.requiredTargets > 0 && numTarget != objective.requiredTargets {
		return nil, fmt.Errorf("invalid xgboost model: objective %q requires num_target=%d (got %d)", objectiveName, objective.requiredTargets, numTarget)
	}

	baseScoreRaw, ok := lmp["base_score"]
	if !ok || len(baseScoreRaw) == 0 {
		return nil, fmt.Errorf("invalid xgboost model: missing base_score")
	}
	baseScoreStored, err := parseFloatListRaw(baseScoreRaw)
	if err != nil {
		return nil, fmt.Errorf("invalid xgboost model base_score: %w", err)
	}
	if len(baseScoreStored) == 0 {
		return nil, fmt.Errorf("invalid xgboost model: empty base_score")
	}
	if len(baseScoreStored) == 1 {
		v := baseScoreStored[0]
		baseScoreStored = make([]float32, outputGroups)
		for i := range baseScoreStored {
			baseScoreStored[i] = v
		}
	} else if len(baseScoreStored) != outputGroups {
		return nil, fmt.Errorf("invalid xgboost model: base_score length %d does not match output groups %d", len(baseScoreStored), outputGroups)
	}
	for _, v := range baseScoreStored {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("invalid xgboost model base_score: non-finite value %v", v)
		}
	}
	baseScore, err := objective.baseScoresToMargin(baseScoreStored)
	if err != nil {
		return nil, fmt.Errorf("invalid xgboost model base_score: %w", err)
	}

	attrs := make(map[string]string, len(w.Learner.Attributes))
	for k, raw := range w.Learner.Attributes {
		attrs[k] = rawScalarString(raw)
	}
	bestIteration := -1
	if s, ok := attrs["best_iteration"]; ok && strings.TrimSpace(s) != "" {
		n, err := strconv.Atoi(strings.TrimSpace(s))
		if err != nil || n < 0 {
			return nil, fmt.Errorf("invalid best_iteration attribute %q", s)
		}
		bestIteration = n
	}

	if len(w.Learner.FeatureNames) > 0 && len(w.Learner.FeatureNames) != numFeature {
		return nil, fmt.Errorf("invalid xgboost model: feature_names length %d does not match num_feature %d", len(w.Learner.FeatureNames), numFeature)
	}
	if len(w.Learner.FeatureTypes) > 0 && len(w.Learner.FeatureTypes) != numFeature {
		return nil, fmt.Errorf("invalid xgboost model: feature_types length %d does not match num_feature %d", len(w.Learner.FeatureTypes), numFeature)
	}

	m := &Model{
		Version:       version,
		numFeatures:   numFeature,
		numClasses:    numClass,
		numTargets:    numTarget,
		outputGroups:  outputGroups,
		Objective:     objective,
		BaseScore:     baseScore,
		featureNames:  append([]string(nil), w.Learner.FeatureNames...),
		featureTypes:  append([]string(nil), w.Learner.FeatureTypes...),
		Attributes:    attrs,
		bestIteration: bestIteration,
	}

	booster := w.Learner.GradientBooster
	if strings.TrimSpace(booster.Name) == "" {
		return nil, fmt.Errorf("invalid xgboost model: missing gradient_booster name")
	}
	switch booster.Name {
	case "gbtree", "dart":
		payload := booster
		if booster.Name == "dart" && booster.GBTree != nil {
			payload = *booster.GBTree
			if payload.Name == "" {
				payload.Name = "gbtree"
			}
		}
		modelPayload := payload.Model
		if modelPayload == nil {
			modelPayload = booster.Model
		}
		if modelPayload == nil {
			return nil, fmt.Errorf("invalid xgboost model: missing gradient_booster.model")
		}
		trees := make([]*Tree, len(modelPayload.Trees))
		for i := range modelPayload.Trees {
			t, err := treeFromWire(modelPayload.Trees[i], numFeature)
			if err != nil {
				return nil, fmt.Errorf("invalid xgboost tree %d: %w", i, err)
			}
			if t.isVectorLeaf() && t.LeafVectorSize != outputGroups {
				return nil, fmt.Errorf("invalid xgboost tree %d: vector-leaf size %d != output groups %d", i, t.LeafVectorSize, outputGroups)
			}
			trees[i] = t
		}
		if len(trees) == 0 {
			return nil, fmt.Errorf("invalid xgboost model: no trees")
		}
		if n, ok, err := optionalParamIntFromMap(modelPayload.GBTReeModelParam, "num_trees"); err != nil {
			return nil, err
		} else if ok && n != len(trees) {
			return nil, fmt.Errorf("invalid xgboost model: num_trees=%d but got %d trees", n, len(trees))
		}
		numParallelTree := 1
		if n, ok, err := optionalParamIntFromMap(modelPayload.GBTReeModelParam, "num_parallel_tree"); err != nil {
			return nil, err
		} else if ok {
			numParallelTree = n
		}
		if numParallelTree < 1 {
			return nil, fmt.Errorf("invalid xgboost model: num_parallel_tree must be >= 1 (got %d)", numParallelTree)
		}

		treeInfo := make([]int32, len(trees))
		if len(modelPayload.TreeInfo) > 0 {
			if len(modelPayload.TreeInfo) != len(trees) {
				return nil, fmt.Errorf("invalid xgboost model: tree_info length %d != num_trees %d", len(modelPayload.TreeInfo), len(trees))
			}
			copy(treeInfo, modelPayload.TreeInfo)
		} else {
			for i := range treeInfo {
				treeInfo[i] = int32(i % outputGroups)
			}
		}
		for i, g := range treeInfo {
			if g < 0 || int(g) >= outputGroups {
				return nil, fmt.Errorf("invalid xgboost model: tree_info[%d]=%d out of range [0,%d)", i, g, outputGroups)
			}
		}

		indptr, err := normalizeIterationIndptr([]int64(modelPayload.IterationIndptr), len(trees), treeInfo, numParallelTree)
		if err != nil {
			return nil, err
		}

		var weightDrop []float32
		rawWeights := []float32(modelPayload.WeightDrop)
		if len(rawWeights) == 0 {
			rawWeights = []float32(payload.WeightDrop)
		}
		if len(rawWeights) == 0 {
			rawWeights = []float32(booster.WeightDrop)
		}
		if len(rawWeights) > 0 {
			if len(rawWeights) > len(trees) {
				return nil, fmt.Errorf("invalid xgboost model: weight_drop length %d > num_trees %d", len(rawWeights), len(trees))
			}
			weightDrop = make([]float32, len(trees))
			for i := range weightDrop {
				weightDrop[i] = 1
			}
			copy(weightDrop, rawWeights)
		}

		m.BoosterName = "gbtree"
		if booster.Name == "dart" || len(weightDrop) > 0 {
			m.BoosterName = "dart"
		}
		m.Trees = trees
		m.TreeInfo = treeInfo
		m.IterationIndptr = indptr
		m.WeightDrop = weightDrop
		m.NumParallelTree = numParallelTree

	case "gblinear":
		modelPayload := booster.Model
		if modelPayload == nil {
			return nil, fmt.Errorf("invalid xgboost gblinear model: missing model")
		}
		weights := []float32(modelPayload.Weights)
		want := (numFeature + 1) * outputGroups
		if len(weights) != want {
			return nil, fmt.Errorf("invalid xgboost gblinear model: weights length %d != (num_feature+1)*output_groups=%d", len(weights), want)
		}
		m.BoosterName = "gblinear"
		m.Weights = append([]float32(nil), weights...)

	default:
		return nil, fmt.Errorf("unsupported xgboost gradient_booster %q", booster.Name)
	}

	if m.BoosterName != "gblinear" && bestIteration >= 0 && bestIteration >= m.NumIterations() {
		return nil, fmt.Errorf("invalid xgboost model: best_iteration=%d out of range [0,%d)", bestIteration, m.NumIterations())
	}
	return m, nil
}

func normalizeIterationIndptr(raw []int64, numTrees int, treeInfo []int32, numParallelTree int) ([]int32, error) {
	if len(raw) > 0 {
		indptr := make([]int32, len(raw))
		for i, v := range raw {
			if v < 0 || v > int64(numTrees) {
				return nil, fmt.Errorf("invalid xgboost model: iteration_indptr[%d]=%d out of range [0,%d]", i, v, numTrees)
			}
			indptr[i] = int32(v)
		}
		if len(indptr) < 2 || indptr[0] != 0 {
			return nil, fmt.Errorf("invalid xgboost model: iteration_indptr must start at 0 and have at least 2 entries")
		}
		for i := 1; i < len(indptr); i++ {
			if indptr[i] < indptr[i-1] {
				return nil, fmt.Errorf("invalid xgboost model: iteration_indptr is not monotonic")
			}
		}
		if int(indptr[len(indptr)-1]) != numTrees {
			return nil, fmt.Errorf("invalid xgboost model: iteration_indptr last=%d != num_trees=%d", indptr[len(indptr)-1], numTrees)
		}
		return indptr, nil
	}

	// Older JSON models may omit iteration_indptr. Derive it the same way as
	// XGBoost's GBTreeModel::MakeIndptr.
	nGroups := 1
	for _, g := range treeInfo {
		if int(g)+1 > nGroups {
			nGroups = int(g) + 1
		}
	}
	layerTrees := nGroups * numParallelTree
	if layerTrees <= 0 {
		return nil, fmt.Errorf("invalid xgboost model: cannot derive iteration_indptr (layer trees=%d)", layerTrees)
	}
	if numTrees%layerTrees != 0 {
		return nil, fmt.Errorf("invalid xgboost model: num_trees=%d is not divisible by layer trees=%d", numTrees, layerTrees)
	}
	layers := numTrees / layerTrees
	indptr := make([]int32, layers+1)
	for i := 1; i <= layers; i++ {
		indptr[i] = int32(i * layerTrees)
	}
	return indptr, nil
}

func treeFromWire(w wireTree, numFeature int) (*Tree, error) {
	n := len(w.LeftChildren)
	if n == 0 {
		return nil, fmt.Errorf("tree has no nodes")
	}
	if numNodes, ok, err := optionalParamIntFromMap(w.TreeParam, "num_nodes"); err != nil {
		return nil, err
	} else if ok && numNodes != n {
		return nil, fmt.Errorf("tree_param.num_nodes=%d != num_nodes %d", numNodes, n)
	}
	if numRoots, ok, err := optionalParamIntFromMap(w.TreeParam, "num_roots"); err != nil {
		return nil, err
	} else if ok && numRoots != 1 {
		return nil, fmt.Errorf("support only trees with 1 root (got %d)", numRoots)
	}
	if len(w.RightChildren) != n {
		return nil, fmt.Errorf("right_children length %d != left_children length %d", len(w.RightChildren), n)
	}
	if len(w.SplitConditions) != n {
		return nil, fmt.Errorf("split_conditions length %d != num_nodes %d", len(w.SplitConditions), n)
	}
	if len(w.SplitIndices) > 0 && len(w.SplitIndices) != n {
		return nil, fmt.Errorf("split_indices length %d != num_nodes %d", len(w.SplitIndices), n)
	}
	if len(w.DefaultLeft) > 0 && len(w.DefaultLeft) != n {
		return nil, fmt.Errorf("default_left length %d != num_nodes %d", len(w.DefaultLeft), n)
	}
	if len(w.SplitType) > 0 && len(w.SplitType) != n {
		return nil, fmt.Errorf("split_type length %d != num_nodes %d", len(w.SplitType), n)
	}
	if l := w.SumHessian.decodedLen(); l > 0 && l != n {
		return nil, fmt.Errorf("sum_hessian length %d != num_nodes %d", l, n)
	}
	if l := w.LossChanges.decodedLen(); l > 0 && l != n {
		return nil, fmt.Errorf("loss_changes length %d != num_nodes %d", l, n)
	}
	sizeLeaf := 1
	if n, ok, err := optionalParamIntFromMap(w.TreeParam, "size_leaf_vector"); err != nil {
		return nil, err
	} else if ok && n > 1 {
		sizeLeaf = n
	} else if ok && n < 0 {
		return nil, fmt.Errorf("invalid tree_param.size_leaf_vector=%d", n)
	}
	isVectorLeaf := sizeLeaf > 1
	if !isVectorLeaf && len(w.LeafWeights) > 0 {
		return nil, fmt.Errorf("leaf_weights requires size_leaf_vector > 1 (got %d)", sizeLeaf)
	}
	numDeleted := 0
	hasNumDeleted := false
	if v, ok, err := optionalParamIntFromMap(w.TreeParam, "num_deleted"); err != nil {
		return nil, err
	} else if ok {
		hasNumDeleted = true
		if v < 0 || v > n {
			return nil, fmt.Errorf("invalid tree_param.num_deleted=%d for num_nodes=%d", v, n)
		}
		numDeleted = v
	}

	hasCategorical := len(w.CategoriesNodes) > 0 || len(w.CategoriesSegments) > 0 ||
		len(w.CategoriesSizes) > 0 || len(w.Categories) > 0
	for i, st := range w.SplitType {
		switch st {
		case 0:
		case 1:
			hasCategorical = true
		default:
			return nil, fmt.Errorf("node %d has unsupported split_type=%d", i, st)
		}
	}

	t := &Tree{
		Left:        []int32(w.LeftChildren),
		Right:       []int32(w.RightChildren),
		SplitIndex:  make([]uint32, n),
		Value:       []float32(w.SplitConditions),
		DefaultLeft: make([]bool, n),
	}
	if hasCategorical {
		t.SplitType = make([]uint8, n)
		t.CatStart = make([]int32, n)
		t.CatEnd = make([]int32, n)
	}
	actualDeleted := 0
	for i := 0; i < n; i++ {
		if i < len(w.SplitIndices) {
			idx := w.SplitIndices[i]
			if idx < 0 || idx > 0xffffffff {
				return nil, fmt.Errorf("node %d has invalid split feature index %d", i, idx)
			}
			t.SplitIndex[i] = uint32(idx)
		}
		if i < len(w.DefaultLeft) {
			switch w.DefaultLeft[i] {
			case 0:
				t.DefaultLeft[i] = false
			case 1:
				t.DefaultLeft[i] = true
			default:
				return nil, fmt.Errorf("node %d has invalid default_left=%d", i, w.DefaultLeft[i])
			}
		}
		if hasCategorical && i < len(w.SplitType) {
			t.SplitType[i] = uint8(w.SplitType[i])
		}
		if t.isDeleted(i) {
			actualDeleted++
			continue
		}
		if t.Left[i] != -1 {
			if t.Left[i] < 0 || int(t.Left[i]) >= n {
				return nil, fmt.Errorf("node %d has invalid left child %d", i, t.Left[i])
			}
			if t.Right[i] < 0 || int(t.Right[i]) >= n {
				return nil, fmt.Errorf("node %d has invalid right child %d", i, t.Right[i])
			}
			if i >= len(w.SplitIndices) {
				return nil, fmt.Errorf("node %d is internal but split_indices is missing", i)
			}
			if int(t.SplitIndex[i]) >= numFeature {
				return nil, fmt.Errorf("node %d split feature %d >= num_feature %d", i, t.SplitIndex[i], numFeature)
			}
		}
	}
	if hasNumDeleted && actualDeleted != numDeleted {
		return nil, fmt.Errorf("tree_param.num_deleted=%d != detected deleted nodes %d", numDeleted, actualDeleted)
	}

	// Categorical split storage (CSR-style in XGBoost's JSON).
	if hasCategorical && (len(w.CategoriesNodes) > 0 || len(w.CategoriesSegments) > 0 || len(w.CategoriesSizes) > 0 || len(w.Categories) > 0) {
		if len(w.CategoriesNodes) != len(w.CategoriesSegments) || len(w.CategoriesNodes) != len(w.CategoriesSizes) {
			return nil, fmt.Errorf("inconsistent categorical arrays lengths: nodes=%d segments=%d sizes=%d",
				len(w.CategoriesNodes), len(w.CategoriesSegments), len(w.CategoriesSizes))
		}
		flat := make([]int32, 0, len(w.Categories))
		segmentsSorted := true
		for k, nodeRaw := range w.CategoriesNodes {
			if nodeRaw < 0 || int(nodeRaw) >= n {
				return nil, fmt.Errorf("categorical node id %d out of range", nodeRaw)
			}
			node := int(nodeRaw)
			if t.SplitType[node] != 1 {
				return nil, fmt.Errorf("node %d has categories but split_type=%d", node, t.SplitType[node])
			}
			beg := w.CategoriesSegments[k]
			size := w.CategoriesSizes[k]
			if beg < 0 || size <= 0 || beg+size > int64(len(w.Categories)) {
				return nil, fmt.Errorf("invalid categories segment for node %d: begin=%d size=%d total=%d", node, beg, size, len(w.Categories))
			}
			vals := []int32(w.Categories[beg : beg+size])
			for _, c := range vals {
				if c < 0 || c >= 16777216 {
					return nil, fmt.Errorf("node %d has invalid category %d", node, c)
				}
			}
			if !sort.SliceIsSorted(vals, func(i, j int) bool { return vals[i] < vals[j] }) {
				segmentsSorted = false
			}
			start := int32(len(flat))
			if segmentsSorted {
				flat = append(flat, vals...)
			} else {
				copied := append([]int32(nil), vals...)
				sort.Slice(copied, func(i, j int) bool { return copied[i] < copied[j] })
				flat = append(flat, copied...)
			}
			t.CatStart[node] = start
			t.CatEnd[node] = int32(len(flat))
		}
		if segmentsSorted {
			// Reuse XGBoost's already-sorted flat category storage when
			// possible (single allocation instead of two).
			t.Categories = flat
		} else {
			t.Categories = flat
		}
	}
	if hasCategorical {
		for i := 0; i < n; i++ {
			if t.SplitType[i] == 1 && t.Left[i] != -1 && t.CatStart[i] == t.CatEnd[i] {
				return nil, fmt.Errorf("categorical node %d has empty category set", i)
			}
		}
	}

	if l := w.SumHessian.decodedLen(); l > 0 {
		t.SumHessian = w.SumHessian.values
	}
	if l := w.LossChanges.decodedLen(); l > 0 {
		t.LossChanges = w.LossChanges.values
	}
	if isVectorLeaf {
		nLeaves := 0
		for i := 0; i < n; i++ {
			if !t.isDeleted(i) && t.Left[i] == -1 {
				nLeaves++
			}
		}
		leafValues := make([]float32, n*sizeLeaf)
		switch {
		case len(w.LeafWeights) > 0:
			if len(w.LeafWeights) != nLeaves*sizeLeaf {
				return nil, fmt.Errorf("leaf_weights length %d != num_leaves*size_leaf_vector=%d", len(w.LeafWeights), nLeaves*sizeLeaf)
			}
			for i := 0; i < n; i++ {
				if t.isDeleted(i) || t.Left[i] != -1 {
					continue
				}
				leafIdx := int(t.Right[i])
				if leafIdx < 0 || leafIdx >= nLeaves {
					return nil, fmt.Errorf("leaf node %d has invalid leaf mapping %d", i, leafIdx)
				}
				copy(leafValues[i*sizeLeaf:(i+1)*sizeLeaf], w.LeafWeights[leafIdx*sizeLeaf:(leafIdx+1)*sizeLeaf])
			}
		default:
			baseWeights, err := w.BaseWeights.decode()
			if err != nil {
				return nil, fmt.Errorf("base_weights: %w", err)
			}
			if len(baseWeights) == 0 {
				return nil, fmt.Errorf("vector-leaf tree is missing leaf_weights/base_weights")
			}
			if len(baseWeights) != n*sizeLeaf {
				return nil, fmt.Errorf("base_weights length %d != num_nodes*size_leaf_vector=%d", len(baseWeights), n*sizeLeaf)
			}
			for i := 0; i < n; i++ {
				if !t.isDeleted(i) && t.Left[i] == -1 {
					copy(leafValues[i*sizeLeaf:(i+1)*sizeLeaf], baseWeights[i*sizeLeaf:(i+1)*sizeLeaf])
				}
			}
		}
		t.LeafVectorSize = sizeLeaf
		t.LeafValues = leafValues
	}

	if err := validateTreeGraph(t); err != nil {
		return nil, err
	}
	return t, nil
}

// validateTreeGraph verifies that every node reachable from the root is
// valid and that the graph is acyclic.
func validateTreeGraph(t *Tree) error {
	n := len(t.Left)
	state := make([]uint8, n) // 0=unseen, 1=in stack, 2=done
	var visit func(int) error
	visit = func(i int) error {
		if i < 0 || i >= n {
			return fmt.Errorf("child node %d out of range", i)
		}
		if t.isDeleted(i) {
			return fmt.Errorf("deleted node %d is reachable from root", i)
		}
		switch state[i] {
		case 1:
			return fmt.Errorf("cycle detected at node %d", i)
		case 2:
			return nil
		}
		state[i] = 1
		if t.Left[i] != -1 {
			if err := visit(int(t.Left[i])); err != nil {
				return err
			}
			if err := visit(int(t.Right[i])); err != nil {
				return err
			}
		}
		state[i] = 2
		return nil
	}
	return visit(0)
}

func rawScalarString(raw json.RawMessage) string {
	s := strings.TrimSpace(string(raw))
	if s == "" || s == "null" {
		return ""
	}
	if strings.HasPrefix(s, "\"") {
		var v string
		if err := json.Unmarshal(raw, &v); err == nil {
			return v
		}
	}
	return s
}

func requiredParamInt(params map[string]json.RawMessage, key string) (int, error) {
	v, ok := params[key]
	if !ok {
		return 0, fmt.Errorf("invalid xgboost model: missing %s", key)
	}
	return parseIntScalar(rawScalarString(v))
}

func optionalParamInt(params map[string]json.RawMessage, key string, def int) int {
	n, ok, err := optionalParamIntFromMap(params, key)
	if err != nil || !ok {
		return def
	}
	return n
}

func optionalParamIntFromMap(params map[string]json.RawMessage, key string) (int, bool, error) {
	v, ok := params[key]
	if !ok {
		return 0, false, nil
	}
	s := strings.TrimSpace(rawScalarString(v))
	if s == "" {
		return 0, false, nil
	}
	n, err := parseIntScalar(s)
	if err != nil {
		return 0, false, fmt.Errorf("invalid xgboost model parameter %s=%q: %w", key, s, err)
	}
	return n, true, nil
}

func parseIntScalar(s string) (int, error) {
	s = strings.TrimSpace(s)
	if n, err := strconv.Atoi(s); err == nil {
		return n, nil
	}
	f, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0, err
	}
	return int(f), nil
}

func parseFloatListRaw(raw json.RawMessage) ([]float32, error) {
	s := strings.TrimSpace(string(raw))
	if s == "" || s == "null" {
		return nil, fmt.Errorf("empty value")
	}
	if strings.HasPrefix(s, "\"") {
		var str string
		if err := json.Unmarshal(raw, &str); err != nil {
			return nil, err
		}
		return parseFloatListString(str)
	}
	if strings.HasPrefix(s, "[") {
		var items []json.RawMessage
		if err := json.Unmarshal(raw, &items); err != nil {
			// UBJSON parameters may carry the raw ParamArray text "[1E-1,5E-1]"
			// without quotes; fall back to the string parser.
			return parseFloatListString(s)
		}
		out := make([]float32, 0, len(items))
		for _, item := range items {
			vals, err := parseFloatListRaw(item)
			if err != nil {
				return nil, err
			}
			out = append(out, vals...)
		}
		return out, nil
	}
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return nil, err
	}
	return []float32{float32(v)}, nil
}

func objectiveAlphasFromWire(obj wireObjective) ([]float32, error) {
	switch strings.TrimSpace(obj.Name) {
	case "reg:quantileerror":
		return parseObjectiveAlphaParam("quantile_loss_param", obj.QuantileLossParam, "quantile_alpha")
	case "reg:expectileerror":
		return parseObjectiveAlphaParam("expectile_loss_param", obj.ExpectileLossParam, "expectile_alpha")
	}
	return nil, nil
}

func parseObjectiveAlphaParam(paramName string, params map[string]json.RawMessage, key string) ([]float32, error) {
	if len(params) == 0 {
		return nil, fmt.Errorf("invalid xgboost model: objective requires %s", paramName)
	}
	raw, ok := params[key]
	if !ok {
		return nil, fmt.Errorf("invalid xgboost model: %s is missing %s", paramName, key)
	}
	alphas, err := parseFloatListRaw(raw)
	if err != nil {
		return nil, fmt.Errorf("invalid xgboost objective %s.%s: %w", paramName, key, err)
	}
	return alphas, nil
}

func parseFloatListString(s string) ([]float32, error) {
	s = strings.TrimSpace(s)
	if len(s) >= 2 && s[0] == '[' && s[len(s)-1] == ']' {
		s = s[1 : len(s)-1]
	}
	s = strings.TrimSpace(s)
	if s == "" {
		return nil, fmt.Errorf("empty float list")
	}
	fields := strings.FieldsFunc(s, func(r rune) bool {
		return r == ',' || unicode.IsSpace(r)
	})
	out := make([]float32, 0, len(fields))
	for _, f := range fields {
		if f == "" {
			continue
		}
		v, err := strconv.ParseFloat(f, 32)
		if err != nil {
			return nil, fmt.Errorf("invalid float %q: %w", f, err)
		}
		out = append(out, float32(v))
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("empty float list")
	}
	return out, nil
}

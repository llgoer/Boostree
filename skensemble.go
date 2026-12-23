package boostree

import (
	"fmt"
	"math"
	"sync"

	"github.com/llgoer/boostree/internal/pickle"
)

// skNode is a compiled scikit-learn tree node.
type skNode struct {
	left, right int32
	feature     int32
	threshold   float64
	missingLeft bool
	splitKind   int8 // 0 numeric, 1 categorical bitset, 2 categorical hash
	catBitset   [8]uint32
	hashSeed    uint32
}

// skTree is a compiled, immutable scikit-learn tree.
type skTree struct {
	nodes        []skNode
	values       []float64
	nOutputs     int
	nClasses     []int
	maxClasses   int
	valueStride  int
	scale        float64
	float32Input bool
	nLeaves      int
}

func compileSkTree(src *pickle.SklearnTree, scale float64, float32Input bool) (skTree, error) {
	t := skTree{
		scale:        scale,
		float32Input: float32Input,
		nOutputs:     src.NOutputs,
		nClasses:     append([]int(nil), src.Classes...),
		values:       append([]float64(nil), src.Values...),
		valueStride:  src.ValueStride,
	}
	if t.nOutputs <= 0 {
		t.nOutputs = 1
	}
	if t.valueStride <= 0 {
		t.valueStride = 1
	}
	maxClasses := 0
	for _, c := range t.nClasses {
		if c > maxClasses {
			maxClasses = c
		}
	}
	if len(src.ValuesShape) >= 3 && src.ValuesShape[2] > maxClasses {
		maxClasses = src.ValuesShape[2]
	}
	if maxClasses <= 0 {
		maxClasses = 1
	}
	t.maxClasses = maxClasses
	if len(t.values) < src.NNodes*t.valueStride {
		return t, fmt.Errorf("tree values shorter than expected")
	}
	t.nodes = make([]skNode, src.NNodes)
	for i := 0; i < src.NNodes; i++ {
		n := &src.Nodes[i]
		if n.LeftChild < 0 {
			t.nodes[i] = skNode{left: -1, right: -1}
			t.nLeaves++
			continue
		}
		if n.LeftChild >= src.NNodes || n.RightChild >= src.NNodes {
			return t, fmt.Errorf("tree node %d has out-of-range children (%d, %d)", i, n.LeftChild, n.RightChild)
		}
		if n.Feature < 0 || (src.NFeatures > 0 && n.Feature >= src.NFeatures) {
			return t, fmt.Errorf("tree node %d has invalid feature %d", i, n.Feature)
		}
		kind := n.SplitKind
		if kind < 0 {
			kind = 0
		}
		if kind > 2 {
			return t, fmt.Errorf("tree node %d has unsupported split_kind %d", i, kind)
		}
		t.nodes[i] = skNode{
			left:        int32(n.LeftChild),
			right:       int32(n.RightChild),
			feature:     int32(n.Feature),
			threshold:   n.Threshold,
			missingLeft: n.MissingGoToLeft,
			splitKind:   kind,
			catBitset:   n.LeftCatBitset,
			hashSeed:    n.LeftCatBitset[0],
		}
	}
	if src.NNodes == 0 {
		return t, fmt.Errorf("tree has no nodes")
	}
	if err := validateTreeGraph(t.nodes); err != nil {
		return t, err
	}
	return t, nil
}

func validateTreeGraph(nodes []skNode) error {
	// 0=unvisited, 1=visiting, 2=done
	state := make([]uint8, len(nodes))
	var stack []int32
	var idx []int32
	stack = append(stack, 0)
	idx = append(idx, 0)
	state[0] = 1
	for len(stack) > 0 {
		top := len(stack) - 1
		nodeIdx := stack[top]
		step := idx[top]
		n := nodes[nodeIdx]
		if n.left < 0 {
			state[nodeIdx] = 2
			stack = stack[:top]
			idx = idx[:top]
			continue
		}
		if step == 0 {
			idx[top] = 1
			child := n.left
			if state[child] == 1 {
				return fmt.Errorf("tree contains a cycle at node %d", child)
			}
			if state[child] == 0 {
				state[child] = 1
				stack = append(stack, child)
				idx = append(idx, 0)
			}
			continue
		}
		if step == 1 {
			idx[top] = 2
			child := n.right
			if state[child] == 1 {
				return fmt.Errorf("tree contains a cycle at node %d", child)
			}
			if state[child] == 0 {
				state[child] = 1
				stack = append(stack, child)
				idx = append(idx, 0)
			}
			continue
		}
		state[nodeIdx] = 2
		stack = stack[:top]
		idx = idx[:top]
	}
	return nil
}

func mixUint32(x uint32) uint32 {
	x ^= x >> 16
	x *= 0x7feb352d
	x ^= x >> 15
	x *= 0x846ca68b
	x ^= x >> 16
	return x
}

func (t *skTree) predictLeaf(fvals []float64) int {
	if len(t.nodes) == 0 {
		return 0
	}
	nodeIdx := int32(0)
	for {
		n := &t.nodes[nodeIdx]
		if n.left < 0 {
			return int(nodeIdx)
		}
		if int(n.feature) >= len(fvals) {
			return int(nodeIdx)
		}
		v := fvals[n.feature]
		if t.float32Input {
			v = float64(float32(v))
		}
		left := false
		if math.IsNaN(v) {
			left = n.missingLeft
		} else {
			switch n.splitKind {
			case 0:
				left = v <= n.threshold
			case 1:
				cat := uint8(int32(v))
				left = (n.catBitset[cat/32]>>(cat%32))&1 != 0
			case 2:
				left = mixUint32(n.hashSeed^uint32(int32(v)))&1 != 0
			default:
				left = false
			}
		}
		if left {
			nodeIdx = n.left
		} else {
			nodeIdx = n.right
		}
	}
}

func (t *skTree) leafLinear(leaf, linear int) float64 {
	if len(t.values) == 0 {
		return 0
	}
	idx := leaf*t.valueStride + linear
	if idx < 0 || idx >= len(t.values) {
		return 0
	}
	return t.values[idx] * t.scale
}

func (t *skTree) leafScalar(leaf, output int) float64 {
	if t.maxClasses <= 0 {
		return t.leafLinear(leaf, output)
	}
	return t.leafLinear(leaf, output*t.maxClasses)
}

func (t *skTree) leafClass(leaf, output, class int) float64 {
	return t.leafLinear(leaf, output*t.maxClasses+class)
}

func (t *skTree) numLeaves() int { return t.nLeaves }

type skModelKind int

const (
	skKindGBDT skModelKind = iota
	skKindHGB
	skKindForestClassifier
	skKindForestRegressor
	skKindDecisionTreeClassifier
	skKindDecisionTreeRegressor
)

type skPreprocessor struct {
	features   []int
	categories [][]float64
	pipeline   *skPipelinePreprocessor
}

// skPipelinePreprocessor corresponds to a pickled ColumnTransformer used by
// HistGradientBoosting: categorical columns are ordinal-encoded and output
// columns follow the transformer output order (often categorical first).
type skPipelinePreprocessor struct {
	categories     [][]float64
	outputSource   []int
	outputIsCat    []bool
	outputCatIndex []int
}

func (p *skPreprocessor) applyPipeline(fvals []float64, scratch []float64) []float64 {
	pl := p.pipeline
	if pl == nil {
		return p.apply(fvals, scratch)
	}
	for outIdx, src := range pl.outputSource {
		var v float64
		if src < 0 || src >= len(fvals) {
			v = math.NaN()
		} else if outIdx < len(pl.outputIsCat) && pl.outputIsCat[outIdx] {
			catIdx := 0
			if outIdx < len(pl.outputCatIndex) {
				catIdx = pl.outputCatIndex[outIdx]
			}
			raw := fvals[src]
			if math.IsNaN(raw) || catIdx < 0 || catIdx >= len(pl.categories) {
				v = math.NaN()
			} else {
				v = math.NaN()
				for i, cat := range pl.categories[catIdx] {
					if raw == cat {
						v = float64(i)
						break
					}
				}
			}
		} else {
			v = fvals[src]
		}
		scratch[outIdx] = v
	}
	return scratch
}

func (p *skPreprocessor) outputLen() int {
	if p == nil {
		return 0
	}
	if p.pipeline != nil {
		return len(p.pipeline.outputSource)
	}
	return 0
}

// apply copies fvals into scratch and maps raw categorical values to ordinal
// indices using the pickled OrdinalEncoder categories. Unknown categories map
// to NaN, matching sklearn's OrdinalEncoder(handle_unknown="use_encoded_value",
// unknown_value=np.nan).
func (p *skPreprocessor) apply(fvals []float64, scratch []float64) []float64 {
	if p == nil || len(p.features) == 0 {
		return fvals
	}
	copy(scratch, fvals)
	for i, feat := range p.features {
		if feat < 0 || feat >= len(scratch) {
			continue
		}
		if i >= len(p.categories) {
			continue
		}
		v := fvals[feat]
		if math.IsNaN(v) {
			scratch[feat] = math.NaN()
			continue
		}
		found := false
		for idx, cat := range p.categories[i] {
			if v == cat {
				scratch[feat] = float64(idx)
				found = true
				break
			}
		}
		if !found {
			scratch[feat] = math.NaN()
		}
	}
	return scratch
}

// hgbTree is a compiled HistGradientBoosting TreePredictor.
type hgbTree struct {
	nodes         []skHGBNode
	rawCatBitsets [][8]uint32
	nLeaves       int
}

type skHGBNode struct {
	value         float64
	feature       int32
	threshold     float64
	missingLeft   bool
	left, right   int32
	isLeaf        bool
	isCategorical bool
	bitsetIdx     int32
}

func (t *hgbTree) predictLeaf(fvals []float64, knownCatBitsets [][8]uint32) int {
	if len(t.nodes) == 0 {
		return 0
	}
	nodeIdx := int32(0)
	for {
		n := &t.nodes[nodeIdx]
		if n.isLeaf {
			return int(nodeIdx)
		}
		if int(n.feature) >= len(fvals) {
			return int(nodeIdx)
		}
		v := fvals[n.feature]
		left := false
		if math.IsNaN(v) {
			left = n.missingLeft
		} else if n.isCategorical {
			cat := uint8(int32(v))
			if int(n.bitsetIdx) >= 0 && int(n.bitsetIdx) < len(t.rawCatBitsets) {
				left = (t.rawCatBitsets[n.bitsetIdx][cat/32]>>(cat%32))&1 != 0
			}
			if !left {
				known := false
				if int(n.feature) < len(knownCatBitsets) {
					known = (knownCatBitsets[n.feature][cat/32]>>(cat%32))&1 != 0
				}
				if !known {
					left = n.missingLeft
				}
			}
		} else {
			left = v <= n.threshold
		}
		if left {
			nodeIdx = n.left
		} else {
			nodeIdx = n.right
		}
	}
}

func (t *hgbTree) leafValue(leaf int) float64 {
	if leaf < 0 || leaf >= len(t.nodes) {
		return 0
	}
	return t.nodes[leaf].value
}

type skEnsemble struct {
	kind            skModelKind
	trees           []skTree
	hgbTrees        []hgbTree
	hgbKnownCatBits [][8]uint32
	nEstimators     int
	nGroups         int
	nFeatures       int
	nOutputs        int
	nClasses        []int
	name            string
	baseMargin      []float64
	baseline        []float64
	preprocessor    *skPreprocessor
	// forest/decision-tree classifier offsets per output
	classOffsets []int
	// leaf index layout
	leafGroups  int
	scratchPool sync.Pool
}

func newSkEnsemble(kind skModelKind) *skEnsemble {
	e := &skEnsemble{kind: kind}
	e.scratchPool.New = func() any { return make([]float64, 0) }
	return e
}

func (e *skEnsemble) NEstimators() int      { return e.nEstimators }
func (e *skEnsemble) NRawOutputGroups() int { return e.nGroups }
func (e *skEnsemble) NFeatures() int        { return e.nFeatures }
func (e *skEnsemble) Name() string          { return e.name }
func (e *skEnsemble) adjustNEstimators(n int) int {
	if n <= 0 || n > e.nEstimators {
		return e.nEstimators
	}
	return n
}

func (e *skEnsemble) NLeaves() []int {
	out := make([]int, e.nGroups*e.nEstimators)
	for i := 0; i < e.nEstimators; i++ {
		for g := 0; g < e.nGroups; g++ {
			tIdx := e.treeIndex(i, g)
			if e.kind == skKindHGB {
				if tIdx >= 0 && tIdx < len(e.hgbTrees) {
					out[g*e.nEstimators+i] = e.hgbTrees[tIdx].nLeaves
				}
				continue
			}
			if tIdx >= 0 && tIdx < len(e.trees) {
				out[g*e.nEstimators+i] = e.trees[tIdx].numLeaves()
			}
		}
	}
	return out
}

func (e *skEnsemble) treeIndex(estimator, group int) int {
	switch e.kind {
	case skKindGBDT, skKindHGB:
		if e.nGroups <= 0 {
			return estimator
		}
		return estimator*e.nGroups + group
	default:
		return estimator
	}
}

func (e *skEnsemble) resetFVals(fvals []float64) {
	for i := range fvals {
		fvals[i] = 0.0
	}
}

func (e *skEnsemble) getScratch(n int) []float64 {
	if e.preprocessor == nil {
		return nil
	}
	if e.preprocessor.pipeline == nil && len(e.preprocessor.features) == 0 {
		return nil
	}
	v := e.scratchPool.Get().([]float64)
	if cap(v) < n {
		v = make([]float64, n)
	} else {
		v = v[:n]
	}
	return v
}

func (e *skEnsemble) putScratch(v []float64) {
	if v != nil {
		e.scratchPool.Put(v)
	}
}

func (e *skEnsemble) prepareRow(fvals []float64) ([]float64, []float64) {
	if e.preprocessor == nil {
		return fvals, nil
	}
	if e.preprocessor.pipeline != nil {
		n := len(e.preprocessor.pipeline.outputSource)
		scratch := e.getScratch(n)
		return e.preprocessor.applyPipeline(fvals, scratch), scratch
	}
	if len(e.preprocessor.features) == 0 {
		return fvals, nil
	}
	scratch := e.getScratch(len(fvals))
	return e.preprocessor.apply(fvals, scratch), scratch
}

func (e *skEnsemble) predictInner(fvals []float64, nEstimators int, predictions []float64, startIndex int) {
	for k := 0; k < e.nGroups; k++ {
		predictions[startIndex+k] = 0
	}
	row, scratch := e.prepareRow(fvals)
	defer e.putScratch(scratch)

	switch e.kind {
	case skKindGBDT:
		for k := 0; k < e.nGroups; k++ {
			if k < len(e.baseMargin) {
				predictions[startIndex+k] = e.baseMargin[k]
			}
		}
		for i := 0; i < nEstimators; i++ {
			base := i * e.nGroups
			for k := 0; k < e.nGroups; k++ {
				idx := base + k
				if idx >= len(e.trees) {
					continue
				}
				leaf := e.trees[idx].predictLeaf(row)
				predictions[startIndex+k] += e.trees[idx].leafScalar(leaf, 0)
			}
		}
	case skKindHGB:
		for k := 0; k < e.nGroups; k++ {
			if k < len(e.baseline) {
				predictions[startIndex+k] = e.baseline[k]
			}
		}
		for i := 0; i < nEstimators; i++ {
			for k := 0; k < e.nGroups; k++ {
				idx := i*e.nGroups + k
				if idx >= len(e.hgbTrees) {
					continue
				}
				leaf := e.hgbTrees[idx].predictLeaf(row, e.hgbKnownCatBits)
				predictions[startIndex+k] += e.hgbTrees[idx].leafValue(leaf)
			}
		}
	case skKindForestRegressor, skKindDecisionTreeRegressor:
		for i := 0; i < nEstimators; i++ {
			tree := &e.trees[i]
			leaf := tree.predictLeaf(row)
			for out := 0; out < e.nGroups; out++ {
				predictions[startIndex+out] += tree.leafScalar(leaf, out)
			}
		}
		if e.kind == skKindForestRegressor && nEstimators > 0 {
			inv := 1.0 / float64(nEstimators)
			for out := 0; out < e.nGroups; out++ {
				predictions[startIndex+out] *= inv
			}
		}
	case skKindForestClassifier, skKindDecisionTreeClassifier:
		for i := 0; i < nEstimators; i++ {
			tree := &e.trees[i]
			leaf := tree.predictLeaf(row)
			for outIdx, nCls := range e.nClasses {
				offset := 0
				if outIdx < len(e.classOffsets) {
					offset = e.classOffsets[outIdx]
				}
				for c := 0; c < nCls; c++ {
					predictions[startIndex+offset+c] += tree.leafClass(leaf, outIdx, c)
				}
			}
		}
		if e.kind == skKindForestClassifier && nEstimators > 0 {
			inv := 1.0 / float64(nEstimators)
			for k := 0; k < e.nGroups; k++ {
				predictions[startIndex+k] *= inv
			}
		}
	}
}

func (e *skEnsemble) predictLeafIndicesInner(fvals []float64, nEstimators int, predictions []float64, startIndex int) {
	row, scratch := e.prepareRow(fvals)
	defer e.putScratch(scratch)
	for k := 0; k < e.nGroups; k++ {
		for i := 0; i < nEstimators; i++ {
			tIdx := e.treeIndex(i, k)
			if e.kind == skKindHGB {
				if tIdx >= 0 && tIdx < len(e.hgbTrees) {
					leaf := e.hgbTrees[tIdx].predictLeaf(row, e.hgbKnownCatBits)
					predictions[startIndex+k*nEstimators+i] = float64(leaf)
				} else {
					predictions[startIndex+k*nEstimators+i] = 0
				}
				continue
			}
			if tIdx < 0 || tIdx >= len(e.trees) {
				predictions[startIndex+k*nEstimators+i] = 0
				continue
			}
			leaf := e.trees[tIdx].predictLeaf(row)
			predictions[startIndex+k*nEstimators+i] = float64(leaf)
		}
	}
}

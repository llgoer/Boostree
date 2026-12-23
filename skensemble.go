package boostree

import (
	"fmt"
	"math"
	"sync"

	"github.com/llgoer/boostree/internal/pickle"
)

// skNode is a compiled scikit-learn tree node. Numeric trees only touch
// threshold/left/right/feature/kind; categorical metadata is stored separately
// in skTree.catInfo so the hot node stays compact (24 bytes).
type skNode struct {
	threshold   float64
	left, right int32
	feature     int32
	kind        uint8 // 0 numeric, 1 categorical bitset, 2 categorical hash
	missingLeft bool
}

type skCatInfo struct {
	bitset   [8]uint32
	hashSeed uint32
}

// skTree is a compiled, immutable scikit-learn tree.
type skTree struct {
	nodes        []skNode
	catInfo      []skCatInfo
	values       []float64
	nOutputs     int
	nClasses     []int
	maxClasses   int
	valueStride  int
	float32Input bool
	fastScalar   bool
	nLeaves      int
}

func compileSkTree(src *pickle.SklearnTree, scale float64, float32Input bool) (skTree, error) {
	t := skTree{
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
	if scale != 0 && scale != 1 {
		for i := range t.values {
			t.values[i] *= scale
		}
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
	t.fastScalar = t.nOutputs == 1 && t.maxClasses == 1 && t.valueStride == 1
	t.nodes = make([]skNode, src.NNodes)
	hasCategorical := false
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
		if kind != 0 {
			hasCategorical = true
		}
		t.nodes[i] = skNode{
			threshold:   n.Threshold,
			left:        int32(n.LeftChild),
			right:       int32(n.RightChild),
			feature:     int32(n.Feature),
			kind:        uint8(kind),
			missingLeft: n.MissingGoToLeft,
		}
	}
	if src.NNodes == 0 {
		return t, fmt.Errorf("tree has no nodes")
	}
	if hasCategorical {
		t.catInfo = make([]skCatInfo, src.NNodes)
		for i := 0; i < src.NNodes; i++ {
			if t.nodes[i].left < 0 || t.nodes[i].kind == 0 {
				continue
			}
			n := &src.Nodes[i]
			t.catInfo[i] = skCatInfo{bitset: n.LeftCatBitset, hashSeed: n.LeftCatBitset[0]}
		}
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

// predictLeaf is the NaN-aware traversal path.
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
		v := fvals[n.feature]
		if t.float32Input {
			v = float64(float32(v))
		}
		var left bool
		if math.IsNaN(v) {
			left = n.missingLeft
		} else {
			switch n.kind {
			case 0:
				left = v <= n.threshold
			case 1:
				cat := uint8(int32(v))
				ci := &t.catInfo[nodeIdx]
				left = (ci.bitset[cat/32]>>(cat%32))&1 != 0
			default:
				ci := &t.catInfo[nodeIdx]
				left = mixUint32(ci.hashSeed^uint32(int32(v)))&1 != 0
			}
		}
		if left {
			nodeIdx = n.left
		} else {
			nodeIdx = n.right
		}
	}
}

// predictLeafNoNaN is the fast path when the input row contains no NaN.
func (t *skTree) predictLeafNoNaN(fvals []float64) int {
	if len(t.nodes) == 0 {
		return 0
	}
	nodeIdx := int32(0)
	if len(t.catInfo) == 0 {
		for {
			n := &t.nodes[nodeIdx]
			if n.left < 0 {
				return int(nodeIdx)
			}
			v := fvals[n.feature]
			if t.float32Input {
				v = float64(float32(v))
			}
			if v <= n.threshold {
				nodeIdx = n.left
			} else {
				nodeIdx = n.right
			}
		}
	}
	for {
		n := &t.nodes[nodeIdx]
		if n.left < 0 {
			return int(nodeIdx)
		}
		v := fvals[n.feature]
		if t.float32Input {
			v = float64(float32(v))
		}
		left := false
		switch n.kind {
		case 0:
			left = v <= n.threshold
		case 1:
			cat := uint8(int32(v))
			ci := &t.catInfo[nodeIdx]
			left = (ci.bitset[cat/32]>>(cat%32))&1 != 0
		default:
			ci := &t.catInfo[nodeIdx]
			left = mixUint32(ci.hashSeed^uint32(int32(v)))&1 != 0
		}
		if left {
			nodeIdx = n.left
		} else {
			nodeIdx = n.right
		}
	}
}

// predictLeafNoNaNF32 is the fast path for float32-input models (GBDT, trees,
// forests) when the row contains no NaN. It avoids casting each feature value
// on every node visit: the row is converted to float32 once per row.
func (t *skTree) predictLeafNoNaNF32(fvals []float32) int {
	if len(t.nodes) == 0 {
		return 0
	}
	nodeIdx := int32(0)
	if len(t.catInfo) == 0 {
		for {
			n := &t.nodes[nodeIdx]
			if n.left < 0 {
				return int(nodeIdx)
			}
			if float64(fvals[n.feature]) <= n.threshold {
				nodeIdx = n.left
			} else {
				nodeIdx = n.right
			}
		}
	}
	for {
		n := &t.nodes[nodeIdx]
		if n.left < 0 {
			return int(nodeIdx)
		}
		v := fvals[n.feature]
		left := false
		switch n.kind {
		case 0:
			left = float64(v) <= n.threshold
		case 1:
			cat := uint8(int32(v))
			ci := &t.catInfo[nodeIdx]
			left = (ci.bitset[cat/32]>>(cat%32))&1 != 0
		default:
			ci := &t.catInfo[nodeIdx]
			left = mixUint32(ci.hashSeed^uint32(int32(v)))&1 != 0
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
	return t.values[idx]
}

func (t *skTree) leafScalar(leaf, output int) float64 {
	if t.fastScalar {
		return t.values[leaf]
	}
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

// hgbTree is a compiled HistGradientBoosting TreePredictor.
type hgbTree struct {
	nodes         []skHGBNode
	rawCatBitsets [][8]uint32
	nLeaves       int
}

type skHGBNode struct {
	value         float64
	threshold     float64
	left, right   int32
	feature       int32
	bitsetIdx     int32
	missingLeft   bool
	isCategorical bool
	isLeaf        bool
}

func (t *hgbTree) predictLeaf(fvals []float64, knownCatBitsets [][8]uint32, noNaN bool) int {
	if len(t.nodes) == 0 {
		return 0
	}
	nodeIdx := int32(0)
	for {
		n := &t.nodes[nodeIdx]
		if n.isLeaf {
			return int(nodeIdx)
		}
		v := fvals[n.feature]
		var left bool
		if !noNaN && math.IsNaN(v) {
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

type f32Buf struct {
	data []float32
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
	leafGroups   int
	float32Input bool
	scratchPool  sync.Pool
	row32Pool    sync.Pool
}

func newSkEnsemble(kind skModelKind) *skEnsemble {
	e := &skEnsemble{kind: kind}
	e.scratchPool.New = func() any { return make([]float64, 0) }
	e.row32Pool.New = func() any { return &f32Buf{data: make([]float32, 0, 64)} }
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

func (e *skEnsemble) getRow32(n int) *f32Buf {
	b := e.row32Pool.Get().(*f32Buf)
	if cap(b.data) < n {
		b.data = make([]float32, n)
	} else {
		b.data = b.data[:n]
	}
	return b
}

func (e *skEnsemble) putRow32(b *f32Buf) {
	if b != nil {
		e.row32Pool.Put(b)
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

func rowHasNaN(vals []float64) bool {
	for _, v := range vals {
		if math.IsNaN(v) {
			return true
		}
	}
	return false
}

func (e *skEnsemble) pickLeaf(t *skTree, row []float64, row32 []float32, noNaN bool) int {
	if row32 != nil {
		return t.predictLeafNoNaNF32(row32)
	}
	if noNaN {
		return t.predictLeafNoNaN(row)
	}
	return t.predictLeaf(row)
}

func (e *skEnsemble) predictInner(fvals []float64, nEstimators int, predictions []float64, startIndex int) {
	for k := 0; k < e.nGroups; k++ {
		predictions[startIndex+k] = 0
	}
	row, scratch := e.prepareRow(fvals)
	if scratch != nil {
		defer e.putScratch(scratch)
	}
	noNaN := !rowHasNaN(row)
	var row32 []float32
	if e.float32Input && noNaN {
		buf := e.getRow32(len(row))
		row32 = buf.data
		for i, v := range row {
			row32[i] = float32(v)
		}
		defer e.putRow32(buf)
	}

	switch e.kind {
	case skKindGBDT:
		if e.nGroups == 1 {
			sum := 0.0
			if len(e.baseMargin) > 0 {
				sum = e.baseMargin[0]
			}
			trees := e.trees
			if nEstimators < len(trees) {
				trees = trees[:nEstimators]
			}
			for i := range trees {
				t := &trees[i]
				leaf := e.pickLeaf(t, row, row32, noNaN)
				if t.fastScalar {
					sum += t.values[leaf]
				} else {
					sum += t.leafScalar(leaf, 0)
				}
			}
			predictions[startIndex] = sum
			return
		}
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
				t := &e.trees[idx]
				leaf := e.pickLeaf(t, row, row32, noNaN)
				if t.fastScalar {
					predictions[startIndex+k] += t.values[leaf]
				} else {
					predictions[startIndex+k] += t.leafScalar(leaf, 0)
				}
			}
		}
	case skKindHGB:
		if e.nGroups == 1 {
			sum := 0.0
			if len(e.baseline) > 0 {
				sum = e.baseline[0]
			}
			for i := 0; i < nEstimators && i < len(e.hgbTrees); i++ {
				t := &e.hgbTrees[i]
				leaf := t.predictLeaf(row, e.hgbKnownCatBits, noNaN)
				sum += t.leafValue(leaf)
			}
			predictions[startIndex] = sum
			return
		}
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
				leaf := e.hgbTrees[idx].predictLeaf(row, e.hgbKnownCatBits, noNaN)
				predictions[startIndex+k] += e.hgbTrees[idx].leafValue(leaf)
			}
		}
	case skKindForestRegressor, skKindDecisionTreeRegressor:
		trees := e.trees
		if nEstimators < len(trees) {
			trees = trees[:nEstimators]
		}
		for i := range trees {
			tree := &trees[i]
			leaf := e.pickLeaf(tree, row, row32, noNaN)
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
		trees := e.trees
		if nEstimators < len(trees) {
			trees = trees[:nEstimators]
		}
		for i := range trees {
			tree := &trees[i]
			leaf := e.pickLeaf(tree, row, row32, noNaN)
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
	if scratch != nil {
		defer e.putScratch(scratch)
	}
	noNaN := !rowHasNaN(row)
	var row32 []float32
	if e.float32Input && noNaN {
		buf := e.getRow32(len(row))
		row32 = buf.data
		for i, v := range row {
			row32[i] = float32(v)
		}
		defer e.putRow32(buf)
	}
	for k := 0; k < e.nGroups; k++ {
		for i := 0; i < nEstimators; i++ {
			tIdx := e.treeIndex(i, k)
			if e.kind == skKindHGB {
				if tIdx >= 0 && tIdx < len(e.hgbTrees) {
					leaf := e.hgbTrees[tIdx].predictLeaf(row, e.hgbKnownCatBits, noNaN)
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
			var leaf int
			if row32 != nil {
				leaf = e.trees[tIdx].predictLeafNoNaNF32(row32)
			} else if noNaN {
				leaf = e.trees[tIdx].predictLeafNoNaN(row)
			} else {
				leaf = e.trees[tIdx].predictLeaf(row)
			}
			predictions[startIndex+k*nEstimators+i] = float64(leaf)
		}
	}
}

package xgb

import (
	"math"
	"sync"
)

// CompactForest is a prediction-optimized layout inspired by sequoia-boost's
// CompactForest. Every numerically-split tree is re-laid out breadth-first in
// one shared arena so that a node's two children are adjacent and can be
// selected arithmetically (`next = left + b2i(key > threshold)`). Numeric
// thresholds are mapped to order-preserving unsigned keys; NaN keys to 0 so a
// missing value never compares greater. See compact.go module notes in the
// reference implementation for the encoding details.
//
// Trees containing categorical splits fall back to the scalar Tree walker.
const (
	compactLanes  = 16
	featureLanes  = 2 * compactLanes
	maxFixedDepth = 16
	leafNodeKey   = 0xFF800000 // key(+inf)
	keySignBit    = uint32(1) << 31
)

// compactNode is one arena node. `slot` is the feature key slot within a lane
// group: feature*featureLanes, plus compactLanes when the node reads the
// negated feature key (default_right numerical splits). `left` is the false
// child (missing-value destination for default_left nodes, or right child for
// mirrored default_right nodes); the true child is left+1. Leaves point at
// themselves with key=leafNodeKey and their value bits in aux.
type compactNode struct {
	slot uint32
	key  uint32
	left uint32
	aux  uint32
}

type compactTreeMeta struct {
	root           uint32
	depth          uint32
	compact        bool // numeric tree laid out in the arena
	lockstep       bool // compact && depth <= maxFixedDepth
	vectorLeaf     bool
	leafVectorSize uint32
	maxFeature     uint32
}

type compactForest struct {
	nodes        []compactNode
	trees        []compactTreeMeta
	vectorValues []float32

	// Original node ids are only needed by PredictLeafIndices; build them
	// lazily so the prediction-only path does not retain another uint32 per node.
	origOnce sync.Once
	origID   []uint32
}

func buildCompactForest(trees []*Tree) *compactForest {
	total := 0
	for _, t := range trees {
		if compactEligibleTree(t) {
			total += len(t.Left)
		}
	}
	f := &compactForest{
		nodes: make([]compactNode, 0, total),
		trees: make([]compactTreeMeta, len(trees)),
	}
	for i, t := range trees {
		f.addTree(i, t)
	}
	return f
}

// compactEligibleTree reports whether the tree can use the numeric compact
// layout. Categorical splits, non-'<' operators (ONNX imports) and unsupported
// thresholds fall back to the scalar walker.
func compactEligibleTree(t *Tree) bool {
	n := len(t.Left)
	if n == 0 {
		return false
	}
	for _, st := range t.SplitType {
		if st == 1 {
			return false
		}
	}
	for i := 0; i < n; i++ {
		if t.isDeleted(i) || t.Left[i] == -1 {
			continue
		}
		if t.Value[i] != t.Value[i] || t.SplitIndex[i] >= uint32(1)<<26 {
			return false
		}
		if len(t.SplitOp) > 0 && t.SplitOp[i] != splitOpLT {
			return false
		}
	}
	return true
}

// floatKey maps a float32 to an order-preserving uint32: key(a) > key(b) iff
// a > b for non-NaN inputs, -0.0 and +0.0 share a key, and NaN maps to 0.
func floatKey(v float32) uint32 {
	if v != v { // NaN
		return 0
	}
	var bits uint32
	if v == 0 {
		bits = 0 // normalize -0.0 to +0.0
	} else {
		bits = math.Float32bits(v)
	}
	return bits ^ ((uint32(int32(bits) >> 31)) | keySignBit)
}

// unkey is the inverse of floatKey up to the NaN payload and zero sign. It is
// used by fallback paths that reconstruct a row value from a keyed lane.
func unkey(key uint32) float32 {
	if key == 0 {
		return float32(math.NaN())
	}
	var bits uint32
	if key&keySignBit != 0 {
		bits = key ^ keySignBit
	} else {
		bits = ^key
	}
	return math.Float32frombits(bits)
}

// nextBelow returns the largest finite float strictly below c, so that
// v > nextBelow(c) is exactly v >= c for every non-NaN v.
func nextBelow(c float32) float32 {
	if c > 0 {
		return math.Float32frombits(math.Float32bits(c) - 1)
	}
	if c == 0 {
		return -math.Float32frombits(1)
	}
	return math.Float32frombits(math.Float32bits(c) + 1)
}

// thresholdKeyGE is the key threshold for a default_left numeric node: go
// right (true child) iff key(v) > thresholdKeyGE(cond), equivalent to v >= cond.
func thresholdKeyGE(cond float32) uint32 {
	if cond == float32(math.Inf(-1)) {
		// No float is below -Inf; every non-NaN value satisfies v >= -Inf.
		return 0
	}
	return floatKey(nextBelow(cond))
}

// compactBFSOrder returns the breadth-first node order used by the arena
// layout, together with each node's depth. Children are ordered so the false
// child is adjacent to the node and the true child is left+1.
func compactBFSOrder(t *Tree) ([]uint32, []uint32, bool) {
	n := len(t.Left)
	if n == 0 {
		return nil, nil, false
	}
	order := make([]uint32, 0, n)
	newID := make([]uint32, n)
	seen := make([]bool, n)
	depthOf := make([]uint32, n)
	order = append(order, 0)
	seen[0] = true
	newID[0] = 0
	for i := 0; i < len(order); i++ {
		old := order[i]
		left := t.Left[old]
		if left == -1 {
			continue
		}
		right := t.Right[old]
		var first, second int32
		if t.DefaultLeft[old] {
			first, second = left, right
		} else {
			first, second = right, left
		}
		for _, child := range [2]int32{first, second} {
			if child < 0 || int(child) >= n || t.isDeleted(int(child)) || seen[child] {
				return nil, nil, false
			}
			seen[child] = true
			newID[child] = uint32(len(order))
			depthOf[child] = depthOf[old] + 1
			order = append(order, uint32(child))
		}
	}
	return order, depthOf, true
}

func (f *compactForest) addTree(ti int, t *Tree) {
	meta := compactTreeMeta{}
	if !compactEligibleTree(t) {
		f.trees[ti] = meta
		return
	}
	n := len(t.Left)
	order, depthOf, ok := compactBFSOrder(t)
	if !ok {
		f.trees[ti] = meta
		return
	}

	var depth, maxFeature uint32
	for _, old := range order {
		if d := depthOf[old]; d > depth {
			depth = d
		}
		if t.Left[old] != -1 {
			if fi := t.SplitIndex[old]; fi > maxFeature {
				maxFeature = fi
			}
		}
	}

	vectorLeaf := t.isVectorLeaf()
	vectorSize := 1
	if vectorLeaf {
		vectorSize = t.LeafVectorSize
	}
	base := uint32(len(f.nodes))
	newID := make([]uint32, n)
	for idx, old := range order {
		newID[old] = uint32(idx)
	}
	for _, old := range order {
		id := uint32(len(f.nodes))
		node := compactNode{}
		if t.Left[old] == -1 {
			node.slot = 0
			node.key = leafNodeKey
			node.left = id
			if vectorLeaf {
				node.aux = uint32(len(f.vectorValues))
				start := int(old) * vectorSize
				f.vectorValues = append(f.vectorValues, t.LeafValues[start:start+vectorSize]...)
			} else {
				node.aux = math.Float32bits(t.Value[old])
			}
		} else {
			feature := t.SplitIndex[old]
			cond := t.Value[old]
			if t.DefaultLeft[old] {
				node.slot = feature * featureLanes
				node.key = thresholdKeyGE(cond)
				node.left = base + newID[t.Left[old]]
			} else {
				node.slot = feature*featureLanes + compactLanes
				node.key = floatKey(-cond)
				node.left = base + newID[t.Right[old]]
			}
		}
		f.nodes = append(f.nodes, node)
	}
	meta = compactTreeMeta{
		root:           base,
		depth:          depth,
		compact:        true,
		lockstep:       depth <= maxFixedDepth,
		vectorLeaf:     vectorLeaf,
		leafVectorSize: uint32(vectorSize),
		maxFeature:     maxFeature,
	}
	f.trees[ti] = meta
}

// ensureOrigIDs lazily reconstructs compact-node -> original-node ids for
// PredictLeafIndices. The BFS layout is deterministic, so replaying it is
// cheaper than keeping the mapping for every model loaded.
func (f *compactForest) ensureOrigIDs(trees []*Tree) {
	f.origOnce.Do(func() {
		orig := make([]uint32, len(f.nodes))
		for ti := range f.trees {
			meta := f.trees[ti]
			if !meta.compact || ti >= len(trees) {
				continue
			}
			order, _, ok := compactBFSOrder(trees[ti])
			if !ok {
				continue
			}
			for j, old := range order {
				id := int(meta.root) + j
				if id < len(orig) {
					orig[id] = old
				}
			}
		}
		f.origID = orig
	})
}

func (f *compactForest) leafValue(id uint32) float32 {
	return math.Float32frombits(f.nodes[id].aux)
}

// fillRowKeys encodes one dense row into the compact key layout used by the
// single-row lockstep walker: keys[feature*featureLanes] holds key(v) and
// keys[feature*featureLanes+compactLanes] holds key(-v).
func fillRowKeys(buf []uint32, row []float32, cols int) []uint32 {
	need := cols * featureLanes
	if cap(buf) < need {
		buf = make([]uint32, need)
	} else {
		buf = buf[:need]
	}
	for f := 0; f < cols; f++ {
		v := row[f]
		buf[f*featureLanes] = floatKey(v)
		buf[f*featureLanes+compactLanes] = floatKey(-v)
	}
	return buf
}

// leafCompact walks one raw feature row through tree ti using the compact
// early-exit path and returns the arena leaf node id.
func (f *compactForest) leafCompact(ti int, row []float32) uint32 {
	meta := f.trees[ti]
	nid := meta.root
	for {
		node := &f.nodes[nid]
		if node.left == nid {
			return nid
		}
		feature := node.slot / featureLanes
		v := row[feature]
		if node.slot&compactLanes != 0 {
			v = -v
		}
		k := floatKey(v)
		next := node.left
		if k > node.key {
			next++
		}
		nid = next
	}
}

// accumulateLockstep walks `rows` block rows through tree ti. Full lane groups
// (groups*compactLanes rows) are supplied keyed in `keys`, laid out
// [group][feature][lane] for v and -v keys; the remaining rows are row-major
// in `tail`. out[outStart + r*stride] += weight * leafValue(r).
func (f *compactForest) accumulateLockstep(ti int, keys []uint32, tail []float32, cols, rows, groups int, out []float32, outStart, stride int, weight float32) {
	meta := f.trees[ti]
	nodes := f.nodes
	for g := 0; g < groups; g++ {
		grp := keys[g*featureLanes*cols : (g+1)*featureLanes*cols]
		var nid [compactLanes]uint32
		for j := range nid {
			nid[j] = meta.root
		}
		for d := uint32(0); d < meta.depth; d++ {
			for j := 0; j < compactLanes; j++ {
				node := &nodes[nid[j]]
				k := grp[int(node.slot)+j]
				next := node.left
				if k > node.key {
					next++
				}
				nid[j] = next
			}
		}
		for j := 0; j < compactLanes; j++ {
			r := g*compactLanes + j
			out[outStart+r*stride] += weight * math.Float32frombits(nodes[nid[j]].aux)
		}
	}
	tailStart := groups * compactLanes
	for r := tailStart; r < rows; r++ {
		row := tail[(r-tailStart)*cols : (r-tailStart+1)*cols]
		leaf := f.leafCompact(ti, row)
		out[outStart+r*stride] += weight * math.Float32frombits(nodes[leaf].aux)
	}
}

// accumulateLockstepVector is accumulateLockstep for vector-leaf trees: each
// leaf writes its full per-target vector into the row's output groups.
// outStart points at the first output value of the block row range and stride
// is the model output group count.
func (f *compactForest) accumulateLockstepVector(ti int, keys []uint32, tail []float32, cols, rows, groups int, out []float32, outStart, stride, vectorSize int, weight float32) {
	meta := f.trees[ti]
	nodes := f.nodes
	values := f.vectorValues
	for g := 0; g < groups; g++ {
		grp := keys[g*featureLanes*cols : (g+1)*featureLanes*cols]
		var nid [compactLanes]uint32
		for j := range nid {
			nid[j] = meta.root
		}
		for d := uint32(0); d < meta.depth; d++ {
			for j := 0; j < compactLanes; j++ {
				node := &nodes[nid[j]]
				k := grp[int(node.slot)+j]
				next := node.left
				if k > node.key {
					next++
				}
				nid[j] = next
			}
		}
		for j := 0; j < compactLanes; j++ {
			r := g*compactLanes + j
			off := int(nodes[nid[j]].aux)
			dst := outStart + r*stride
			for k := 0; k < vectorSize; k++ {
				out[dst+k] += weight * values[off+k]
			}
		}
	}
	tailStart := groups * compactLanes
	for r := tailStart; r < rows; r++ {
		row := tail[(r-tailStart)*cols : (r-tailStart+1)*cols]
		leaf := f.leafCompact(ti, row)
		off := int(nodes[leaf].aux)
		dst := outStart + r*stride
		for k := 0; k < vectorSize; k++ {
			out[dst+k] += weight * values[off+k]
		}
	}
}

// compactLeafIDs writes original node ids for tree ti over the block rows.
func (f *compactForest) compactLeafIDs(ti int, keys []uint32, tail []float32, cols, rows, groups int, out []float32, outStart, stride int) {
	meta := f.trees[ti]
	orig := f.origID
	nodes := f.nodes
	for g := 0; g < groups; g++ {
		grp := keys[g*featureLanes*cols : (g+1)*featureLanes*cols]
		var nid [compactLanes]uint32
		for j := range nid {
			nid[j] = meta.root
		}
		for d := uint32(0); d < meta.depth; d++ {
			for j := 0; j < compactLanes; j++ {
				node := &nodes[nid[j]]
				k := grp[int(node.slot)+j]
				next := node.left
				if k > node.key {
					next++
				}
				nid[j] = next
			}
		}
		for j := 0; j < compactLanes; j++ {
			r := g*compactLanes + j
			out[outStart+r*stride] = float32(orig[nid[j]])
		}
	}
	tailStart := groups * compactLanes
	for r := tailStart; r < rows; r++ {
		row := tail[(r-tailStart)*cols : (r-tailStart+1)*cols]
		leaf := f.leafCompact(ti, row)
		out[outStart+r*stride] = float32(orig[leaf])
	}
}

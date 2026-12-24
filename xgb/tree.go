package xgb

import (
	"math"
	"sort"
)

// Tree is a compact scalar-leaf XGBoost tree. Arrays are indexed by node id.
type Tree struct {
	Left       []int32
	Right      []int32
	SplitIndex []uint32
	// Value holds split thresholds for internal nodes and leaf values for
	// leaf nodes (XGBoost's split_conditions array).
	Value       []float32
	DefaultLeft []bool
	// SplitType is nil when the whole tree is numerical; otherwise 0=numerical,
	// 1=categorical (integer category set), 2=exact floating-point membership
	// (ONNX TreeEnsemble BRANCH_MEMBER).
	SplitType []uint8
	// SplitOp is nil when every internal node uses XGBoost's standard numeric
	// '<' comparison. ONNX TreeEnsemble imports may set it to other comparison
	// operators (see splitOp* constants).
	SplitOp []uint8

	// Categorical node sets are stored as flat sorted slices; CatStart/CatEnd
	// are per-node offsets. Non-categorical nodes have CatStart == CatEnd.
	Categories []int32
	CatStart   []int32
	CatEnd     []int32

	// Exact float membership sets for SplitType == 2 nodes, stored as flat
	// sorted slices with per-node offsets. ONNX BRANCH_MEMBER uses exact float
	// equality, including fractional and negative values.
	MemberValues []float32
	MemberStart  []int32
	MemberEnd    []int32

	// Optional per-node training statistics retained when the model is loaded
	// with LoadOptions.KeepStats. Nil on the default prediction-only path.
	SumHessian  []float32
	LossChanges []float32

	// LeafVectorSize is > 1 for vector-leaf (multi-target) trees. LeafValues
	// stores the flattened per-node leaf vectors, indexed node*LeafVectorSize +
	// target; it is nil for ordinary scalar trees.
	LeafVectorSize int
	LeafValues     []float32
}

func (t *Tree) isVectorLeaf() bool { return t.LeafVectorSize > 1 }

const (
	splitOpLT uint8 = iota // '<' (default; nil SplitOp also means LT)
	splitOpLE
	splitOpGT
	splitOpGE
	splitOpEQ
	splitOpNE
)

const (
	// deletedSplitIndex is the 31-bit masked form of XGBoost's
	// kDeletedNodeMarker (std::numeric_limits<uint32_t>::max()) as written to
	// JSON/UBJSON split_indices. The deleted marker also has default_left=true.
	deletedSplitIndex = uint32(0x7fffffff)
	// deletedSplitIndex64 is accepted defensively for older/hand-built models.
	deletedSplitIndex64 = uint32(0xffffffff)
)

func (t *Tree) isDeleted(node int) bool {
	if node < 0 || node >= len(t.SplitIndex) {
		return false
	}
	idx := t.SplitIndex[node]
	if idx == deletedSplitIndex64 {
		return true
	}
	return idx == deletedSplitIndex && node < len(t.DefaultLeft) && t.DefaultLeft[node]
}

func (t *Tree) nLeaves() int {
	n := 0
	for i := range t.Left {
		if t.isDeleted(i) {
			continue
		}
		if t.Left[i] == -1 {
			n++
		}
	}
	return n
}

func (t *Tree) isLeaf(node int32) bool {
	return t.Left[node] == -1
}

// predictValue returns only the leaf value for one feature row. It avoids
// returning the leaf id and uses a dedicated numerical fast path for the
// common case where a tree has no categorical splits.
func (t *Tree) predictValue(fvals []float32) float32 {
	return t.Value[t.predictLeafNode(fvals)]
}

// predictLeafNode walks one feature row and returns the leaf node id. It works
// for both scalar and vector-leaf trees.
func (t *Tree) predictLeafNode(fvals []float32) int32 {
	nidx := int32(0)
	if len(t.SplitType) == 0 && len(t.SplitOp) == 0 {
		for {
			left := t.Left[nidx]
			if left == -1 {
				return nidx
			}
			fv := fvals[t.SplitIndex[nidx]]
			if fv != fv { // NaN
				if t.DefaultLeft[nidx] {
					nidx = left
				} else {
					nidx = t.Right[nidx]
				}
				continue
			}
			if fv < t.Value[nidx] {
				nidx = left
			} else {
				nidx = t.Right[nidx]
			}
		}
	}
	for {
		left := t.Left[nidx]
		if left == -1 {
			return nidx
		}
		if t.routeLeft(nidx, fvals[t.SplitIndex[nidx]]) {
			nidx = left
		} else {
			nidx = t.Right[nidx]
		}
	}
}

// predict returns the leaf value and leaf node id for one feature row.
func (t *Tree) predict(fvals []float32) (float32, int32) {
	nidx := t.predictLeafNode(fvals)
	if t.isVectorLeaf() {
		return t.LeafValues[int(nidx)*t.LeafVectorSize], nidx
	}
	return t.Value[nidx], nidx
}

func invalidCategory(v float32) bool {
	// common::OutOfRangeCat() = 16777217 - 1 = 16777216.
	return v < 0 || v >= 16777216
}

// routeLeft reports whether a non-missing value (or a missing value when v is
// NaN) goes to the left child, using the same semantics as predictValue.
func (t *Tree) routeLeft(node int32, v float32) bool {
	if v != v { // NaN missing value
		// ONNX BRANCH_NEQ evaluates NaN != threshold as true and takes the
		// true branch regardless of nodes_missing_value_tracks_true.
		if len(t.SplitOp) > 0 && t.SplitOp[node] == splitOpNE {
			return true
		}
		return t.DefaultLeft[node]
	}
	if len(t.SplitType) > 0 {
		switch t.SplitType[node] {
		case 1:
			return invalidCategory(v) || !t.hasCategory(node, v)
		case 2:
			return !t.hasMember(node, v)
		}
	}
	if len(t.SplitOp) == 0 {
		return v < t.Value[node]
	}
	switch t.SplitOp[node] {
	case splitOpLE:
		return v <= t.Value[node]
	case splitOpGT:
		return v > t.Value[node]
	case splitOpGE:
		return v >= t.Value[node]
	case splitOpEQ:
		return v == t.Value[node]
	case splitOpNE:
		return v != t.Value[node]
	default:
		return v < t.Value[node]
	}
}

func (t *Tree) hasCategory(node int32, v float32) bool {
	start, end := t.CatStart[node], t.CatEnd[node]
	if end <= start {
		return false
	}
	// XGBoost converts the float category with a static cast to the bitfield
	// position type, so fractional values truncate toward zero.
	cat := int32(v)
	vals := t.Categories[start:end]
	idx := sort.Search(len(vals), func(i int) bool { return vals[i] >= cat })
	return idx < len(vals) && vals[idx] == cat
}

func (t *Tree) hasMember(node int32, v float32) bool {
	start, end := t.MemberStart[node], t.MemberEnd[node]
	if end <= start {
		return false
	}
	vals := t.MemberValues[start:end]
	idx := sort.Search(len(vals), func(i int) bool { return vals[i] >= v })
	return idx < len(vals) && vals[idx] == v
}

// IsNaN is a small helper used by internal checks/tests.
func isNaN32(v float32) bool { return math.IsNaN(float64(v)) }

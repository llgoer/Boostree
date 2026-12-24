package xgb

// TreeStats summarizes one tree in a loaded model.
type TreeStats struct {
	Index   int
	Nodes   int // active (non-deleted) nodes
	Deleted int // deleted nodes retained in the arrays
	Leaves  int
	Depth   int // edges from root to deepest leaf (0 for a single-leaf tree)
}

// ForestStats summarizes the tree forest of a loaded model.
type ForestStats struct {
	NumTrees    int
	TotalNodes  int
	TotalLeaves int
	MaxDepth    int
	MinLeaves   int
	MaxLeaves   int
	Trees       []TreeStats
}

// TreeStats returns structural statistics for every tree. gblinear models have
// no trees and return a zero ForestStats.
func (m *Model) TreeStats() ForestStats {
	if m == nil {
		return ForestStats{}
	}
	out := ForestStats{
		NumTrees: len(m.Trees),
		Trees:    make([]TreeStats, len(m.Trees)),
	}
	for ti, t := range m.Trees {
		st := inspectTree(ti, t)
		out.Trees[ti] = st
		out.TotalNodes += st.Nodes
		out.TotalLeaves += st.Leaves
		if st.Depth > out.MaxDepth {
			out.MaxDepth = st.Depth
		}
		if ti == 0 || st.Leaves < out.MinLeaves {
			out.MinLeaves = st.Leaves
		}
		if st.Leaves > out.MaxLeaves {
			out.MaxLeaves = st.Leaves
		}
	}
	return out
}

func inspectTree(index int, t *Tree) TreeStats {
	st := TreeStats{Index: index}
	if t == nil {
		return st
	}
	n := len(t.Left)
	if n == 0 {
		return st
	}
	for i := 0; i < n; i++ {
		if t.isDeleted(i) {
			st.Deleted++
			continue
		}
		st.Nodes++
		if t.Left[i] == -1 {
			st.Leaves++
		}
	}
	if t.isDeleted(0) {
		return st
	}
	// Iterative deepest-path walk with a visited guard for malformed graphs.
	type frame struct {
		node  int32
		depth int
	}
	stack := make([]frame, 0, 32)
	stack = append(stack, frame{node: 0})
	seen := make([]bool, n)
	for len(stack) > 0 {
		f := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if f.node < 0 || int(f.node) >= n || seen[f.node] || t.isDeleted(int(f.node)) {
			continue
		}
		seen[f.node] = true
		if f.depth > st.Depth {
			st.Depth = f.depth
		}
		left := t.Left[f.node]
		if left == -1 {
			continue
		}
		right := t.Right[f.node]
		if left >= 0 && int(left) < n {
			stack = append(stack, frame{node: left, depth: f.depth + 1})
		}
		if right >= 0 && int(right) < n {
			stack = append(stack, frame{node: right, depth: f.depth + 1})
		}
	}
	return st
}

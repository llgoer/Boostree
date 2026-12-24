package xgb

import (
	"fmt"
	"time"
)

// WalkStats describes how many trees and node visits a single-row walk took.
type WalkStats struct {
	Trees int // trees participating in the iteration range
	Steps int // visited nodes, including the leaf node
}

// walkSteps counts node visits for one row from the root to a leaf.
func (t *Tree) walkSteps(fvals []float32) int {
	if t == nil || len(t.Left) == 0 {
		return 0
	}
	n := len(t.Left)
	nidx := int32(0)
	steps := 0
	for steps <= n+1 {
		steps++
		if nidx < 0 || int(nidx) >= n {
			return steps
		}
		left := t.Left[nidx]
		if left == -1 {
			return steps
		}
		fi := t.SplitIndex[nidx]
		if int(fi) >= len(fvals) {
			return steps
		}
		next := t.Right[nidx]
		if t.routeLeft(nidx, fvals[fi]) {
			next = left
		}
		nidx = next
	}
	return steps
}

// ProfileWalk returns the tree count and node visits for a single feature row
// using the iteration range selected by opt. It does not run a prediction.
func (m *Model) ProfileWalk(input []float32, opt PredictOptions) (WalkStats, error) {
	if m == nil {
		return WalkStats{}, fmt.Errorf("xgb: nil model")
	}
	if len(input) < m.NumFeatures() {
		return WalkStats{}, fmt.Errorf("input length %d < num_features %d", len(input), m.NumFeatures())
	}
	if m.BoosterName == "gblinear" || len(m.Trees) == 0 {
		if _, _, err := m.resolveTreeRange(opt); err != nil {
			return WalkStats{}, err
		}
		return WalkStats{}, nil
	}
	treeBegin, treeEnd, err := m.resolveTreeRange(opt)
	if err != nil {
		return WalkStats{}, err
	}
	var ws WalkStats
	for ti := treeBegin; ti < treeEnd; ti++ {
		ws.Trees++
		ws.Steps += m.Trees[ti].walkSteps(input[:m.NumFeatures()])
	}
	return ws, nil
}

// DenseProfile is the result of profiling a dense raw-margin prediction pass.
type DenseProfile struct {
	Rows            int
	Elapsed         time.Duration
	TotalWalkSteps  int64
	TreesPerSample  int
	AvgStepsPerTree float64
}

// ProfileDense times a raw-margin dense prediction (equivalent to PredictRaw)
// and reports aggregate tree-walk statistics for the same rows. out must have
// room for rows*OutputGroups() values (or rows*len(opt.BaseMargin) rules as in
// PredictRaw).
func (m *Model) ProfileDense(input []float32, rows, cols int, out []float32, opt PredictOptions) (DenseProfile, error) {
	var prof DenseProfile
	if m == nil {
		return prof, fmt.Errorf("xgb: nil model")
	}
	prof.Rows = rows

	treeBegin, treeEnd := 0, 0
	if m.BoosterName != "gblinear" && len(m.Trees) > 0 {
		var err error
		treeBegin, treeEnd, err = m.resolveTreeRange(opt)
		if err != nil {
			return prof, err
		}
		prof.TreesPerSample = treeEnd - treeBegin
	}

	start := time.Now()
	err := m.PredictRaw(input, rows, cols, out, opt)
	prof.Elapsed = time.Since(start)
	if err != nil {
		return prof, err
	}

	if prof.TreesPerSample > 0 && rows > 0 {
		nf := m.NumFeatures()
		for r := 0; r < rows; r++ {
			row := input[r*cols : r*cols+cols]
			if len(row) < nf {
				continue
			}
			for ti := treeBegin; ti < treeEnd; ti++ {
				prof.TotalWalkSteps += int64(m.Trees[ti].walkSteps(row[:nf]))
			}
		}
		prof.AvgStepsPerTree = float64(prof.TotalWalkSteps) / (float64(prof.TreesPerSample) * float64(rows))
	}
	return prof, nil
}

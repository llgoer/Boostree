package xgb

import (
	"fmt"
)

// ImportanceType selects the feature importance metric.
type ImportanceType int

const (
	// ImportanceWeight counts how many splits use a feature.
	ImportanceWeight ImportanceType = iota
	// ImportanceTotalGain sums loss_changes over splits on a feature.
	ImportanceTotalGain
	// ImportanceGain averages loss_changes over splits on a feature.
	ImportanceGain
	// ImportanceTotalCover sums sum_hessian over splits on a feature.
	ImportanceTotalCover
	// ImportanceCover averages sum_hessian over splits on a feature.
	ImportanceCover
)

// FeatureImportance computes per-feature importance over all loaded trees.
// The returned slice has length NumFeatures(); features never used for a split
// have score 0. Weight requires no extra statistics; gain types require
// loss_changes and cover types require sum_hessian (load with
// LoadOptions{KeepStats: true}). DART tree weights are not applied, matching
// sequoia-boost's importance accounting.
func (m *Model) FeatureImportance(kind ImportanceType) ([]float64, error) {
	if m.BoosterName == "gblinear" {
		return nil, fmt.Errorf("feature importance is not supported for gblinear models")
	}
	if kind < ImportanceWeight || kind > ImportanceCover {
		return nil, fmt.Errorf("unsupported importance type %d", kind)
	}
	needStats := kind == ImportanceTotalCover || kind == ImportanceCover
	needLoss := kind == ImportanceTotalGain || kind == ImportanceGain
	if needStats && !m.HasStats() {
		return nil, fmt.Errorf("feature importance requires sum_hessian statistics; load the model with LoadOptions{KeepStats: true}")
	}
	if needLoss && !m.HasLossChanges() {
		return nil, fmt.Errorf("feature importance requires loss_changes statistics; load the model with LoadOptions{KeepStats: true}")
	}
	scores := make([]float64, m.numFeatures)
	counts := make([]float64, 0)
	if kind == ImportanceGain || kind == ImportanceCover {
		counts = make([]float64, m.numFeatures)
	}
	for _, t := range m.Trees {
		for node, left := range t.Left {
			if t.isDeleted(node) || left == -1 {
				continue
			}
			f := int(t.SplitIndex[node])
			if f < 0 || f >= m.numFeatures {
				continue
			}
			switch kind {
			case ImportanceWeight:
				scores[f]++
			case ImportanceTotalGain:
				scores[f] += float64(t.LossChanges[node])
			case ImportanceGain:
				scores[f] += float64(t.LossChanges[node])
				counts[f]++
			case ImportanceTotalCover:
				scores[f] += float64(t.SumHessian[node])
			case ImportanceCover:
				scores[f] += float64(t.SumHessian[node])
				counts[f]++
			}
		}
	}
	if kind == ImportanceGain || kind == ImportanceCover {
		for f := range scores {
			if counts[f] > 0 {
				scores[f] /= counts[f]
			}
		}
	}
	return scores, nil
}

func validateBaseMargin(bm []float32, rows, groups int) error {
	if len(bm) != 0 && len(bm) != rows && len(bm) != rows*groups {
		return fmt.Errorf("base_margin length %d must be %d (rows) or %d (rows*output_groups)", len(bm), rows, rows*groups)
	}
	return nil
}

// initialMarginAt mirrors initMargins for a single row/group.
func (m *Model) initialMarginAt(bm []float32, rows, row, g, groups int, scalarBase bool) float32 {
	if len(bm) != 0 {
		if len(bm) == rows {
			return bm[row]
		}
		return bm[row*groups+g]
	}
	if scalarBase {
		return m.BaseScore[0]
	}
	return m.BaseScore[g]
}

// shapScratch holds per-worker buffers for approximate contributions.
type shapScratch struct {
	acc []float64
}

func newShapScratch(groups, nf int) *shapScratch {
	return &shapScratch{acc: make([]float64, groups*(nf+1))}
}

func runShapRows[T any](rows, workers int, fn func(row int, sc *T), makeScratch func() *T) {
	if workers <= 1 {
		sc := makeScratch()
		for row := 0; row < rows; row++ {
			fn(row, sc)
		}
		return
	}
	if workers > rows {
		workers = rows
	}
	if workers <= 1 {
		sc := makeScratch()
		for row := 0; row < rows; row++ {
			fn(row, sc)
		}
		return
	}
	parallelFor(workers, workers, func(ci int) {
		start := ci * rows / workers
		end := (ci + 1) * rows / workers
		if start >= end {
			return
		}
		sc := makeScratch()
		for row := start; row < end; row++ {
			fn(row, sc)
		}
	})
}

// buildNodeMeanValues computes the cover-weighted expected leaf value for
// every node, matching XGBoost's FillNodeMeanValues.
func buildNodeMeanValues(t *Tree) ([]float64, error) {
	n := len(t.Left)
	if len(t.SumHessian) != n {
		return nil, fmt.Errorf("tree is missing sum_hessian statistics; load the model with LoadOptions{KeepStats: true}")
	}
	means := make([]float64, n)
	type frame struct {
		node    int32
		visited bool
	}
	stack := []frame{{node: 0}}
	for len(stack) > 0 {
		fr := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		node := fr.node
		left := t.Left[node]
		if left == -1 {
			means[node] = float64(t.Value[node])
			continue
		}
		if !fr.visited {
			stack = append(stack, frame{node: node, visited: true})
			stack = append(stack, frame{node: t.Right[node]})
			stack = append(stack, frame{node: left})
			continue
		}
		cover := float64(t.SumHessian[node])
		if cover <= 0 {
			continue
		}
		right := t.Right[node]
		means[node] = (float64(t.SumHessian[left])*means[left] + float64(t.SumHessian[right])*means[right]) / cover
	}
	return means, nil
}

// ApproxContribs computes approximate feature contributions matching
// XGBoost's approx_contribs: along each row's decision path it assigns
// (child mean value - parent mean value) to the split feature. It is much
// faster than exact TreeSHAP but is an approximation (though it still
// telescopes to the raw margin). The output layout matches PredictContribs.
// Requires statistics loaded with LoadOptions{KeepStats: true} for tree
// models; vector-leaf trees are rejected like XGBoost.
func (m *Model) ApproxContribs(input []float32, rows, cols int, out []float32, opt PredictOptions) error {
	if err := validateDenseInput(rows, cols, m.numFeatures, len(input)); err != nil {
		return err
	}
	if opt.Workers < 0 {
		return fmt.Errorf("workers must be >= 0 (got %d)", opt.Workers)
	}
	groups := m.outputGroups
	nf := m.numFeatures
	width := nf + 1
	need := rows * groups * width
	if len(out) < need {
		return fmt.Errorf("output slice too short: need %d, got %d", need, len(out))
	}
	if rows == 0 {
		return nil
	}
	if err := validateBaseMargin(opt.BaseMargin, rows, groups); err != nil {
		return err
	}
	if _, _, err := m.resolveTreeRange(opt); err != nil {
		return err
	}
	if m.BoosterName == "gblinear" {
		return m.PredictContribs(input, rows, cols, out, opt)
	}
	treeBegin, treeEnd, err := m.resolveTreeRange(opt)
	if err != nil {
		return err
	}
	nTrees := treeEnd - treeBegin
	means := make([][]float64, nTrees)
	treeGroups := make([]int, nTrees)
	weights := make([]float64, nTrees)
	hasWeightDrop := len(m.WeightDrop) > 0
	for i := 0; i < nTrees; i++ {
		ti := treeBegin + i
		t := m.Trees[ti]
		if t.isVectorLeaf() {
			return fmt.Errorf("approximate contributions are not supported for vector-leaf (multi-target) trees")
		}
		mv, err := buildNodeMeanValues(t)
		if err != nil {
			return fmt.Errorf("tree %d: %w", ti, err)
		}
		means[i] = mv
		weights[i] = float64(m.treeWeight(ti, hasWeightDrop))
		if groups > 1 {
			treeGroups[i] = int(m.TreeInfo[ti])
		}
	}
	workers, _ := resolveWorkers(opt.Workers, rows)
	makeScratch := func() *shapScratch {
		return newShapScratch(groups, nf)
	}
	runShapRows(rows, workers, func(row int, sc *shapScratch) {
		acc := sc.acc
		for i := range acc {
			acc[i] = 0
		}
		for g := 0; g < groups; g++ {
			acc[g*width+nf] = float64(m.initialMarginAt(opt.BaseMargin, rows, row, g, groups, false))
		}
		xrow := input[row*cols : (row+1)*cols]
		for i := 0; i < nTrees; i++ {
			t := m.Trees[treeBegin+i]
			mv := means[i]
			w := weights[i]
			off := treeGroups[i] * width
			nodeValue := mv[0]
			acc[off+nf] += w * nodeValue
			if t.isLeaf(0) {
				continue
			}
			nidx := int32(0)
			var split uint32
			for !t.isLeaf(nidx) {
				split = t.SplitIndex[nidx]
				if t.routeLeft(nidx, xrow[split]) {
					nidx = t.Left[nidx]
				} else {
					nidx = t.Right[nidx]
				}
				newValue := mv[nidx]
				acc[off+int(split)] += w * (newValue - nodeValue)
				nodeValue = newValue
			}
			acc[off+int(split)] += w * (float64(t.Value[nidx]) - nodeValue)
		}
		outBase := row * groups * width
		for i, v := range acc {
			out[outBase+i] = float32(v)
		}
	}, makeScratch)
	return nil
}

// PredictContribs computes path-dependent TreeSHAP feature contributions using
// XGBoost 3.5's QuadratureTreeSHAP (8-point Gauss-Legendre rule), matching
// XGBoost's pred_contribs. Both scalar and vector-leaf (multi-target) trees are
// supported. For a single-output model the output layout is
// rows × (NumFeatures()+1), with the last column holding the bias so that the
// row sums to the raw margin. For multi-output models the layout is
// rows × OutputGroups() × (NumFeatures()+1). Requires statistics loaded with
// LoadOptions{KeepStats: true} for tree models; gblinear models compute linear
// contributions directly.
func (m *Model) PredictContribs(input []float32, rows, cols int, out []float32, opt PredictOptions) error {
	if err := validateDenseInput(rows, cols, m.numFeatures, len(input)); err != nil {
		return err
	}
	if opt.Workers < 0 {
		return fmt.Errorf("workers must be >= 0 (got %d)", opt.Workers)
	}
	groups := m.outputGroups
	nf := m.numFeatures
	width := nf + 1
	need := rows * groups * width
	if len(out) < need {
		return fmt.Errorf("output slice too short: need %d, got %d", need, len(out))
	}
	if rows == 0 {
		return nil
	}
	if err := validateBaseMargin(opt.BaseMargin, rows, groups); err != nil {
		return err
	}
	if _, _, err := m.resolveTreeRange(opt); err != nil {
		return err
	}

	if m.BoosterName == "gblinear" {
		for row := 0; row < rows; row++ {
			xrow := input[row*cols : (row+1)*cols]
			for g := 0; g < groups; g++ {
				base := row*groups*width + g*width
				for j := 0; j < width; j++ {
					out[base+j] = 0
				}
				out[base+nf] = float32(float64(m.initialMarginAt(opt.BaseMargin, rows, row, g, groups, true)) +
					float64(m.Weights[nf*groups+g]))
				for f := 0; f < nf; f++ {
					x := xrow[f]
					if x != x {
						continue // missing contributes 0
					}
					out[base+f] = float32(float64(m.Weights[f*groups+g]) * float64(x))
				}
			}
		}
		return nil
	}

	treeBegin, treeEnd, err := m.resolveTreeRange(opt)
	if err != nil {
		return err
	}
	return m.quadratureContribs(input, rows, cols, treeBegin, treeEnd, out, opt)
}

// PredictInteractions computes TreeSHAP interaction values matching XGBoost
// 3.5's QuadratureTreeSHAP pred_interactions (including vector-leaf trees). For
// a single-output model each row holds a (NumFeatures()+1) × (NumFeatures()+1)
// row-major matrix whose entries sum to the raw margin; the last row/column
// carry the bias. For multi-output models the layout is rows × OutputGroups() ×
// (NumFeatures()+1)^2.
func (m *Model) PredictInteractions(input []float32, rows, cols int, out []float32, opt PredictOptions) error {
	if err := validateDenseInput(rows, cols, m.numFeatures, len(input)); err != nil {
		return err
	}
	if opt.Workers < 0 {
		return fmt.Errorf("workers must be >= 0 (got %d)", opt.Workers)
	}
	groups := m.outputGroups
	nf := m.numFeatures
	width := nf + 1
	mwidth := width * width
	need := rows * groups * mwidth
	if len(out) < need {
		return fmt.Errorf("output slice too short: need %d, got %d", need, len(out))
	}
	if rows == 0 {
		return nil
	}
	if err := validateBaseMargin(opt.BaseMargin, rows, groups); err != nil {
		return err
	}
	if _, _, err := m.resolveTreeRange(opt); err != nil {
		return err
	}

	if m.BoosterName == "gblinear" {
		for row := 0; row < rows; row++ {
			xrow := input[row*cols : (row+1)*cols]
			for g := 0; g < groups; g++ {
				base := row*groups*mwidth + g*mwidth
				for j := range out[base : base+mwidth] {
					out[base+j] = 0
				}
				for f := 0; f < nf; f++ {
					x := xrow[f]
					if x != x {
						continue
					}
					out[base+f*width+f] = float32(float64(m.Weights[f*groups+g]) * float64(x))
				}
				out[base+nf*width+nf] = float32(float64(m.initialMarginAt(opt.BaseMargin, rows, row, g, groups, true)) +
					float64(m.Weights[nf*groups+g]))
			}
		}
		return nil
	}

	treeBegin, treeEnd, err := m.resolveTreeRange(opt)
	if err != nil {
		return err
	}
	return m.quadratureInteractions(input, rows, cols, treeBegin, treeEnd, out, opt)
}

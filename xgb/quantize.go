package xgb

import (
	"fmt"
	"math"
)

// DefaultQuantLevels is the number of positive quantization steps used for
// threshold quantization (0..127, matching int8 positive range).
const DefaultQuantLevels = 127

// QuantInfo describes the result of threshold quantization.
type QuantInfo struct {
	Levels            int
	QuantizedNodes    int
	SkippedNodes      int
	MaxThresholdError float64
	FeatureMin        []float64
	FeatureSpan       []float64
}

// QuantizationInfo returns a copy of the threshold quantization metadata, or
// nil when the model was not produced by QuantizeThresholds.
func (m *Model) QuantizationInfo() *QuantInfo {
	if m == nil || m.quant == nil {
		return nil
	}
	q := *m.quant
	q.FeatureMin = append([]float64(nil), m.quant.FeatureMin...)
	q.FeatureSpan = append([]float64(nil), m.quant.FeatureSpan...)
	return &q
}

// QuantizeThresholds returns a deep-copied model whose numeric comparison
// thresholds are affine-quantized per feature to the int8 positive range
// 0..levels (levels=0 selects DefaultQuantLevels). Leaf values are unchanged.
// Categorical, exact-membership and EQ/NE nodes are left unquantized.
//
// Thresholds are stored as their dequantized float32 values so the returned
// model uses the normal prediction path; the compact arena layout is rebuilt
// lazily for the quantized model.
func (m *Model) QuantizeThresholds(levels int) (*Model, error) {
	if m == nil {
		return nil, fmt.Errorf("xgb: nil model")
	}
	if levels == 0 {
		levels = DefaultQuantLevels
	}
	if levels < 1 || levels > DefaultQuantLevels {
		return nil, fmt.Errorf("quantize: levels %d out of range [1, %d]", levels, DefaultQuantLevels)
	}
	if m.BoosterName == "gblinear" || len(m.Trees) == 0 {
		return nil, fmt.Errorf("quantize: threshold quantization requires a tree model")
	}
	nFeat := m.NumFeatures()
	minV := make([]float64, nFeat)
	maxV := make([]float64, nFeat)
	seen := make([]bool, nFeat)
	for _, t := range m.Trees {
		if t == nil {
			continue
		}
		for node := range t.Left {
			if !quantizableNode(t, node) {
				continue
			}
			feat := int(t.SplitIndex[node])
			if feat < 0 || feat >= nFeat {
				continue
			}
			th := float64(t.Value[node])
			if !isFinite64(th) {
				continue
			}
			if !seen[feat] {
				minV[feat], maxV[feat], seen[feat] = th, th, true
				continue
			}
			if th < minV[feat] {
				minV[feat] = th
			}
			if th > maxV[feat] {
				maxV[feat] = th
			}
		}
	}
	span := make([]float64, nFeat)
	for i := range span {
		if seen[i] && maxV[i] > minV[i] {
			d := maxV[i] - minV[i]
			if isFinite64(d) && d > 0 {
				span[i] = d
			}
		}
	}

	out := cloneModel(m)
	quant := &QuantInfo{
		Levels:      levels,
		FeatureMin:  append([]float64(nil), minV...),
		FeatureSpan: append([]float64(nil), span...),
	}
	for _, t := range out.Trees {
		if t == nil {
			continue
		}
		for node := range t.Left {
			if !quantizableNode(t, node) {
				quant.SkippedNodes++
				continue
			}
			feat := int(t.SplitIndex[node])
			if feat < 0 || feat >= nFeat || span[feat] <= 0 {
				quant.SkippedNodes++
				continue
			}
			orig := float64(t.Value[node])
			q := int(math.Round(((orig - minV[feat]) / span[feat]) * float64(levels)))
			if q < 0 {
				q = 0
			} else if q > levels {
				q = levels
			}
			deq := minV[feat] + (float64(q)/float64(levels))*span[feat]
			dq := float32(deq)
			t.Value[node] = dq
			diff := math.Abs(float64(dq) - orig)
			if diff > quant.MaxThresholdError {
				quant.MaxThresholdError = diff
			}
			quant.QuantizedNodes++
		}
	}
	out.quant = quant
	return out, nil
}

func isFinite64(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

func quantizableNode(t *Tree, node int) bool {
	if t == nil || node < 0 || node >= len(t.Left) {
		return false
	}
	if t.isDeleted(node) || t.Left[node] == -1 {
		return false
	}
	if len(t.SplitType) > 0 && t.SplitType[node] != 0 {
		return false
	}
	if len(t.SplitOp) > 0 {
		switch t.SplitOp[node] {
		case splitOpLT, splitOpLE, splitOpGT, splitOpGE:
		default:
			return false
		}
	}
	return isFinite64(float64(t.Value[node]))
}

// cloneModel deep-copies the model payload but drops the lazily built compact
// forest and its sync.Once.
func cloneModel(m *Model) *Model {
	if m == nil {
		return nil
	}
	c := &Model{
		Version:         m.Version,
		numFeatures:     m.numFeatures,
		numClasses:      m.numClasses,
		numTargets:      m.numTargets,
		outputGroups:    m.outputGroups,
		Objective:       m.Objective,
		BoosterName:     m.BoosterName,
		Trees:           make([]*Tree, len(m.Trees)),
		TreeInfo:        append([]int32(nil), m.TreeInfo...),
		IterationIndptr: append([]int32(nil), m.IterationIndptr...),
		WeightDrop:      append([]float32(nil), m.WeightDrop...),
		NumParallelTree: m.NumParallelTree,
		Weights:         append([]float32(nil), m.Weights...),
		BaseScore:       append([]float32(nil), m.BaseScore...),
		featureNames:    append([]string(nil), m.featureNames...),
		featureTypes:    append([]string(nil), m.featureTypes...),
		Attributes:      make(map[string]string, len(m.Attributes)),
		bestIteration:   m.bestIteration,
		ignoreBest:      m.ignoreBest,
	}
	if len(m.Objective.alphas) > 0 {
		c.Objective.alphas = append([]float32(nil), m.Objective.alphas...)
	}
	for k, v := range m.Attributes {
		c.Attributes[k] = v
	}
	for i, t := range m.Trees {
		c.Trees[i] = cloneTree(t)
	}
	return c
}

func cloneTree(t *Tree) *Tree {
	if t == nil {
		return nil
	}
	return &Tree{
		Left:           append([]int32(nil), t.Left...),
		Right:          append([]int32(nil), t.Right...),
		SplitIndex:     append([]uint32(nil), t.SplitIndex...),
		Value:          append([]float32(nil), t.Value...),
		DefaultLeft:    append([]bool(nil), t.DefaultLeft...),
		SplitType:      append([]uint8(nil), t.SplitType...),
		SplitOp:        append([]uint8(nil), t.SplitOp...),
		Categories:     append([]int32(nil), t.Categories...),
		CatStart:       append([]int32(nil), t.CatStart...),
		CatEnd:         append([]int32(nil), t.CatEnd...),
		MemberValues:   append([]float32(nil), t.MemberValues...),
		MemberStart:    append([]int32(nil), t.MemberStart...),
		MemberEnd:      append([]int32(nil), t.MemberEnd...),
		SumHessian:     append([]float32(nil), t.SumHessian...),
		LossChanges:    append([]float32(nil), t.LossChanges...),
		LeafVectorSize: t.LeafVectorSize,
		LeafValues:     append([]float32(nil), t.LeafValues...),
	}
}

// QuantizeGate defines the maximum acceptable prediction drift between the
// original and quantized model.
type QuantizeGate struct {
	// MaxAbsDiff is the per-output raw-margin difference threshold above which
	// a row counts as a failure. Zero means any difference fails.
	MaxAbsDiff float64
	// HardMaxAbsDiff, when > 0, rejects the model if any row exceeds it
	// regardless of MaxFailRate.
	HardMaxAbsDiff float64
	// MaxFailRate is the maximum fraction of rows allowed to exceed MaxAbsDiff.
	MaxFailRate float64
}

// DefaultQuantizeGate is a conservative starting gate. Tune it per model
// against a representative validation sample.
func DefaultQuantizeGate() QuantizeGate {
	return QuantizeGate{MaxAbsDiff: 1e-2, MaxFailRate: 0.01}
}

// StrictQuantizeGate rejects any row whose raw margin differs by more than
// 1e-3 from the original model.
func StrictQuantizeGate() QuantizeGate {
	return QuantizeGate{MaxAbsDiff: 1e-3, MaxFailRate: 0}
}

// ParityResult summarizes original vs quantized raw-margin differences.
type ParityResult struct {
	Samples         int
	MaxAbsDiff      float64
	MeanAbsDiff     float64
	MaxThresholdErr float64
	Failures        int
}

// Pass reports whether the parity result satisfies gate.
func (r ParityResult) Pass(g QuantizeGate) bool {
	if r.Samples <= 0 {
		return false
	}
	if !isFinite64(r.MaxAbsDiff) || !isFinite64(r.MeanAbsDiff) || !isFinite64(r.MaxThresholdErr) {
		return false
	}
	if !isFinite64(g.MaxAbsDiff) || !isFinite64(g.HardMaxAbsDiff) || !isFinite64(g.MaxFailRate) {
		return false
	}
	if g.HardMaxAbsDiff > 0 && r.MaxAbsDiff > g.HardMaxAbsDiff {
		return false
	}
	if g.MaxFailRate <= 0 {
		if g.MaxAbsDiff > 0 {
			return r.MaxAbsDiff <= g.MaxAbsDiff
		}
		return r.MaxAbsDiff == 0
	}
	rate := float64(r.Failures) / float64(r.Samples)
	return rate <= g.MaxFailRate
}

// CheckQuantizedParity compares raw margins of the original and quantized
// models over the supplied dense input. opt is passed to PredictRaw (including
// iteration range and base margins).
func CheckQuantizedParity(orig, quant *Model, input []float32, rows, cols int, opt PredictOptions) (ParityResult, error) {
	return checkQuantizedParity(orig, quant, input, rows, cols, opt, nil)
}

// CheckQuantizedParityWithGate runs CheckQuantizedParity and counts rows whose
// worst output difference exceeds gate.MaxAbsDiff.
func CheckQuantizedParityWithGate(orig, quant *Model, input []float32, rows, cols int, opt PredictOptions, gate QuantizeGate) (ParityResult, error) {
	return checkQuantizedParity(orig, quant, input, rows, cols, opt, &gate)
}

func checkQuantizedParity(orig, quant *Model, input []float32, rows, cols int, opt PredictOptions, gate *QuantizeGate) (ParityResult, error) {
	var res ParityResult
	if orig == nil || quant == nil {
		return res, fmt.Errorf("quantize: nil model")
	}
	if orig.NumFeatures() != quant.NumFeatures() {
		return res, fmt.Errorf("quantize: feature count mismatch (%d vs %d)", orig.NumFeatures(), quant.NumFeatures())
	}
	if orig.OutputGroups() != quant.OutputGroups() {
		return res, fmt.Errorf("quantize: output groups mismatch (%d vs %d)", orig.OutputGroups(), quant.OutputGroups())
	}
	groups := orig.OutputGroups()
	outOrig := make([]float32, rows*groups)
	outQuant := make([]float32, rows*groups)
	if err := orig.PredictRaw(input, rows, cols, outOrig, opt); err != nil {
		return res, fmt.Errorf("quantize: original predict: %w", err)
	}
	if err := quant.PredictRaw(input, rows, cols, outQuant, opt); err != nil {
		return res, fmt.Errorf("quantize: quantized predict: %w", err)
	}
	if qi := quant.QuantizationInfo(); qi != nil {
		res.MaxThresholdErr = qi.MaxThresholdError
	}
	threshold := 0.0
	if gate != nil {
		threshold = gate.MaxAbsDiff
	}
	var sum float64
	for r := 0; r < rows; r++ {
		rowMax := 0.0
		for g := 0; g < groups; g++ {
			i := r*groups + g
			d := math.Abs(float64(outOrig[i] - outQuant[i]))
			if d > rowMax {
				rowMax = d
			}
		}
		if rowMax > res.MaxAbsDiff {
			res.MaxAbsDiff = rowMax
		}
		if gate != nil && ((threshold == 0 && rowMax > 0) || (threshold > 0 && rowMax > threshold)) {
			res.Failures++
		}
		sum += rowMax
	}
	res.Samples = rows
	if rows > 0 {
		res.MeanAbsDiff = sum / float64(rows)
	}
	return res, nil
}

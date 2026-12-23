package xgb

import (
	"fmt"
	"math"
	"sort"
)

// QuadratureTreeSHAP is the XGBoost 3.5 default TreeSHAP implementation. It
// integrates the path-dependent SHAP integral with a fixed 8-point
// Gauss-Legendre rule on [0, 1], which is exact for paths with up to 16
// distinct features and works for both scalar and vector-leaf (multi-target)
// trees.
const (
	quadratureTreeShapPoints    = 8
	quadratureTreeShapUnseen    = float32(-999.0)
	quadratureTreeShapMinWeight = float32(1e-12)
)

type quadratureRule struct {
	nodes   [quadratureTreeShapPoints]float32
	weights [quadratureTreeShapPoints]float32
}

func legendrePolynomial(n int, x float64) float64 {
	p0 := 1.0
	if n == 0 {
		return p0
	}
	p1 := x
	if n == 1 {
		return p1
	}
	for k := 2; k <= n; k++ {
		pk := ((2.0*float64(k)-1.0)*x*p1 - (float64(k)-1.0)*p0) / float64(k)
		p0 = p1
		p1 = pk
	}
	return p1
}

func legendreDerivative(n int, x, pn float64) float64 {
	nd := float64(n)
	return nd * (x*pn - legendrePolynomial(n-1, x)) / (x*x - 1.0)
}

// makeGaussLegendreQuadrature mirrors detail::MakeGaussLegendreQuadrature in
// XGBoost's quadrature.h.
func makeGaussLegendreQuadrature() quadratureRule {
	const kN = quadratureTreeShapPoints
	const eps = 1e-15
	var rule quadratureRule
	for i := 0; i < kN; i++ {
		theta := math.Pi * (float64(i) + 0.75) / (float64(kN) + 0.5)
		x := math.Cos(theta)
		for iter := 0; iter < 64; iter++ {
			pn := legendrePolynomial(kN, x)
			dpn := legendreDerivative(kN, x, pn)
			dx := pn / dpn
			x -= dx
			if math.Abs(dx) < eps {
				break
			}
		}
		pn := legendrePolynomial(kN, x)
		dpn := legendreDerivative(kN, x, pn)
		w := 2.0 / ((1.0 - x*x) * dpn * dpn)
		outIdx := kN - 1 - i
		rule.nodes[outIdx] = float32(0.5 * (x + 1.0))
		rule.weights[outIdx] = float32(0.5 * w)
	}
	return rule
}

var quadratureRule8 = makeGaussLegendreQuadrature()

func quadratureBranchWeight(cover, parentCover float32) float32 {
	if parentCover <= 0 {
		return 0.5
	}
	weight := cover / parentCover
	if weight < quadratureTreeShapMinWeight {
		return quadratureTreeShapMinWeight
	}
	return weight
}

func makeQuadratureCoverRatios(t *Tree) ([]float32, error) {
	n := len(t.Left)
	if len(t.SumHessian) != n {
		return nil, fmt.Errorf("tree is missing sum_hessian statistics; load the model with LoadOptions{KeepStats: true}")
	}
	out := make([]float32, n)
	for i := range out {
		out[i] = 1
	}
	for i := 0; i < n; i++ {
		if t.isDeleted(i) || t.Left[i] == -1 {
			continue
		}
		parentCover := t.SumHessian[i]
		left, right := t.Left[i], t.Right[i]
		if parentCover < 0 || t.SumHessian[left] < 0 || t.SumHessian[right] < 0 {
			return nil, fmt.Errorf("QuadratureTreeSHAP is undefined for trees with negative cover (node %d)", i)
		}
		out[left] = quadratureBranchWeight(t.SumHessian[left], parentCover)
		out[right] = quadratureBranchWeight(t.SumHessian[right], parentCover)
	}
	return out, nil
}

func makeQuadratureSplitFeatures(t *Tree) []int {
	var features []int
	for i := range t.Left {
		if t.isDeleted(i) || t.Left[i] == -1 {
			continue
		}
		features = append(features, int(t.SplitIndex[i]))
	}
	if len(features) == 0 {
		return nil
	}
	sort.Ints(features)
	out := features[:1]
	for _, f := range features[1:] {
		if f != out[len(out)-1] {
			out = append(out, f)
		}
	}
	return out
}

func quadratureIsLeaf(t *Tree, node int32) bool {
	return t.isDeleted(int(node)) || t.Left[node] == -1
}

func fillQuadratureRootMeanScalar(t *Tree, node int32) (float64, error) {
	if quadratureIsLeaf(t, node) {
		return float64(t.Value[node]), nil
	}
	left, right := t.Left[node], t.Right[node]
	parentCover := t.SumHessian[node]
	if parentCover < 0 || t.SumHessian[left] < 0 || t.SumHessian[right] < 0 {
		return 0, fmt.Errorf("QuadratureTreeSHAP is undefined for trees with negative cover")
	}
	leftMean, err := fillQuadratureRootMeanScalar(t, left)
	if err != nil {
		return 0, err
	}
	rightMean, err := fillQuadratureRootMeanScalar(t, right)
	if err != nil {
		return 0, err
	}
	if parentCover == 0 {
		return 0.5 * (leftMean + rightMean), nil
	}
	return (leftMean*float64(t.SumHessian[left]) + rightMean*float64(t.SumHessian[right])) / float64(parentCover), nil
}

func fillQuadratureRootMeansVector(t *Tree, out []float64) error {
	nTargets := t.LeafVectorSize
	type frame struct {
		node   int32
		weight float64
	}
	stack := []frame{{node: 0, weight: 1}}
	for len(stack) > 0 {
		fr := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		node := fr.node
		if quadratureIsLeaf(t, node) {
			base := int(node) * nTargets
			for k := 0; k < nTargets; k++ {
				out[k] += fr.weight * float64(t.LeafValues[base+k])
			}
			continue
		}
		left, right := t.Left[node], t.Right[node]
		parentCover := t.SumHessian[node]
		if parentCover < 0 || t.SumHessian[left] < 0 || t.SumHessian[right] < 0 {
			return fmt.Errorf("QuadratureTreeSHAP is undefined for trees with negative cover")
		}
		if parentCover == 0 {
			stack = append(stack,
				frame{node: right, weight: fr.weight * 0.5},
				frame{node: left, weight: fr.weight * 0.5})
		} else {
			stack = append(stack,
				frame{node: right, weight: fr.weight * float64(t.SumHessian[right]) / float64(parentCover)},
				frame{node: left, weight: fr.weight * float64(t.SumHessian[left]) / float64(parentCover)})
		}
	}
	return nil
}

type quadratureTreeData struct {
	tree          *Tree
	coverRatios   []float32
	splitFeatures []int
}

type quadratureEntry struct {
	treeIdx   int
	targetIdx int
	groupIdx  int
	weight    float32
}

type quadratureModelData struct {
	trees          []*quadratureTreeData
	entriesByGroup [][]quadratureEntry
	rootMeanSums   []float32
}

func (m *Model) buildQuadratureModelData(treeBegin, treeEnd int) (*quadratureModelData, error) {
	groups := m.outputGroups
	nTrees := treeEnd - treeBegin
	out := &quadratureModelData{
		trees:          make([]*quadratureTreeData, nTrees),
		entriesByGroup: make([][]quadratureEntry, groups),
	}
	rootMeanSums := make([]float64, groups)
	hasWeightDrop := len(m.WeightDrop) > 0
	for i := 0; i < nTrees; i++ {
		ti := treeBegin + i
		t := m.Trees[ti]
		coverRatios, err := makeQuadratureCoverRatios(t)
		if err != nil {
			return nil, fmt.Errorf("tree %d: %w", ti, err)
		}
		td := &quadratureTreeData{
			tree:          t,
			coverRatios:   coverRatios,
			splitFeatures: makeQuadratureSplitFeatures(t),
		}
		weight := m.treeWeight(ti, hasWeightDrop)
		if t.isVectorLeaf() {
			if t.LeafVectorSize != groups {
				return nil, fmt.Errorf("tree %d: vector-leaf size %d != output groups %d", ti, t.LeafVectorSize, groups)
			}
			rootMeans := make([]float64, t.LeafVectorSize)
			if err := fillQuadratureRootMeansVector(t, rootMeans); err != nil {
				return nil, fmt.Errorf("tree %d: %w", ti, err)
			}
			for target := 0; target < t.LeafVectorSize; target++ {
				out.entriesByGroup[target] = append(out.entriesByGroup[target], quadratureEntry{
					treeIdx:   i,
					targetIdx: target,
					groupIdx:  target,
					weight:    weight,
				})
				rootMeanSums[target] += rootMeans[target] * float64(weight)
			}
		} else {
			rootMean, err := fillQuadratureRootMeanScalar(t, 0)
			if err != nil {
				return nil, fmt.Errorf("tree %d: %w", ti, err)
			}
			gid := 0
			if groups > 1 {
				gid = int(m.TreeInfo[ti])
			}
			out.entriesByGroup[gid] = append(out.entriesByGroup[gid], quadratureEntry{
				treeIdx:   i,
				targetIdx: 0,
				groupIdx:  gid,
				weight:    weight,
			})
			rootMeanSums[gid] += rootMean * float64(weight)
		}
		out.trees[i] = td
	}
	out.rootMeanSums = make([]float32, groups)
	for g := range rootMeanSums {
		out.rootMeanSums[g] = float32(rootMeanSums[g])
	}
	return out, nil
}

type quadraturePathFeature struct {
	splitIndex    int
	partnerFactor [quadratureTreeShapPoints]float32
}

func extractQuadratureEdgeTerms(rule *quadratureRule, hVals *[quadratureTreeShapPoints]float32, pEnter, pExit float32) [quadratureTreeShapPoints]float32 {
	var terms [quadratureTreeShapPoints]float32
	alphaEnter := pEnter - 1
	if pExit == 1 {
		for i := 0; i < quadratureTreeShapPoints; i++ {
			terms[i] = hVals[i] * (alphaEnter / (1 + alphaEnter*rule.nodes[i]))
		}
		return terms
	}
	alphaExit := pExit - 1
	for i := 0; i < quadratureTreeShapPoints; i++ {
		terms[i] = hVals[i] * (alphaEnter/(1+alphaEnter*rule.nodes[i]) -
			alphaExit/(1+alphaExit*rule.nodes[i]))
	}
	return terms
}

type quadratureRunner struct {
	tree        *Tree
	coverRatios []float32
	targetIdx   int
	row         []float32
	rule        *quadratureRule
	pathProb    []float32

	// Additive mode target (interaction == false).
	interaction bool
	phi         []float32

	// Interaction mode state.
	diag          []float32
	matrix        []float32
	ncols         int
	scale         float32
	pathFeatures  []quadraturePathFeature
	nPathFeatures int
}

func (r *quadratureRunner) setPartnerFactor(splitIndex int, value float32) {
	p := r.nPathFeatures
	for p > 0 {
		p--
		if r.pathFeatures[p].splitIndex == splitIndex {
			alpha := value - 1
			factor := &r.pathFeatures[p].partnerFactor
			for i := 0; i < quadratureTreeShapPoints; i++ {
				factor[i] = alpha / (1 + alpha*r.rule.nodes[i])
			}
			return
		}
	}
}

func (r *quadratureRunner) enterFeature(splitIndex int, pEnter float32, firstOnPath bool) {
	if !r.interaction {
		return
	}
	if firstOnPath {
		r.pathFeatures[r.nPathFeatures].splitIndex = splitIndex
		r.nPathFeatures++
	}
	r.setPartnerFactor(splitIndex, pEnter)
}

func (r *quadratureRunner) leaveFeature(splitIndex int, pOld float32, firstOnPath bool) {
	if !r.interaction {
		return
	}
	if firstOnPath {
		r.nPathFeatures--
	} else {
		r.setPartnerFactor(splitIndex, pOld)
	}
}

func (r *quadratureRunner) handleReturn(splitIndex int, hVals *[quadratureTreeShapPoints]float32, pEnter, pExit float32) {
	terms := extractQuadratureEdgeTerms(r.rule, hVals, pEnter, pExit)
	var edgeDelta float32
	if !r.interaction {
		for i := 0; i < quadratureTreeShapPoints; i++ {
			edgeDelta += r.rule.weights[i] * terms[i]
		}
		r.phi[splitIndex] += edgeDelta
		return
	}
	for i := 0; i < quadratureTreeShapPoints; i++ {
		terms[i] *= r.rule.weights[i]
		edgeDelta += terms[i]
	}
	r.diag[splitIndex] += r.scale * edgeDelta
	for p := 0; p < r.nPathFeatures; p++ {
		partner := &r.pathFeatures[p]
		if partner.splitIndex == splitIndex {
			continue
		}
		var pairDelta float32
		for i := 0; i < quadratureTreeShapPoints; i++ {
			pairDelta += terms[i] * partner.partnerFactor[i]
		}
		r.matrix[splitIndex*r.ncols+partner.splitIndex] += r.scale * pairDelta
	}
}

func (r *quadratureRunner) visitChild(splitNode, childNode int32, childWeight float32, satisfies bool, cVals *[quadratureTreeShapPoints]float32, wProd float32, outH *[quadratureTreeShapPoints]float32) {
	splitIndex := int(r.tree.SplitIndex[splitNode])
	pOld := r.pathProb[splitIndex]
	var pEnter float32
	if pOld == quadratureTreeShapUnseen {
		if satisfies {
			pEnter = 1.0 / childWeight
		}
	} else if satisfies {
		pEnter = pOld / childWeight
	}
	cChild := *cVals
	alphaEnter := pEnter - 1
	for i := 0; i < quadratureTreeShapPoints; i++ {
		cChild[i] *= 1 + alphaEnter*r.rule.nodes[i]
	}
	if pOld != quadratureTreeShapUnseen {
		alphaOld := pOld - 1
		if alphaOld != 0 {
			for i := 0; i < quadratureTreeShapPoints; i++ {
				cChild[i] /= 1 + alphaOld*r.rule.nodes[i]
			}
		}
	}
	r.pathProb[splitIndex] = pEnter
	firstOnPath := pOld == quadratureTreeShapUnseen
	r.enterFeature(splitIndex, pEnter, firstOnPath)
	r.runNode(childNode, &cChild, wProd*childWeight, outH)
	pExit := pOld
	if firstOnPath {
		pExit = 1
	}
	r.handleReturn(splitIndex, outH, pEnter, pExit)
	r.leaveFeature(splitIndex, pOld, firstOnPath)
	r.pathProb[splitIndex] = pOld
}

func (r *quadratureRunner) runNode(node int32, cVals *[quadratureTreeShapPoints]float32, wProd float32, outH *[quadratureTreeShapPoints]float32) {
	if quadratureIsLeaf(r.tree, node) {
		var leafValue float32
		if r.tree.isVectorLeaf() {
			leafValue = r.tree.LeafValues[int(node)*r.tree.LeafVectorSize+r.targetIdx]
		} else {
			leafValue = r.tree.Value[node]
		}
		leafScale := wProd * leafValue
		for i := 0; i < quadratureTreeShapPoints; i++ {
			outH[i] = cVals[i] * leafScale
		}
		return
	}
	left, right := r.tree.Left[node], r.tree.Right[node]
	leftWeight := r.coverRatios[left]
	rightWeight := r.coverRatios[right]
	goesLeft := r.tree.routeLeft(node, r.row[int(r.tree.SplitIndex[node])])
	var rightH [quadratureTreeShapPoints]float32
	r.visitChild(node, left, leftWeight, goesLeft, cVals, wProd, outH)
	r.visitChild(node, right, rightWeight, !goesLeft, cVals, wProd, &rightH)
	for i := 0; i < quadratureTreeShapPoints; i++ {
		outH[i] += rightH[i]
	}
}

func (r *quadratureRunner) run() {
	if quadratureIsLeaf(r.tree, 0) {
		return
	}
	var cInit [quadratureTreeShapPoints]float32
	for i := range cInit {
		cInit[i] = 1
	}
	var hVals [quadratureTreeShapPoints]float32
	r.runNode(0, &cInit, 1, &hVals)
}

type quadratureScratch struct {
	acc          []float32
	treeContribs []float32
	pathProb     []float32
	diag         []float32
	pathFeatures []quadraturePathFeature
}

func newQuadratureScratch(groups, nf, width int, interactions bool) *quadratureScratch {
	s := &quadratureScratch{
		treeContribs: make([]float32, nf),
		pathProb:     make([]float32, nf),
	}
	for i := range s.pathProb {
		s.pathProb[i] = quadratureTreeShapUnseen
	}
	if interactions {
		s.diag = make([]float32, width)
		s.pathFeatures = make([]quadraturePathFeature, nf)
	} else {
		s.acc = make([]float32, groups*width)
	}
	return s
}

func (m *Model) quadratureContribs(input []float32, rows, cols, treeBegin, treeEnd int, out []float32, opt PredictOptions) error {
	groups := m.outputGroups
	nf := m.numFeatures
	width := nf + 1
	md, err := m.buildQuadratureModelData(treeBegin, treeEnd)
	if err != nil {
		return err
	}
	workers, _ := resolveWorkers(opt.Workers, rows)
	makeScratch := func() *quadratureScratch {
		return newQuadratureScratch(groups, nf, width, false)
	}
	runShapRows(rows, workers, func(row int, sc *quadratureScratch) {
		acc := sc.acc
		for i := range acc {
			acc[i] = 0
		}
		xrow := input[row*cols : (row+1)*cols]
		for g := 0; g < groups; g++ {
			off := g * width
			for _, entry := range md.entriesByGroup[g] {
				td := md.trees[entry.treeIdx]
				for _, f := range td.splitFeatures {
					sc.treeContribs[f] = 0
				}
				runner := quadratureRunner{
					tree:        td.tree,
					coverRatios: td.coverRatios,
					targetIdx:   entry.targetIdx,
					row:         xrow,
					rule:        &quadratureRule8,
					pathProb:    sc.pathProb,
					phi:         sc.treeContribs,
				}
				runner.run()
				for _, f := range td.splitFeatures {
					acc[off+f] += sc.treeContribs[f] * entry.weight
				}
			}
			acc[off+nf] += md.rootMeanSums[g] + m.initialMarginAt(opt.BaseMargin, rows, row, g, groups, false)
		}
		outBase := row * groups * width
		for i, v := range acc {
			out[outBase+i] = v
		}
	}, makeScratch)
	return nil
}

func (m *Model) quadratureInteractions(input []float32, rows, cols, treeBegin, treeEnd int, out []float32, opt PredictOptions) error {
	groups := m.outputGroups
	nf := m.numFeatures
	width := nf + 1
	mwidth := width * width
	md, err := m.buildQuadratureModelData(treeBegin, treeEnd)
	if err != nil {
		return err
	}
	workers, _ := resolveWorkers(opt.Workers, rows)
	makeScratch := func() *quadratureScratch {
		return newQuadratureScratch(groups, nf, width, true)
	}
	runShapRows(rows, workers, func(row int, sc *quadratureScratch) {
		xrow := input[row*cols : (row+1)*cols]
		for g := 0; g < groups; g++ {
			matrixBase := row*groups*mwidth + g*mwidth
			matrix := out[matrixBase : matrixBase+mwidth]
			for i := range matrix {
				matrix[i] = 0
			}
			diag := sc.diag
			for i := range diag {
				diag[i] = 0
			}
			for _, entry := range md.entriesByGroup[g] {
				td := md.trees[entry.treeIdx]
				runner := quadratureRunner{
					tree:         td.tree,
					coverRatios:  td.coverRatios,
					targetIdx:    entry.targetIdx,
					row:          xrow,
					rule:         &quadratureRule8,
					pathProb:     sc.pathProb,
					interaction:  true,
					diag:         diag,
					matrix:       matrix,
					ncols:        width,
					scale:        entry.weight,
					pathFeatures: sc.pathFeatures,
				}
				runner.run()
			}
			diag[nf] += md.rootMeanSums[g] + m.initialMarginAt(opt.BaseMargin, rows, row, g, groups, false)
			for r := 0; r < width; r++ {
				for c := r + 1; c < width; c++ {
					sym := 0.5 * (matrix[r*width+c] + matrix[c*width+r])
					matrix[r*width+c] = sym
					matrix[c*width+r] = sym
				}
			}
			for r := 0; r < width; r++ {
				value := diag[r]
				for c := 0; c < width; c++ {
					if c != r {
						value -= matrix[r*width+c]
					}
				}
				matrix[r*width+r] = value
			}
		}
	}, makeScratch)
	return nil
}

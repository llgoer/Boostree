package boostree

import (
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/llgoer/boostree/transformation"
	"github.com/llgoer/boostree/util"
	"github.com/llgoer/boostree/xgb"
)

// xgNativeEnsemble adapts the modern pure-Go xgb.Model to the legacy Ensemble
// interface. Its default iteration range follows the sklearn wrapper and
// truncates to best_iteration+1 when the model carries that attribute.
type xgNativeEnsemble struct {
	model           *xgb.Model
	nFeatures       int
	rawOutputGroups int
	nEstimators     int
	usableLayers    int
	parallel        int
	leafTreeEnd     int
	mappingBase     []int
	leafCounts      []int
	pool            sync.Pool
	batchPool       sync.Pool
}

type xgNativeScratch struct {
	fvals []float32
	raw   []float32
	leaf  []float32
}

type xgNativeBatchScratch struct {
	in32  []float32
	raw32 []float32
}

func newNativeEnsemble(m *xgb.Model, loadTransformation bool) (*Ensemble, error) {
	if m == nil {
		return nil, fmt.Errorf("nil xgboost model")
	}
	e := &xgNativeEnsemble{
		model:           m,
		nFeatures:       m.NumFeatures(),
		rawOutputGroups: m.OutputGroups(),
	}
	e.pool.New = func() any { return &xgNativeScratch{} }
	e.batchPool.New = func() any { return &xgNativeBatchScratch{} }

	if m.BoosterName == "gblinear" {
		e.nEstimators = 1
		e.parallel = 1
	} else {
		layers := m.NumIterations()
		if layers <= 0 {
			return nil, fmt.Errorf("xgboost model has no boosting iterations")
		}
		usable := layers
		if best, ok := m.BestIteration(); ok {
			if end := best + 1; end < usable {
				usable = end
			}
		}
		if usable < 1 {
			usable = 1
		}

		// Tree layout in a layer is group-major with num_parallel_tree trees
		// per group. Use the maximum observed count so hand-crafted models with
		// an inconsistent num_parallel_tree still map without collisions.
		parallel := m.NumParallelTree
		if parallel < 1 {
			parallel = 1
		}
		for l := 0; l < usable; l++ {
			counts := make(map[int]int)
			begin, end := int(m.IterationIndptr[l]), int(m.IterationIndptr[l+1])
			for ti := begin; ti < end; ti++ {
				g := int(m.TreeInfo[ti])
				counts[g]++
				if counts[g] > parallel {
					parallel = counts[g]
				}
			}
		}

		nEstimators := usable * parallel
		treeEnd := int(m.IterationIndptr[usable])
		mapping := make([]int, len(m.Trees))
		for i := range mapping {
			mapping[i] = -1
		}
		allLeaves := m.NLeaves()
		leafCounts := make([]int, len(m.Trees))
		for l := 0; l < usable; l++ {
			counts := make(map[int]int)
			begin, end := int(m.IterationIndptr[l]), int(m.IterationIndptr[l+1])
			for ti := begin; ti < end; ti++ {
				g := int(m.TreeInfo[ti])
				sub := counts[g]
				counts[g]++
				pos := l*parallel + sub
				if pos >= nEstimators {
					continue
				}
				mapping[ti] = g*nEstimators + pos
				if ti < len(allLeaves) {
					leafCounts[ti] = allLeaves[ti]
				}
			}
		}
		e.nEstimators = nEstimators
		e.usableLayers = usable
		e.parallel = parallel
		e.leafTreeEnd = treeEnd
		e.mappingBase = mapping
		e.leafCounts = leafCounts
	}

	return &Ensemble{
		ensembleBaseInterface: e,
		transform:             newNativeTransform(m, loadTransformation),
	}, nil
}

func (e *xgNativeEnsemble) NEstimators() int {
	return e.nEstimators
}

func (e *xgNativeEnsemble) NRawOutputGroups() int {
	return e.rawOutputGroups
}

func (e *xgNativeEnsemble) NFeatures() int {
	return e.nFeatures
}

func (e *xgNativeEnsemble) NLeaves() []int {
	if e.model.BoosterName == "gblinear" {
		return []int{}
	}
	nleaves := make([]int, e.rawOutputGroups*e.nEstimators)
	for ti := 0; ti < e.leafTreeEnd && ti < len(e.mappingBase); ti++ {
		base := e.mappingBase[ti]
		if base < 0 || base >= len(nleaves) {
			continue
		}
		nleaves[base] = e.leafCounts[ti]
	}
	return nleaves
}

func (e *xgNativeEnsemble) Name() string {
	return "xgboost." + e.model.BoosterName
}

func (e *xgNativeEnsemble) adjustNEstimators(nEstimators int) int {
	if nEstimators > 0 {
		return util.MinInt(nEstimators, e.NEstimators())
	}
	return e.NEstimators()
}

func (e *xgNativeEnsemble) predictOptions(nEstimators int) xgb.PredictOptions {
	var opt xgb.PredictOptions
	if e.model.BoosterName == "gblinear" {
		return opt
	}
	if nEstimators <= 0 || nEstimators >= e.nEstimators {
		opt.IterationEnd = e.usableLayers
		return opt
	}
	end := (nEstimators + e.parallel - 1) / e.parallel
	if end < 1 {
		end = 1
	}
	if end > e.usableLayers {
		end = e.usableLayers
	}
	opt.IterationEnd = end
	return opt
}

func (e *xgNativeEnsemble) fillFeatureScratch(fvals []float64, sc *xgNativeScratch) {
	if cap(sc.fvals) < e.nFeatures {
		sc.fvals = make([]float32, e.nFeatures)
	} else {
		sc.fvals = sc.fvals[:e.nFeatures]
	}
	for i := 0; i < e.nFeatures; i++ {
		if i < len(fvals) {
			sc.fvals[i] = float32(fvals[i])
		} else {
			sc.fvals[i] = float32(math.NaN())
		}
	}
}

func (e *xgNativeEnsemble) batchWorkers(rows, nThreads int) int {
	if rows <= BatchSize || nThreads == 0 || nThreads == 1 {
		return 1
	}
	if nThreads > runtime.GOMAXPROCS(0) || nThreads < 1 {
		nThreads = runtime.GOMAXPROCS(0)
	}
	if nThreads > rows {
		nThreads = rows
	}
	if nThreads < 1 {
		nThreads = 1
	}
	return nThreads
}

func (e *xgNativeEnsemble) predictRawCSRBatch(indptr, cols []int, vals []float64, out []float64, nEstimators, nThreads int) error {
	rows := len(indptr) - 1
	if rows <= 0 {
		return nil
	}
	sc := e.batchPool.Get().(*xgNativeBatchScratch)
	defer e.batchPool.Put(sc)
	if cap(sc.in32) < len(vals) {
		sc.in32 = make([]float32, len(vals))
	} else {
		sc.in32 = sc.in32[:len(vals)]
	}
	for i, v := range vals {
		sc.in32[i] = float32(v)
	}
	need := rows * e.rawOutputGroups
	if cap(sc.raw32) < need {
		sc.raw32 = make([]float32, need)
	} else {
		sc.raw32 = sc.raw32[:need]
	}
	opt := e.predictOptions(nEstimators)
	opt.Workers = e.batchWorkers(rows, nThreads)
	if err := e.model.PredictRawCSR(indptr, cols, sc.in32, rows, e.nFeatures, sc.raw32, opt); err != nil {
		return err
	}
	for i, v := range sc.raw32 {
		out[i] = float64(v)
	}
	return nil
}

func (e *xgNativeEnsemble) predictRawDenseBatch(vals []float64, rows, cols int, out []float64, nEstimators, nThreads int) error {
	if rows <= 0 {
		return nil
	}
	sc := e.batchPool.Get().(*xgNativeBatchScratch)
	defer e.batchPool.Put(sc)
	needIn := rows * e.nFeatures
	if cap(sc.in32) < needIn {
		sc.in32 = make([]float32, needIn)
	} else {
		sc.in32 = sc.in32[:needIn]
	}
	for r := 0; r < rows; r++ {
		src := vals[r*cols : (r+1)*cols]
		dst := sc.in32[r*e.nFeatures : (r+1)*e.nFeatures]
		for c := 0; c < e.nFeatures; c++ {
			dst[c] = float32(src[c])
		}
	}
	need := rows * e.rawOutputGroups
	if cap(sc.raw32) < need {
		sc.raw32 = make([]float32, need)
	} else {
		sc.raw32 = sc.raw32[:need]
	}
	opt := e.predictOptions(nEstimators)
	opt.Workers = e.batchWorkers(rows, nThreads)
	if err := e.model.PredictRaw(sc.in32, rows, e.nFeatures, sc.raw32, opt); err != nil {
		return err
	}
	for i, v := range sc.raw32 {
		out[i] = float64(v)
	}
	return nil
}

func (e *xgNativeEnsemble) predictCSRBatch(indptr, cols []int, vals []float64, out []float64, nEstimators, nThreads int) error {
	rows := len(indptr) - 1
	if rows <= 0 {
		return nil
	}
	sc := e.batchPool.Get().(*xgNativeBatchScratch)
	defer e.batchPool.Put(sc)
	if cap(sc.in32) < len(vals) {
		sc.in32 = make([]float32, len(vals))
	} else {
		sc.in32 = sc.in32[:len(vals)]
	}
	for i, v := range vals {
		sc.in32[i] = float32(v)
	}
	need := rows * e.model.TransformedOutputGroups()
	if cap(sc.raw32) < need {
		sc.raw32 = make([]float32, need)
	} else {
		sc.raw32 = sc.raw32[:need]
	}
	opt := e.predictOptions(nEstimators)
	opt.Workers = e.batchWorkers(rows, nThreads)
	if err := e.model.PredictCSR(indptr, cols, sc.in32, rows, e.nFeatures, sc.raw32, opt); err != nil {
		return err
	}
	for i, v := range sc.raw32 {
		out[i] = float64(v)
	}
	return nil
}

func (e *xgNativeEnsemble) predictDenseBatch(vals []float64, rows, cols int, out []float64, nEstimators, nThreads int) error {
	if rows <= 0 {
		return nil
	}
	sc := e.batchPool.Get().(*xgNativeBatchScratch)
	defer e.batchPool.Put(sc)
	needIn := rows * e.nFeatures
	if cap(sc.in32) < needIn {
		sc.in32 = make([]float32, needIn)
	} else {
		sc.in32 = sc.in32[:needIn]
	}
	for r := 0; r < rows; r++ {
		src := vals[r*cols : (r+1)*cols]
		dst := sc.in32[r*e.nFeatures : (r+1)*e.nFeatures]
		for c := 0; c < e.nFeatures; c++ {
			dst[c] = float32(src[c])
		}
	}
	need := rows * e.model.TransformedOutputGroups()
	if cap(sc.raw32) < need {
		sc.raw32 = make([]float32, need)
	} else {
		sc.raw32 = sc.raw32[:need]
	}
	opt := e.predictOptions(nEstimators)
	opt.Workers = e.batchWorkers(rows, nThreads)
	if err := e.model.Predict(sc.in32, rows, e.nFeatures, sc.raw32, opt); err != nil {
		return err
	}
	for i, v := range sc.raw32 {
		out[i] = float64(v)
	}
	return nil
}

func (e *xgNativeEnsemble) predictInner(fvals []float64, nEstimators int, predictions []float64, startIndex int) {
	sc := e.pool.Get().(*xgNativeScratch)
	e.fillFeatureScratch(fvals, sc)
	if cap(sc.raw) < e.rawOutputGroups {
		sc.raw = make([]float32, e.rawOutputGroups)
	} else {
		sc.raw = sc.raw[:e.rawOutputGroups]
	}
	opt := e.predictOptions(nEstimators)
	if err := e.model.PredictRaw(sc.fvals, 1, e.nFeatures, sc.raw, opt); err != nil {
		for k := 0; k < e.rawOutputGroups && startIndex+k < len(predictions); k++ {
			predictions[startIndex+k] = 0.0
		}
	} else {
		for k := 0; k < e.rawOutputGroups && startIndex+k < len(predictions); k++ {
			predictions[startIndex+k] = float64(sc.raw[k])
		}
	}
	e.pool.Put(sc)
}

func (e *xgNativeEnsemble) predictLeafIndicesInner(fvals []float64, nEstimators int, predictions []float64, startIndex int) {
	nResults := e.rawOutputGroups * nEstimators
	for k := 0; k < nResults && startIndex+k < len(predictions); k++ {
		predictions[startIndex+k] = 0.0
	}
	if e.model.BoosterName == "gblinear" {
		return
	}
	sc := e.pool.Get().(*xgNativeScratch)
	e.fillFeatureScratch(fvals, sc)
	opt := e.predictOptions(nEstimators)
	treeEnd := e.leafTreeEnd
	if opt.IterationEnd > 0 && opt.IterationEnd <= e.usableLayers {
		treeEnd = int(e.model.IterationIndptr[opt.IterationEnd])
	}
	if cap(sc.leaf) < treeEnd {
		sc.leaf = make([]float32, treeEnd)
	} else {
		sc.leaf = sc.leaf[:treeEnd]
	}
	if err := e.model.PredictLeafIndicesWithOptions(sc.fvals, 1, e.nFeatures, sc.leaf, opt); err != nil {
		e.pool.Put(sc)
		return
	}
	for ti := 0; ti < treeEnd && ti < len(e.mappingBase); ti++ {
		base := e.mappingBase[ti]
		if base < 0 || startIndex+base >= len(predictions) {
			continue
		}
		predictions[startIndex+base] = float64(sc.leaf[ti])
	}
	e.pool.Put(sc)
}

func (e *xgNativeEnsemble) resetFVals(fvals []float64) {
	for j := 0; j < len(fvals); j++ {
		fvals[j] = math.NaN()
	}
}

// xgObjectiveTransform applies an xgb.Model objective transform while
// satisfying the legacy transformation.Transform interface.
type xgObjectiveTransform struct {
	model         *xgb.Model
	typ           transformation.TransformType
	nOutputGroups int
	name          string
}

func (t *xgObjectiveTransform) Transform(rawPredictions []float64, outputPredictions []float64, startIndex int) error {
	if t.typ == transformation.Logistic && t.nOutputGroups == 1 && len(rawPredictions) == 1 {
		x := float32(rawPredictions[0])
		v := -x
		if v > 88.7 {
			v = 88.7
		}
		y := float32(1.0 / (float32(math.Exp(float64(v))) + 1.0 + 1e-16))
		if startIndex < len(outputPredictions) {
			outputPredictions[startIndex] = float64(y)
		}
		return nil
	}
	if t.typ == transformation.Exponential && t.nOutputGroups == 1 && len(rawPredictions) == 1 {
		y := float32(math.Exp(float64(float32(rawPredictions[0]))))
		if startIndex < len(outputPredictions) {
			outputPredictions[startIndex] = float64(y)
		}
		return nil
	}
	var rawStack [8]float32
	var outStack [8]float32
	var raw32 []float32
	if len(rawPredictions) <= len(rawStack) {
		raw32 = rawStack[:len(rawPredictions)]
	} else {
		raw32 = make([]float32, len(rawPredictions))
	}
	for i, v := range rawPredictions {
		raw32[i] = float32(v)
	}
	var out32 []float32
	if t.nOutputGroups <= len(outStack) {
		out32 = outStack[:t.nOutputGroups]
	} else {
		out32 = make([]float32, t.nOutputGroups)
	}
	if err := t.model.Objective.Transform(raw32, 1, out32); err != nil {
		return err
	}
	for i, v := range out32 {
		if startIndex+i < len(outputPredictions) {
			outputPredictions[startIndex+i] = float64(v)
		}
	}
	return nil
}

func (t *xgObjectiveTransform) NOutputGroups() int {
	return t.nOutputGroups
}

func (t *xgObjectiveTransform) Type() transformation.TransformType {
	return t.typ
}

func (t *xgObjectiveTransform) Name() string {
	return t.name
}

func newNativeTransform(m *xgb.Model, loadTransformation bool) transformation.Transform {
	if !loadTransformation {
		return &transformation.TransformRaw{NumOutputGroups: m.OutputGroups()}
	}
	name := m.ObjectiveName()
	switch name {
	case "binary:logistic", "reg:logistic":
		return &xgObjectiveTransform{model: m, typ: transformation.Logistic, nOutputGroups: 1, name: name}
	case "multi:softprob":
		return &xgObjectiveTransform{model: m, typ: transformation.Softmax, nOutputGroups: m.TransformedOutputGroups(), name: name}
	case "multi:softmax":
		return &xgObjectiveTransform{model: m, typ: transformation.Custom, nOutputGroups: m.TransformedOutputGroups(), name: name}
	case "count:poisson", "reg:gamma", "reg:tweedie", "survival:aft", "survival:cox":
		return &xgObjectiveTransform{model: m, typ: transformation.Exponential, nOutputGroups: m.TransformedOutputGroups(), name: name}
	case "binary:hinge", "reg:squaredlog1perror":
		return &xgObjectiveTransform{model: m, typ: transformation.Custom, nOutputGroups: m.TransformedOutputGroups(), name: name}
	default:
		// Identity-like objectives (regression/ranking/binary:logitraw).
		return &transformation.TransformRaw{NumOutputGroups: m.TransformedOutputGroups()}
	}
}

// XGBModel returns the underlying modern xgb.Model when this Ensemble was
// loaded from an XGBoost JSON/UBJSON model. It returns nil for legacy binary,
// LightGBM and sklearn models.
func (e *Ensemble) XGBModel() *xgb.Model {
	if e == nil {
		return nil
	}
	if native, ok := e.ensembleBaseInterface.(*xgNativeEnsemble); ok {
		return native.model
	}
	return nil
}

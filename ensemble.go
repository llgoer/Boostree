package boostree

import (
	"fmt"
	"runtime"
	"sync"

	"github.com/llgoer/boostree/transformation"
)

// BatchSize for parallel task
const BatchSize = 16

type ensembleBaseInterface interface {
	NEstimators() int
	NRawOutputGroups() int
	NFeatures() int
	NLeaves() []int
	Name() string
	adjustNEstimators(nEstimators int) int
	predictInner(fvals []float64, nEstimators int, predictions []float64, startIndex int)
	predictLeafIndicesInner(fvals []float64, nEstimators int, predictions []float64, startIndex int)
	resetFVals(fvals []float64)
}

// Optional batch fast paths for ensembles backed by a vectorized runtime.
type ensembleRawCSRBatchPredictor interface {
	predictRawCSRBatch(indptr, cols []int, vals []float64, out []float64, nEstimators, nThreads int) error
}

type ensembleRawDenseBatchPredictor interface {
	predictRawDenseBatch(vals []float64, rows, cols int, out []float64, nEstimators, nThreads int) error
}

type ensembleTransformedCSRBatchPredictor interface {
	predictCSRBatch(indptr, cols []int, vals []float64, out []float64, nEstimators, nThreads int) error
}

type ensembleTransformedDenseBatchPredictor interface {
	predictDenseBatch(vals []float64, rows, cols int, out []float64, nEstimators, nThreads int) error
}

// Ensemble is a common wrapper for all models
type Ensemble struct {
	ensembleBaseInterface
	transform transformation.Transform
}

type ensembleRawScratch struct {
	buf []float64
	out [8]float64
}

var ensembleRawScratchPool = sync.Pool{
	New: func() any { return &ensembleRawScratch{buf: make([]float64, 8)} },
}

func (e *Ensemble) needsRawScratch() bool {
	switch e.Transformation().Type() {
	case transformation.Raw, transformation.LeafIndex:
		return false
	default:
		return true
	}
}

func (e *Ensemble) acquireRawScratch() (*ensembleRawScratch, []float64) {
	sc := ensembleRawScratchPool.Get().(*ensembleRawScratch)
	n := e.NRawOutputGroups()
	if cap(sc.buf) < n {
		sc.buf = make([]float64, n)
	} else {
		sc.buf = sc.buf[:n]
	}
	return sc, sc.buf
}

func (e *Ensemble) predictInnerAndTransform(fvals []float64, nEstimators int, predictions []float64, startIndex int, rawScratch []float64) error {
	switch e.Transformation().Type() {
	case transformation.Raw:
		e.predictInner(fvals, nEstimators, predictions, startIndex)
		return nil
	case transformation.LeafIndex:
		e.predictLeafIndicesInner(fvals, nEstimators, predictions, startIndex)
		return nil
	default:
		n := e.NRawOutputGroups()
		rawPredictions := rawScratch
		if cap(rawPredictions) < n {
			rawPredictions = make([]float64, n)
		} else {
			rawPredictions = rawPredictions[:n]
		}
		e.predictInner(fvals, nEstimators, rawPredictions, 0)
		return e.transform.Transform(rawPredictions, predictions, startIndex)
	}
}

func (e *Ensemble) checkNEstimators(nEstimators int) error {
	if e.transform.Type() == transformation.LeafIndex && nEstimators != e.NEstimators() {
		return fmt.Errorf("while predicting leaf indices all estimators should be used (provided num. of estimators = %d, should be %d)",
			nEstimators, e.NEstimators())
	}
	return nil
}

// PredictSingle calculates prediction for single class model. If ensemble is
// multiclass, will return quitely 0.0. Only `nEstimators` first estimators
// (trees in most cases) will be used. If `len(fvals)` is not enough function
// will quietly return 0.0.
// NOTE: for multiclass or leaf indices predictions use Predict
func (e *Ensemble) PredictSingle(fvals []float64, nEstimators int) float64 {
	if e.NOutputGroups() != 1 {
		return 0.0
	}
	if e.NFeatures() > len(fvals) {
		return 0.0
	}
	nEstimators = e.adjustNEstimators(nEstimators)
	err := e.checkNEstimators(nEstimators)
	if err != nil {
		return 0.0
	}
	sc, rawScratch := e.acquireRawScratch()
	defer ensembleRawScratchPool.Put(sc)
	if !e.needsRawScratch() {
		rawScratch = nil
	}
	ret := sc.out[:1]
	if err := e.predictInnerAndTransform(fvals, nEstimators, ret, 0, rawScratch); err != nil {
		return 0.0
	}
	return ret[0]
}

// Predict calculates single prediction for one or multiclass ensembles. Only
// `nEstimators` first estimators (trees in most cases) will be used.
// NOTE: for single class predictions one can use simplified function PredictSingle
func (e *Ensemble) Predict(fvals []float64, nEstimators int, predictions []float64) error {
	nRows := 1
	if len(predictions) < e.NOutputGroups()*nRows {
		return fmt.Errorf("predictions slice too short (should be at least %d)", e.NOutputGroups()*nRows)
	}
	if e.NFeatures() > len(fvals) {
		return fmt.Errorf("incorrect number of features (%d)", len(fvals))
	}
	nEstimators = e.adjustNEstimators(nEstimators)
	err := e.checkNEstimators(nEstimators)
	if err != nil {
		return err
	}

	var sc *ensembleRawScratch
	var rawScratch []float64
	if e.needsRawScratch() {
		sc, rawScratch = e.acquireRawScratch()
		defer ensembleRawScratchPool.Put(sc)
	}
	return e.predictInnerAndTransform(fvals, nEstimators, predictions, 0, rawScratch)
}

// PredictCSR calculates predictions from ensemble. `indptr`, `cols`, `vals`
// represent data structures from Compressed Sparse Row Matrix format (see
// CSRMat). Only `nEstimators` first estimators (trees) will be used.
// `nThreads` points to number of threads that will be utilized (maximum
// is GO_MAX_PROCS)
// Note, `predictions` slice should be properly allocated on call side
func (e *Ensemble) PredictCSR(indptr []int, cols []int, vals []float64, predictions []float64, nEstimators int, nThreads int) error {
	nRows := len(indptr) - 1
	if len(predictions) < e.NOutputGroups()*nRows {
		return fmt.Errorf("predictions slice too short (should be at least %d)", e.NOutputGroups()*nRows)
	}
	nEstimators = e.adjustNEstimators(nEstimators)
	err := e.checkNEstimators(nEstimators)
	if err != nil {
		return err
	}
	if nRows > 0 && e.Transformation().Type() != transformation.LeafIndex {
		if e.Transformation().Type() == transformation.Raw {
			if bp, ok := e.ensembleBaseInterface.(ensembleRawCSRBatchPredictor); ok {
				return bp.predictRawCSRBatch(indptr, cols, vals, predictions, nEstimators, nThreads)
			}
		} else {
			if _, ok := e.transform.(*xgObjectiveTransform); ok {
				if bp, ok := e.ensembleBaseInterface.(ensembleTransformedCSRBatchPredictor); ok {
					return bp.predictCSRBatch(indptr, cols, vals, predictions, nEstimators, nThreads)
				}
			}
			if bp, ok := e.ensembleBaseInterface.(ensembleRawCSRBatchPredictor); ok {
				return e.predictCSRBatchFast(bp, indptr, cols, vals, predictions, nEstimators, nThreads)
			}
		}
	}

	if nRows <= BatchSize || nThreads == 0 || nThreads == 1 {
		// single thread calculations
		fvals := make([]float64, e.NFeatures())
		e.resetFVals(fvals)
		var sc *ensembleRawScratch
		var rawScratch []float64
		if e.needsRawScratch() {
			sc, rawScratch = e.acquireRawScratch()
			defer ensembleRawScratchPool.Put(sc)
		}
		return e.predictCSRInner(indptr, cols, vals, 0, len(indptr)-1, predictions, nEstimators, fvals, rawScratch)
	}
	if nThreads > runtime.GOMAXPROCS(0) || nThreads < 1 {
		nThreads = runtime.GOMAXPROCS(0)
	}
	if nThreads > nRows {
		nThreads = nRows
	}
	var errOnce sync.Once
	var firstErr error
	wg := sync.WaitGroup{}
	for w := 0; w < nThreads; w++ {
		startIndex := w * nRows / nThreads
		endIndex := (w + 1) * nRows / nThreads
		if startIndex == endIndex {
			continue
		}
		wg.Add(1)
		go func(startIndex, endIndex, nEstimators int) {
			defer wg.Done()
			fvals := make([]float64, e.NFeatures())
			e.resetFVals(fvals)
			var sc *ensembleRawScratch
			var rawScratch []float64
			if e.needsRawScratch() {
				sc, rawScratch = e.acquireRawScratch()
			}
			err := e.predictCSRInner(indptr, cols, vals, startIndex, endIndex, predictions, nEstimators, fvals, rawScratch)
			if sc != nil {
				ensembleRawScratchPool.Put(sc)
			}
			if err != nil {
				errOnce.Do(func() { firstErr = err })
			}
		}(startIndex, endIndex, nEstimators)
	}
	wg.Wait()
	return firstErr
}

func (e *Ensemble) predictCSRBatchFast(
	bp ensembleRawCSRBatchPredictor,
	indptr, cols []int,
	vals []float64,
	predictions []float64,
	nEstimators, nThreads int,
) error {
	nRows := len(indptr) - 1
	rawGroups := e.NRawOutputGroups()
	if e.Transformation().Type() == transformation.Raw {
		return bp.predictRawCSRBatch(indptr, cols, vals, predictions, nEstimators, nThreads)
	}
	raw := make([]float64, nRows*rawGroups)
	if err := bp.predictRawCSRBatch(indptr, cols, vals, raw, nEstimators, nThreads); err != nil {
		return err
	}
	outGroups := e.NOutputGroups()
	for i := 0; i < nRows; i++ {
		if err := e.transform.Transform(raw[i*rawGroups:(i+1)*rawGroups], predictions, i*outGroups); err != nil {
			return err
		}
	}
	return nil
}

func (e *Ensemble) predictCSRInner(
	indptr []int,
	cols []int,
	vals []float64,
	startIndex int,
	endIndex int,
	predictions []float64,
	nEstimators int,
	fvals []float64,
	rawScratch []float64,
) error {
	for i := startIndex; i < endIndex; i++ {
		start := indptr[i]
		end := indptr[i+1]
		for j := start; j < end; j++ {
			if cols[j] < len(fvals) {
				fvals[cols[j]] = vals[j]
			}
		}

		if err := e.predictInnerAndTransform(fvals, nEstimators, predictions, i*e.NOutputGroups(), rawScratch); err != nil {
			return err
		}
		e.resetFVals(fvals)
	}
	return nil
}

func (e *Ensemble) predictDenseBatchFast(
	bp ensembleRawDenseBatchPredictor,
	vals []float64,
	nRows, ncols int,
	predictions []float64,
	nEstimators, nThreads int,
) error {
	rawGroups := e.NRawOutputGroups()
	if e.Transformation().Type() == transformation.Raw {
		return bp.predictRawDenseBatch(vals, nRows, ncols, predictions, nEstimators, nThreads)
	}
	raw := make([]float64, nRows*rawGroups)
	if err := bp.predictRawDenseBatch(vals, nRows, ncols, raw, nEstimators, nThreads); err != nil {
		return err
	}
	outGroups := e.NOutputGroups()
	for i := 0; i < nRows; i++ {
		if err := e.transform.Transform(raw[i*rawGroups:(i+1)*rawGroups], predictions, i*outGroups); err != nil {
			return err
		}
	}
	return nil
}

// PredictDense calculates predictions from ensemble. `vals`, `rows`, `cols`
// represent data structures from Rom Major Matrix format (see DenseMat). Only
// `nEstimators` first estimators (trees in most cases) will be used. `nThreads`
// points to number of threads that will be utilized (maximum is GO_MAX_PROCS)
// Note, `predictions` slice should be properly allocated on call side
func (e *Ensemble) PredictDense(
	vals []float64,
	nrows int,
	ncols int,
	predictions []float64,
	nEstimators int,
	nThreads int,
) error {
	nRows := nrows
	if len(predictions) < e.NOutputGroups()*nRows {
		return fmt.Errorf("predictions slice too short (should be at least %d)", e.NOutputGroups()*nRows)
	}
	if ncols == 0 || e.NFeatures() > ncols {
		return fmt.Errorf("incorrect number of columns")
	}
	nEstimators = e.adjustNEstimators(nEstimators)
	err := e.checkNEstimators(nEstimators)
	if err != nil {
		return err
	}
	if nRows > 0 && e.Transformation().Type() != transformation.LeafIndex {
		if e.Transformation().Type() == transformation.Raw {
			if bp, ok := e.ensembleBaseInterface.(ensembleRawDenseBatchPredictor); ok {
				return bp.predictRawDenseBatch(vals, nRows, ncols, predictions, nEstimators, nThreads)
			}
		} else {
			if _, ok := e.transform.(*xgObjectiveTransform); ok {
				if bp, ok := e.ensembleBaseInterface.(ensembleTransformedDenseBatchPredictor); ok {
					return bp.predictDenseBatch(vals, nRows, ncols, predictions, nEstimators, nThreads)
				}
			}
			if bp, ok := e.ensembleBaseInterface.(ensembleRawDenseBatchPredictor); ok {
				return e.predictDenseBatchFast(bp, vals, nRows, ncols, predictions, nEstimators, nThreads)
			}
		}
	}

	if nRows <= BatchSize || nThreads == 0 || nThreads == 1 {
		// single thread calculations
		var sc *ensembleRawScratch
		var rawScratch []float64
		if e.needsRawScratch() {
			sc, rawScratch = e.acquireRawScratch()
			defer ensembleRawScratchPool.Put(sc)
		}
		for i := 0; i < nRows; i++ {
			fvals := vals[i*ncols : (i+1)*ncols]
			if err := e.predictInnerAndTransform(fvals, nEstimators, predictions, i*e.NOutputGroups(), rawScratch); err != nil {
				return err
			}
		}
		return nil
	}
	if nThreads > runtime.GOMAXPROCS(0) || nThreads < 1 {
		nThreads = runtime.GOMAXPROCS(0)
	}
	if nThreads > nRows {
		nThreads = nRows
	}
	var errOnce sync.Once
	var firstErr error
	wg := sync.WaitGroup{}
	for w := 0; w < nThreads; w++ {
		startIndex := w * nRows / nThreads
		endIndex := (w + 1) * nRows / nThreads
		if startIndex == endIndex {
			continue
		}
		wg.Add(1)
		go func(startIndex, endIndex, nEstimators int) {
			defer wg.Done()
			var sc *ensembleRawScratch
			var rawScratch []float64
			if e.needsRawScratch() {
				sc, rawScratch = e.acquireRawScratch()
			}
			var err error
			for i := startIndex; i < endIndex; i++ {
				if err = e.predictInnerAndTransform(vals[i*int(ncols):(i+1)*int(ncols)], nEstimators, predictions, i*e.NOutputGroups(), rawScratch); err != nil {
					break
				}
			}
			if sc != nil {
				ensembleRawScratchPool.Put(sc)
			}
			if err != nil {
				errOnce.Do(func() { firstErr = err })
			}
		}(startIndex, endIndex, nEstimators)
	}
	wg.Wait()
	return firstErr
}

// NEstimators returns number of estimators (trees) in ensemble (per group)
func (e *Ensemble) NEstimators() int {
	return e.ensembleBaseInterface.NEstimators()
}

// NRawOutputGroups returns number of groups (numbers) in every object
// predictions before transformation function applied. This value is provided
// mainly for information purpose
func (e *Ensemble) NRawOutputGroups() int {
	return e.ensembleBaseInterface.NRawOutputGroups()
}

// NOutputGroups returns number of groups (numbers) in every object predictions.
// For example binary logistic model will give 1, but 4-class prediction model
// will give 4 numbers per object. This value usually used to preallocate slice
// for prediction values
func (e *Ensemble) NOutputGroups() int {
	return e.transform.NOutputGroups()
}

// NFeatures returns number of features in the model
func (e *Ensemble) NFeatures() int {
	return e.ensembleBaseInterface.NFeatures()
}

// NLeaves returns number of leaves in each tree of the ensemble. Returned
// vector has size NRawOutputGroups() * NEstimators(). For example to get number
// of leaves in group groupID for estimator estimatorID:
//
//	NLeaves()[groupID*NEstimators() + estimatorID].
//
// In case of NRawOutputGroups() == 1 (binary classification or regression):
//
//	NLeaves()[estimatorID]
func (e *Ensemble) NLeaves() []int {
	return e.ensembleBaseInterface.NLeaves()
}

// Name returns name of the estimator
func (e *Ensemble) Name() string {
	return e.ensembleBaseInterface.Name()
}

// Transformation returns transformation objects which applied to model outputs.
func (e *Ensemble) Transformation() transformation.Transform {
	return e.transform
}

// EnsembleWithRawPredictions returns ensemble instance with TransformRaw (no
// transformation functions will be applied to the model resulst)
func (e *Ensemble) EnsembleWithRawPredictions() *Ensemble {
	return &Ensemble{e, &transformation.TransformRaw{NumOutputGroups: e.NRawOutputGroups()}}
}

// EnsembleWithLeafPredictions returns ensemble instance with TransformLeafIndex
// (return trees indices instead of numerical values)
func (e *Ensemble) EnsembleWithLeafPredictions() *Ensemble {
	// each predictions will produce NRawOutputGroups() * NEstimators() values
	return &Ensemble{e, &transformation.TransformLeafIndex{NumOutputGroups: e.NRawOutputGroups() * e.NEstimators()}}
}

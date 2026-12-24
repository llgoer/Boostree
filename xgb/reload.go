package xgb

import (
	"fmt"
	"sync"
	"sync/atomic"
)

// Reloadable holds an atomically replaceable model for hot reload in serving
// processes. Prediction calls read one immutable model snapshot and are safe to
// run concurrently with Reload. A failed reload keeps the previous model.
type Reloadable struct {
	mu    sync.Mutex
	model atomic.Pointer[Model]
	opts  LoadOptions
}

// NewReloadable loads path and returns a Reloadable model holder.
func NewReloadable(path string, opts LoadOptions) (*Reloadable, error) {
	m, err := LoadWithOptions(path, opts)
	if err != nil {
		return nil, err
	}
	r := &Reloadable{opts: opts}
	r.model.Store(m)
	return r, nil
}

// NewReloadableFromModel wraps an existing model. The model's loading options
// default to zero values; call ReloadWithOptions to change them.
func NewReloadableFromModel(m *Model, opts LoadOptions) *Reloadable {
	if m == nil {
		return nil
	}
	r := &Reloadable{opts: opts}
	r.model.Store(m)
	return r
}

// Model returns the current immutable model snapshot. It returns nil only for
// a nil or uninitialized receiver.
func (r *Reloadable) Model() *Model {
	if r == nil {
		return nil
	}
	return r.model.Load()
}

// Reload loads path using the options from the last successful load and
// atomically swaps it in. Loading happens outside the publish step, so
// concurrent predictions keep using the old model until the new one is ready.
func (r *Reloadable) Reload(path string) error {
	if r == nil {
		return fmt.Errorf("xgb: reload nil Reloadable")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.reloadLocked(path, r.opts)
}

// ReloadWithOptions loads path with opts and, on success, stores opts for
// subsequent Reload calls.
func (r *Reloadable) ReloadWithOptions(path string, opts LoadOptions) error {
	if r == nil {
		return fmt.Errorf("xgb: reload nil Reloadable")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.reloadLocked(path, opts)
}

func (r *Reloadable) reloadLocked(path string, opts LoadOptions) error {
	m, err := LoadWithOptions(path, opts)
	if err != nil {
		return err
	}
	r.model.Store(m)
	r.opts = opts
	return nil
}

// ReloadBytes loads a model from memory using the stored load options.
func (r *Reloadable) ReloadBytes(data []byte) error {
	if r == nil {
		return fmt.Errorf("xgb: reload nil Reloadable")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	m, err := LoadBytesWithOptions(data, r.opts)
	if err != nil {
		return err
	}
	r.model.Store(m)
	return nil
}

// ReloadBytesWithOptions loads a model from memory with opts and stores opts
// for subsequent Reload calls.
func (r *Reloadable) ReloadBytesWithOptions(data []byte, opts LoadOptions) error {
	if r == nil {
		return fmt.Errorf("xgb: reload nil Reloadable")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	m, err := LoadBytesWithOptions(data, opts)
	if err != nil {
		return err
	}
	r.model.Store(m)
	r.opts = opts
	return nil
}

// NumFeatures returns the current model's feature count.
func (r *Reloadable) NumFeatures() int {
	if m := r.Model(); m != nil {
		return m.NumFeatures()
	}
	return 0
}

// OutputGroups returns the current model's raw output width.
func (r *Reloadable) OutputGroups() int {
	if m := r.Model(); m != nil {
		return m.OutputGroups()
	}
	return 0
}

// TransformedOutputGroups returns the current model's transformed output width.
func (r *Reloadable) TransformedOutputGroups() int {
	if m := r.Model(); m != nil {
		return m.TransformedOutputGroups()
	}
	return 0
}

// ValidateFeatureCount checks the configured feature count against the current
// model snapshot.
func (r *Reloadable) ValidateFeatureCount(cols int) error {
	m := r.Model()
	if m == nil {
		return fmt.Errorf("xgb: nil model")
	}
	return m.ValidateFeatureCount(cols)
}

// Predict runs transformed dense batch prediction on the current snapshot.
func (r *Reloadable) Predict(input []float32, rows, cols int, out []float32, opt PredictOptions) error {
	m := r.Model()
	if m == nil {
		return fmt.Errorf("xgb: nil model")
	}
	return m.Predict(input, rows, cols, out, opt)
}

// PredictRaw runs raw-margin dense batch prediction on the current snapshot.
func (r *Reloadable) PredictRaw(input []float32, rows, cols int, out []float32, opt PredictOptions) error {
	m := r.Model()
	if m == nil {
		return fmt.Errorf("xgb: nil model")
	}
	return m.PredictRaw(input, rows, cols, out, opt)
}

// PredictOne runs zero-allocation single-row prediction on the current
// snapshot.
func (r *Reloadable) PredictOne(input, out []float32, opt PredictOptions) error {
	m := r.Model()
	if m == nil {
		return fmt.Errorf("xgb: nil model")
	}
	return m.PredictOne(input, out, opt)
}

// PredictCSR runs transformed CSR sparse prediction on the current snapshot.
func (r *Reloadable) PredictCSR(indptr, cols []int, vals []float32, rows, ncols int, out []float32, opt PredictOptions) error {
	m := r.Model()
	if m == nil {
		return fmt.Errorf("xgb: nil model")
	}
	return m.PredictCSR(indptr, cols, vals, rows, ncols, out, opt)
}

// PredictRawCSR runs raw-margin CSR sparse prediction on the current snapshot.
func (r *Reloadable) PredictRawCSR(indptr, cols []int, vals []float32, rows, ncols int, out []float32, opt PredictOptions) error {
	m := r.Model()
	if m == nil {
		return fmt.Errorf("xgb: nil model")
	}
	return m.PredictRawCSR(indptr, cols, vals, rows, ncols, out, opt)
}

// PredictLeafIndices returns leaf indices from the current snapshot.
func (r *Reloadable) PredictLeafIndices(input []float32, rows, cols int, out []float32) error {
	m := r.Model()
	if m == nil {
		return fmt.Errorf("xgb: nil model")
	}
	return m.PredictLeafIndices(input, rows, cols, out)
}

// PredictContribs computes TreeSHAP contributions on the current snapshot.
func (r *Reloadable) PredictContribs(input []float32, rows, cols int, out []float32, opt PredictOptions) error {
	m := r.Model()
	if m == nil {
		return fmt.Errorf("xgb: nil model")
	}
	return m.PredictContribs(input, rows, cols, out, opt)
}

// PredictInteractions computes TreeSHAP interactions on the current snapshot.
func (r *Reloadable) PredictInteractions(input []float32, rows, cols int, out []float32, opt PredictOptions) error {
	m := r.Model()
	if m == nil {
		return fmt.Errorf("xgb: nil model")
	}
	return m.PredictInteractions(input, rows, cols, out, opt)
}

// ApproxContribs computes approximate contributions on the current snapshot.
func (r *Reloadable) ApproxContribs(input []float32, rows, cols int, out []float32, opt PredictOptions) error {
	m := r.Model()
	if m == nil {
		return fmt.Errorf("xgb: nil model")
	}
	return m.ApproxContribs(input, rows, cols, out, opt)
}

// FeatureImportance computes feature importance on the current snapshot.
func (r *Reloadable) FeatureImportance(kind ImportanceType) ([]float64, error) {
	m := r.Model()
	if m == nil {
		return nil, fmt.Errorf("xgb: nil model")
	}
	return m.FeatureImportance(kind)
}

// Reloadable is concurrency-safe; verify the interface used by hot-reload
// callers at compile time for the most common prediction entry points.
var (
	_ interface {
		Predict(input []float32, rows, cols int, out []float32, opt PredictOptions) error
		PredictOne(input, out []float32, opt PredictOptions) error
		Model() *Model
	} = (*Reloadable)(nil)
)

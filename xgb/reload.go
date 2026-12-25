package xgb

import (
	"fmt"
	"sync"
	"sync/atomic"
	"time"
)

// Snapshot is a consistent view of a Reloadable's current model and metadata.
// LoadedAt, Source and Version describe the last successful load; LastError
// records the most recent failed reload (nil after a successful load). The
// Model and Info values describe the same immutable model generation.
type Snapshot struct {
	Model     *Model
	Info      ModelInfo
	LoadedAt  time.Time
	Source    string
	Version   string
	LastError error
}

// Reloadable holds an atomically replaceable model for hot reload in serving
// processes. Prediction calls read one immutable model snapshot and are safe to
// run concurrently with Reload. A failed reload keeps the previous model.
type Reloadable struct {
	mu       sync.Mutex
	model    atomic.Pointer[Model]
	opts     LoadOptions
	source   string
	version  string
	loadedAt time.Time
	lastErr  error
}

// NewReloadable loads path and returns a Reloadable model holder.
func NewReloadable(path string, opts LoadOptions) (*Reloadable, error) {
	m, err := LoadWithOptions(path, opts)
	if err != nil {
		return nil, err
	}
	r := &Reloadable{opts: opts}
	r.model.Store(m)
	r.source = path
	r.loadedAt = time.Now()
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
	r.source = m.Source()
	r.loadedAt = time.Now()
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

// Snapshot returns the current model together with its load metadata and the
// most recent reload error. The returned Model is immutable and remains valid
// after later reloads.
func (r *Reloadable) Snapshot() Snapshot {
	if r == nil {
		return Snapshot{}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.snapshotLocked()
}

func (r *Reloadable) snapshotLocked() Snapshot {
	m := r.model.Load()
	var info ModelInfo
	if m != nil {
		info = m.Info()
	}
	return Snapshot{
		Model:     m,
		Info:      info,
		LoadedAt:  r.loadedAt,
		Source:    r.source,
		Version:   r.version,
		LastError: r.lastErr,
	}
}

// LastError returns the error from the most recent failed reload, or nil when
// the last reload succeeded (or none happened).
func (r *Reloadable) LastError() error {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.lastErr
}

// Info returns the metadata of the current model snapshot.
func (r *Reloadable) Info() ModelInfo {
	if m := r.Model(); m != nil {
		return m.Info()
	}
	return ModelInfo{}
}

// OutputSpec returns the output contract of the current model snapshot.
func (r *Reloadable) OutputSpec() OutputSpec {
	if m := r.Model(); m != nil {
		return m.OutputSpec()
	}
	return OutputSpec{}
}

// FeatureSpec returns the feature contract of the current model snapshot.
func (r *Reloadable) FeatureSpec() FeatureSpec {
	if m := r.Model(); m != nil {
		return m.FeatureSpec()
	}
	return FeatureSpec{}
}

// ValidateFeatureSchema checks a feature schema against the current model
// snapshot.
func (r *Reloadable) ValidateFeatureSchema(s FeatureSchema) error {
	m := r.Model()
	if m == nil {
		return fmt.Errorf("xgb: nil model")
	}
	return m.ValidateFeatureSchema(s)
}

// Reload loads path using the options from the last successful load and
// atomically swaps it in. Loading happens outside the publish step, so
// concurrent predictions keep using the old model until the new one is ready.
// It clears the recorded Version (use ReloadWithVersion to set one).
func (r *Reloadable) Reload(path string) error {
	if r == nil {
		return fmt.Errorf("xgb: reload nil Reloadable")
	}
	_, err := r.reloadPath(path, r.storedOptions(), "")
	return err
}

// ReloadWithOptions loads path with opts and, on success, stores opts for
// subsequent Reload calls. It clears the recorded Version.
func (r *Reloadable) ReloadWithOptions(path string, opts LoadOptions) error {
	_, err := r.reloadPath(path, opts, "")
	return err
}

// ReloadWithVersion is Reload that records version in the resulting Snapshot.
// On failure the previous model and metadata are kept and LastError records the
// failing error.
func (r *Reloadable) ReloadWithVersion(path, version string) (Snapshot, error) {
	return r.reloadPath(path, r.storedOptions(), version)
}

func (r *Reloadable) storedOptions() LoadOptions {
	if r == nil {
		return LoadOptions{}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.opts
}

func (r *Reloadable) reloadPath(path string, opts LoadOptions, version string) (Snapshot, error) {
	if r == nil {
		return Snapshot{}, fmt.Errorf("xgb: reload nil Reloadable")
	}
	m, err := LoadWithOptions(path, opts)
	r.mu.Lock()
	defer r.mu.Unlock()
	if err != nil {
		r.lastErr = err
		return r.snapshotLocked(), err
	}
	return r.storeLocked(m, path, version, opts), nil
}

func (r *Reloadable) storeLocked(m *Model, source, version string, opts LoadOptions) Snapshot {
	r.model.Store(m)
	r.opts = opts
	r.source = source
	r.version = version
	r.loadedAt = time.Now()
	r.lastErr = nil
	return r.snapshotLocked()
}

// ReloadBytes loads a model from memory using the stored load options.
func (r *Reloadable) ReloadBytes(data []byte) error {
	if r == nil {
		return fmt.Errorf("xgb: reload nil Reloadable")
	}
	_, err := r.reloadBytes(data, r.storedOptions(), "")
	return err
}

// ReloadBytesWithOptions loads a model from memory with opts and stores opts
// for subsequent Reload calls. It clears the recorded Version.
func (r *Reloadable) ReloadBytesWithOptions(data []byte, opts LoadOptions) error {
	_, err := r.reloadBytes(data, opts, "")
	return err
}

// ReloadBytesWithVersion is ReloadBytes that records version in the resulting
// Snapshot.
func (r *Reloadable) ReloadBytesWithVersion(data []byte, version string) (Snapshot, error) {
	return r.reloadBytes(data, r.storedOptions(), version)
}

func (r *Reloadable) reloadBytes(data []byte, opts LoadOptions, version string) (Snapshot, error) {
	if r == nil {
		return Snapshot{}, fmt.Errorf("xgb: reload nil Reloadable")
	}
	m, err := LoadBytesWithOptions(data, opts)
	r.mu.Lock()
	defer r.mu.Unlock()
	if err != nil {
		r.lastErr = err
		return r.snapshotLocked(), err
	}
	return r.storeLocked(m, "", version, opts), nil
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

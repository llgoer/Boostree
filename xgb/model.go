// Package xgb implements pure-Go inference for XGBoost models.
//
// It reads XGBoost's native JSON and UBJSON model formats (the formats used
// by XGBoost 1.6+/2.x/3.x), preserving the prediction semantics of the
// upstream predictor: strict '<' numerical splits, NaN/default-child missing
// handling, categorical splits, per-tree weights (DART), gblinear models,
// base-score margin conversion and objective transforms.
package xgb

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
)

// Format identifies the serialized model format.
type Format int

const (
	// FormatAuto detects JSON vs UBJSON from the file contents.
	FormatAuto Format = iota
	// FormatJSON is XGBoost's textual JSON model format.
	FormatJSON
	// FormatUBJ is XGBoost's UBJSON model format.
	FormatUBJ
	// FormatONNX is an ONNX tree ensemble model (TreeEnsemble,
	// TreeEnsembleClassifier or TreeEnsembleRegressor).
	FormatONNX
)

// PredictOptions controls prediction.
type PredictOptions struct {
	// IterationBegin is the first boosting layer to use (0-based).
	IterationBegin int
	// IterationEnd is the exclusive last boosting layer. Zero selects the
	// model default: best_iteration+1 when the model has a best_iteration
	// attribute (matching the sklearn wrapper), otherwise all layers.
	// Use AllIterations to force all layers when IterationEnd is zero.
	IterationEnd int
	// AllIterations overrides the best_iteration default and uses all layers.
	AllIterations bool
	// OutputMargin makes Predict return raw margins instead of applying the
	// objective transform. PredictRaw ignores this field.
	OutputMargin bool
	// Workers controls batch row parallelism. Zero selects the automatic
	// policy: batches of at least one 256-row block use up to GOMAXPROCS
	// workers while smaller batches stay single-threaded. One disables
	// parallelism; values greater than one request that many workers (capped
	// by the row count). Negative values are rejected.
	Workers int
	// BaseMargin supplies per-row initial margins that replace the model's
	// base_score, matching XGBoost's per-instance base_margin. Its length
	// must be rows (broadcast to every output group) or rows*OutputGroups().
	// It applies to tree, DART and gblinear models.
	BaseMargin []float32
}

// LoadOptions controls model loading.
type LoadOptions struct {
	// KeepStats retains per-node training statistics (sum_hessian and
	// loss_changes) needed by TreeSHAP and gain/cover feature importance.
	// The default false keeps the low-memory prediction-only model.
	KeepStats bool

	// IgnoreBestIteration makes default prediction use all boosting iterations
	// even when a native XGBoost model carries the best_iteration attribute.
	// Explicit PredictOptions.IterationEnd still takes precedence. This is
	// useful when shadow-comparing a native model (whose default is
	// best_iteration+1) against an equivalent ONNX export (which has no
	// best_iteration metadata and therefore uses all iterations).
	IgnoreBestIteration bool
}

// Model is an immutable, concurrency-safe XGBoost model.
type Model struct {
	Version [3]int

	numFeatures  int
	numClasses   int
	numTargets   int
	outputGroups int

	Objective Objective

	// BoosterName is the normalized booster name: "gbtree", "dart" or
	// "gblinear".
	BoosterName string

	// format/source describe where the model came from (set at load time,
	// immutable afterwards). onnxTask is "classifier", "regressor" or
	// "ensemble" for ONNX imports; classLabels holds ONNX classlabels_int64s.
	format      Format
	source      string
	onnxTask    string
	classLabels []int64

	// gbtree/dart fields.
	Trees           []*Tree
	TreeInfo        []int32
	IterationIndptr []int32
	WeightDrop      []float32
	NumParallelTree int

	// gblinear field: layout is feature-major, bias at the end:
	// weights[feature*outputGroups + group], bias at
	// weights[NumFeatures*outputGroups + group].
	Weights []float32

	// BaseScore is stored in margin space (objective.ProbToMargin has already
	// been applied).
	BaseScore []float32

	featureNames []string
	featureTypes []string
	Attributes   map[string]string

	bestIteration int  // -1 when absent
	ignoreBest    bool // LoadOptions.IgnoreBestIteration

	// quant holds threshold-quantization metadata when produced by
	// QuantizeThresholds.
	quant *QuantInfo

	// Lazy compact prediction layout (see compact.go).
	compactOnce sync.Once
	compact     *compactForest
}

// NumFeatures returns the number of input features.
func (m *Model) NumFeatures() int { return m.numFeatures }

// NumClasses returns num_class from learner_model_param (0 for binary/reg).
func (m *Model) NumClasses() int { return m.numClasses }

// NumTargets returns num_target from learner_model_param (at least 1).
func (m *Model) NumTargets() int { return m.numTargets }

// OutputGroups returns the number of raw output values per row (before the
// objective transform). Examples: binary logistic=1, multi-class softprob=
// num_class, vector-leaf multi-target=num_targets.
func (m *Model) OutputGroups() int { return m.outputGroups }

// TransformedOutputGroups returns the number of values per row returned by
// Predict after applying the objective transform. It differs from
// OutputGroups for multi:softmax, where Predict returns one class id per row
// (1 value) while raw output has num_class values. For binary logistic /
// reg:logistic it is 1; for multi:softprob it is num_class; for vector-leaf
// multi-target regression it is num_targets. Use OutputGroups when calling
// PredictRaw or PredictRawCSR, and TransformedOutputGroups when calling
// Predict / PredictCSR with OutputMargin=false.
func (m *Model) TransformedOutputGroups() int {
	if m.Objective.kind == objectiveSoftmaxClass {
		return 1
	}
	return m.outputGroups
}

// ValidateFeatureCount checks that a caller-configured feature count matches
// the model. It can be called once after loading to fail fast instead of
// waiting for the first prediction call.
func (m *Model) ValidateFeatureCount(cols int) error {
	if cols != m.numFeatures {
		return fmt.Errorf("feature count mismatch: model has %d features, got %d", m.numFeatures, cols)
	}
	return nil
}

// ObjectiveName returns the objective name stored in the model.
func (m *Model) ObjectiveName() string { return m.Objective.Name }

// FeatureNames returns the feature names stored in the model, if any.
func (m *Model) FeatureNames() []string { return m.featureNames }

// FeatureTypes returns the feature types stored in the model, if any.
func (m *Model) FeatureTypes() []string { return m.featureTypes }

// BestIteration returns the best_iteration attribute when present.
func (m *Model) BestIteration() (int, bool) {
	if m.bestIteration < 0 {
		return 0, false
	}
	return m.bestIteration, true
}

// NumIterations returns the number of boosting layers.
func (m *Model) NumIterations() int {
	if m.BoosterName == "gblinear" {
		return 1
	}
	if len(m.IterationIndptr) < 2 {
		return 0
	}
	return len(m.IterationIndptr) - 1
}

// DefaultIterationEnd returns the default exclusive iteration end used when
// PredictOptions.IterationEnd is zero. It matches the sklearn XGBModel wrapper
// behavior: best_iteration+1 when present, otherwise all layers.
func (m *Model) DefaultIterationEnd() int {
	n := m.NumIterations()
	if n <= 0 {
		return 0
	}
	if m.ignoreBest {
		return n
	}
	if m.bestIteration >= 0 {
		end := m.bestIteration + 1
		if end > n {
			return n
		}
		return end
	}
	return n
}

// NumTrees returns the number of trees (0 for gblinear).
func (m *Model) NumTrees() int { return len(m.Trees) }

// HasVectorLeaf reports whether any tree uses vector leaves (multi-target
// multi_output_tree models).
func (m *Model) HasVectorLeaf() bool {
	for _, t := range m.Trees {
		if t.isVectorLeaf() {
			return true
		}
	}
	return false
}

// HasStats reports whether the model carries the per-node training statistics
// (sum_hessian and loss_changes) required by TreeSHAP and gain/cover feature
// importance. Models loaded without LoadOptions.KeepStats return false.
func (m *Model) HasStats() bool {
	if m.BoosterName == "gblinear" {
		return false
	}
	if len(m.Trees) == 0 {
		return false
	}
	for _, t := range m.Trees {
		if len(t.SumHessian) != len(t.Left) {
			return false
		}
	}
	return true
}

// HasLossChanges reports whether loss_changes statistics are available.
func (m *Model) HasLossChanges() bool {
	if m.BoosterName == "gblinear" || len(m.Trees) == 0 {
		return false
	}
	for _, t := range m.Trees {
		if len(t.LossChanges) != len(t.Left) {
			return false
		}
	}
	return true
}

// NLeaves returns the number of leaves in each tree, in tree order.
func (m *Model) NLeaves() []int {
	out := make([]int, len(m.Trees))
	for i, t := range m.Trees {
		out[i] = t.nLeaves()
	}
	return out
}

// Load reads an XGBoost JSON/UBJSON or ONNX model from path. The format is
// detected from the file contents (JSON, UBJSON, or ONNX TreeEnsemble /
// TreeEnsembleClassifier / TreeEnsembleRegressor).
func Load(path string) (*Model, error) {
	return LoadWithOptions(path, LoadOptions{})
}

// LoadWithOptions reads an XGBoost JSON/UBJSON or ONNX model from path with the
// given loading options.
func LoadWithOptions(path string, opts LoadOptions) (*Model, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, wrapReadError(path, err)
	}
	m, err := LoadBytesWithOptions(data, opts)
	if err != nil {
		return nil, withLoadErrorPath(path, err)
	}
	m.source = path
	return m, nil
}

// LoadBytes reads an XGBoost JSON/UBJSON or ONNX TreeEnsemble /
// TreeEnsembleClassifier / TreeEnsembleRegressor model from memory.
func LoadBytes(data []byte) (*Model, error) {
	return LoadBytesWithOptions(data, LoadOptions{})
}

// LoadBytesWithOptions reads an XGBoost JSON/UBJSON or ONNX TreeEnsemble /
// TreeEnsembleClassifier / TreeEnsembleRegressor model from memory with the
// given loading options.
func LoadBytesWithOptions(data []byte, opts LoadOptions) (*Model, error) {
	i := 0
	for i < len(data) && isSpaceByte(data[i]) {
		i++
	}
	if i < len(data) && data[i] == 0x08 {
		// Parse ONNX directly so auto-detection does not parse the protobuf
		// model twice.
		m, err := parseONNXModel(data)
		if err != nil {
			return nil, wrapLoadError("", FormatONNX, "load", fmt.Errorf("load xgboost ONNX model: %w", err))
		}
		m.format = FormatONNX
		applyLoadOptions(m, opts)
		return m, nil
	}
	format, err := DetectFormat(data)
	if err != nil {
		return nil, wrapLoadError("", FormatAuto, "detect", err)
	}
	m, err := decodeModelBytes(data, format, opts)
	if err != nil {
		return nil, wrapLoadError("", format, "load", err)
	}
	applyLoadOptions(m, opts)
	return m, nil
}

func applyLoadOptions(m *Model, opts LoadOptions) {
	if m != nil && opts.IgnoreBestIteration {
		m.ignoreBest = true
	}
}

// LoadReader reads an XGBoost model from r using the given format.
func LoadReader(r io.Reader, format Format) (*Model, error) {
	return LoadReaderWithOptions(r, format, LoadOptions{})
}

// LoadReaderWithOptions reads an XGBoost model from r using the given format
// and loading options. It currently buffers all model bytes before parsing
// (the same peak-memory behavior as Load/LoadWithOptions); when bytes are
// already available, prefer LoadBytesWithOptions.
func LoadReaderWithOptions(r io.Reader, format Format, opts LoadOptions) (*Model, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, wrapReadError("", err)
	}
	if format == FormatAuto {
		return LoadBytesWithOptions(data, opts)
	}
	m, err := decodeModelBytes(data, format, opts)
	if err != nil {
		return nil, wrapLoadError("", format, "load", err)
	}
	applyLoadOptions(m, opts)
	return m, nil
}

func decodeModelBytes(data []byte, format Format, opts LoadOptions) (*Model, error) {
	var wire wireModel
	switch format {
	case FormatJSON:
		sanitized := sanitizeJSONSpecialFloats(data)
		if err := json.Unmarshal(sanitized, &wire); err != nil {
			return nil, fmt.Errorf("parse xgboost JSON model: %w", err)
		}
		if opts.KeepStats {
			if err := decodeJSONTreeStats(&wire); err != nil {
				return nil, fmt.Errorf("parse xgboost JSON tree stats: %w", err)
			}
		}
	case FormatUBJ:
		v, err := parseUBJ(data)
		if err != nil {
			return nil, fmt.Errorf("parse xgboost UBJSON model: %w", err)
		}
		converted, err := wireModelFromUBJ(v, opts.KeepStats)
		if err != nil {
			return nil, fmt.Errorf("decode xgboost UBJSON model: %w", err)
		}
		wire = converted
	case FormatONNX:
		return parseONNXModel(data)
	default:
		return nil, fmt.Errorf("unsupported xgboost model format %d", format)
	}
	m, err := modelFromWire(wire)
	if err != nil {
		return nil, err
	}
	m.format = format
	return m, nil
}

// DetectFormat detects whether data is an XGBoost JSON or UBJSON model. Old
// XGBoost binary models are intentionally rejected with a clear hint.
func DetectFormat(data []byte) (Format, error) {
	i := 0
	for i < len(data) && isSpaceByte(data[i]) {
		i++
	}
	if i >= len(data) {
		return FormatAuto, fmt.Errorf("empty model file")
	}
	if data[i] != '{' {
		if data[i] == 0x08 { // ModelProto.ir_version field key
			if _, err := parseONNXModel(data); err == nil {
				return FormatONNX, nil
			} else {
				return FormatAuto, fmt.Errorf("unsupported xgb model format: failed to parse ONNX model: %w (if this is a legacy XGBoost binary or another format, see compatibility notes)", err)
			}
		}
		return FormatAuto, fmt.Errorf("unsupported xgb model format: expected JSON, UBJSON or ONNX model, got byte 0x%02x (old binary XGBoost models are not supported; see compatibility notes)", data[i])
	}
	j := i + 1
	for j < len(data) && isSpaceByte(data[j]) {
		j++
	}
	if j >= len(data) {
		return FormatAuto, fmt.Errorf("truncated xgb model")
	}
	switch data[j] {
	case '"':
		return FormatJSON, nil
	case 'L':
		// XGBoost's UBJSON writer encodes object keys as: 'L' + int64 length + bytes.
		return FormatUBJ, nil
	default:
		return FormatAuto, fmt.Errorf("unsupported xgb model format: expected JSON/UBJSON object key, got byte 0x%02x", data[j])
	}
}

func isSpaceByte(b byte) bool {
	return b == ' ' || b == '\t' || b == '\r' || b == '\n'
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func (m *Model) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "xgb.Model{booster=%s objective=%s features=%d output_groups=%d trees=%d iterations=%d}",
		m.BoosterName, m.Objective.Name, m.numFeatures, m.outputGroups, len(m.Trees), m.NumIterations())
	return b.String()
}

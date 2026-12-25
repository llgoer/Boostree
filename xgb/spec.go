package xgb

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// OutputKind classifies the values returned by Predict (after the objective
// transform). Consumers should dispatch on OutputSpec.Kind instead of
// inferring meaning from output column counts.
type OutputKind string

const (
	// OutputPositiveProbability is one positive-class probability per row
	// (binary:logistic, reg:logistic and ONNX binary LOGISTIC classifiers).
	OutputPositiveProbability OutputKind = "positive_probability"
	// OutputClassProbabilities is one probability per class per row
	// (multi:softprob and ONNX SOFTMAX classifiers).
	OutputClassProbabilities OutputKind = "class_probabilities"
	// OutputClassID is one class id per row (multi:softmax, binary:hinge).
	OutputClassID OutputKind = "class_id"
	// OutputRegression is one scalar regression value per row.
	OutputRegression OutputKind = "regression"
	// OutputMultiTarget is multiple regression values per row (vector-leaf /
	// multi-target models, reg:normal, multi-alpha quantile/expectile).
	OutputMultiTarget OutputKind = "multi_target"
	// OutputRawMargin is a raw unnormalized score per row (binary:logitraw or
	// an ONNX classifier exported with post_transform NONE). Callers must
	// apply the model-specific post-processing before interpreting it as a
	// probability.
	OutputRawMargin OutputKind = "raw_margin"
)

// OutputSpec is an explicit, executable description of what Predict returns.
// Groups is the number of transformed values per row (the width consumed by
// callers); RawGroups is the number of raw margin values per row returned by
// PredictRaw.
type OutputSpec struct {
	Kind           OutputKind
	Groups         int
	RawGroups      int
	ClassLabels    []int64
	RawTransformer string
	Note           string
}

// OutputSpec returns the explicit output contract of the model.
func (m *Model) OutputSpec() OutputSpec {
	if m == nil {
		return OutputSpec{}
	}
	spec := OutputSpec{
		Groups:    m.TransformedOutputGroups(),
		RawGroups: m.outputGroups,
	}
	if len(m.classLabels) > 0 {
		spec.ClassLabels = append([]int64(nil), m.classLabels...)
	}
	post := ""
	if m.Attributes != nil {
		post = m.Attributes["onnx_post_transform"]
	}
	if m.format == FormatONNX || m.onnxTask != "" {
		name := post
		if name == "" {
			name = "NONE"
		}
		spec.RawTransformer = "onnx_post_transform=" + name
	} else {
		name := m.Objective.Name
		if name == "" {
			name = "identity"
		}
		spec.RawTransformer = "objective=" + name
	}

	onnxNoPost := m.onnxTask == "classifier" && (post == "" || post == "NONE")
	switch m.Objective.kind {
	case objectiveLogistic:
		spec.Kind = OutputPositiveProbability
		spec.Note = "positive-class probability (sigmoid of the raw margin)"
	case objectiveLogitRaw:
		spec.Kind = OutputRawMargin
		spec.Note = "raw logit margin (binary:logitraw); apply sigmoid for a probability"
	case objectiveSoftmax:
		spec.Kind = OutputClassProbabilities
		spec.Note = "class probabilities (softmax); one value per class"
	case objectiveSoftmaxClass:
		spec.Kind = OutputClassID
		spec.Note = "class id (argmax); one value per row"
	case objectiveHinge:
		spec.Kind = OutputClassID
		spec.Note = "hard binary label 0/1 (hinge)"
	default:
		switch {
		case onnxNoPost && m.outputGroups == 1:
			spec.Kind = OutputRawMargin
			spec.Note = "raw score (ONNX classifier without post_transform); apply the model post-processing for a probability"
		case m.HasVectorLeaf(), m.outputGroups > 1, m.numTargets > 1, len(m.Objective.alphas) > 1:
			spec.Kind = OutputMultiTarget
			switch {
			case onnxNoPost:
				spec.Note = "raw class scores (ONNX classifier without post_transform)"
			case m.Objective.Name == "reg:normal":
				spec.Note = "mean and standard deviation per row (reg:normal)"
			case m.Objective.hasAlphas():
				spec.Note = "one prediction per quantile/expectile alpha"
			case m.HasVectorLeaf():
				spec.Note = "multi-target vector leaf (num_targets values per row)"
			default:
				spec.Note = "multiple output values per row"
			}
		default:
			spec.Kind = OutputRegression
			switch m.Objective.kind {
			case objectiveExponential:
				spec.Note = "positive regression output (exp of the raw margin)"
			case objectiveSquaredLog1p:
				spec.Note = "regression output (expm1 of the raw margin)"
			case objectiveQuantile, objectiveExpectile:
				spec.Note = "single quantile/expectile prediction"
			default:
				spec.Note = "regression prediction"
			}
		}
	}
	return spec
}

// MissingPolicy describes how missing feature values are represented.
type MissingPolicy string

const (
	// MissingNaNOnly is the XGBoost/ONNX tree semantics: only NaN is a missing
	// value. Numeric 0 (and any other finite value) is a real feature value
	// and is never rewritten to NaN by Boostree.
	MissingNaNOnly MissingPolicy = "nan_only"
)

// FeatureSpec describes the feature contract of a loaded model.
type FeatureSpec struct {
	NumFeatures   int
	Names         []string
	Types         []string
	MissingPolicy MissingPolicy
}

// FeatureSpec returns the feature contract of the model. Names and Types are
// nil when the model file does not carry them.
func (m *Model) FeatureSpec() FeatureSpec {
	if m == nil {
		return FeatureSpec{}
	}
	return FeatureSpec{
		NumFeatures:   m.numFeatures,
		Names:         append([]string(nil), m.featureNames...),
		Types:         append([]string(nil), m.featureTypes...),
		MissingPolicy: MissingNaNOnly,
	}
}

// FeatureSchema is a caller-supplied feature contract (for example derived
// from a serving feature configuration). Empty Names/Types mean the field is
// not constrained; a non-empty list must match the model's feature count and
// order. Empty entries inside Names/Types act as wildcards.
type FeatureSchema struct {
	Names         []string
	Types         []string
	MissingPolicy MissingPolicy
}

// ValidateFeatureSchema checks a caller feature configuration against the
// model. Name and type comparisons are trimmed and case-insensitive. When the
// model itself carries no names (or types), only the count is validated.
func (m *Model) ValidateFeatureSchema(s FeatureSchema) error {
	if m == nil {
		return fmt.Errorf("xgb: nil model")
	}
	if s.MissingPolicy != "" && s.MissingPolicy != MissingNaNOnly {
		return fmt.Errorf("unsupported missing policy %q: only %q is supported (NaN is missing; numeric 0 is a real value)",
			s.MissingPolicy, MissingNaNOnly)
	}
	if len(s.Names) > 0 {
		if len(s.Names) != m.numFeatures {
			return fmt.Errorf("feature name count mismatch: model has %d features, schema has %d names",
				m.numFeatures, len(s.Names))
		}
		if len(m.featureNames) > 0 {
			for i, want := range s.Names {
				want = strings.TrimSpace(want)
				if want == "" {
					continue
				}
				got := strings.TrimSpace(m.featureNames[i])
				if !strings.EqualFold(got, want) {
					return fmt.Errorf("feature name mismatch at index %d: model has %q, schema expects %q",
						i, got, want)
				}
			}
		}
	}
	if len(s.Types) > 0 {
		if len(s.Types) != m.numFeatures {
			return fmt.Errorf("feature type count mismatch: model has %d features, schema has %d types",
				m.numFeatures, len(s.Types))
		}
		if len(m.featureTypes) > 0 {
			for i, want := range s.Types {
				want = strings.TrimSpace(want)
				if want == "" {
					continue
				}
				got := strings.TrimSpace(m.featureTypes[i])
				if !strings.EqualFold(got, want) {
					return fmt.Errorf("feature type mismatch at index %d (%s): model has %q, schema expects %q",
						i, m.featureLabel(i), got, want)
				}
			}
		}
	}
	return nil
}

func (m *Model) featureLabel(i int) string {
	if i >= 0 && i < len(m.featureNames) && strings.TrimSpace(m.featureNames[i]) != "" {
		return m.featureNames[i]
	}
	return fmt.Sprintf("f%d", i)
}

// ModelInfo is an immutable metadata snapshot for logging and health checks.
// OutputGroups is the transformed width returned by Predict; RawOutputGroups
// is the raw margin width returned by PredictRaw.
type ModelInfo struct {
	Format Format
	Source string
	Name   string
	// Version is the model version stored in the file (XGBoost JSON/UBJSON)
	// or {3,0,0} for imported ONNX tree ensembles.
	Version [3]int

	Booster       string
	Objective     string
	NumFeatures   int
	NumClasses    int
	NumTargets    int
	NumTrees      int
	NumIterations int
	// NumEstimators is the number of estimators: tree count for gbtree/dart
	// and 1 for gblinear.
	NumEstimators int

	BestIteration       *int
	DefaultIterationEnd int
	NumParallelTree     int
	WeightDropCount     int

	RawOutputGroups int
	OutputGroups    int
	Output          OutputSpec
	Features        FeatureSpec

	HasStats        bool
	HasLossChanges  bool
	HasVectorLeaf   bool
	HasCategorical  bool
	HasLinearLeaf   bool
	Quantized       bool
	NativePrecision int
	Attributes      map[string]string
}

// Info returns a metadata snapshot of the model.
func (m *Model) Info() ModelInfo {
	if m == nil {
		return ModelInfo{}
	}
	info := ModelInfo{
		Format:              m.format,
		Source:              m.source,
		Version:             m.Version,
		Booster:             m.BoosterName,
		Objective:           m.Objective.Name,
		NumFeatures:         m.numFeatures,
		NumClasses:          m.numClasses,
		NumTargets:          m.numTargets,
		NumTrees:            len(m.Trees),
		NumIterations:       m.NumIterations(),
		DefaultIterationEnd: m.DefaultIterationEnd(),
		NumParallelTree:     m.NumParallelTree,
		WeightDropCount:     len(m.WeightDrop),
		RawOutputGroups:     m.outputGroups,
		OutputGroups:        m.TransformedOutputGroups(),
		Output:              m.OutputSpec(),
		Features:            m.FeatureSpec(),
		HasStats:            m.HasStats(),
		HasLossChanges:      m.HasLossChanges(),
		HasVectorLeaf:       m.HasVectorLeaf(),
		HasCategorical:      m.HasCategorical(),
		Quantized:           m.quant != nil,
		NativePrecision:     32,
	}
	info.Name = m.Name()
	if best, ok := m.BestIteration(); ok {
		b := best
		info.BestIteration = &b
	}
	if info.Booster == "gblinear" {
		info.NumEstimators = 1
	} else {
		info.NumEstimators = len(m.Trees)
	}
	if len(m.Attributes) > 0 {
		info.Attributes = make(map[string]string, len(m.Attributes))
		for k, v := range m.Attributes {
			info.Attributes[k] = v
		}
	}
	return info
}

// Format returns the serialized format the model was loaded from.
func (m *Model) Format() Format {
	if m == nil {
		return FormatAuto
	}
	return m.format
}

// Source returns the loading path when the model was loaded from a file, or
// an empty string for memory/reader loads.
func (m *Model) Source() string {
	if m == nil {
		return ""
	}
	return m.source
}

// Name returns the base file name of Source, or an empty string.
func (m *Model) Name() string {
	if m == nil || m.source == "" {
		return ""
	}
	return filepath.Base(m.source)
}

// HasCategorical reports whether any tree uses categorical or exact
// membership splits.
func (m *Model) HasCategorical() bool {
	for _, t := range m.Trees {
		if t == nil {
			continue
		}
		if len(t.Categories) > 0 || len(t.MemberValues) > 0 {
			return true
		}
		for _, st := range t.SplitType {
			if st != 0 {
				return true
			}
		}
	}
	return false
}

// ProbeReport is the structured result of checking whether a model file can be
// served by Boostree. It never panics: unsupported or malformed inputs return
// Supported=false with a Reason and actionable Hint. When Supported is false,
// Format and SupportLevel still describe the detected format when possible.
type ProbeReport struct {
	Supported    bool
	Format       Format
	SupportLevel SupportLevel

	Booster       string
	Objective     string
	NumFeatures   int
	NumClasses    int
	NumTargets    int
	NumTrees      int
	NumIterations int

	BestIteration       *int
	DefaultIterationEnd int
	NumParallelTree     int
	WeightDropCount     int

	// RawOutputGroups is the PredictRaw width; OutputGroups is the Predict
	// (transformed) width.
	RawOutputGroups int
	OutputGroups    int
	Output          OutputSpec
	Features        FeatureSpec

	HasStats       bool
	HasLossChanges bool
	HasVectorLeaf  bool
	HasCategorical bool
	Quantized      bool
	Attributes     map[string]string

	// Warnings lists cross-format or semantic caveats that do not make the
	// model unsupported (for example best_iteration default ranges that differ
	// from ONNX exports).
	Warnings []string

	Reason string
	Hint   string
	Err    error
}

// ProbeFile reads path and reports whether Boostree can serve the model.
func ProbeFile(path string) ProbeReport {
	data, err := os.ReadFile(path)
	if err != nil {
		wrapped := wrapReadError(path, err)
		return ProbeReport{
			Supported:    false,
			Format:       FormatAuto,
			SupportLevel: SupportUnsupported,
			Reason:       fmt.Sprintf("read failed: %v", err),
			Hint:         "check that the model path exists and is readable",
			Err:          wrapped,
		}
	}
	rep := ProbeBytesWithOptions(data, LoadOptions{})
	if rep.Err != nil {
		rep.Err = withLoadErrorPath(path, rep.Err)
	}
	return rep
}

// ProbeBytes reports whether Boostree can serve the model bytes.
func ProbeBytes(data []byte) ProbeReport {
	return ProbeBytesWithOptions(data, LoadOptions{})
}

// ProbeBytesWithOptions is ProbeBytes with loading options (for example
// KeepStats or IgnoreBestIteration).
func ProbeBytesWithOptions(data []byte, opts LoadOptions) ProbeReport {
	rep := ProbeReport{
		Supported:    false,
		Format:       FormatAuto,
		SupportLevel: SupportUnsupported,
	}
	m, err := LoadBytesWithOptions(data, opts)
	if err != nil {
		rep.Err = err
		var le *LoadError
		if errors.As(err, &le) {
			rep.Format = le.Format
			rep.SupportLevel = le.Level
			rep.Reason = le.Msg
			if rep.Reason == "" {
				rep.Reason = err.Error()
			}
			rep.Hint = le.Hint
		} else {
			rep.Reason = err.Error()
			rep.Hint = SupportOf(FormatAuto).Hint
		}
		if rep.Format == FormatAuto {
			if f, ok := sniffFormat(data); ok {
				rep.Format = f
			}
		}
		if rep.Format != FormatAuto && rep.SupportLevel == SupportUnsupported {
			rep.SupportLevel = SupportOf(rep.Format).Level
		}
		return rep
	}

	info := m.Info()
	rep.Supported = true
	rep.Format = info.Format
	if rep.Format == FormatAuto {
		rep.Format = FormatONNX
		if f, ok := sniffFormat(data); ok {
			rep.Format = f
		}
	}
	rep.SupportLevel = SupportOf(rep.Format).Level
	rep.Booster = info.Booster
	rep.Objective = info.Objective
	rep.NumFeatures = info.NumFeatures
	rep.NumClasses = info.NumClasses
	rep.NumTargets = info.NumTargets
	rep.NumTrees = info.NumTrees
	rep.NumIterations = info.NumIterations
	rep.BestIteration = info.BestIteration
	rep.DefaultIterationEnd = info.DefaultIterationEnd
	rep.NumParallelTree = info.NumParallelTree
	rep.WeightDropCount = info.WeightDropCount
	rep.RawOutputGroups = info.RawOutputGroups
	rep.OutputGroups = info.OutputGroups
	rep.Output = info.Output
	rep.Features = info.Features
	rep.HasStats = info.HasStats
	rep.HasLossChanges = info.HasLossChanges
	rep.HasVectorLeaf = info.HasVectorLeaf
	rep.HasCategorical = info.HasCategorical
	rep.Quantized = info.Quantized
	rep.Attributes = info.Attributes
	rep.Warnings = probeWarnings(m, info)
	return rep
}

// sniffFormat performs a conservative format guess that does not parse the
// model. It is used to label failures when loading fails before detection.
func sniffFormat(data []byte) (Format, bool) {
	i := 0
	for i < len(data) && isSpaceByte(data[i]) {
		i++
	}
	if i >= len(data) {
		return FormatAuto, false
	}
	if data[i] == 0x08 {
		return FormatONNX, true
	}
	if data[i] == '{' {
		j := i + 1
		for j < len(data) && isSpaceByte(data[j]) {
			j++
		}
		if j < len(data) {
			switch data[j] {
			case '"':
				return FormatJSON, true
			case 'L':
				return FormatUBJ, true
			}
		}
	}
	return FormatAuto, false
}

func probeWarnings(m *Model, info ModelInfo) []string {
	var warnings []string
	if best, ok := m.BestIteration(); ok {
		warnings = append(warnings, fmt.Sprintf(
			"model has best_iteration=%d: the default prediction uses iterations [0,%d) while an ONNX export has no best_iteration and uses all %d iterations; use PredictOptions.AllIterations or LoadOptions.IgnoreBestIteration to align",
			best, info.DefaultIterationEnd, info.NumIterations))
	}
	if m.BoosterName == "dart" {
		warnings = append(warnings, "DART model: ONNX exports cannot represent weight_drop equivalently; prefer the native JSON/UBJSON model")
	}
	if m.NumParallelTree > 1 {
		warnings = append(warnings, fmt.Sprintf(
			"num_parallel_tree=%d: every boosting layer sums %d trees", m.NumParallelTree, m.NumParallelTree))
	}
	if m.onnxTask == "classifier" && m.Objective.Name == "identity" {
		warnings = append(warnings, "ONNX classifier uses post_transform NONE: outputs are raw scores, not probabilities")
	}
	return warnings
}

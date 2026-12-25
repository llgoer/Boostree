package deepfm

import (
	"fmt"
	"math"
)

// InputLayout describes how a DeepFM model consumes features.
type InputLayout string

const (
	// InputTwoInput is the standard layout with a sparse field input
	// (x_cat, integer field ids) and a dense float input (x_num).
	InputTwoInput InputLayout = "two_input"
	// InputSingleInput is the flattened layout with one float feature input
	// (input_features) containing categorical ids followed by numeric values.
	InputSingleInput InputLayout = "single_input"
)

// InputSpec describes the input layout derived from the ONNX graph metadata.
// Fields and Numerics are the static last-dimension widths; -1 means the
// model does not declare a usable static width.
type InputSpec struct {
	Layout     InputLayout
	SparseName string
	DenseName  string
	Fields     int
	Numerics   int
}

// InputSpec returns the input layout of the model.
func (m *Model) InputSpec() InputSpec {
	if m == nil {
		return InputSpec{}
	}
	ins := m.Inputs()
	if len(ins) == 1 {
		return InputSpec{
			Layout:    InputSingleInput,
			DenseName: ins[0].Name,
			Fields:    0,
			Numerics:  lastFeatureDim(ins[0].Shape),
		}
	}
	if len(ins) == 2 {
		sparseIdx, denseIdx := -1, -1
		for i, in := range ins {
			if isSparseInput(in) {
				if sparseIdx < 0 {
					sparseIdx = i
				}
			} else if in.DType == Float32 {
				if denseIdx < 0 {
					denseIdx = i
				}
			}
		}
		if sparseIdx >= 0 && denseIdx >= 0 && sparseIdx != denseIdx {
			sparse := ins[sparseIdx]
			dense := ins[denseIdx]
			return InputSpec{
				Layout:     InputTwoInput,
				SparseName: sparse.Name,
				DenseName:  dense.Name,
				Fields:     lastFeatureDim(sparse.Shape),
				Numerics:   lastFeatureDim(dense.Shape),
			}
		}
	}
	return InputSpec{}
}

func isSparseInput(in InputInfo) bool {
	if in.Kind == InputSparseField {
		return true
	}
	return in.DType == Int64 || in.DType == Int32
}

func lastFeatureDim(shape []int) int {
	if len(shape) < 2 {
		return -1
	}
	d := shape[len(shape)-1]
	if d <= 0 {
		return -1
	}
	return d
}

// ValidateFeatureLayout checks a serving feature configuration (number of
// categorical fields and numeric features) against the model input layout.
//
// For two-input models Fields must equal the static x_cat width and Numerics
// must equal the static x_num width. For single-input models Fields+Numerics
// must equal the static input_features width.
func (m *Model) ValidateFeatureLayout(fields, numerics int) error {
	if m == nil {
		return fmt.Errorf("deepfm: nil model")
	}
	if fields < 0 || numerics < 0 {
		return fmt.Errorf("feature layout must be non-negative (fields=%d numerics=%d)", fields, numerics)
	}
	spec := m.InputSpec()
	switch spec.Layout {
	case InputTwoInput:
		if spec.Fields <= 0 {
			return fmt.Errorf("model input %q has an unknown field width; cannot validate %d fields", spec.SparseName, fields)
		}
		if fields != spec.Fields {
			return fmt.Errorf("field count mismatch: model input %q expects %d, got %d", spec.SparseName, spec.Fields, fields)
		}
		if spec.Numerics <= 0 {
			return fmt.Errorf("model input %q has an unknown numeric width; cannot validate %d numeric features", spec.DenseName, numerics)
		}
		if numerics != spec.Numerics {
			return fmt.Errorf("numeric feature count mismatch: model input %q expects %d, got %d", spec.DenseName, spec.Numerics, numerics)
		}
		return nil
	case InputSingleInput:
		if spec.Numerics <= 0 {
			return fmt.Errorf("model input %q has an unknown feature width; cannot validate %d features", spec.DenseName, fields+numerics)
		}
		if fields+numerics != spec.Numerics {
			return fmt.Errorf("feature count mismatch: model input %q expects %d features, got %d fields + %d numerics = %d",
				spec.DenseName, spec.Numerics, fields, numerics, fields+numerics)
		}
		return nil
	default:
		return fmt.Errorf("unsupported DeepFM input layout for a model with %d inputs", len(m.Inputs()))
	}
}

// DeepFMOutputKind describes the output space of a DeepFM model.
type DeepFMOutputKind string

const (
	// DeepFMOutputProbability means the model already applies a sigmoid and
	// emits probabilities in (0, 1).
	DeepFMOutputProbability DeepFMOutputKind = "probability"
	// DeepFMOutputLogit means the model emits raw logits that must be passed
	// through a sigmoid exactly once before calibration.
	DeepFMOutputLogit DeepFMOutputKind = "logit"
)

// PlattParams holds the Platt calibration parameters used by the training
// pipeline: z = clamp(logit(clamp(p)), -50, 50); z = A*z + B; sigmoid(z).
type PlattParams struct {
	A float64 `json:"a"`
	B float64 `json:"b"`
}

// ValidatePlatt checks that the Platt parameters are finite.
func ValidatePlatt(p PlattParams) error {
	if math.IsNaN(p.A) || math.IsInf(p.A, 0) || math.IsNaN(p.B) || math.IsInf(p.B, 0) {
		return fmt.Errorf("invalid Platt parameters: a=%v b=%v (must be finite)", p.A, p.B)
	}
	return nil
}

// Apply returns a newly allocated slice with Platt calibration applied.
func (p PlattParams) Apply(probs []float32) ([]float32, error) {
	if err := ValidatePlatt(p); err != nil {
		return nil, err
	}
	return ApplyPlatt(probs, p.A, p.B), nil
}

// ApplyInPlace applies Platt calibration in place.
func (p PlattParams) ApplyInPlace(probs []float32) error {
	if err := ValidatePlatt(p); err != nil {
		return err
	}
	ApplyPlattInPlace(probs, p.A, p.B)
	return nil
}

// OutputSpec describes the output space of a DeepFM model. Platt is optional
// metadata supplied by the caller (it is not stored in the ONNX graph).
type OutputSpec struct {
	Kind  DeepFMOutputKind
	Platt *PlattParams
}

// OutputSpec returns the output contract of the model. The kind is inferred
// from the producer of the graph output: a Sigmoid (also when followed only by
// stateless wrappers such as Cast/Reshape/Squeeze/Flatten/Identity) means the
// model already emits probabilities; any other producer means raw logits.
// When the producer cannot be determined the default is probability, matching
// the common exported DeepFM wrapper.
func (m *Model) OutputSpec() OutputSpec {
	if m == nil {
		return OutputSpec{}
	}
	kind := DeepFMOutputProbability
	if op := m.inner.OutputProducerOp(); op != "" && op != "Sigmoid" {
		kind = DeepFMOutputLogit
	}
	return OutputSpec{Kind: kind}
}

// CalibrateInPlace converts scores to probabilities exactly once according to
// Kind and applies Platt calibration when provided (the explicit platt argument
// takes precedence over o.Platt). For logit models scores are passed through a
// sigmoid first; for probability models they are used as-is. This prevents
// applying sigmoid and Platt twice or in the wrong order.
func (o OutputSpec) CalibrateInPlace(scores []float32, platt *PlattParams) error {
	switch o.Kind {
	case DeepFMOutputLogit:
		for i, v := range scores {
			scores[i] = sigmoid32(v)
		}
	case DeepFMOutputProbability:
		// Already probabilities.
	default:
		return fmt.Errorf("invalid DeepFM output kind %q", o.Kind)
	}
	p := platt
	if p == nil {
		p = o.Platt
	}
	if p == nil {
		return nil
	}
	return p.ApplyInPlace(scores)
}

func sigmoid32(x float32) float32 {
	return float32(1.0 / (1.0 + math.Exp(-float64(x))))
}

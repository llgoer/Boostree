package deepfm

import (
	"fmt"
	"io"
	"os"

	"github.com/llgoer/boostree/internal/onnxrt"
)

// LoadOptions controls model loading limits. Zero values use defaults.
type LoadOptions struct {
	MaxModelBytes     int64
	MaxWorkspaceBytes int64
}

// InputKind describes the expected usage of a model input.
type InputKind uint8

const (
	InputSparseField InputKind = iota + 1
	InputDenseFloat
	InputGeneric
)

// Convenience aliases matching the names used in the design document.
const (
	SparseField = InputSparseField
	DenseFloat  = InputDenseFloat
	Generic     = InputGeneric
)

// InputInfo describes a DeepFM model input.
type InputInfo struct {
	Name  string
	Kind  InputKind
	DType DType
	Shape []int // -1 denotes a dynamic batch dimension
}

// OutputInfo describes a model output.
type OutputInfo struct {
	Name  string
	DType DType
	Shape []int
}

// Info describes a loaded DeepFM model.
type Info struct {
	Opset     int64
	Producer  string
	NodeCount int
	Inputs    []InputInfo
	Outputs   []OutputInfo
}

// PredictOptions controls prediction.
type PredictOptions struct {
	// Workers is the requested number of workers. 0 selects the automatic
	// policy; negative values are rejected.
	Workers int
}

// Model is an immutable, concurrency-safe DeepFM inference model.
type Model struct {
	inner *onnxrt.Model
}

// Load loads a DeepFM ONNX model from path.
func Load(path string, opts LoadOptions) (*Model, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	m, err := LoadBytes(data, opts)
	if err != nil {
		return nil, fmt.Errorf("load deepfm model %q: %w", path, err)
	}
	return m, nil
}

// LoadBytes loads a DeepFM ONNX model from memory.
func LoadBytes(data []byte, opts LoadOptions) (*Model, error) {
	m, err := onnxrt.LoadBytes(data, onnxrt.LoadOptions{
		MaxModelBytes:     opts.MaxModelBytes,
		MaxWorkspaceBytes: opts.MaxWorkspaceBytes,
	})
	if err != nil {
		return nil, err
	}
	outs := m.Outputs()
	if len(outs) != 1 {
		return nil, fmt.Errorf("DeepFM model must have exactly 1 output, got %d", len(outs))
	}
	if outs[0].DType != onnxrt.Float32 {
		return nil, fmt.Errorf("DeepFM model output %q must be float32, got %s", outs[0].Name, outs[0].DType)
	}
	return &Model{inner: m}, nil
}

// LoadReader loads a DeepFM ONNX model from r.
func LoadReader(r io.Reader, opts LoadOptions) (*Model, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	return LoadBytes(data, opts)
}

func inputKindFromInternal(k onnxrt.InputKind) InputKind {
	switch k {
	case onnxrt.InputSparseField:
		return InputSparseField
	case onnxrt.InputDenseFloat:
		return InputDenseFloat
	default:
		return InputGeneric
	}
}

func cloneShape(s []int) []int {
	if s == nil {
		return nil
	}
	return append([]int(nil), s...)
}

// Info returns model metadata.
func (m *Model) Info() Info {
	ins := m.Inputs()
	out := m.Outputs()
	return Info{
		Opset:     m.inner.Opset,
		Producer:  m.inner.Producer,
		NodeCount: m.inner.NodeCount,
		Inputs:    ins,
		Outputs:   out,
	}
}

// Inputs returns input metadata in feed order.
func (m *Model) Inputs() []InputInfo {
	vis := m.inner.Inputs()
	kinds := m.inner.InputKinds()
	out := make([]InputInfo, len(vis))
	for i, vi := range vis {
		kind := InputGeneric
		if i < len(kinds) {
			kind = inputKindFromInternal(kinds[i])
		}
		out[i] = InputInfo{
			Name:  vi.Name,
			Kind:  kind,
			DType: fromInternalDType(vi.DType),
			Shape: cloneShape(vi.Shape),
		}
	}
	return out
}

// Outputs returns output metadata in declaration order.
func (m *Model) Outputs() []OutputInfo {
	vis := m.inner.Outputs()
	out := make([]OutputInfo, len(vis))
	for i, vi := range vis {
		out[i] = OutputInfo{
			Name:  vi.Name,
			DType: fromInternalDType(vi.DType),
			Shape: cloneShape(vi.Shape),
		}
	}
	return out
}

// InputIndex returns the feed index for an input name.
func (m *Model) InputIndex(name string) (int, bool) {
	return m.inner.InputIndex(name)
}

// ValidateInputs checks input count, dtypes, shapes and data lengths without
// running the graph.
func (m *Model) ValidateInputs(feeds []Tensor) error {
	in, err := toInternalFeeds(feeds)
	if err != nil {
		return err
	}
	return m.inner.ValidateInputs(in)
}

// OutputShape returns the runtime output shape for the given feeds.
func (m *Model) OutputShape(feeds []Tensor) ([]int, error) {
	in, err := toInternalFeeds(feeds)
	if err != nil {
		return nil, err
	}
	return m.inner.OutputShape(in)
}

// Predict runs batch inference and writes row-major float32 outputs into out.
// The output slice must have room for the full output tensor (see OutputShape).
func (m *Model) Predict(feeds []Tensor, out []float32, opt PredictOptions) error {
	in, err := toInternalFeeds(feeds)
	if err != nil {
		return err
	}
	_, err = m.inner.Predict(in, out, opt.Workers)
	return err
}

// PredictOne runs single-row inference on the fast path. Inputs may either
// carry a leading batch dimension of 1 or omit the batch dimension entirely.
// Worker parallelism is disabled for this single-row entry point.
func (m *Model) PredictOne(feeds []Tensor, out []float32, opt PredictOptions) error {
	if opt.Workers < 0 {
		return fmt.Errorf("workers must be >= 0 (got %d)", opt.Workers)
	}
	infos := m.inner.Inputs()
	if len(feeds) != len(infos) {
		return fmt.Errorf("input count mismatch: model expects %d inputs, got %d", len(infos), len(feeds))
	}
	norm := make([]Tensor, len(feeds))
	for i, f := range feeds {
		info := infos[i]
		nf := f
		if info.HasShape && len(info.Shape) > 0 {
			switch {
			case len(f.Shape) == len(info.Shape):
				if f.Shape[0] != 1 {
					return fmt.Errorf("PredictOne requires batch size 1 for input %q, got shape %v", info.Name, f.Shape)
				}
			case len(f.Shape) == len(info.Shape)-1:
				for d := 0; d < len(f.Shape); d++ {
					want := info.Shape[d+1]
					if want >= 0 && f.Shape[d] != want {
						return fmt.Errorf("input %q shape %v does not match expected non-batch dims %v", info.Name, f.Shape, info.Shape[1:])
					}
				}
				newShape := make([]int, len(f.Shape)+1)
				newShape[0] = 1
				copy(newShape[1:], f.Shape)
				nf.Shape = newShape
			default:
				return fmt.Errorf("PredictOne input %q shape %v rank does not match expected %v", info.Name, f.Shape, info.Shape)
			}
		}
		norm[i] = nf
	}
	return m.Predict(norm, out, PredictOptions{Workers: 1})
}

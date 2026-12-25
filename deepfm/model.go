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
	inner     *onnxrt.Model
	inputs    []InputInfo
	outputs   []OutputInfo
	inputMeta []onnxrt.ValueInfo // cached Inputs() metadata for PredictOne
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
	mm := &Model{inner: m}
	mm.inputMeta = m.Inputs()
	mm.inputs = inputInfosFromInner(m)
	mm.outputs = outputInfosFromInner(m)
	return mm, nil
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
	return Info{
		Opset:     m.inner.Opset,
		Producer:  m.inner.Producer,
		NodeCount: m.inner.NodeCount,
		Inputs:    m.Inputs(),
		Outputs:   m.Outputs(),
	}
}

func inputInfosFromInner(inner *onnxrt.Model) []InputInfo {
	vis := inner.Inputs()
	kinds := inner.InputKinds()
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

func outputInfosFromInner(inner *onnxrt.Model) []OutputInfo {
	vis := inner.Outputs()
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

// Inputs returns input metadata in feed order.
func (m *Model) Inputs() []InputInfo {
	out := make([]InputInfo, len(m.inputs))
	for i, in := range m.inputs {
		in.Shape = cloneShape(in.Shape)
		out[i] = in
	}
	return out
}

// Outputs returns output metadata in declaration order.
func (m *Model) Outputs() []OutputInfo {
	out := make([]OutputInfo, len(m.outputs))
	for i, o := range m.outputs {
		o.Shape = cloneShape(o.Shape)
		out[i] = o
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
	sc := feedScratchPool.Get().(*feedScratch)
	defer feedScratchPool.Put(sc)
	in, err := sc.convert(feeds)
	if err != nil {
		return err
	}
	return m.inner.ValidateInputs(in)
}

// OutputShape returns the runtime output shape for the given feeds.
func (m *Model) OutputShape(feeds []Tensor) ([]int, error) {
	sc := feedScratchPool.Get().(*feedScratch)
	defer feedScratchPool.Put(sc)
	in, err := sc.convert(feeds)
	if err != nil {
		return nil, err
	}
	return m.inner.OutputShape(in)
}

// Predict runs batch inference and writes row-major float32 outputs into out.
// The output slice must have room for the full output tensor (see OutputShape).
func (m *Model) Predict(feeds []Tensor, out []float32, opt PredictOptions) error {
	if opt.Workers < 0 {
		return fmt.Errorf("workers must be >= 0 (got %d)", opt.Workers)
	}
	sc := feedScratchPool.Get().(*feedScratch)
	defer feedScratchPool.Put(sc)
	in, err := sc.convert(feeds)
	if err != nil {
		return err
	}
	return m.inner.PredictInto(in, out, opt.Workers)
}

// PredictOne runs single-row inference on the fast path. Inputs may either
// carry a leading batch dimension of 1 or omit the batch dimension entirely.
// Worker parallelism is disabled for this single-row entry point.
func (m *Model) PredictOne(feeds []Tensor, out []float32, opt PredictOptions) error {
	if opt.Workers < 0 {
		return fmt.Errorf("workers must be >= 0 (got %d)", opt.Workers)
	}
	sc := feedScratchPool.Get().(*feedScratch)
	defer feedScratchPool.Put(sc)
	in, err := sc.convertOne(m, feeds)
	if err != nil {
		return err
	}
	return m.inner.PredictInto(in, out, 1)
}

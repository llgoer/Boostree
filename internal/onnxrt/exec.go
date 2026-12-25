package onnxrt

import (
	"fmt"

	"github.com/llgoer/boostree/internal/onnxproto"
)

// Inputs returns graph input metadata in declaration order.
func (m *Model) Inputs() []ValueInfo {
	out := make([]ValueInfo, len(m.inputs))
	for i, in := range m.inputs {
		in.Shape = cloneIntSlice(in.Shape)
		out[i] = in
	}
	return out
}

// Outputs returns graph output metadata in declaration order.
func (m *Model) Outputs() []ValueInfo {
	out := make([]ValueInfo, len(m.outputs))
	for i, o := range m.outputs {
		o.Shape = cloneIntSlice(o.Shape)
		out[i] = o
	}
	return out
}

// InputKinds returns the inferred input kinds in declaration order.
func (m *Model) InputKinds() []InputKind {
	return append([]InputKind(nil), m.inputKinds...)
}

// InputIndex looks up an input index by name.
func (m *Model) InputIndex(name string) (int, bool) {
	for i, in := range m.inputs {
		if in.Name == name {
			return i, true
		}
	}
	return 0, false
}

func tensorDataLen(t *Tensor) int {
	if t == nil {
		return 0
	}
	switch t.DType {
	case Float32:
		return len(t.F32)
	case Int32:
		return len(t.I32)
	case Int64:
		return len(t.I64)
	default:
		return 0
	}
}

func (m *Model) ValidateInputs(feeds []*Tensor) error {
	if len(feeds) != len(m.inputs) {
		return fmt.Errorf("input count mismatch: model expects %d inputs, got %d", len(m.inputs), len(feeds))
	}
	batch := -1
	for i, in := range m.inputs {
		if i >= len(feeds) || feeds[i] == nil {
			return fmt.Errorf("input %d (%q) is nil", i, in.Name)
		}
		f := feeds[i]
		if f.DType != in.DType {
			return fmt.Errorf("input %d (%q) dtype mismatch: want %s, got %s", i, in.Name, in.DType, f.DType)
		}
		if len(f.Shape) == 0 && in.HasShape && len(in.Shape) != 0 {
			return fmt.Errorf("input %d (%q) shape %v rank mismatch: want %v", i, in.Name, f.Shape, in.Shape)
		}
		for _, d := range f.Shape {
			if d < 0 {
				return fmt.Errorf("input %d (%q) has invalid negative dimension in %v", i, in.Name, f.Shape)
			}
		}
		if in.HasShape {
			if len(f.Shape) != len(in.Shape) {
				return fmt.Errorf("input %d (%q) shape %v rank mismatch: want shape %v", i, in.Name, f.Shape, in.Shape)
			}
			for d := range in.Shape {
				if in.Shape[d] >= 0 && f.Shape[d] != in.Shape[d] {
					return fmt.Errorf("input %d (%q) shape %v mismatch: want %v at dim %d", i, in.Name, f.Shape, in.Shape, d)
				}
			}
		}
		if got, want := tensorDataLen(f), f.Numel(); want < 0 || got != want {
			return fmt.Errorf("input %d (%q) data length %d does not match shape %v (%d elements)", i, in.Name, got, f.Shape, want)
		}
		if len(in.Shape) > 0 && in.HasShape && len(f.Shape) > 0 {
			if batch < 0 {
				batch = f.Shape[0]
			} else if f.Shape[0] != batch && in.Shape[0] < 0 {
				return fmt.Errorf("input %d (%q) batch size %d differs from first input batch %d", i, in.Name, f.Shape[0], batch)
			}
		}
	}
	return nil
}

func (m *Model) resolveRef(ref inputRef, feeds, vals []*Tensor) (*Tensor, error) {
	switch ref.kind {
	case refNone:
		return nil, nil
	case refInput:
		if ref.idx < 0 || ref.idx >= len(feeds) {
			return nil, fmt.Errorf("internal error: input ref %d out of range", ref.idx)
		}
		return feeds[ref.idx], nil
	case refConst:
		if ref.idx < 0 || ref.idx >= len(m.consts) {
			return nil, fmt.Errorf("internal error: constant ref %d out of range", ref.idx)
		}
		return m.consts[ref.idx], nil
	case refSlot:
		if ref.idx < 0 || ref.idx >= len(vals) {
			return nil, fmt.Errorf("internal error: slot ref %d out of range", ref.idx)
		}
		if vals[ref.idx] == nil {
			return nil, fmt.Errorf("value %q has not been computed", ref.name)
		}
		return vals[ref.idx], nil
	default:
		return nil, fmt.Errorf("internal error: invalid input ref kind %d", ref.kind)
	}
}

func finishStep(outs []*Tensor, t *Tensor, err error) error {
	if err != nil {
		return err
	}
	if len(outs) != 1 {
		return fmt.Errorf("op expects 1 output, graph declares %d", len(outs))
	}
	outs[0] = t
	return nil
}

func (m *Model) evalStep(w *workspace, st *step, ins []*Tensor, outs []*Tensor) error {
	if len(outs) == 0 {
		return fmt.Errorf("node has no outputs")
	}
	switch st.opType {
	case "Gather":
		t, err := evalGather(w, st, ins)
		return finishStep(outs, t, err)
	case "Concat":
		t, err := evalConcat(w, st, ins)
		return finishStep(outs, t, err)
	case "Reshape":
		t, err := evalReshape(w, st, ins)
		return finishStep(outs, t, err)
	case "Shape":
		t, err := evalShape(w, st, ins)
		return finishStep(outs, t, err)
	case "Slice":
		t, err := evalSlice(w, st, ins)
		return finishStep(outs, t, err)
	case "Squeeze":
		t, err := evalSqueezeUnsqueeze(w, st, ins, false)
		return finishStep(outs, t, err)
	case "Unsqueeze":
		t, err := evalSqueezeUnsqueeze(w, st, ins, true)
		return finishStep(outs, t, err)
	case "Flatten":
		t, err := evalFlatten(w, st, ins)
		return finishStep(outs, t, err)
	case "Transpose":
		t, err := evalTranspose(w, st, ins)
		return finishStep(outs, t, err)
	case "Mul", "Add", "Sub", "Div", "Pow":
		if len(ins) < 2 {
			return fmt.Errorf("%s requires two inputs", st.opType)
		}
		t, err := evalBinaryElementwise(w, st.opType, ins[0], ins[1])
		return finishStep(outs, t, err)
	case "Clip":
		t, err := evalClip(w, st, ins)
		return finishStep(outs, t, err)
	case "ReduceSum":
		t, err := evalReduce(w, st, ins, false)
		return finishStep(outs, t, err)
	case "ReduceMean":
		t, err := evalReduce(w, st, ins, true)
		return finishStep(outs, t, err)
	case "MatMul":
		t, err := evalMatMul(w, ins)
		return finishStep(outs, t, err)
	case "Gemm":
		t, err := evalGemm(w, st, ins)
		return finishStep(outs, t, err)
	case "BatchNormalization":
		return evalBatchNormalization(w, st, ins, outs)
	case "Relu", "Sigmoid", "Tanh", "LeakyRelu", "Erf", "HardSwish", "Swish", "Mish", "Softplus":
		if len(ins) < 1 || ins[0] == nil {
			return fmt.Errorf("%s requires input", st.opType)
		}
		alpha := float32(0.01)
		if st.opType == "LeakyRelu" {
			var err error
			alpha, err = attrFloat(st.attrs, "alpha", 0.01)
			if err != nil {
				return err
			}
		}
		t, err := evalUnaryFloat(w, st.opType, alpha, ins[0])
		return finishStep(outs, t, err)
	case "Gelu":
		if len(ins) < 1 || ins[0] == nil {
			return fmt.Errorf("Gelu requires input")
		}
		t, err := evalGelu(w, st, ins[0])
		return finishStep(outs, t, err)
	case "Softmax":
		t, err := evalSoftmax(w, st, ins, false)
		return finishStep(outs, t, err)
	case "LogSoftmax":
		t, err := evalSoftmax(w, st, ins, true)
		return finishStep(outs, t, err)
	case "Min", "Max":
		t, err := evalMinMax(w, st, ins, st.opType == "Max")
		return finishStep(outs, t, err)
	case "LayerNormalization":
		return evalLayerNormalization(w, st, ins, outs)
	case "Expand":
		t, err := evalExpand(w, st, ins)
		return finishStep(outs, t, err)
	case "Tile":
		t, err := evalTile(w, st, ins)
		return finishStep(outs, t, err)
	case "GatherElements":
		t, err := evalGatherElements(w, st, ins)
		return finishStep(outs, t, err)
	case "Split":
		return evalSplit(w, st, ins, outs)
	case "Dropout":
		t, err := evalDropout(w, st, ins, len(outs))
		return finishStep(outs, t, err)
	case "Identity":
		if len(ins) < 1 || ins[0] == nil {
			return fmt.Errorf("Identity requires input")
		}
		t, err := w.view(ins[0], ins[0].Shape)
		return finishStep(outs, t, err)
	case "Cast":
		if len(ins) < 1 || ins[0] == nil {
			return fmt.Errorf("Cast requires input")
		}
		toRaw, err := attrInt(st.attrs, "to", 0)
		if err != nil {
			return err
		}
		var target DType
		switch toRaw {
		case onnxproto.DataTypeFloat, onnxproto.DataTypeDouble:
			target = Float32
		case onnxproto.DataTypeInt32,
			onnxproto.DataTypeUint8, onnxproto.DataTypeInt8,
			onnxproto.DataTypeUint16, onnxproto.DataTypeInt16:
			target = Int32
		case onnxproto.DataTypeInt64, onnxproto.DataTypeUint64, onnxproto.DataTypeUint32,
			onnxproto.DataTypeBool:
			target = Int64
		default:
			return fmt.Errorf("unsupported Cast target data_type %d", toRaw)
		}
		t, err := castTensor(w, ins[0], target)
		return finishStep(outs, t, err)
	default:
		return fmt.Errorf("unsupported ONNX op_type=%q name=%q", st.opType, st.name)
	}
}

// OutputProducerOp returns the op_type of the node that produces the first
// graph output. Stateless wrapper nodes (Identity, Cast, Reshape, Squeeze,
// Unsqueeze, Flatten, Dropout) are traced through to the nearest producing
// node. An empty string is returned when the output is directly an input or
// initializer.
func (m *Model) OutputProducerOp() string {
	if m == nil || len(m.outputRefs) == 0 {
		return ""
	}
	ref := m.outputRefs[0]
	for depth := 0; depth < 64; depth++ {
		if ref.kind != refSlot || ref.idx < 0 || ref.idx >= len(m.slotProducer) {
			return ""
		}
		si := m.slotProducer[ref.idx]
		if si < 0 || si >= len(m.steps) {
			return ""
		}
		st := &m.steps[si]
		switch st.opType {
		case "Identity", "Cast", "Reshape", "Squeeze", "Unsqueeze", "Flatten", "Dropout":
			if len(st.inputs) == 0 {
				return st.opType
			}
			ref = st.inputs[0]
			continue
		default:
			return st.opType
		}
	}
	return ""
}

// runWithWorkspace executes steps using w. ValidateInputs must have succeeded
// and w.prepareSlices(m) must have been called.
func (m *Model) runWithWorkspace(w *workspace, feeds []*Tensor) ([]*Tensor, error) {
	vals := w.vals
	insBuf := w.ins
	for si := range m.steps {
		st := &m.steps[si]
		ins := insBuf[:len(st.inputs)]
		for j, ref := range st.inputs {
			v, err := m.resolveRef(ref, feeds, vals)
			if err != nil {
				return nil, fmt.Errorf("node %q op_type=%q input %d: %w", st.name, st.opType, j, err)
			}
			ins[j] = v
		}
		nOut := len(st.outputs)
		if cap(w.stepOuts) < nOut {
			w.stepOuts = make([]*Tensor, nOut)
		}
		outs := w.stepOuts[:nOut]
		for i := range outs {
			outs[i] = nil
		}
		if err := m.evalStep(w, st, ins, outs); err != nil {
			return nil, fmt.Errorf("node %q op_type=%q: %w", st.name, st.opType, err)
		}
		for j, slot := range st.outputs {
			t := outs[j]
			if t == nil {
				return nil, fmt.Errorf("node %q op_type=%q produced nil output %d", st.name, st.opType, j)
			}
			if m.maxWork > 0 {
				bytes := int64(t.Numel()) * int64(dtypeSize(t.DType))
				if bytes > m.maxWork {
					return nil, fmt.Errorf("workspace limit exceeded: tensor %q requires %d bytes, MaxWorkspaceBytes=%d", st.outputNames[j], bytes, m.maxWork)
				}
			}
			vals[slot] = t
		}
	}
	results := w.results
	for i, ref := range m.outputRefs {
		v, err := m.resolveRef(ref, feeds, vals)
		if err != nil {
			return nil, fmt.Errorf("graph output %d: %w", i, err)
		}
		if v == nil {
			return nil, fmt.Errorf("graph output %d (%q) resolved to nil", i, m.outputs[i].Name)
		}
		results[i] = v
	}
	return results, nil
}

// Run executes the graph and returns the graph outputs. The caller owns the
// returned tensors.
func (m *Model) Run(feeds []*Tensor) ([]*Tensor, error) {
	if err := m.ValidateInputs(feeds); err != nil {
		return nil, err
	}
	w := &workspace{}
	w.prepareSlices(m)
	return m.runWithWorkspace(w, feeds)
}

func allFeedsEmptyBatch(feeds []*Tensor) bool {
	if len(feeds) == 0 {
		return false
	}
	for _, f := range feeds {
		if f == nil || len(f.Shape) == 0 || f.Shape[0] != 0 {
			return false
		}
	}
	return true
}

func (m *Model) emptyBatchOutputShape() ([]int, bool) {
	if len(m.outputs) != 1 || !m.outputs[0].HasShape {
		return nil, false
	}
	sh := cloneIntSlice(m.outputs[0].Shape)
	if len(sh) == 0 {
		return nil, false
	}
	if sh[0] != -1 && sh[0] != 0 {
		return nil, false
	}
	sh[0] = 0
	for _, d := range sh {
		if d < 0 {
			return nil, false
		}
	}
	return sh, true
}

// OutputShape executes the graph with the supplied feeds and returns the shape
// of the first (and only) graph output.
func (m *Model) OutputShape(feeds []*Tensor) ([]int, error) {
	if err := m.ValidateInputs(feeds); err != nil {
		return nil, err
	}
	if allFeedsEmptyBatch(feeds) {
		if sh, ok := m.emptyBatchOutputShape(); ok {
			return sh, nil
		}
	}
	w := getWorkspace(m)
	defer putWorkspace(w)
	outs, err := m.runWithWorkspace(w, feeds)
	if err != nil {
		return nil, err
	}
	if len(outs) != 1 {
		return nil, fmt.Errorf("model has %d outputs; DeepFM Predict requires exactly 1", len(outs))
	}
	return cloneIntSlice(outs[0].Shape), nil
}

func (m *Model) predict(feeds []*Tensor, out []float32, workers int, wantShape bool) ([]int, error) {
	if workers < 0 {
		return nil, fmt.Errorf("workers must be >= 0 (got %d)", workers)
	}
	if err := m.ValidateInputs(feeds); err != nil {
		return nil, err
	}
	if allFeedsEmptyBatch(feeds) {
		if sh, ok := m.emptyBatchOutputShape(); ok {
			if len(m.outputs) == 1 && m.outputs[0].DType != Float32 {
				return nil, fmt.Errorf("model output must be float32, got %s", m.outputs[0].DType)
			}
			if need := shapeNumel(sh); len(out) < need {
				return nil, fmt.Errorf("output slice too short: need %d, got %d", need, len(out))
			}
			if wantShape {
				return sh, nil
			}
			return nil, nil
		}
	}
	w := getWorkspace(m)
	defer putWorkspace(w)
	outs, err := m.runWithWorkspace(w, feeds)
	if err != nil {
		return nil, err
	}
	if len(outs) != 1 {
		return nil, fmt.Errorf("model has %d outputs; Predict requires exactly 1 output", len(outs))
	}
	res := outs[0]
	if res.DType != Float32 {
		return nil, fmt.Errorf("model output must be float32, got %s", res.DType)
	}
	need := res.Numel()
	if len(out) < need {
		return nil, fmt.Errorf("output slice too short: need %d, got %d", need, len(out))
	}
	copy(out, res.F32)
	if wantShape {
		return cloneIntSlice(res.Shape), nil
	}
	return nil, nil
}

// Predict runs the graph and copies the single float32 output into out.
// It returns the output shape.
func (m *Model) Predict(feeds []*Tensor, out []float32, workers int) ([]int, error) {
	return m.predict(feeds, out, workers, true)
}

// PredictInto is Predict without allocating a shape result. It is the
// allocation-free hot path used by the deepfm package.
func (m *Model) PredictInto(feeds []*Tensor, out []float32, workers int) error {
	_, err := m.predict(feeds, out, workers, false)
	return err
}

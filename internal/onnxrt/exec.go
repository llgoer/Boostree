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

func (m *Model) evalStep(st *step, ins []*Tensor) ([]*Tensor, error) {
	outCount := len(st.outputs)
	if outCount == 0 {
		return nil, fmt.Errorf("node has no outputs")
	}
	one := func(t *Tensor, err error) ([]*Tensor, error) {
		if err != nil {
			return nil, err
		}
		if outCount != 1 {
			return nil, fmt.Errorf("op expects 1 output, graph declares %d", outCount)
		}
		return []*Tensor{t}, nil
	}
	switch st.opType {
	case "Gather":
		t, err := evalGather(st, ins)
		return one(t, err)
	case "Concat":
		t, err := evalConcat(st, ins)
		return one(t, err)
	case "Reshape":
		t, err := evalReshape(st, ins)
		return one(t, err)
	case "Shape":
		t, err := evalShape(st, ins)
		return one(t, err)
	case "Slice":
		t, err := evalSlice(st, ins)
		return one(t, err)
	case "Squeeze":
		t, err := evalSqueezeUnsqueeze(st, ins, false)
		return one(t, err)
	case "Unsqueeze":
		t, err := evalSqueezeUnsqueeze(st, ins, true)
		return one(t, err)
	case "Flatten":
		t, err := evalFlatten(st, ins)
		return one(t, err)
	case "Transpose":
		t, err := evalTranspose(st, ins)
		return one(t, err)
	case "Mul", "Add", "Sub", "Div", "Pow":
		if len(ins) < 2 {
			return nil, fmt.Errorf("%s requires two inputs", st.opType)
		}
		t, err := evalBinaryElementwise(st.opType, ins[0], ins[1])
		return one(t, err)
	case "Clip":
		t, err := evalClip(st, ins)
		return one(t, err)
	case "ReduceSum":
		t, err := evalReduce(st, ins, false)
		return one(t, err)
	case "ReduceMean":
		t, err := evalReduce(st, ins, true)
		return one(t, err)
	case "MatMul":
		t, err := evalMatMul(ins)
		return one(t, err)
	case "Gemm":
		t, err := evalGemm(st, ins)
		return one(t, err)
	case "BatchNormalization":
		return evalBatchNormalization(st, ins, outCount)
	case "Relu", "Sigmoid", "Tanh", "LeakyRelu":
		if len(ins) < 1 || ins[0] == nil {
			return nil, fmt.Errorf("%s requires input", st.opType)
		}
		alpha := float32(0.01)
		if st.opType == "LeakyRelu" {
			var err error
			alpha, err = attrFloat(st.attrs, "alpha", 0.01)
			if err != nil {
				return nil, err
			}
		}
		t, err := evalUnaryFloat(st.opType, alpha, ins[0])
		return one(t, err)
	case "Dropout":
		return evalDropout(st, ins, outCount)
	case "Identity":
		if len(ins) < 1 || ins[0] == nil {
			return nil, fmt.Errorf("Identity requires input")
		}
		t, err := ins[0].view(ins[0].Shape)
		return one(t, err)
	case "Cast":
		if len(ins) < 1 || ins[0] == nil {
			return nil, fmt.Errorf("Cast requires input")
		}
		toRaw, err := attrInt(st.attrs, "to", 0)
		if err != nil {
			return nil, err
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
			return nil, fmt.Errorf("unsupported Cast target data_type %d", toRaw)
		}
		t, err := castTensor(ins[0], target)
		return one(t, err)
	default:
		return nil, fmt.Errorf("unsupported ONNX op_type=%q name=%q", st.opType, st.name)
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

// Run executes the graph and returns the graph outputs. The caller owns the
// returned tensors.
func (m *Model) Run(feeds []*Tensor) ([]*Tensor, error) {
	if err := m.ValidateInputs(feeds); err != nil {
		return nil, err
	}
	vals := make([]*Tensor, m.numSlots)
	maxInputs := 0
	for i := range m.steps {
		if len(m.steps[i].inputs) > maxInputs {
			maxInputs = len(m.steps[i].inputs)
		}
	}
	insBuf := make([]*Tensor, maxInputs)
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
		outs, err := m.evalStep(st, ins)
		if err != nil {
			return nil, fmt.Errorf("node %q op_type=%q: %w", st.name, st.opType, err)
		}
		if len(outs) != len(st.outputs) {
			return nil, fmt.Errorf("node %q op_type=%q returned %d outputs, graph declares %d", st.name, st.opType, len(outs), len(st.outputs))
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
	results := make([]*Tensor, len(m.outputRefs))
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
	outs, err := m.Run(feeds)
	if err != nil {
		return nil, err
	}
	if len(outs) != 1 {
		return nil, fmt.Errorf("model has %d outputs; DeepFM Predict requires exactly 1", len(outs))
	}
	return cloneIntSlice(outs[0].Shape), nil
}

// Predict runs the graph and copies the single float32 output into out.
// It returns the output shape.
func (m *Model) Predict(feeds []*Tensor, out []float32, workers int) ([]int, error) {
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
			return sh, nil
		}
	}
	outs, err := m.Run(feeds)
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
	return cloneIntSlice(res.Shape), nil
}

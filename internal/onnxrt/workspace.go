package onnxrt

import (
	"fmt"
	"sync"
)

// workspace holds all scratch buffers, tensor headers and typed arenas reused
// across inference calls. A workspace is owned by one execution at a time; the
// caller obtains it from workspacePool and returns it after copying outputs out.
//
// Arenas are bump-allocated and reset at the start of every call. Data slices
// returned by tensor producing ops are drawn from the typed arenas and remain
// valid until the workspace is reused.
type workspace struct {
	vals     []*Tensor // per-slot intermediate values
	ins      []*Tensor // per-step input buffers
	stepOuts []*Tensor // per-step output buffer
	results  []*Tensor // graph outputs

	tensors  []*Tensor // reusable tensor headers
	nTensors int

	ints  []int // shape/stride/coordinate scratch
	nInts int

	f32  []float32
	nF32 int

	i64  []int64
	nI64 int

	i32  []int32
	nI32 int
}

const (
	maxStepOutputs = 4
	// maxPooledWorkspaceBytes caps the retained arena capacity per pooled
	// workspace so a one-off huge batch does not pin memory forever.
	maxPooledWorkspaceBytes = 64 << 20
)

var workspacePool = sync.Pool{
	New: func() any { return &workspace{} },
}

func getWorkspace(m *Model) *workspace {
	w := workspacePool.Get().(*workspace)
	w.reset()
	w.prepareSlices(m)
	return w
}

func putWorkspace(w *workspace) {
	if w == nil {
		return
	}
	if w.retainedBytes() > maxPooledWorkspaceBytes {
		return
	}
	workspacePool.Put(w)
}

func (w *workspace) reset() {
	w.nTensors = 0
	w.nInts = 0
	w.nF32 = 0
	w.nI64 = 0
	w.nI32 = 0
}

func (w *workspace) retainedBytes() int64 {
	n := int64(cap(w.ints))*8 +
		int64(cap(w.f32))*4 +
		int64(cap(w.i64))*8 +
		int64(cap(w.i32))*4 +
		int64(cap(w.vals)+cap(w.ins)+cap(w.stepOuts)+cap(w.results)+cap(w.tensors))*8
	return n
}

func (w *workspace) prepareSlices(m *Model) {
	if cap(w.vals) < m.numSlots {
		w.vals = make([]*Tensor, m.numSlots)
	} else {
		w.vals = w.vals[:m.numSlots]
	}
	for i := range w.vals {
		w.vals[i] = nil
	}
	maxIn := m.maxInputs
	if cap(w.ins) < maxIn {
		w.ins = make([]*Tensor, maxIn)
	} else {
		w.ins = w.ins[:maxIn]
	}
	for i := range w.ins {
		w.ins[i] = nil
	}
	if cap(w.stepOuts) < maxStepOutputs {
		w.stepOuts = make([]*Tensor, maxStepOutputs)
	} else {
		w.stepOuts = w.stepOuts[:maxStepOutputs]
	}
	if cap(w.results) < len(m.outputRefs) {
		w.results = make([]*Tensor, len(m.outputRefs))
	} else {
		w.results = w.results[:len(m.outputRefs)]
	}
}

func (w *workspace) nextTensor() *Tensor {
	if w.nTensors < len(w.tensors) {
		t := w.tensors[w.nTensors]
		w.nTensors++
		t.DType = 0
		t.Shape = nil
		t.F32 = nil
		t.I32 = nil
		t.I64 = nil
		return t
	}
	t := &Tensor{}
	w.tensors = append(w.tensors, t)
	w.nTensors++
	return t
}

// newTensor allocates a zero-initialized tensor backed by the workspace arenas.
func (w *workspace) newTensor(dtype DType, shape []int) (*Tensor, error) {
	if shapeNumel(shape) < 0 {
		return nil, fmt.Errorf("invalid tensor shape %v", shape)
	}
	t := w.nextTensor()
	t.DType = dtype
	t.Shape = w.cloneInts(shape)
	n := t.Numel()
	switch dtype {
	case Float32:
		if n > 0 {
			t.F32 = w.allocF32Zero(n)
		}
	case Int32:
		if n > 0 {
			t.I32 = w.allocI32Zero(n)
		}
	case Int64:
		if n > 0 {
			t.I64 = w.allocI64Zero(n)
		}
	default:
		return nil, fmt.Errorf("unsupported tensor dtype %d", dtype)
	}
	return t, nil
}

// view creates a shape view sharing the input data. Identical shapes reuse x.
func (w *workspace) view(x *Tensor, shape []int) (*Tensor, error) {
	if shapeNumel(shape) != x.Numel() {
		return nil, fmt.Errorf("reshape element count mismatch: shape %v has %d elements, input has %d", shape, shapeNumel(shape), x.Numel())
	}
	if shapesEqual(x.Shape, shape) {
		return x, nil
	}
	t := w.nextTensor()
	t.DType = x.DType
	t.Shape = w.cloneInts(shape)
	t.F32 = x.F32
	t.I32 = x.I32
	t.I64 = x.I64
	return t, nil
}

func (w *workspace) cloneTensor(x *Tensor) (*Tensor, error) {
	out, err := w.newTensor(x.DType, x.Shape)
	if err != nil {
		return nil, err
	}
	switch x.DType {
	case Float32:
		copy(out.F32, x.F32)
	case Int32:
		copy(out.I32, x.I32)
	case Int64:
		copy(out.I64, x.I64)
	}
	return out, nil
}

func (w *workspace) cloneInts(s []int) []int {
	if len(s) == 0 {
		return nil
	}
	out := w.allocInts(len(s))
	copy(out, s)
	return out
}

func (w *workspace) intValues(t *Tensor) ([]int64, error) {
	if t == nil {
		return nil, fmt.Errorf("nil integer tensor")
	}
	switch t.DType {
	case Int64:
		return t.I64, nil
	case Int32:
		out := w.allocI64(len(t.I32))
		for i, v := range t.I32 {
			out[i] = int64(v)
		}
		return out, nil
	default:
		return nil, fmt.Errorf("expected int32/int64 tensor, got %s", t.DType)
	}
}

func (w *workspace) grow1D(oldLen, need int) int {
	newCap := 64
	if capHint := oldLen * 2; capHint > newCap {
		newCap = capHint
	}
	if newCap < need {
		newCap = need
	}
	return newCap
}

func (w *workspace) allocInts(n int) []int {
	if n <= 0 {
		return nil
	}
	if w.nInts+n > cap(w.ints) {
		newCap := w.grow1D(cap(w.ints), w.nInts+n)
		nb := make([]int, newCap)
		copy(nb, w.ints[:w.nInts])
		w.ints = nb
	}
	s := w.ints[w.nInts : w.nInts+n]
	w.nInts += n
	return s
}

func (w *workspace) allocIntsZero(n int) []int {
	s := w.allocInts(n)
	clear(s)
	return s
}

func (w *workspace) allocI64(n int) []int64 {
	if n <= 0 {
		return nil
	}
	if w.nI64+n > cap(w.i64) {
		newCap := w.grow1D(cap(w.i64), w.nI64+n)
		nb := make([]int64, newCap)
		copy(nb, w.i64[:w.nI64])
		w.i64 = nb
	}
	s := w.i64[w.nI64 : w.nI64+n]
	w.nI64 += n
	return s
}

func (w *workspace) allocI64Zero(n int) []int64 {
	s := w.allocI64(n)
	clear(s)
	return s
}

func (w *workspace) allocI32(n int) []int32 {
	if n <= 0 {
		return nil
	}
	if w.nI32+n > cap(w.i32) {
		newCap := w.grow1D(cap(w.i32), w.nI32+n)
		nb := make([]int32, newCap)
		copy(nb, w.i32[:w.nI32])
		w.i32 = nb
	}
	s := w.i32[w.nI32 : w.nI32+n]
	w.nI32 += n
	return s
}

func (w *workspace) allocI32Zero(n int) []int32 {
	s := w.allocI32(n)
	clear(s)
	return s
}

func (w *workspace) allocF32Raw(n int) []float32 {
	if n <= 0 {
		return nil
	}
	if w.nF32+n > cap(w.f32) {
		newCap := w.grow1D(cap(w.f32), w.nF32+n)
		nb := make([]float32, newCap)
		copy(nb, w.f32[:w.nF32])
		w.f32 = nb
	}
	s := w.f32[w.nF32 : w.nF32+n]
	w.nF32 += n
	return s
}

func (w *workspace) allocF32Zero(n int) []float32 {
	s := w.allocF32Raw(n)
	clear(s)
	return s
}

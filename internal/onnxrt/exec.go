package onnxrt

import (
	"fmt"
	"runtime"
	"sync"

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
		t, err := evalFusedGemm(w, st, ins)
		return finishStep(outs, t, err)
	case "BatchNormalization":
		return evalBatchNormalization(w, st, ins, outs)
	case "Relu", "Sigmoid", "Tanh", "LeakyRelu", "Erf", "HardSwish", "Swish", "Mish", "Softplus":
		if len(ins) < 1 || ins[0] == nil {
			return fmt.Errorf("%s requires input", st.opType)
		}
		alpha := float32(0.01)
		if st.opType == "LeakyRelu" {
			alpha = st.alpha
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
		toRaw := st.castTo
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
	maxWork := m.maxWork
	consts := m.consts
	steps := m.steps
	for si := range steps {
		st := &steps[si]
		ins := insBuf[:len(st.inputs)]
		for j, ref := range st.inputs {
			var v *Tensor
			switch ref.kind {
			case refSlot:
				if ref.idx >= 0 && ref.idx < len(vals) {
					v = vals[ref.idx]
					if v == nil {
						return nil, fmt.Errorf("node %q op_type=%q input %d: value %q has not been computed", st.name, st.opType, j, ref.name)
					}
				} else {
					return nil, fmt.Errorf("node %q op_type=%q input %d: internal error: slot ref %d out of range", st.name, st.opType, j, ref.idx)
				}
			case refConst:
				if ref.idx >= 0 && ref.idx < len(consts) {
					v = consts[ref.idx]
				} else {
					return nil, fmt.Errorf("node %q op_type=%q input %d: internal error: constant ref %d out of range", st.name, st.opType, j, ref.idx)
				}
			case refInput:
				if ref.idx >= 0 && ref.idx < len(feeds) {
					v = feeds[ref.idx]
				} else {
					return nil, fmt.Errorf("node %q op_type=%q input %d: internal error: input ref %d out of range", st.name, st.opType, j, ref.idx)
				}
			case refNone:
				v = nil
			default:
				return nil, fmt.Errorf("node %q op_type=%q input %d: internal error: invalid input ref kind %d", st.name, st.opType, j, ref.kind)
			}
			ins[j] = v
		}
		if len(st.outputs) == 1 {
			if cap(w.stepOuts) < 1 {
				w.stepOuts = make([]*Tensor, 1)
			}
			outs := w.stepOuts[:1]
			if err := m.evalStep(w, st, ins, outs); err != nil {
				return nil, fmt.Errorf("node %q op_type=%q: %w", st.name, st.opType, err)
			}
			t := outs[0]
			if t == nil {
				return nil, fmt.Errorf("node %q op_type=%q produced nil output 0", st.name, st.opType)
			}
			if maxWork > 0 {
				bytes := int64(t.Numel()) * int64(dtypeSize(t.DType))
				if bytes > maxWork {
					return nil, fmt.Errorf("workspace limit exceeded: tensor %q requires %d bytes, MaxWorkspaceBytes=%d", st.outputNames[0], bytes, maxWork)
				}
			}
			vals[st.outputs[0]] = t
			continue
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
			if maxWork > 0 {
				bytes := int64(t.Numel()) * int64(dtypeSize(t.DType))
				if bytes > maxWork {
					return nil, fmt.Errorf("workspace limit exceeded: tensor %q requires %d bytes, MaxWorkspaceBytes=%d", st.outputNames[j], bytes, maxWork)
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

func (m *Model) outputRowWidth() int {
	if len(m.outputs) != 1 || !m.outputs[0].HasShape || len(m.outputs[0].Shape) == 0 {
		return -1
	}
	n := 1
	for _, d := range m.outputs[0].Shape[1:] {
		if d < 0 {
			return -1
		}
		n *= d
	}
	if n <= 0 {
		return -1
	}
	return n
}

// parallelWorkers decides whether row-parallel execution is safe and useful.
// Only models whose ranked inputs all declare a dynamic batch dimension can be
// split; rows=1 and small automatic batches stay on the allocation-free
// single-row path.
func (m *Model) parallelWorkers(feeds []*Tensor, requested int) int {
	if requested == 1 || !m.parallelSafe {
		return 1
	}
	batch := 0
	for i := range m.inputs {
		in := m.inputs[i]
		f := feeds[i]
		if f == nil || len(f.Shape) == 0 {
			continue
		}
		if !in.HasShape || len(in.Shape) == 0 || in.Shape[0] >= 0 {
			return 1
		}
		b := f.Shape[0]
		if batch == 0 {
			batch = b
		} else if b != batch {
			return 1
		}
	}
	if batch <= 1 {
		return 1
	}
	if requested > 1 {
		if requested > batch {
			return batch
		}
		return requested
	}
	// Automatic policy: only parallelize batches large enough to amortize
	// goroutine/workspace overhead, with at least 16 rows per worker.
	if batch < 32 {
		return 1
	}
	workers := runtime.GOMAXPROCS(0)
	if workers < 1 {
		workers = 1
	}
	if maxByRows := batch / 16; maxByRows < workers {
		workers = maxByRows
	}
	if workers < 2 {
		return 1
	}
	if workers > batch {
		workers = batch
	}
	return workers
}

type parallelResult struct {
	wg       sync.WaitGroup
	mu       sync.Mutex
	firstErr error
	outShape []int
}

type parallelChunk struct {
	m         *Model
	feeds     []*Tensor
	out       []float32
	batch     int
	rowWidth  int
	start     int
	rows      int
	wantShape bool
	res       *parallelResult
}

type parallelCall struct {
	m         *Model
	feeds     []*Tensor
	out       []float32
	batch     int
	rowWidth  int
	wantShape bool
	res       parallelResult
	tasks     []parallelChunk
}

var parallelCallPool = sync.Pool{
	New: func() any { return &parallelCall{} },
}

func (c *parallelChunk) setErr(err error) {
	c.res.mu.Lock()
	if c.res.firstErr == nil {
		c.res.firstErr = err
	}
	c.res.mu.Unlock()
}

func (c *parallelChunk) setShape(shape []int, batch int) {
	c.res.mu.Lock()
	if c.res.outShape == nil {
		sh := cloneIntSlice(shape)
		if len(sh) > 0 {
			sh[0] = batch
		}
		c.res.outShape = sh
	}
	c.res.mu.Unlock()
}

func runParallelChunk(c *parallelChunk) {
	defer c.res.wg.Done()
	ws := getWorkspace(c.m)
	defer putWorkspace(ws)
	subFeeds := ws.sliceFeeds(c.feeds, c.start, c.rows, c.batch)
	outs, err := c.m.runWithWorkspace(ws, subFeeds)
	if err != nil {
		c.setErr(err)
		return
	}
	if len(outs) != 1 {
		c.setErr(fmt.Errorf("model has %d outputs; Predict requires exactly 1 output", len(outs)))
		return
	}
	res := outs[0]
	if res.DType != Float32 {
		c.setErr(fmt.Errorf("model output must be float32, got %s", res.DType))
		return
	}
	if res.Numel() != c.rows*c.rowWidth {
		c.setErr(fmt.Errorf("parallel chunk produced %d output values, want %d", res.Numel(), c.rows*c.rowWidth))
		return
	}
	copy(c.out[c.start*c.rowWidth:(c.start+c.rows)*c.rowWidth], res.F32)
	if c.wantShape {
		c.setShape(res.Shape, c.batch)
	}
}

func (m *Model) predictParallel(feeds []*Tensor, out []float32, workers, rowWidth int, wantShape bool) ([]int, error) {
	batch := 0
	for i := range feeds {
		f := feeds[i]
		in := m.inputs[i]
		if f != nil && len(f.Shape) > 0 && in.HasShape && len(in.Shape) > 0 && in.Shape[0] < 0 {
			batch = f.Shape[0]
			break
		}
	}
	if need := batch * rowWidth; len(out) < need {
		return nil, fmt.Errorf("output slice too short: need %d, got %d", need, len(out))
	}
	chunkRows := (batch + workers - 1) / workers
	pc := parallelCallPool.Get().(*parallelCall)
	pc.m = m
	pc.feeds = feeds
	pc.out = out
	pc.batch = batch
	pc.rowWidth = rowWidth
	pc.wantShape = wantShape
	pc.res.firstErr = nil
	pc.res.outShape = nil
	if cap(pc.tasks) < workers {
		pc.tasks = make([]parallelChunk, workers)
	} else {
		pc.tasks = pc.tasks[:workers]
	}
	launched := 0
	for w := 0; w < workers; w++ {
		start := w * chunkRows
		if start >= batch {
			break
		}
		end := start + chunkRows
		if end > batch {
			end = batch
		}
		t := &pc.tasks[launched]
		t.m = m
		t.feeds = feeds
		t.out = out
		t.batch = batch
		t.rowWidth = rowWidth
		t.start = start
		t.rows = end - start
		t.wantShape = wantShape
		t.res = &pc.res
		launched++
		pc.res.wg.Add(1)
		go runParallelChunk(t)
	}
	pc.res.wg.Wait()
	err := pc.res.firstErr
	shape := pc.res.outShape
	for i := range pc.tasks {
		pc.tasks[i].m = nil
		pc.tasks[i].feeds = nil
		pc.tasks[i].out = nil
		pc.tasks[i].res = nil
	}
	pc.m = nil
	pc.feeds = nil
	pc.out = nil
	parallelCallPool.Put(pc)
	if err != nil {
		return nil, err
	}
	if wantShape {
		return shape, nil
	}
	return nil, nil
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
	if workers != 1 {
		if rowWidth := m.outputRowWidth(); rowWidth > 0 {
			if n := m.parallelWorkers(feeds, workers); n > 1 {
				return m.predictParallel(feeds, out, n, rowWidth, wantShape)
			}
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

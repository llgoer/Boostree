package onnxrt

import (
	"fmt"
	"strings"

	"github.com/llgoer/boostree/internal/onnxproto"
)

const (
	defaultMaxModelBytes     = int64(512 << 20)
	defaultMaxWorkspaceBytes = int64(256 << 20)
)

// LoadOptions controls model loading and execution limits.
type LoadOptions struct {
	MaxModelBytes     int64
	MaxWorkspaceBytes int64
}

// InputKind describes how a model input is typically consumed by a DeepFM graph.
type InputKind uint8

const (
	InputSparseField InputKind = iota + 1
	InputDenseFloat
	InputGeneric
)

// ValueInfo describes a graph input or output tensor.
type ValueInfo struct {
	Name     string
	DType    DType
	Shape    []int // -1 denotes a dynamic batch/symbolic dimension
	HasShape bool
}

const (
	refNone uint8 = iota
	refInput
	refConst
	refSlot
)

type inputRef struct {
	kind uint8
	idx  int
	name string
}

type step struct {
	name        string
	opType      string
	opset       int64
	attrs       map[string]*onnxproto.Attribute
	inputs      []inputRef
	rawInputs   []string
	outputs     []int // slot ids, only for non-empty output names
	outputNames []string
	// precompA/precompB hold folded BatchNormalization scale/offset vectors
	// when all parameters are constant initializers.
	precompA []float32
	precompB []float32
	// Fused Gemm pipeline metadata (see plan.go).
	fusedBN       bool
	fusedAct      string
	fusedActAlpha float32
	// precompBT holds a load-time transposed copy of a constant Gemm B
	// matrix when transB=1, enabling contiguous k-major accumulation.
	precompBT []float32

	// Precompiled hot attributes (see compileStepAttrs) so the inference path
	// does not look up attribute maps on every call.
	axis         int64
	axisSet      bool
	keepdims     int64
	noopEmpty    int64
	allowZero    int64
	alpha        float32
	beta         float32
	transA       int64
	transB       int64
	epsilon      float32
	trainingMode int64
	castTo       int64
	clipMin      float32
	clipMax      float32
	clipMinSet   bool
	clipMaxSet   bool
	geluApprox   string
}

// Model is a compiled, immutable ONNX subset model.
type Model struct {
	Producer   string
	Opset      int64
	NodeCount  int
	inputs     []ValueInfo
	outputs    []ValueInfo
	inputKinds []InputKind
	consts     []*Tensor
	steps      []step
	numSlots   int
	maxInputs  int
	// parallelSafe reports whether row-parallel chunking preserves per-row
	// results (no batch-axis mixing or batch-size-dependent numerics).
	parallelSafe bool
	slotProducer []int
	outputRefs   []inputRef
	maxWork      int64
}

// LoadBytes parses and compiles an ONNX model.
func LoadBytes(data []byte, opts LoadOptions) (*Model, error) {
	maxModel := opts.MaxModelBytes
	if maxModel <= 0 {
		maxModel = defaultMaxModelBytes
	}
	if int64(len(data)) > maxModel {
		return nil, fmt.Errorf("ONNX model size %d exceeds MaxModelBytes %d", len(data), maxModel)
	}
	maxWork := opts.MaxWorkspaceBytes
	if maxWork <= 0 {
		maxWork = defaultMaxWorkspaceBytes
	}
	pm, err := onnxproto.Parse(data)
	if err != nil {
		return nil, fmt.Errorf("parse ONNX model: %w", err)
	}
	if pm.Graph == nil {
		return nil, fmt.Errorf("ONNX model has no graph")
	}
	if pm.Graph.SparseInitializers {
		return nil, fmt.Errorf("ONNX sparse initializers are not supported")
	}
	opset, err := defaultOpset(pm.Opsets)
	if err != nil {
		return nil, err
	}

	constMap := make(map[string]*Tensor)
	constOrder := make([]string, 0)
	addConst := func(name string, t *Tensor) error {
		if name == "" {
			return fmt.Errorf("empty constant name")
		}
		if _, ok := constMap[name]; ok {
			return fmt.Errorf("duplicate ONNX constant/initializer name %q", name)
		}
		constMap[name] = t
		constOrder = append(constOrder, name)
		return nil
	}
	for _, it := range pm.Graph.Initializers {
		if it.Name == "" {
			return nil, fmt.Errorf("ONNX initializer has empty name")
		}
		t, err := decodeProtoTensor(it, it.Name)
		if err != nil {
			return nil, err
		}
		if err := addConst(it.Name, t); err != nil {
			return nil, err
		}
	}

	// Graph inputs that are also initializers are legacy constant inputs and are
	// not required from the caller.
	inputs := make([]ValueInfo, 0, len(pm.Graph.Inputs))
	seenInput := make(map[string]bool)
	for _, vi := range pm.Graph.Inputs {
		if vi.Name == "" {
			return nil, fmt.Errorf("ONNX graph input has empty name")
		}
		if _, isConst := constMap[vi.Name]; isConst {
			continue
		}
		if seenInput[vi.Name] {
			return nil, fmt.Errorf("duplicate ONNX graph input %q", vi.Name)
		}
		if _, isConst := constMap[vi.Name]; isConst {
			return nil, fmt.Errorf("ONNX input %q conflicts with initializer", vi.Name)
		}
		info, err := protoValueInfo(vi)
		if err != nil {
			return nil, fmt.Errorf("graph input %q: %w", vi.Name, err)
		}
		seenInput[vi.Name] = true
		inputs = append(inputs, info)
	}
	outputs := make([]ValueInfo, 0, len(pm.Graph.Outputs))
	for _, vi := range pm.Graph.Outputs {
		if vi.Name == "" {
			return nil, fmt.Errorf("ONNX graph output has empty name")
		}
		info, err := protoValueInfo(vi)
		if err != nil {
			return nil, fmt.Errorf("graph output %q: %w", vi.Name, err)
		}
		outputs = append(outputs, info)
	}
	if len(outputs) == 0 {
		return nil, fmt.Errorf("ONNX model has no outputs")
	}

	// First pass: extract Constant nodes. This allows constants to be referenced
	// regardless of node ordering.
	pending := make([]onnxproto.Node, 0, len(pm.Graph.Nodes))
	for _, pn := range pm.Graph.Nodes {
		if err := validateNodeDomain(pn); err != nil {
			return nil, err
		}
		if pn.OpType == "" {
			return nil, fmt.Errorf("node %q has empty op_type", pn.Name)
		}
		if pn.OpType == "Constant" {
			t, err := evalConstantNode(pn)
			if err != nil {
				return nil, fmt.Errorf("Constant node %q: %w", pn.Name, err)
			}
			if len(pn.Output) != 1 || pn.Output[0] == "" {
				return nil, fmt.Errorf("Constant node %q must have exactly one output", pn.Name)
			}
			if err := addConst(pn.Output[0], t); err != nil {
				return nil, err
			}
			continue
		}
		pending = append(pending, pn)
	}

	// Constants indexed for runtime lookup.
	consts := make([]*Tensor, len(constOrder))
	constIdx := make(map[string]int, len(constOrder))
	for i, name := range constOrder {
		consts[i] = constMap[name]
		constIdx[name] = i
	}

	owner := make(map[string]inputRef)
	for i, in := range inputs {
		owner[in.Name] = inputRef{kind: refInput, idx: i, name: in.Name}
	}
	for name, idx := range constIdx {
		owner[name] = inputRef{kind: refConst, idx: idx, name: name}
	}

	// Assign output slots and check name collisions.
	steps := make([]step, 0, len(pending))
	slotProducer := make([]int, 0)
	nextSlot := 0
	for pi, pn := range pending {
		st := step{
			name:        pn.Name,
			opType:      pn.OpType,
			opset:       opset,
			attrs:       pn.Attrs,
			rawInputs:   append([]string(nil), pn.Input...),
			outputNames: make([]string, 0, len(pn.Output)),
		}
		if st.attrs == nil {
			st.attrs = map[string]*onnxproto.Attribute{}
		}
		for _, out := range pn.Output {
			if out == "" {
				continue
			}
			if _, exists := owner[out]; exists {
				return nil, fmt.Errorf("duplicate ONNX value name %q (node %q)", out, pn.Name)
			}
			slot := nextSlot
			nextSlot++
			owner[out] = inputRef{kind: refSlot, idx: slot, name: out}
			slotProducer = append(slotProducer, pi)
			st.outputs = append(st.outputs, slot)
			st.outputNames = append(st.outputNames, out)
		}
		if err := validateNodeShape(pn); err != nil {
			return nil, err
		}
		steps = append(steps, st)
	}

	// Resolve inputs and dependencies.
	deps := make([][]int, len(steps))
	for i := range steps {
		raw := append([]string(nil), steps[i].rawInputs...)
		// Trim trailing empty optional inputs? Keep exact positions so kernels
		// can distinguish Clip min/max and Dropout training_mode. Empty names
		// become refNone.
		steps[i].inputs = make([]inputRef, len(raw))
		for j, name := range raw {
			if name == "" {
				steps[i].inputs[j] = inputRef{kind: refNone, name: ""}
				continue
			}
			ref, ok := owner[name]
			if !ok {
				return nil, fmt.Errorf("node %q op_type=%q references unknown input %q", steps[i].name, steps[i].opType, name)
			}
			steps[i].inputs[j] = ref
			if ref.kind == refSlot {
				producer := slotProducer[ref.idx]
				if producer == i {
					return nil, fmt.Errorf("cycle detected in ONNX graph at node %q", steps[i].name)
				}
				deps[i] = append(deps[i], producer)
			}
		}
	}

	// Topological sort (Kahn).
	indeg := make([]int, len(steps))
	adj := make([][]int, len(steps))
	for i, ds := range deps {
		seen := make(map[int]bool, len(ds))
		for _, d := range ds {
			if seen[d] {
				continue
			}
			seen[d] = true
			adj[d] = append(adj[d], i)
			indeg[i]++
		}
	}
	queue := make([]int, 0, len(steps))
	for i := range steps {
		if indeg[i] == 0 {
			queue = append(queue, i)
		}
	}
	order := make([]int, 0, len(steps))
	for qi := 0; qi < len(queue); qi++ {
		u := queue[qi]
		order = append(order, u)
		for _, v := range adj[u] {
			indeg[v]--
			if indeg[v] == 0 {
				queue = append(queue, v)
			}
		}
	}
	if len(order) != len(steps) {
		return nil, fmt.Errorf("cycle detected in ONNX graph")
	}
	orderedSteps := make([]step, len(steps))
	for i, idx := range order {
		orderedSteps[i] = steps[idx]
	}
	steps = orderedSteps
	metas, err := validateModelStatic(steps, inputs, consts, nextSlot)
	if err != nil {
		return nil, err
	}
	if err := compileStepAttrs(steps); err != nil {
		return nil, err
	}

	// Resolve graph outputs.
	outputRefs := make([]inputRef, len(pm.Graph.Outputs))
	for i, vi := range pm.Graph.Outputs {
		ref, ok := owner[vi.Name]
		if !ok {
			return nil, fmt.Errorf("graph output %q is not produced by any node/input/initializer", vi.Name)
		}
		outputRefs[i] = ref
	}

	// Compile-time simplification: drop Identity aliases (which also exposes
	// constant initializers to BatchNormalization folding), fold constant BN
	// parameters, then fuse Gemm -> BN -> activation chains.
	steps, outputRefs = foldIdentityAliases(steps, outputRefs, nextSlot)
	precomputeGemmTranspose(steps, consts)
	precomputeBatchNorm(steps, consts)
	steps = fuseGemmChains(steps, outputRefs, nextSlot)
	slotProducer = rebuildSlotProducer(steps, nextSlot)
	maxInputs := 0
	for i := range steps {
		if len(steps[i].inputs) > maxInputs {
			maxInputs = len(steps[i].inputs)
		}
	}
	parallelSafe := analyzeParallelSafe(steps, outputRefs, metas, inputs, consts, nextSlot)

	// Infer input kinds (SparseField for index inputs, DenseFloat otherwise).
	inputKinds := classifyInputKinds(inputs, pm.Graph.Nodes, constMap)
	model := &Model{
		Producer:     pm.ProducerName,
		Opset:        opset,
		NodeCount:    len(pm.Graph.Nodes),
		inputs:       inputs,
		outputs:      outputs,
		inputKinds:   inputKinds,
		consts:       consts,
		steps:        steps,
		numSlots:     nextSlot,
		maxInputs:    maxInputs,
		parallelSafe: parallelSafe,
		slotProducer: slotProducer,
		outputRefs:   outputRefs,
		maxWork:      maxWork,
	}
	return model, nil
}

func defaultOpset(opsets []onnxproto.Opset) (int64, error) {
	for _, op := range opsets {
		if op.Domain == "" || op.Domain == "ai.onnx" {
			if op.Version <= 0 {
				return 0, fmt.Errorf("invalid ONNX opset version %d", op.Version)
			}
			return op.Version, nil
		}
	}
	return 0, fmt.Errorf("ONNX model has no default-domain opset_import")
}

func validateNodeDomain(pn onnxproto.Node) error {
	if pn.Domain == "" || pn.Domain == "ai.onnx" {
		return nil
	}
	return fmt.Errorf("unsupported ONNX domain %q on node op_type=%q name=%q", pn.Domain, pn.OpType, pn.Name)
}

func protoValueInfo(vi onnxproto.ValueInfo) (ValueInfo, error) {
	dtype, err := elemTypeToDType(vi.ElemType)
	if err != nil {
		return ValueInfo{}, err
	}
	shape := cloneIntSlice(vi.Shape)
	return ValueInfo{Name: vi.Name, DType: dtype, Shape: shape, HasShape: vi.HasShape}, nil
}

func evalConstantNode(pn onnxproto.Node) (*Tensor, error) {
	attrs := pn.Attrs
	name := ""
	if len(pn.Output) > 0 {
		name = pn.Output[0]
	}
	if a, ok := attrs["value"]; ok {
		if a.HasT && a.T != nil {
			return decodeProtoTensor(*a.T, name)
		}
		return nil, fmt.Errorf("Constant attribute value is not a tensor")
	}
	if a, ok := attrs["value_float"]; ok {
		if !a.HasF {
			return nil, fmt.Errorf("Constant value_float is not a float")
		}
		return &Tensor{DType: Float32, Shape: []int{}, F32: []float32{a.F}}, nil
	}
	if a, ok := attrs["value_floats"]; ok {
		if !a.HasFloats {
			return nil, fmt.Errorf("Constant value_floats is not a float list")
		}
		return &Tensor{DType: Float32, Shape: []int{len(a.Floats)}, F32: append([]float32(nil), a.Floats...)}, nil
	}
	if a, ok := attrs["value_int"]; ok {
		if !a.HasI {
			return nil, fmt.Errorf("Constant value_int is not an int")
		}
		return &Tensor{DType: Int64, Shape: []int{}, I64: []int64{a.I}}, nil
	}
	if a, ok := attrs["value_ints"]; ok {
		if !a.HasInts {
			return nil, fmt.Errorf("Constant value_ints is not an int list")
		}
		return &Tensor{DType: Int64, Shape: []int{len(a.Ints)}, I64: append([]int64(nil), a.Ints...)}, nil
	}
	return nil, fmt.Errorf("Constant node has no supported value attribute")
}

func validateNodeShape(pn onnxproto.Node) error {
	op := pn.OpType
	allowed := map[string]bool{"input": true}
	_ = allowed
	switch op {
	case "Gather", "Concat", "Reshape", "Shape", "Squeeze", "Unsqueeze", "Slice",
		"Mul", "Add", "Sub", "Div", "Pow", "Clip", "ReduceSum", "ReduceMean",
		"MatMul", "Gemm", "BatchNormalization", "Relu", "Sigmoid", "Tanh",
		"LeakyRelu", "Dropout", "Identity", "Cast", "Flatten", "Transpose", "Constant",
		"Softmax", "LogSoftmax", "Min", "Max", "GatherElements", "Expand", "Split",
		"LayerNormalization", "Gelu", "Erf", "HardSwish", "Swish", "Mish", "Softplus", "Tile":
		// supported below
	case "Where", "ConstantOfShape", "ReduceProd", "ReduceMax", "ReduceMin":
		return fmt.Errorf("unsupported ONNX op_type=%q name=%q (not in Boostree DeepFM subset)", op, pn.Name)
	default:
		return fmt.Errorf("unsupported ONNX op_type=%q name=%q (not in Boostree DeepFM subset)", op, pn.Name)
	}
	// Basic attribute allow-list validation.
	allowedAttrs := map[string]map[string]bool{
		"Gather":             {"axis": true},
		"Concat":             {"axis": true},
		"Reshape":            {"allowzero": true},
		"Shape":              {"start": true, "end": true},
		"Squeeze":            {"axes": true},
		"Unsqueeze":          {"axes": true},
		"Slice":              {"starts": true, "ends": true, "axes": true, "steps": true},
		"Clip":               {"min": true, "max": true},
		"ReduceSum":          {"axes": true, "keepdims": true, "noop_with_empty_axes": true},
		"ReduceMean":         {"axes": true, "keepdims": true, "noop_with_empty_axes": true},
		"Gemm":               {"alpha": true, "beta": true, "transA": true, "transB": true},
		"BatchNormalization": {"epsilon": true, "momentum": true, "training_mode": true, "spatial": true},
		"Dropout":            {"ratio": true, "training_mode": true, "seed": true},
		"LeakyRelu":          {"alpha": true},
		"Cast":               {"to": true},
		"Flatten":            {"axis": true},
		"Transpose":          {"perm": true},
		"Softmax":            {"axis": true},
		"LogSoftmax":         {"axis": true},
		"GatherElements":     {"axis": true},
		"Split":              {"axis": true, "split": true, "num_outputs": true},
		"LayerNormalization": {"axis": true, "epsilon": true, "stash_type": true},
		"Gelu":               {"approximate": true},
	}
	if allow, ok := allowedAttrs[op]; ok {
		for name := range pn.Attrs {
			if !allow[name] {
				return fmt.Errorf("unsupported attribute %q on ONNX op_type=%q name=%q", name, op, pn.Name)
			}
		}
	}
	return nil
}

func classifyInputKinds(inputs []ValueInfo, nodes []onnxproto.Node, consts map[string]*Tensor) []InputKind {
	// Collect values that flow into Gather indices. This taint is propagated
	// backwards through stateless/elementwise ops so int64 categorical inputs
	// are classified as SparseField even when preceded by Clip/Add/Cast.
	producers := make(map[string]onnxproto.Node)
	for _, n := range nodes {
		for _, out := range n.Output {
			if out != "" {
				producers[out] = n
			}
		}
	}
	tainted := make(map[string]bool)
	work := make([]string, 0)
	for _, n := range nodes {
		if n.OpType == "Gather" && len(n.Input) >= 2 && n.Input[1] != "" {
			tainted[n.Input[1]] = true
			work = append(work, n.Input[1])
		}
	}
	propagateOps := map[string]bool{
		"Cast": true, "Clip": true, "Add": true, "Sub": true, "Mul": true, "Div": true,
		"Slice": true, "Reshape": true, "Identity": true, "Squeeze": true, "Unsqueeze": true,
		"Concat": true, "Gather": true,
	}
	for len(work) > 0 {
		name := work[len(work)-1]
		work = work[:len(work)-1]
		pn, ok := producers[name]
		if !ok || !propagateOps[pn.OpType] {
			continue
		}
		for _, in := range pn.Input {
			if in == "" || tainted[in] {
				continue
			}
			if _, isConst := consts[in]; isConst {
				continue
			}
			tainted[in] = true
			work = append(work, in)
		}
	}
	kinds := make([]InputKind, len(inputs))
	for i, in := range inputs {
		switch {
		case in.DType == Float32:
			kinds[i] = InputDenseFloat
		case tainted[in.Name]:
			kinds[i] = InputSparseField
		case in.DType == Int32 || in.DType == Int64:
			kinds[i] = InputSparseField
		default:
			kinds[i] = InputGeneric
		}
	}
	return kinds
}

func attrInt(attrs map[string]*onnxproto.Attribute, name string, def int64) (int64, error) {
	a, ok := attrs[name]
	if !ok {
		return def, nil
	}
	if a.HasI {
		return a.I, nil
	}
	return 0, fmt.Errorf("attribute %q must be int", name)
}

func attrFloat(attrs map[string]*onnxproto.Attribute, name string, def float32) (float32, error) {
	a, ok := attrs[name]
	if !ok {
		return def, nil
	}
	if a.HasF {
		return a.F, nil
	}
	return 0, fmt.Errorf("attribute %q must be float", name)
}

func attrInts(attrs map[string]*onnxproto.Attribute, name string) ([]int64, bool, error) {
	a, ok := attrs[name]
	if !ok {
		return nil, false, nil
	}
	if !a.HasInts {
		return nil, true, fmt.Errorf("attribute %q must be ints", name)
	}
	return a.Ints, true, nil
}

func attrTensor(attrs map[string]*onnxproto.Attribute, name string) (*Tensor, bool, error) {
	a, ok := attrs[name]
	if !ok {
		return nil, false, nil
	}
	if !a.HasT || a.T == nil {
		return nil, true, fmt.Errorf("attribute %q must be tensor", name)
	}
	t, err := decodeProtoTensor(*a.T, name)
	if err != nil {
		return nil, true, err
	}
	return t, true, nil
}

func attrString(attrs map[string]*onnxproto.Attribute, name string, def string) (string, error) {
	a, ok := attrs[name]
	if !ok {
		return def, nil
	}
	if a.HasS {
		return a.S, nil
	}
	return "", fmt.Errorf("attribute %q must be string", name)
}

func nonEmpty(s string) bool { return strings.TrimSpace(s) != "" }

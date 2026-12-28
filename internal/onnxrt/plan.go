package onnxrt

// foldIdentityAliases eliminates Identity steps by redirecting consumers to the
// Identity input. It runs after static validation, so equivalent graphs are
// not re-validated. Constant sources become refConst, which lets subsequent
// passes (for example BatchNormalization folding) see initializers directly.
func foldIdentityAliases(steps []step, outputRefs []inputRef, numSlots int) ([]step, []inputRef) {
	if len(steps) == 0 {
		return steps, outputRefs
	}
	aliases := make(map[int]inputRef)
	removed := make([]bool, len(steps))
	anyRemoved := false
	for i := range steps {
		st := &steps[i]
		if st.opType == "Identity" && len(st.inputs) == 1 && len(st.outputs) == 1 && st.inputs[0].kind != refNone {
			aliases[st.outputs[0]] = st.inputs[0]
			removed[i] = true
			anyRemoved = true
		}
	}
	if !anyRemoved {
		return steps, outputRefs
	}
	terminal := make(map[int]inputRef, len(aliases))
	for slot := range aliases {
		ref := aliases[slot]
		for d := 0; d < len(aliases)+1 && ref.kind == refSlot; d++ {
			next, ok := aliases[ref.idx]
			if !ok {
				break
			}
			ref = next
		}
		terminal[slot] = ref
	}
	resolve := func(ref inputRef) inputRef {
		if ref.kind == refSlot {
			if t, ok := terminal[ref.idx]; ok {
				return t
			}
		}
		return ref
	}
	out := make([]step, 0, len(steps))
	for i := range steps {
		if removed[i] {
			continue
		}
		st := steps[i]
		for j := range st.inputs {
			st.inputs[j] = resolve(st.inputs[j])
		}
		out = append(out, st)
	}
	newOut := make([]inputRef, len(outputRefs))
	for i, ref := range outputRefs {
		newOut[i] = resolve(ref)
	}
	return out, newOut
}

func fusedActivation(st *step) (ok bool, op string, alpha float32, err error) {
	switch st.opType {
	case "Relu", "Sigmoid", "Tanh", "LeakyRelu", "Erf", "HardSwish", "Swish", "Mish", "Softplus":
	default:
		return false, "", 0, nil
	}
	if len(st.inputs) < 1 || len(st.outputs) != 1 {
		return false, "", 0, nil
	}
	alpha = 0.01
	if st.opType == "LeakyRelu" {
		v, aerr := attrFloat(st.attrs, "alpha", 0.01)
		if aerr != nil {
			return false, "", 0, aerr
		}
		alpha = v
	}
	return true, st.opType, alpha, nil
}

// fuseGemmChains fuses Gemm followed (optionally) by a constant-parameter
// BatchNormalization and a unary activation into one step. Intermediate slots
// must have a single consumer and must not be graph outputs.
func fuseGemmChains(steps []step, outputRefs []inputRef, numSlots int) []step {
	if len(steps) == 0 {
		return steps
	}
	consumers := make([][]int, numSlots)
	graphOutSlot := make([]bool, numSlots)
	for i := range steps {
		for _, ref := range steps[i].inputs {
			if ref.kind == refSlot && ref.idx >= 0 && ref.idx < numSlots {
				consumers[ref.idx] = append(consumers[ref.idx], i)
			}
		}
	}
	for _, ref := range outputRefs {
		if ref.kind == refSlot && ref.idx >= 0 && ref.idx < numSlots {
			graphOutSlot[ref.idx] = true
		}
	}
	removed := make([]bool, len(steps))
	anyRemoved := false
	for i := range steps {
		if removed[i] {
			continue
		}
		gemm := &steps[i]
		if gemm.opType != "Gemm" || len(gemm.outputs) != 1 {
			continue
		}
		gemmOut := gemm.outputs[0]
		if gemmOut < 0 || gemmOut >= numSlots || graphOutSlot[gemmOut] || len(consumers[gemmOut]) != 1 {
			continue
		}
		j := consumers[gemmOut][0]
		if j <= i || removed[j] {
			continue
		}
		bn := &steps[j]
		if bn.opType == "BatchNormalization" && len(bn.outputs) == 1 && len(bn.inputs) >= 5 &&
			bn.inputs[0].kind == refSlot && bn.inputs[0].idx == gemmOut &&
			len(bn.precompA) > 0 && len(bn.precompA) == len(bn.precompB) {
			bnOut := bn.outputs[0]
			if bnOut < 0 || bnOut >= numSlots {
				continue
			}
			// Gemm -> BN -> activation
			if !graphOutSlot[bnOut] && len(consumers[bnOut]) == 1 {
				k := consumers[bnOut][0]
				if k > j && !removed[k] {
					act := &steps[k]
					if ok, op, alpha, err := fusedActivation(act); err == nil && ok &&
						act.inputs[0].kind == refSlot && act.inputs[0].idx == bnOut {
						gemm.fusedBN = true
						gemm.precompA = bn.precompA
						gemm.precompB = bn.precompB
						gemm.fusedAct = op
						gemm.fusedActAlpha = alpha
						gemm.outputs[0] = act.outputs[0]
						gemm.outputNames = append([]string(nil), act.outputNames...)
						removed[j] = true
						removed[k] = true
						anyRemoved = true
						continue
					}
				}
			}
			// Gemm -> BN where BN output is a graph output.
			if graphOutSlot[bnOut] && len(consumers[bnOut]) == 0 {
				gemm.fusedBN = true
				gemm.precompA = bn.precompA
				gemm.precompB = bn.precompB
				gemm.outputs[0] = bnOut
				gemm.outputNames = append([]string(nil), bn.outputNames...)
				removed[j] = true
				anyRemoved = true
				continue
			}
			continue
		}
		// Gemm -> activation directly.
		if ok, op, alpha, err := fusedActivation(bn); err == nil && ok &&
			bn.inputs[0].kind == refSlot && bn.inputs[0].idx == gemmOut {
			gemm.fusedAct = op
			gemm.fusedActAlpha = alpha
			gemm.outputs[0] = bn.outputs[0]
			gemm.outputNames = append([]string(nil), bn.outputNames...)
			removed[j] = true
			anyRemoved = true
		}
	}
	if !anyRemoved {
		return steps
	}
	out := make([]step, 0, len(steps))
	for i := range steps {
		if removed[i] {
			continue
		}
		out = append(out, steps[i])
	}
	return out
}

// precomputeGemmTranspose materializes a transposed copy of constant Gemm B
// weights (transB=1) up to a modest size cap so inference can accumulate over
// contiguous rows in k-major order. Arithmetic order per output is unchanged.
func precomputeGemmTranspose(steps []step, consts []*Tensor) {
	const maxTransposeElems = 1 << 20
	for i := range steps {
		st := &steps[i]
		if st.opType != "Gemm" || st.transB == 0 || len(st.inputs) < 2 {
			continue
		}
		ref := st.inputs[1]
		if ref.kind != refConst || ref.idx < 0 || ref.idx >= len(consts) {
			continue
		}
		b := consts[ref.idx]
		if b == nil || b.DType != Float32 || len(b.Shape) != 2 {
			continue
		}
		N, K := b.Shape[0], b.Shape[1]
		if N <= 0 || K <= 0 || int64(N)*int64(K) > maxTransposeElems || len(b.F32) < N*K {
			continue
		}
		bt := make([]float32, N*K)
		for n := 0; n < N; n++ {
			row := b.F32[n*K : (n+1)*K]
			for k := 0; k < K; k++ {
				bt[k*N+n] = row[k]
			}
		}
		st.precompBT = bt
	}
}

// compileStepAttrs resolves the attributes read on the hot inference path into
// typed step fields. It runs after static validation, so attribute type errors
// have already been reported.
func compileStepAttrs(steps []step) error {
	for i := range steps {
		st := &steps[i]
		switch st.opType {
		case "Gather", "GatherElements", "Split":
			v, err := attrInt(st.attrs, "axis", 0)
			if err != nil {
				return err
			}
			st.axis = v
			_, st.axisSet = st.attrs["axis"]
		case "Concat":
			v, err := attrInt(st.attrs, "axis", 0)
			if err != nil {
				return err
			}
			st.axis = v
			_, st.axisSet = st.attrs["axis"]
		case "Flatten":
			v, err := attrInt(st.attrs, "axis", 1)
			if err != nil {
				return err
			}
			st.axis = v
		case "Softmax", "LogSoftmax":
			def := int64(-1)
			if st.opset > 0 && st.opset < 13 {
				def = 1
			}
			v, err := attrInt(st.attrs, "axis", def)
			if err != nil {
				return err
			}
			st.axis = v
		case "LayerNormalization":
			v, err := attrInt(st.attrs, "axis", -1)
			if err != nil {
				return err
			}
			st.axis = v
			eps, err := attrFloat(st.attrs, "epsilon", 1e-5)
			if err != nil {
				return err
			}
			st.epsilon = eps
		case "ReduceSum", "ReduceMean":
			kd, err := attrInt(st.attrs, "keepdims", 1)
			if err != nil {
				return err
			}
			noop, err := attrInt(st.attrs, "noop_with_empty_axes", 0)
			if err != nil {
				return err
			}
			st.keepdims, st.noopEmpty = kd, noop
		case "Reshape":
			v, err := attrInt(st.attrs, "allowzero", 0)
			if err != nil {
				return err
			}
			st.allowZero = v
		case "Gemm":
			a, err := attrFloat(st.attrs, "alpha", 1)
			if err != nil {
				return err
			}
			b, err := attrFloat(st.attrs, "beta", 1)
			if err != nil {
				return err
			}
			ta, err := attrInt(st.attrs, "transA", 0)
			if err != nil {
				return err
			}
			tb, err := attrInt(st.attrs, "transB", 0)
			if err != nil {
				return err
			}
			st.alpha, st.beta, st.transA, st.transB = a, b, ta, tb
		case "BatchNormalization":
			mode, err := attrInt(st.attrs, "training_mode", 0)
			if err != nil {
				return err
			}
			eps, err := attrFloat(st.attrs, "epsilon", 1e-5)
			if err != nil {
				return err
			}
			st.trainingMode, st.epsilon = mode, eps
		case "Dropout":
			mode, err := attrInt(st.attrs, "training_mode", 0)
			if err != nil {
				return err
			}
			st.trainingMode = mode
		case "Cast":
			v, err := attrInt(st.attrs, "to", 0)
			if err != nil {
				return err
			}
			st.castTo = v
		case "LeakyRelu":
			v, err := attrFloat(st.attrs, "alpha", 0.01)
			if err != nil {
				return err
			}
			st.alpha = v
		case "Gelu":
			v, err := attrString(st.attrs, "approximate", "none")
			if err != nil {
				return err
			}
			st.geluApprox = v
		case "Clip":
			if a, ok := st.attrs["min"]; ok && a.HasF {
				st.clipMinSet = true
				st.clipMin = a.F
			}
			if a, ok := st.attrs["max"]; ok && a.HasF {
				st.clipMaxSet = true
				st.clipMax = a.F
			}
		}
	}
	return nil
}

func rebuildSlotProducer(steps []step, numSlots int) []int {
	sp := make([]int, numSlots)
	for i := range sp {
		sp[i] = -1
	}
	for i := range steps {
		for _, slot := range steps[i].outputs {
			if slot >= 0 && slot < numSlots {
				sp[slot] = i
			}
		}
	}
	return sp
}

func compileRefMeta(ref inputRef, metas []valueMeta, inputs []ValueInfo, consts []*Tensor) valueMeta {
	switch ref.kind {
	case refInput:
		if ref.idx >= 0 && ref.idx < len(inputs) {
			in := inputs[ref.idx]
			return valueMeta{dtype: in.DType, shape: cloneIntSlice(in.Shape), hasShape: in.HasShape}
		}
	case refConst:
		if ref.idx >= 0 && ref.idx < len(consts) && consts[ref.idx] != nil {
			c := consts[ref.idx]
			return valueMeta{dtype: c.DType, shape: append([]int(nil), c.Shape...), hasShape: true}
		}
	case refSlot:
		if ref.idx >= 0 && ref.idx < len(metas) {
			return metas[ref.idx]
		}
	}
	return valueMeta{}
}

func refIsConstInt64(ref inputRef, consts []*Tensor) ([]int64, bool) {
	if ref.kind != refConst || ref.idx < 0 || ref.idx >= len(consts) || consts[ref.idx] == nil {
		return nil, false
	}
	c := consts[ref.idx]
	switch c.DType {
	case Int64:
		return c.I64, true
	case Int32:
		out := make([]int64, len(c.I32))
		for i, v := range c.I32 {
			out[i] = int64(v)
		}
		return out, true
	default:
		return nil, false
	}
}

func axisExcludesBatch(axisRaw int64, meta valueMeta) bool {
	if !meta.hasShape || len(meta.shape) == 0 {
		// Positive axes cannot be the batch axis (0); negative axes need rank.
		return axisRaw > 0
	}
	a := int(axisRaw)
	if a < 0 {
		a += len(meta.shape)
	}
	return a != 0 && a >= 0 && a < len(meta.shape)
}

func sameAxisValue(axisRaw int64, meta valueMeta) (int, bool) {
	if !meta.hasShape || len(meta.shape) == 0 {
		return 0, false
	}
	a := int(axisRaw)
	if a < 0 {
		a += len(meta.shape)
	}
	if a < 0 || a >= len(meta.shape) {
		return 0, false
	}
	return a, true
}

// analyzeParallelSafe reports whether executing rows in independent chunks
// produces the same per-row results. It is conservative: operations that can
// mix rows (batch-axis reductions/transposes/concat/split/softmax/group norm),
// dynamic shape arithmetic and Shape values that leak into numeric outputs
// disable row parallelism.
func analyzeParallelSafe(steps []step, outputRefs []inputRef, metas []valueMeta, inputs []ValueInfo, consts []*Tensor, numSlots int) bool {
	tainted := make([]bool, numSlots)
	metaOf := func(ref inputRef) valueMeta {
		return compileRefMeta(ref, metas, inputs, consts)
	}
	markOut := func(st *step, v bool) {
		for _, slot := range st.outputs {
			if slot >= 0 && slot < numSlots {
				tainted[slot] = v
			}
		}
	}
	anyTainted := func(refs []inputRef, skip int) bool {
		for i, r := range refs {
			if i == skip {
				continue
			}
			if r.kind == refSlot && r.idx >= 0 && r.idx < numSlots && tainted[r.idx] {
				return true
			}
		}
		return false
	}
	firstTainted := func(refs []inputRef, taintedIn []bool) bool {
		for i := range refs {
			if taintedIn[i] {
				return true
			}
		}
		return false
	}

	for si := range steps {
		st := &steps[si]
		inTainted := make([]bool, len(st.inputs))
		for i, ref := range st.inputs {
			if ref.kind == refSlot && ref.idx >= 0 && ref.idx < numSlots {
				inTainted[i] = tainted[ref.idx]
			}
		}
		anyInTainted := firstTainted(st.inputs, inTainted)
		switch st.opType {
		case "Shape":
			markOut(st, true)
		case "Gather":
			if len(inTainted) > 1 && inTainted[1] {
				return false
			}
			dataMeta := metaOf(st.inputs[0])
			if inTainted[0] {
				markOut(st, true)
				break
			}
			axisRaw, err := attrInt(st.attrs, "axis", 0)
			if err != nil {
				return false
			}
			if !axisExcludesBatch(axisRaw, dataMeta) {
				// Constant/static tables have no batch dimension to mix.
				if dataMeta.hasShape && len(dataMeta.shape) > 0 {
					if len(dataMeta.shape) > 0 && dataMeta.shape[0] >= 0 {
						break
					}
				}
				return false
			}
		case "GatherElements":
			if anyInTainted {
				return false
			}
			axisRaw, err := attrInt(st.attrs, "axis", 0)
			if err != nil {
				return false
			}
			if !axisExcludesBatch(axisRaw, metaOf(st.inputs[0])) {
				return false
			}
		case "Concat":
			if anyInTainted {
				markOut(st, true)
				break
			}
			axisRaw, err := attrInt(st.attrs, "axis", 0)
			if err != nil {
				return false
			}
			if !axisExcludesBatch(axisRaw, metaOf(st.inputs[0])) {
				return false
			}
		case "Split":
			if anyInTainted {
				markOut(st, true)
				break
			}
			axisRaw, err := attrInt(st.attrs, "axis", 0)
			if err != nil {
				return false
			}
			if !axisExcludesBatch(axisRaw, metaOf(st.inputs[0])) {
				return false
			}
		case "Reshape":
			if inTainted[0] {
				markOut(st, true)
				break
			}
			if len(inTainted) > 1 && inTainted[1] {
				// Shape-dependent target layout is safe for row chunks.
				break
			}
		case "Expand":
			if inTainted[0] {
				markOut(st, true)
				break
			}
			if len(inTainted) > 1 && inTainted[1] {
				break
			}
		case "Tile":
			if len(inTainted) > 1 && inTainted[1] {
				return false
			}
			if inTainted[0] {
				markOut(st, true)
				break
			}
		case "Slice":
			if len(inTainted) > 1 && anyTainted(st.inputs[1:], -1) {
				return false
			}
			if inTainted[0] {
				markOut(st, true)
				break
			}
		case "Unsqueeze", "Squeeze":
			if len(inTainted) > 1 && anyTainted(st.inputs[1:], -1) {
				return false
			}
			if inTainted[0] {
				markOut(st, true)
				break
			}
		case "Identity":
			if anyInTainted {
				markOut(st, true)
			}
		case "Cast":
			if anyInTainted {
				outMeta := valueMeta{}
				if len(st.outputs) > 0 {
					outMeta = metas[st.outputs[0]]
				}
				if outMeta.dtype != Int64 && outMeta.dtype != Int32 {
					return false
				}
				markOut(st, true)
			}
		case "ReduceSum", "ReduceMean":
			if anyInTainted {
				return false
			}
			dataMeta := metaOf(st.inputs[0])
			if !dataMeta.hasShape || len(dataMeta.shape) == 0 {
				return false
			}
			var axes []int64
			if len(st.inputs) > 1 && st.inputs[1].kind != refNone {
				vals, ok := refIsConstInt64(st.inputs[1], consts)
				if !ok {
					return false
				}
				axes = vals
			} else if vals, ok, err := attrInts(st.attrs, "axes"); err != nil {
				return false
			} else if ok {
				axes = vals
			} else {
				// No axes => reduce over every dimension, including batch.
				return false
			}
			noop, _ := attrInt(st.attrs, "noop_with_empty_axes", 0)
			if len(axes) == 0 {
				if noop != 0 {
					break
				}
				return false
			}
			for _, a := range axes {
				ax, ok := sameAxisValue(a, dataMeta)
				if !ok || ax == 0 {
					return false
				}
			}
		case "Softmax", "LogSoftmax":
			if anyInTainted {
				return false
			}
			if len(st.inputs) < 1 {
				return false
			}
			defaultAxis := int64(-1)
			if st.opset > 0 && st.opset < 13 {
				defaultAxis = 1
			}
			axisRaw, err := attrInt(st.attrs, "axis", defaultAxis)
			if err != nil {
				return false
			}
			if !axisExcludesBatch(axisRaw, metaOf(st.inputs[0])) {
				return false
			}
		case "LayerNormalization":
			if anyInTainted {
				return false
			}
			if len(st.inputs) < 1 {
				return false
			}
			axisRaw, err := attrInt(st.attrs, "axis", -1)
			if err != nil {
				return false
			}
			meta := metaOf(st.inputs[0])
			if !meta.hasShape || len(meta.shape) == 0 {
				return false
			}
			ax, ok := sameAxisValue(axisRaw, meta)
			if !ok || ax == 0 {
				return false
			}
		case "Transpose":
			if anyInTainted {
				return false
			}
			meta := metaOf(st.inputs[0])
			if !meta.hasShape || len(meta.shape) == 0 {
				return false
			}
			rank := len(meta.shape)
			if perm, ok, err := attrInts(st.attrs, "perm"); err != nil {
				return false
			} else if ok {
				if len(perm) < 1 || perm[0] != 0 {
					return false
				}
			} else if rank > 1 {
				return false
			}
		case "Gelu", "Relu", "Sigmoid", "Tanh", "LeakyRelu", "Erf", "HardSwish", "Swish", "Mish", "Softplus",
			"Min", "Max", "Add", "Sub", "Mul", "Div", "Pow", "Clip",
			"MatMul", "Gemm", "BatchNormalization", "Dropout":
			if anyInTainted {
				return false
			}
		default:
			if anyInTainted {
				return false
			}
		}
	}
	for _, ref := range outputRefs {
		if ref.kind == refSlot && ref.idx >= 0 && ref.idx < numSlots && tainted[ref.idx] {
			return false
		}
		if ref.kind == refConst {
			return false
		}
	}
	return true
}

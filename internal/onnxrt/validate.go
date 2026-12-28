package onnxrt

import (
	"fmt"
)

type valueMeta struct {
	dtype    DType
	shape    []int
	hasShape bool
}

type staticValidator struct {
	steps       []step
	inputs      []ValueInfo
	consts      []*Tensor
	metas       []valueMeta
	knownBySlot []bool
}

func (v *staticValidator) metaForRef(ref inputRef) (valueMeta, *Tensor) {
	switch ref.kind {
	case refInput:
		in := v.inputs[ref.idx]
		return valueMeta{dtype: in.DType, shape: cloneIntSlice(in.Shape), hasShape: in.HasShape}, nil
	case refConst:
		c := v.consts[ref.idx]
		return valueMeta{dtype: c.DType, shape: append([]int(nil), c.Shape...), hasShape: true}, c
	case refSlot:
		return v.metas[ref.idx], nil
	default:
		return valueMeta{}, nil
	}
}

func metaShapeEqual(a, b []int) bool { return shapesEqual(a, b) }

func (v *staticValidator) validate() error {
	for si := range v.steps {
		st := &v.steps[si]
		ins := make([]valueMeta, len(st.inputs))
		consts := make([]*Tensor, len(st.inputs))
		for i, ref := range st.inputs {
			if ref.kind == refNone {
				continue
			}
			m, c := v.metaForRef(ref)
			ins[i] = m
			consts[i] = c
		}
		outs, err := validateStepStatic(st, ins, consts, len(st.outputs))
		if err != nil {
			return fmt.Errorf("node %q op_type=%q: %w", st.name, st.opType, err)
		}
		if len(outs) != len(st.outputs) {
			return fmt.Errorf("node %q op_type=%q static inference produced %d outputs, want %d", st.name, st.opType, len(outs), len(st.outputs))
		}
		for i, slot := range st.outputs {
			v.metas[slot] = outs[i]
			v.knownBySlot[slot] = outs[i].dtype != 0
		}
	}
	return nil
}

func metaOut(dtype DType, shape []int, hasShape bool) valueMeta {
	return valueMeta{dtype: dtype, shape: shape, hasShape: hasShape}
}

func knownDType(m valueMeta) bool { return m.dtype != 0 }

func checkDTypeEqual(op string, a, b valueMeta) error {
	if knownDType(a) && knownDType(b) && a.dtype != b.dtype {
		return fmt.Errorf("%s dtype mismatch: %s vs %s", op, a.dtype, b.dtype)
	}
	return nil
}

func inferBroadcastMeta(op string, a, b valueMeta) (valueMeta, error) {
	dtype := a.dtype
	if dtype == 0 {
		dtype = b.dtype
	}
	if err := checkDTypeEqual(op, a, b); err != nil {
		return valueMeta{}, err
	}
	if !a.hasShape || !b.hasShape {
		return metaOut(dtype, nil, false), nil
	}
	// Shapes may contain dynamic -1 dims; broadcast cannot be fully checked if
	// both sides have unknown dims, but compatible static dims can be checked.
	ra, rb := len(a.shape), len(b.shape)
	r := ra
	if rb > r {
		r = rb
	}
	out := make([]int, r)
	for i := 0; i < r; i++ {
		ia := i - (r - ra)
		ib := i - (r - rb)
		da, db := 1, 1
		if ia >= 0 {
			da = a.shape[ia]
		}
		if ib >= 0 {
			db = b.shape[ib]
		}
		switch {
		case da < 0 || db < 0:
			out[i] = -1
		case da == db:
			out[i] = da
		case da == 1:
			out[i] = db
		case db == 1:
			out[i] = da
		default:
			return valueMeta{}, fmt.Errorf("%s broadcast incompatible shapes %v and %v", op, a.shape, b.shape)
		}
	}
	return metaOut(dtype, out, true), nil
}

func staticIntValues(t *Tensor) ([]int64, bool) {
	if t == nil {
		return nil, false
	}
	vals, err := intValues(t)
	if err != nil {
		return nil, false
	}
	return vals, true
}

func staticReshapeShape(input valueMeta, shapeVals []int64, allowZero int64) ([]int, bool) {
	if !input.hasShape {
		return nil, false
	}
	target := make([]int, len(shapeVals))
	inferIdx := -1
	for i, v := range shapeVals {
		switch {
		case v == 0 && allowZero == 0:
			if i >= len(input.shape) {
				return nil, false
			}
			target[i] = input.shape[i]
		case v == -1:
			if inferIdx >= 0 {
				return nil, false
			}
			inferIdx = i
		case v < -1:
			return nil, false
		default:
			target[i] = int(v)
		}
	}
	if inferIdx >= 0 {
		prod := 1
		for i, d := range target {
			if i == inferIdx {
				continue
			}
			if d < 0 {
				return nil, false
			}
			prod *= d
		}
		// If any input dim is dynamic, we cannot infer the -1 value statically.
		inNumel := 1
		for _, d := range input.shape {
			if d < 0 {
				return nil, false
			}
			inNumel *= d
		}
		if prod == 0 {
			return nil, false
		}
		target[inferIdx] = inNumel / prod
	}
	for _, d := range target {
		if d < 0 {
			return nil, false
		}
	}
	return target, true
}

func validateStepStatic(st *step, ins []valueMeta, consts []*Tensor, outCount int) ([]valueMeta, error) {
	need := func(i int) (valueMeta, error) {
		if i >= len(ins) || !knownDType(ins[i]) {
			return valueMeta{}, fmt.Errorf("missing input %d metadata", i)
		}
		return ins[i], nil
	}
	switch st.opType {
	case "Gather":
		if len(ins) < 2 {
			return nil, fmt.Errorf("Gather requires 2 inputs")
		}
		data, err := need(0)
		if err != nil {
			return nil, err
		}
		idx, err := need(1)
		if err != nil {
			return nil, err
		}
		if idx.dtype != Int64 && idx.dtype != Int32 {
			return nil, fmt.Errorf("Gather indices must be int32/int64, got %s", idx.dtype)
		}
		if !data.hasShape || !idx.hasShape {
			return []valueMeta{metaOut(data.dtype, nil, false)}, nil
		}
		if len(data.shape) == 0 {
			return nil, fmt.Errorf("Gather data must have rank >= 1")
		}
		axisRaw, err := attrInt(st.attrs, "axis", 0)
		if err != nil {
			return nil, err
		}
		axis, err := normalizeAxis(axisRaw, len(data.shape))
		if err != nil {
			return nil, err
		}
		out := make([]int, 0, len(data.shape)-1+len(idx.shape))
		out = append(out, data.shape[:axis]...)
		out = append(out, idx.shape...)
		out = append(out, data.shape[axis+1:]...)
		return []valueMeta{metaOut(data.dtype, out, true)}, nil
	case "Concat":
		if len(ins) == 0 {
			return nil, fmt.Errorf("Concat requires inputs")
		}
		first, err := need(0)
		if err != nil {
			return nil, err
		}
		if _, ok := st.attrs["axis"]; !ok {
			return nil, fmt.Errorf("Concat requires axis attribute")
		}
		axisRaw, err := attrInt(st.attrs, "axis", 0)
		if err != nil {
			return nil, err
		}
		allShapes := first.hasShape
		for i := 1; i < len(ins); i++ {
			m, err := need(i)
			if err != nil {
				return nil, err
			}
			if err := checkDTypeEqual("Concat", first, m); err != nil {
				return nil, err
			}
			if !m.hasShape {
				allShapes = false
			} else if first.hasShape && len(m.shape) != len(first.shape) {
				return nil, fmt.Errorf("Concat rank mismatch between input 0 and input %d", i)
			}
		}
		if !allShapes {
			return []valueMeta{metaOut(first.dtype, nil, false)}, nil
		}
		axis, err := normalizeAxis(axisRaw, len(first.shape))
		if err != nil {
			return nil, err
		}
		out := append([]int(nil), first.shape...)
		sum := 0
		for i := range ins {
			for d := 0; d < len(first.shape); d++ {
				if d == axis {
					continue
				}
				a, b := first.shape[d], ins[i].shape[d]
				if a >= 0 && b >= 0 && a != b {
					return nil, fmt.Errorf("Concat shape mismatch at dim %d: input 0=%d input %d=%d", d, a, i, b)
				}
			}
			if ins[i].shape[axis] < 0 || sum < 0 {
				sum = -1
			} else if sum >= 0 {
				sum += ins[i].shape[axis]
			}
		}
		out[axis] = sum
		return []valueMeta{metaOut(first.dtype, out, true)}, nil
	case "Reshape":
		if len(ins) < 2 {
			return nil, fmt.Errorf("Reshape requires 2 inputs")
		}
		data, err := need(0)
		if err != nil {
			return nil, err
		}
		shapeMeta, err := need(1)
		if err != nil {
			return nil, err
		}
		if shapeMeta.dtype != Int64 && shapeMeta.dtype != Int32 {
			return nil, fmt.Errorf("Reshape shape must be int64/int32, got %s", shapeMeta.dtype)
		}
		if vals, ok := staticIntValues(consts[1]); ok {
			allowZero, err := attrInt(st.attrs, "allowzero", 0)
			if err != nil {
				return nil, err
			}
			if sh, ok := staticReshapeShape(data, vals, allowZero); ok {
				return []valueMeta{metaOut(data.dtype, sh, true)}, nil
			}
		}
		return []valueMeta{metaOut(data.dtype, nil, false)}, nil
	case "Shape":
		x, err := need(0)
		if err != nil {
			return nil, err
		}
		if !x.hasShape {
			return []valueMeta{metaOut(Int64, nil, false)}, nil
		}
		return []valueMeta{metaOut(Int64, []int{len(x.shape)}, true)}, nil
	case "Slice":
		if len(ins) < 3 {
			return nil, fmt.Errorf("Slice requires at least 3 inputs")
		}
		data, err := need(0)
		if err != nil {
			return nil, err
		}
		if !data.hasShape {
			return []valueMeta{metaOut(data.dtype, nil, false)}, nil
		}
		starts, ok1 := staticIntValues(consts[1])
		ends, ok2 := staticIntValues(consts[2])
		if !ok1 || !ok2 || len(starts) != len(ends) {
			return []valueMeta{metaOut(data.dtype, nil, false)}, nil
		}
		var axes, steps []int64
		if len(ins) > 3 && consts[3] != nil {
			axes, ok1 = staticIntValues(consts[3])
			if !ok1 {
				return []valueMeta{metaOut(data.dtype, nil, false)}, nil
			}
		}
		if len(ins) > 4 && consts[4] != nil {
			steps, ok1 = staticIntValues(consts[4])
			if !ok1 {
				return []valueMeta{metaOut(data.dtype, nil, false)}, nil
			}
		}
		if axes == nil {
			axes = make([]int64, len(starts))
			for i := range axes {
				axes[i] = int64(i)
			}
		}
		if steps == nil {
			steps = make([]int64, len(starts))
			for i := range steps {
				steps[i] = 1
			}
		}
		if len(axes) != len(starts) || len(steps) != len(starts) {
			return nil, fmt.Errorf("Slice parameter length mismatch")
		}
		out := append([]int(nil), data.shape...)
		rank := len(data.shape)
		for i := range starts {
			ax, err := normalizeAxis(axes[i], rank)
			if err != nil {
				return nil, err
			}
			if steps[i] <= 0 {
				return nil, fmt.Errorf("Slice only supports positive steps, got %d", steps[i])
			}
			if out[ax] < 0 {
				continue
			}
			dim := out[ax]
			start := normalizeSliceBound(starts[i], dim)
			end := normalizeSliceBound(ends[i], dim)
			if end < start {
				end = start
			}
			if start >= end {
				out[ax] = 0
			} else {
				out[ax] = (end - start + int(steps[i]) - 1) / int(steps[i])
			}
		}
		return []valueMeta{metaOut(data.dtype, out, true)}, nil
	case "Squeeze", "Unsqueeze":
		if len(ins) < 1 {
			return nil, fmt.Errorf("%s requires input", st.opType)
		}
		x, err := need(0)
		if err != nil {
			return nil, err
		}
		if !x.hasShape {
			return []valueMeta{metaOut(x.dtype, nil, false)}, nil
		}
		var axes []int64
		hasAxes := false
		if len(ins) > 1 && consts[1] != nil {
			axes, hasAxes = staticIntValues(consts[1])
		} else if vals, ok, err := attrInts(st.attrs, "axes"); err != nil {
			return nil, err
		} else if ok {
			axes, hasAxes = vals, true
		}
		if st.opType == "Unsqueeze" {
			if !hasAxes {
				return nil, fmt.Errorf("Unsqueeze requires axes")
			}
			outRank := len(x.shape) + len(axes)
			seen := make(map[int]bool)
			for _, a := range axes {
				ax, err := normalizeInsertAxis(a, outRank)
				if err != nil {
					return nil, err
				}
				if seen[ax] {
					return nil, fmt.Errorf("Unsqueeze duplicate axis %d", ax)
				}
				seen[ax] = true
			}
			out := make([]int, 0, outRank)
			for d := 0; d < outRank; d++ {
				if seen[d] {
					out = append(out, 1)
				} else {
					// Fill remaining input dims by skipping inserted axes.
					idx := d
					for k := range seen {
						if k < d {
							idx--
						}
					}
					if idx < 0 || idx >= len(x.shape) {
						return []valueMeta{metaOut(x.dtype, nil, false)}, nil
					}
					out = append(out, x.shape[idx])
				}
			}
			return []valueMeta{metaOut(x.dtype, out, true)}, nil
		}
		if !hasAxes {
			out := make([]int, 0, len(x.shape))
			for _, d := range x.shape {
				if d != 1 {
					out = append(out, d)
				}
			}
			return []valueMeta{metaOut(x.dtype, out, true)}, nil
		}
		seen := make(map[int]bool)
		for _, a := range axes {
			ax, err := normalizeAxis(a, len(x.shape))
			if err != nil {
				return nil, err
			}
			if seen[ax] {
				return nil, fmt.Errorf("Squeeze duplicate axis %d", ax)
			}
			if x.shape[ax] >= 0 && x.shape[ax] != 1 {
				return nil, fmt.Errorf("Squeeze axis %d has dimension %d != 1", ax, x.shape[ax])
			}
			seen[ax] = true
		}
		out := make([]int, 0, len(x.shape))
		for d, dim := range x.shape {
			if !seen[d] {
				out = append(out, dim)
			}
		}
		return []valueMeta{metaOut(x.dtype, out, true)}, nil
	case "Flatten":
		if len(ins) < 1 {
			return nil, fmt.Errorf("Flatten requires input")
		}
		x, err := need(0)
		if err != nil {
			return nil, err
		}
		if !x.hasShape {
			return []valueMeta{metaOut(x.dtype, nil, false)}, nil
		}
		axisRaw, err := attrInt(st.attrs, "axis", 1)
		if err != nil {
			return nil, err
		}
		rank := len(x.shape)
		axis := int(axisRaw)
		if axis < 0 {
			axis += rank
		}
		if axis < 0 || axis > rank {
			return nil, fmt.Errorf("Flatten axis %d out of range for rank %d", axisRaw, rank)
		}
		d0, d1 := 1, 1
		for _, d := range x.shape[:axis] {
			if d < 0 {
				d0 = -1
			} else if d0 >= 0 {
				d0 *= d
			}
		}
		for _, d := range x.shape[axis:] {
			if d < 0 {
				d1 = -1
			} else if d1 >= 0 {
				d1 *= d
			}
		}
		return []valueMeta{metaOut(x.dtype, []int{d0, d1}, true)}, nil
	case "Transpose":
		if len(ins) < 1 {
			return nil, fmt.Errorf("Transpose requires input")
		}
		x, err := need(0)
		if err != nil {
			return nil, err
		}
		if !x.hasShape {
			return []valueMeta{metaOut(x.dtype, nil, false)}, nil
		}
		permRaw, ok, err := attrInts(st.attrs, "perm")
		if err != nil {
			return nil, err
		}
		if !ok {
			out := make([]int, len(x.shape))
			for i := range out {
				out[i] = x.shape[len(x.shape)-1-i]
			}
			return []valueMeta{metaOut(x.dtype, out, true)}, nil
		}
		if len(permRaw) != len(x.shape) {
			return nil, fmt.Errorf("Transpose perm length %d != rank %d", len(permRaw), len(x.shape))
		}
		out := make([]int, len(x.shape))
		for i, p := range permRaw {
			if p < 0 || int(p) >= len(x.shape) {
				return nil, fmt.Errorf("Transpose perm[%d]=%d out of range", i, p)
			}
			out[i] = x.shape[p]
		}
		return []valueMeta{metaOut(x.dtype, out, true)}, nil
	case "Mul", "Add", "Sub", "Div", "Pow":
		if len(ins) < 2 {
			return nil, fmt.Errorf("%s requires 2 inputs", st.opType)
		}
		a, err := need(0)
		if err != nil {
			return nil, err
		}
		b, err := need(1)
		if err != nil {
			return nil, err
		}
		if st.opType == "Pow" && knownDType(a) && a.dtype != Float32 {
			return nil, fmt.Errorf("Pow only supports float32 base")
		}
		out, err := inferBroadcastMeta(st.opType, a, b)
		if err != nil {
			return nil, err
		}
		return []valueMeta{out}, nil
	case "Clip":
		if len(ins) < 1 {
			return nil, fmt.Errorf("Clip requires input")
		}
		x, err := need(0)
		if err != nil {
			return nil, err
		}
		out := x
		out.shape = cloneIntSlice(x.shape)
		return []valueMeta{out}, nil
	case "ReduceSum", "ReduceMean":
		if len(ins) < 1 {
			return nil, fmt.Errorf("%s requires input", st.opType)
		}
		x, err := need(0)
		if err != nil {
			return nil, err
		}
		if st.opType == "ReduceMean" && knownDType(x) && x.dtype != Float32 {
			return nil, fmt.Errorf("ReduceMean only supports float32 input")
		}
		if !x.hasShape {
			return []valueMeta{metaOut(x.dtype, nil, false)}, nil
		}
		keepdims, err := attrInt(st.attrs, "keepdims", 1)
		if err != nil {
			return nil, err
		}
		var axes []int64
		axesProvided := false
		if len(ins) > 1 && consts[1] != nil {
			var ok bool
			axes, ok = staticIntValues(consts[1])
			axesProvided = ok
			if !ok {
				return []valueMeta{metaOut(x.dtype, nil, false)}, nil
			}
		} else {
			var ok bool
			axes, ok, err = attrInts(st.attrs, "axes")
			if err != nil {
				return nil, err
			}
			axesProvided = ok
		}
		if !axesProvided || len(axes) == 0 {
			if axesProvided && len(axes) == 0 {
				noop, _ := attrInt(st.attrs, "noop_with_empty_axes", 0)
				if noop != 0 {
					return []valueMeta{metaOut(x.dtype, x.shape, true)}, nil
				}
			}
			axes = make([]int64, len(x.shape))
			for i := range axes {
				axes[i] = int64(i)
			}
		}
		reduced := make(map[int]bool)
		for _, a := range axes {
			ax, err := normalizeAxis(a, len(x.shape))
			if err != nil {
				return nil, err
			}
			reduced[ax] = true
		}
		out := make([]int, 0, len(x.shape))
		for d, dim := range x.shape {
			if reduced[d] {
				if keepdims != 0 {
					out = append(out, 1)
				}
			} else {
				out = append(out, dim)
			}
		}
		return []valueMeta{metaOut(x.dtype, out, true)}, nil
	case "MatMul":
		if len(ins) < 2 {
			return nil, fmt.Errorf("MatMul requires 2 inputs")
		}
		a, err := need(0)
		if err != nil {
			return nil, err
		}
		b, err := need(1)
		if err != nil {
			return nil, err
		}
		if a.dtype != Float32 || b.dtype != Float32 {
			return nil, fmt.Errorf("MatMul only supports float32")
		}
		if !a.hasShape || !b.hasShape {
			return []valueMeta{metaOut(Float32, nil, false)}, nil
		}
		ash := append([]int(nil), a.shape...)
		bsh := append([]int(nil), b.shape...)
		squeezeA, squeezeB := false, false
		if len(ash) == 1 {
			ash = []int{1, ash[0]}
			squeezeA = true
		}
		if len(bsh) == 1 {
			bsh = []int{bsh[0], 1}
			squeezeB = true
		}
		if len(ash) < 2 || len(bsh) < 2 {
			return nil, fmt.Errorf("MatMul requires rank >= 1")
		}
		K, K2 := ash[len(ash)-1], bsh[len(bsh)-2]
		if K >= 0 && K2 >= 0 && K != K2 {
			return nil, fmt.Errorf("MatMul inner dimension mismatch: %d vs %d", K, K2)
		}
		bm, err := inferBroadcastMeta("MatMul batch", metaOut(Float32, ash[:len(ash)-2], true), metaOut(Float32, bsh[:len(bsh)-2], true))
		if err != nil {
			return nil, err
		}
		out := append([]int(nil), bm.shape...)
		if !squeezeA {
			out = append(out, ash[len(ash)-2])
		}
		if !squeezeB {
			out = append(out, bsh[len(bsh)-1])
		}
		return []valueMeta{metaOut(Float32, out, true)}, nil
	case "Gemm":
		if len(ins) < 2 {
			return nil, fmt.Errorf("Gemm requires A and B")
		}
		a, err := need(0)
		if err != nil {
			return nil, err
		}
		b, err := need(1)
		if err != nil {
			return nil, err
		}
		if a.dtype != Float32 || b.dtype != Float32 {
			return nil, fmt.Errorf("Gemm only supports float32")
		}
		if !a.hasShape || !b.hasShape {
			return []valueMeta{metaOut(Float32, nil, false)}, nil
		}
		if len(a.shape) != 2 || len(b.shape) != 2 {
			return nil, fmt.Errorf("Gemm requires 2D A and B")
		}
		transA, err := attrInt(st.attrs, "transA", 0)
		if err != nil {
			return nil, err
		}
		transB, err := attrInt(st.attrs, "transB", 0)
		if err != nil {
			return nil, err
		}
		M, K := a.shape[0], a.shape[1]
		if transA != 0 {
			M, K = a.shape[1], a.shape[0]
		}
		K2, N := b.shape[0], b.shape[1]
		if transB != 0 {
			K2, N = b.shape[1], b.shape[0]
		}
		if K >= 0 && K2 >= 0 && K != K2 {
			return nil, fmt.Errorf("Gemm inner dimension mismatch: %d vs %d", K, K2)
		}
		if len(ins) > 2 && ins[2].dtype != 0 && ins[2].dtype != Float32 {
			return nil, fmt.Errorf("Gemm C must be float32")
		}
		return []valueMeta{metaOut(Float32, []int{M, N}, true)}, nil
	case "BatchNormalization":
		if len(ins) < 5 {
			return nil, fmt.Errorf("BatchNormalization requires 5 inputs")
		}
		x, err := need(0)
		if err != nil {
			return nil, err
		}
		for i := 1; i < 5; i++ {
			m, err := need(i)
			if err != nil {
				return nil, err
			}
			if m.dtype != Float32 {
				return nil, fmt.Errorf("BatchNormalization input %d must be float32", i)
			}
		}
		if x.dtype != Float32 {
			return nil, fmt.Errorf("BatchNormalization input X must be float32")
		}
		mode, err := attrInt(st.attrs, "training_mode", 0)
		if err != nil {
			return nil, err
		}
		if mode != 0 {
			return nil, fmt.Errorf("BatchNormalization training_mode=%d is not supported (eval inference only)", mode)
		}
		if x.hasShape && len(x.shape) < 2 {
			return nil, fmt.Errorf("BatchNormalization input rank must be >= 2")
		}
		if x.hasShape && len(x.shape) >= 2 && x.shape[1] >= 0 {
			C := x.shape[1]
			// Parameter lengths are known from constants/initializers or metadata.
			for i := 1; i < 5; i++ {
				if ins[i].hasShape {
					n := shapeNumel(ins[i].shape)
					if n >= 0 && n != C {
						return nil, fmt.Errorf("BatchNormalization parameter %d length %d != channel count %d", i, n, C)
					}
				}
			}
		}
		out := metaOut(Float32, cloneIntSlice(x.shape), x.hasShape)
		if outCount == 1 {
			return []valueMeta{out}, nil
		}
		if outCount == 3 {
			return []valueMeta{out, ins[3], ins[4]}, nil
		}
		return nil, fmt.Errorf("BatchNormalization supports 1 or 3 outputs, got %d", outCount)
	case "Relu", "Sigmoid", "Tanh", "LeakyRelu", "Erf", "HardSwish", "Swish", "Mish", "Softplus":
		if len(ins) < 1 {
			return nil, fmt.Errorf("%s requires input", st.opType)
		}
		x, err := need(0)
		if err != nil {
			return nil, err
		}
		if x.dtype != Float32 {
			return nil, fmt.Errorf("%s only supports float32, got %s", st.opType, x.dtype)
		}
		return []valueMeta{metaOut(Float32, cloneIntSlice(x.shape), x.hasShape)}, nil
	case "Gelu":
		if len(ins) < 1 {
			return nil, fmt.Errorf("Gelu requires input")
		}
		x, err := need(0)
		if err != nil {
			return nil, err
		}
		if x.dtype != Float32 {
			return nil, fmt.Errorf("Gelu only supports float32, got %s", x.dtype)
		}
		if approx, err := attrString(st.attrs, "approximate", "none"); err != nil {
			return nil, err
		} else if approx != "none" && approx != "tanh" {
			return nil, fmt.Errorf("unsupported Gelu approximate %q", approx)
		}
		return []valueMeta{metaOut(Float32, cloneIntSlice(x.shape), x.hasShape)}, nil
	case "Softmax", "LogSoftmax":
		if len(ins) < 1 {
			return nil, fmt.Errorf("%s requires input", st.opType)
		}
		x, err := need(0)
		if err != nil {
			return nil, err
		}
		if x.dtype != Float32 {
			return nil, fmt.Errorf("%s only supports float32, got %s", st.opType, x.dtype)
		}
		if x.hasShape {
			if len(x.shape) == 0 {
				return nil, fmt.Errorf("%s requires rank >= 1 input", st.opType)
			}
			defaultAxis := int64(-1)
			if st.opset > 0 && st.opset < 13 {
				defaultAxis = 1
			}
			axisRaw, err := attrInt(st.attrs, "axis", defaultAxis)
			if err != nil {
				return nil, err
			}
			if _, err := normalizeAxis(axisRaw, len(x.shape)); err != nil {
				return nil, err
			}
		}
		return []valueMeta{metaOut(Float32, cloneIntSlice(x.shape), x.hasShape)}, nil
	case "Min", "Max":
		if len(ins) == 0 {
			return nil, fmt.Errorf("%s requires inputs", st.opType)
		}
		acc, err := need(0)
		if err != nil {
			return nil, err
		}
		for i := 1; i < len(ins); i++ {
			m, err := need(i)
			if err != nil {
				return nil, err
			}
			acc, err = inferBroadcastMeta(st.opType, acc, m)
			if err != nil {
				return nil, err
			}
		}
		return []valueMeta{acc}, nil
	case "LayerNormalization":
		if len(ins) < 2 {
			return nil, fmt.Errorf("LayerNormalization requires X and Scale inputs")
		}
		x, err := need(0)
		if err != nil {
			return nil, err
		}
		scale, err := need(1)
		if err != nil {
			return nil, err
		}
		if x.dtype != Float32 || scale.dtype != Float32 {
			return nil, fmt.Errorf("LayerNormalization only supports float32 inputs")
		}
		if len(ins) > 2 && knownDType(ins[2]) && ins[2].dtype != Float32 {
			return nil, fmt.Errorf("LayerNormalization bias must be float32, got %s", ins[2].dtype)
		}
		if !x.hasShape {
			unknown := metaOut(Float32, nil, false)
			if outCount == 1 {
				return []valueMeta{unknown}, nil
			}
			if outCount == 3 {
				return []valueMeta{unknown, unknown, unknown}, nil
			}
			return nil, fmt.Errorf("LayerNormalization supports 1 or 3 outputs, got %d", outCount)
		}
		rank := len(x.shape)
		if rank == 0 {
			return nil, fmt.Errorf("LayerNormalization requires rank >= 1 input")
		}
		axisRaw, err := attrInt(st.attrs, "axis", -1)
		if err != nil {
			return nil, err
		}
		axis, err := normalizeAxis(axisRaw, rank)
		if err != nil {
			return nil, err
		}
		if _, err := attrFloat(st.attrs, "epsilon", 1e-5); err != nil {
			return nil, err
		}
		normShape := x.shape[axis:]
		checkParam := func(name string, m valueMeta) error {
			if !m.hasShape {
				return nil
			}
			if len(m.shape) != len(normShape) {
				return fmt.Errorf("LayerNormalization %s rank %d does not match normalized dims %v", name, len(m.shape), normShape)
			}
			for i := range normShape {
				if normShape[i] >= 0 && m.shape[i] >= 0 && normShape[i] != m.shape[i] {
					return fmt.Errorf("LayerNormalization %s shape %v does not match normalized dims %v", name, m.shape, normShape)
				}
			}
			return nil
		}
		if err := checkParam("scale", scale); err != nil {
			return nil, err
		}
		if len(ins) > 2 {
			if err := checkParam("bias", ins[2]); err != nil {
				return nil, err
			}
		}
		out := metaOut(Float32, cloneIntSlice(x.shape), true)
		if outCount == 1 {
			return []valueMeta{out}, nil
		}
		if outCount != 3 {
			return nil, fmt.Errorf("LayerNormalization supports 1 or 3 outputs, got %d", outCount)
		}
		statShape := cloneIntSlice(x.shape)
		for d := axis; d < rank; d++ {
			statShape[d] = 1
		}
		return []valueMeta{out, metaOut(Float32, statShape, true), metaOut(Float32, cloneIntSlice(statShape), true)}, nil
	case "Expand":
		if len(ins) < 2 {
			return nil, fmt.Errorf("Expand requires input and shape inputs")
		}
		x, err := need(0)
		if err != nil {
			return nil, err
		}
		shapeM, err := need(1)
		if err != nil {
			return nil, err
		}
		if shapeM.dtype != Int64 && shapeM.dtype != Int32 {
			return nil, fmt.Errorf("Expand shape must be int64/int32, got %s", shapeM.dtype)
		}
		if x.hasShape {
			if vals, ok := staticIntValues(consts[1]); ok {
				target := make([]int, len(vals))
				for i, v := range vals {
					if v < 0 {
						return nil, fmt.Errorf("Expand shape contains negative dim %d", v)
					}
					target[i] = int(v)
				}
				shapeMeta := valueMeta{dtype: x.dtype, shape: target, hasShape: true}
				out, err := inferBroadcastMeta("Expand", x, shapeMeta)
				if err != nil {
					return nil, err
				}
				return []valueMeta{out}, nil
			}
		}
		return []valueMeta{metaOut(x.dtype, nil, false)}, nil
	case "Tile":
		if len(ins) < 2 {
			return nil, fmt.Errorf("Tile requires input and repeats inputs")
		}
		x, err := need(0)
		if err != nil {
			return nil, err
		}
		repM, err := need(1)
		if err != nil {
			return nil, err
		}
		if repM.dtype != Int64 && repM.dtype != Int32 {
			return nil, fmt.Errorf("Tile repeats must be int64/int32, got %s", repM.dtype)
		}
		if x.hasShape {
			if vals, ok := staticIntValues(consts[1]); ok {
				if len(vals) != len(x.shape) {
					return nil, fmt.Errorf("Tile repeats length %d != input rank %d", len(vals), len(x.shape))
				}
				outShape := make([]int, len(x.shape))
				for d, v := range vals {
					if v < 0 {
						return nil, fmt.Errorf("Tile repeat[%d]=%d is negative", d, v)
					}
					if x.shape[d] < 0 {
						outShape[d] = -1
					} else {
						outShape[d] = x.shape[d] * int(v)
					}
				}
				return []valueMeta{metaOut(x.dtype, outShape, true)}, nil
			}
		}
		return []valueMeta{metaOut(x.dtype, nil, false)}, nil
	case "GatherElements":
		if len(ins) < 2 {
			return nil, fmt.Errorf("GatherElements requires data and indices inputs")
		}
		data, err := need(0)
		if err != nil {
			return nil, err
		}
		idx, err := need(1)
		if err != nil {
			return nil, err
		}
		if idx.dtype != Int64 && idx.dtype != Int32 {
			return nil, fmt.Errorf("GatherElements indices must be int32/int64, got %s", idx.dtype)
		}
		if data.hasShape && idx.hasShape {
			if len(data.shape) != len(idx.shape) {
				return nil, fmt.Errorf("GatherElements rank mismatch: data rank %d, indices rank %d", len(data.shape), len(idx.shape))
			}
			if len(data.shape) == 0 {
				return nil, fmt.Errorf("GatherElements requires rank >= 1 inputs")
			}
			axisRaw, err := attrInt(st.attrs, "axis", 0)
			if err != nil {
				return nil, err
			}
			axis, err := normalizeAxis(axisRaw, len(data.shape))
			if err != nil {
				return nil, err
			}
			for d := 0; d < len(data.shape); d++ {
				if d != axis && idx.shape[d] >= 0 && data.shape[d] >= 0 && idx.shape[d] > data.shape[d] {
					return nil, fmt.Errorf("GatherElements indices dim %d is %d, larger than data dim %d", d, idx.shape[d], data.shape[d])
				}
			}
			return []valueMeta{metaOut(data.dtype, cloneIntSlice(idx.shape), true)}, nil
		}
		return []valueMeta{metaOut(data.dtype, nil, false)}, nil
	case "Split":
		if len(ins) < 1 {
			return nil, fmt.Errorf("Split requires input")
		}
		if outCount == 0 {
			return nil, fmt.Errorf("Split requires at least one output")
		}
		x, err := need(0)
		if err != nil {
			return nil, err
		}
		unknown := make([]valueMeta, outCount)
		for i := range unknown {
			unknown[i] = metaOut(x.dtype, nil, false)
		}
		if !x.hasShape || len(x.shape) == 0 {
			return unknown, nil
		}
		axisRaw, err := attrInt(st.attrs, "axis", 0)
		if err != nil {
			return nil, err
		}
		axis, err := normalizeAxis(axisRaw, len(x.shape))
		if err != nil {
			return nil, err
		}
		dim := x.shape[axis]
		var sizes []int
		hasSplitInput := len(ins) > 1 && (ins[1].dtype != 0 || consts[1] != nil)
		if hasSplitInput {
			if sm, err := need(1); err != nil {
				return nil, err
			} else if sm.dtype != Int64 && sm.dtype != Int32 {
				return nil, fmt.Errorf("Split sizes must be int64/int32, got %s", sm.dtype)
			}
			if vals, ok := staticIntValues(consts[1]); ok {
				sizes = make([]int, len(vals))
				for i, v := range vals {
					if v < 0 {
						return nil, fmt.Errorf("Split size[%d]=%d is negative", i, v)
					}
					sizes[i] = int(v)
				}
			}
		} else if vals, ok, err := attrInts(st.attrs, "split"); err != nil {
			return nil, err
		} else if ok {
			sizes = make([]int, len(vals))
			for i, v := range vals {
				if v < 0 {
					return nil, fmt.Errorf("Split size[%d]=%d is negative", i, v)
				}
				sizes[i] = int(v)
			}
		}
		if a, ok := st.attrs["num_outputs"]; ok && a.HasI {
			if len(sizes) > 0 || hasSplitInput {
				return nil, fmt.Errorf("Split cannot specify both split and num_outputs")
			}
			if int(a.I) != outCount {
				return nil, fmt.Errorf("Split num_outputs=%d does not match %d outputs", a.I, outCount)
			}
		}
		if len(sizes) > 0 {
			if len(sizes) != outCount {
				return nil, fmt.Errorf("Split has %d outputs, split sizes has %d", outCount, len(sizes))
			}
			sum := 0
			for _, s := range sizes {
				sum += s
			}
			if dim >= 0 && sum != dim {
				return nil, fmt.Errorf("Split sizes sum %d != axis dimension %d", sum, dim)
			}
		} else if dim >= 0 {
			sizes = make([]int, outCount)
			splitEvenSizes(dim, outCount, sizes)
		}
		metas := make([]valueMeta, outCount)
		for i := 0; i < outCount; i++ {
			sh := cloneIntSlice(x.shape)
			if sizes != nil {
				sh[axis] = sizes[i]
			} else {
				sh[axis] = -1
			}
			metas[i] = metaOut(x.dtype, sh, true)
		}
		return metas, nil
	case "Dropout":
		if len(ins) < 1 {
			return nil, fmt.Errorf("Dropout requires input")
		}
		x, err := need(0)
		if err != nil {
			return nil, err
		}
		if len(consts) > 2 && consts[2] != nil {
			v, err := scalarTruthy(consts[2])
			if err != nil {
				return nil, err
			}
			if v {
				return nil, fmt.Errorf("Dropout training_mode=true is not supported (eval inference only)")
			}
		}
		if a, ok := st.attrs["training_mode"]; ok && a.HasI && a.I != 0 {
			return nil, fmt.Errorf("Dropout training_mode=true is not supported (eval inference only)")
		}
		if outCount > 1 {
			return nil, fmt.Errorf("Dropout mask output is not supported")
		}
		return []valueMeta{metaOut(x.dtype, cloneIntSlice(x.shape), x.hasShape)}, nil
	case "Identity":
		if len(ins) < 1 {
			return nil, fmt.Errorf("Identity requires input")
		}
		x, err := need(0)
		if err != nil {
			return nil, err
		}
		return []valueMeta{metaOut(x.dtype, cloneIntSlice(x.shape), x.hasShape)}, nil
	case "Cast":
		if len(ins) < 1 {
			return nil, fmt.Errorf("Cast requires input")
		}
		x, err := need(0)
		if err != nil {
			return nil, err
		}
		toRaw, err := attrInt(st.attrs, "to", 0)
		if err != nil {
			return nil, err
		}
		var target DType
		switch toRaw {
		case 1, 11:
			target = Float32
		case 6, 2, 3, 4, 5:
			target = Int32
		case 7, 13, 12, 9:
			target = Int64
		default:
			return nil, fmt.Errorf("unsupported Cast target data_type %d", toRaw)
		}
		return []valueMeta{metaOut(target, cloneIntSlice(x.shape), x.hasShape)}, nil
	case "Constant":
		return nil, fmt.Errorf("Constant node was not folded during load")
	default:
		return nil, fmt.Errorf("unsupported op_type=%q", st.opType)
	}
}

func validateModelStatic(steps []step, inputs []ValueInfo, consts []*Tensor, numSlots int) ([]valueMeta, error) {
	v := &staticValidator{
		steps:       steps,
		inputs:      inputs,
		consts:      consts,
		metas:       make([]valueMeta, numSlots),
		knownBySlot: make([]bool, numSlots),
	}
	if err := v.validate(); err != nil {
		return nil, err
	}
	return v.metas, nil
}

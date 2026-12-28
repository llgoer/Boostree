package onnxrt

import (
	"fmt"
	"math"
	"sort"
)

func normalizeAxis(axis int64, rank int) (int, error) {
	a := int(axis)
	if a < 0 {
		a += rank
	}
	if a < 0 || a >= rank {
		return 0, fmt.Errorf("axis %d out of range for rank %d", axis, rank)
	}
	return a, nil
}

func normalizeInsertAxis(axis int64, outRank int) (int, error) {
	a := int(axis)
	if a < 0 {
		a += outRank
	}
	if a < 0 || a >= outRank {
		return 0, fmt.Errorf("axis %d out of range for output rank %d", axis, outRank)
	}
	return a, nil
}

// intValues is the load-time/static helper that returns integer tensor values.
// Inference-time ops use workspace.intValues to avoid copying.
func intValues(t *Tensor) ([]int64, error) {
	if t == nil {
		return nil, fmt.Errorf("nil integer tensor")
	}
	switch t.DType {
	case Int64:
		return append([]int64(nil), t.I64...), nil
	case Int32:
		out := make([]int64, len(t.I32))
		for i, v := range t.I32 {
			out[i] = int64(v)
		}
		return out, nil
	default:
		return nil, fmt.Errorf("expected int32/int64 tensor, got %s", t.DType)
	}
}

func evalGather(w *workspace, st *step, ins []*Tensor) (*Tensor, error) {
	if len(ins) < 2 || ins[0] == nil || ins[1] == nil {
		return nil, fmt.Errorf("Gather requires data and indices inputs")
	}
	data, indices := ins[0], ins[1]
	if len(data.Shape) == 0 {
		return nil, fmt.Errorf("Gather data must have rank >= 1")
	}
	axis, err := normalizeAxis(st.axis, len(data.Shape))
	if err != nil {
		return nil, err
	}
	if indices.DType != Int64 && indices.DType != Int32 {
		return nil, fmt.Errorf("Gather indices must be int32/int64, got %s", indices.DType)
	}
	dimAxis := data.Shape[axis]
	outer := 1
	for _, d := range data.Shape[:axis] {
		outer *= d
	}
	inner := 1
	for _, d := range data.Shape[axis+1:] {
		inner *= d
	}
	indicesCount := indices.Numel()
	outRank := len(data.Shape) - 1 + len(indices.Shape)
	var outShape []int
	if outRank > 0 {
		outShape = w.allocInts(outRank)
		n := 0
		for _, d := range data.Shape[:axis] {
			outShape[n] = d
			n++
		}
		for _, d := range indices.Shape {
			outShape[n] = d
			n++
		}
		for _, d := range data.Shape[axis+1:] {
			outShape[n] = d
			n++
		}
	}
	out, err := w.newTensorUninit(data.DType, outShape)
	if err != nil {
		return nil, err
	}
	// Strided Gather over one axis; inner dimension is contiguous in both data
	// and output.
	if outer == 0 || indicesCount == 0 || inner == 0 {
		return out, nil
	}
	for o := 0; o < outer; o++ {
		for j := 0; j < indicesCount; j++ {
			var idx int64
			if indices.DType == Int64 {
				idx = indices.I64[j]
			} else {
				idx = int64(indices.I32[j])
			}
			if idx < 0 {
				idx += int64(dimAxis)
			}
			if idx < 0 || idx >= int64(dimAxis) {
				return nil, fmt.Errorf("Gather index %d out of range [0,%d)", idx, dimAxis)
			}
			seg := inner
			dst := (o*indicesCount + j) * seg
			src := (o*dimAxis + int(idx)) * seg
			switch data.DType {
			case Float32:
				copy(out.F32[dst:dst+seg], data.F32[src:src+seg])
			case Int32:
				copy(out.I32[dst:dst+seg], data.I32[src:src+seg])
			case Int64:
				copy(out.I64[dst:dst+seg], data.I64[src:src+seg])
			}
		}
	}
	return out, nil
}

func evalConcat(w *workspace, st *step, ins []*Tensor) (*Tensor, error) {
	if len(ins) == 0 {
		return nil, fmt.Errorf("Concat requires at least one input")
	}
	if !st.axisSet {
		return nil, fmt.Errorf("Concat requires axis attribute")
	}
	axisRaw := st.axis
	first := ins[0]
	if first == nil {
		return nil, fmt.Errorf("Concat input 0 is nil")
	}
	if len(first.Shape) == 0 {
		return nil, fmt.Errorf("Concat inputs must have rank >= 1")
	}
	axis, err := normalizeAxis(axisRaw, len(first.Shape))
	if err != nil {
		return nil, err
	}
	outShape := w.cloneInts(first.Shape)
	sumAxis := 0
	for i, t := range ins {
		if t == nil {
			return nil, fmt.Errorf("Concat input %d is nil", i)
		}
		if t.DType != first.DType {
			return nil, fmt.Errorf("Concat dtype mismatch: input %d is %s, input 0 is %s", i, t.DType, first.DType)
		}
		if len(t.Shape) != len(first.Shape) {
			return nil, fmt.Errorf("Concat rank mismatch: input %d rank %d, input 0 rank %d", i, len(t.Shape), len(first.Shape))
		}
		for d := range first.Shape {
			if d == axis {
				continue
			}
			if t.Shape[d] != first.Shape[d] {
				return nil, fmt.Errorf("Concat shape mismatch at dim %d: input %d=%d input 0=%d", d, i, t.Shape[d], first.Shape[d])
			}
		}
		sumAxis += t.Shape[axis]
	}
	outShape[axis] = sumAxis
	out, err := w.newTensorUninit(first.DType, outShape)
	if err != nil {
		return nil, err
	}
	outer := 1
	for _, d := range first.Shape[:axis] {
		outer *= d
	}
	inner := 1
	for _, d := range first.Shape[axis+1:] {
		inner *= d
	}
	if outer == 0 || inner == 0 || sumAxis == 0 {
		return out, nil
	}
	outAxisLen := sumAxis
	outChunk := outAxisLen * inner
	offsetAxis := 0
	for _, t := range ins {
		inChunk := t.Shape[axis] * inner
		if inChunk == 0 {
			continue
		}
		for o := 0; o < outer; o++ {
			dst := o*outChunk + offsetAxis*inner
			src := o * inChunk
			switch t.DType {
			case Float32:
				copy(out.F32[dst:dst+inChunk], t.F32[src:src+inChunk])
			case Int32:
				copy(out.I32[dst:dst+inChunk], t.I32[src:src+inChunk])
			case Int64:
				copy(out.I64[dst:dst+inChunk], t.I64[src:src+inChunk])
			}
		}
		offsetAxis += t.Shape[axis]
	}
	return out, nil
}

func evalReshape(w *workspace, st *step, ins []*Tensor) (*Tensor, error) {
	if len(ins) < 2 || ins[0] == nil || ins[1] == nil {
		return nil, fmt.Errorf("Reshape requires data and shape inputs")
	}
	vals, err := w.intValues(ins[1])
	if err != nil {
		return nil, err
	}
	allowZero := st.allowZero
	target := w.allocInts(len(vals))
	inferIdx := -1
	prod := 1
	hasZero := false
	for i, v := range vals {
		switch {
		case v == 0 && allowZero == 0:
			if i >= len(ins[0].Shape) {
				return nil, fmt.Errorf("Reshape 0 at dim %d but input rank is %d", i, len(ins[0].Shape))
			}
			if ins[0].Shape[i] == 0 {
				hasZero = true
			}
			target[i] = ins[0].Shape[i]
			prod *= target[i]
		case v == -1:
			if inferIdx >= 0 {
				return nil, fmt.Errorf("Reshape has more than one -1 dimension")
			}
			inferIdx = i
		case v < -1:
			return nil, fmt.Errorf("Reshape shape contains invalid dim %d", v)
		default:
			target[i] = int(v)
			if v == 0 {
				hasZero = true
			}
			prod *= int(v)
		}
	}
	inNumel := ins[0].Numel()
	if inferIdx >= 0 {
		if prod == 0 {
			if inNumel != 0 {
				return nil, fmt.Errorf("cannot infer Reshape dimension with zero-size shape and %d input elements", inNumel)
			}
			target[inferIdx] = 0
		} else {
			if inNumel%prod != 0 {
				return nil, fmt.Errorf("Reshape cannot split %d elements into shape product %d", inNumel, prod)
			}
			target[inferIdx] = inNumel / prod
		}
	} else if !hasZero && prod != inNumel {
		return nil, fmt.Errorf("Reshape element count mismatch: input has %d, target shape %v has %d", inNumel, target, prod)
	}
	return w.view(ins[0], target)
}

func evalShape(w *workspace, st *step, ins []*Tensor) (*Tensor, error) {
	if len(ins) < 1 || ins[0] == nil {
		return nil, fmt.Errorf("Shape requires input")
	}
	x := ins[0]
	rank := len(x.Shape)
	start64, err := attrInt(st.attrs, "start", 0)
	if err != nil {
		return nil, err
	}
	end64, err := attrInt(st.attrs, "end", int64(rank))
	if err != nil {
		return nil, err
	}
	normalize := func(v int64) int {
		if v < 0 {
			v += int64(rank)
		}
		if v < 0 {
			v = 0
		}
		if v > int64(rank) {
			v = int64(rank)
		}
		return int(v)
	}
	start, end := normalize(start64), normalize(end64)
	if end < start {
		end = start
	}
	n := end - start
	sh := w.allocInts(1)
	sh[0] = n
	out, err := w.newTensorUninit(Int64, sh)
	if err != nil {
		return nil, err
	}
	for i := start; i < end; i++ {
		out.I64[i-start] = int64(x.Shape[i])
	}
	return out, nil
}

func normalizeSliceBound(v int64, dim int) int {
	d := int64(dim)
	if v < 0 {
		v += d
		if v < 0 {
			return 0
		}
	}
	if v > d {
		return dim
	}
	return int(v)
}

func evalSlice(w *workspace, st *step, ins []*Tensor) (*Tensor, error) {
	if len(ins) < 3 || ins[0] == nil || ins[1] == nil || ins[2] == nil {
		return nil, fmt.Errorf("Slice requires data, starts, ends inputs")
	}
	data := ins[0]
	if len(data.Shape) == 0 {
		return nil, fmt.Errorf("Slice input must have rank >= 1")
	}
	starts, err := w.intValues(ins[1])
	if err != nil {
		return nil, err
	}
	ends, err := w.intValues(ins[2])
	if err != nil {
		return nil, err
	}
	if len(starts) != len(ends) {
		return nil, fmt.Errorf("Slice starts length %d != ends length %d", len(starts), len(ends))
	}
	var axes, steps []int64
	if len(ins) > 3 && ins[3] != nil {
		axes, err = w.intValues(ins[3])
		if err != nil {
			return nil, err
		}
	}
	if len(ins) > 4 && ins[4] != nil {
		steps, err = w.intValues(ins[4])
		if err != nil {
			return nil, err
		}
	}
	if axes == nil {
		axes = w.allocI64(len(starts))
		for i := range axes {
			axes[i] = int64(i)
		}
	}
	if steps == nil {
		steps = w.allocI64(len(starts))
		for i := range steps {
			steps[i] = 1
		}
	}
	if len(axes) != len(starts) || len(steps) != len(starts) {
		return nil, fmt.Errorf("Slice parameter length mismatch: starts=%d axes=%d steps=%d", len(starts), len(axes), len(steps))
	}
	rank := len(data.Shape)
	// Fast path: single-axis step-1 slice along the last dimension is a
	// contiguous row copy (numeric feature slicing in DeepFM exports).
	if len(starts) == 1 {
		ax, err := normalizeAxis(axes[0], rank)
		if err != nil {
			return nil, err
		}
		step := steps[0]
		if step <= 0 {
			return nil, fmt.Errorf("Slice only supports positive steps, got %d", step)
		}
		if step > int64(math.MaxInt32) {
			return nil, fmt.Errorf("Slice step %d too large", step)
		}
		if ax == rank-1 && step == 1 {
			dim := data.Shape[rank-1]
			start := normalizeSliceBound(starts[0], dim)
			end := normalizeSliceBound(ends[0], dim)
			if end < start {
				end = start
			}
			width := end - start
			outShape := w.allocInts(rank)
			copy(outShape, data.Shape)
			outShape[rank-1] = width
			out, err := w.newTensorUninit(data.DType, outShape)
			if err != nil {
				return nil, err
			}
			if width == 0 {
				return out, nil
			}
			outer := 1
			for _, d := range data.Shape[:rank-1] {
				outer *= d
			}
			if outer == 0 {
				return out, nil
			}
			switch data.DType {
			case Float32:
				for o := 0; o < outer; o++ {
					src := o*dim + start
					dst := o * width
					copy(out.F32[dst:dst+width], data.F32[src:src+width])
				}
			case Int32:
				for o := 0; o < outer; o++ {
					src := o*dim + start
					dst := o * width
					copy(out.I32[dst:dst+width], data.I32[src:src+width])
				}
			case Int64:
				for o := 0; o < outer; o++ {
					src := o*dim + start
					dst := o * width
					copy(out.I64[dst:dst+width], data.I64[src:src+width])
				}
			}
			return out, nil
		}
	}
	used := w.allocIntsZero(rank)
	pStart := w.allocIntsZero(rank)
	pEnd := w.allocInts(rank)
	pStep := w.allocInts(rank)
	for d := 0; d < rank; d++ {
		pEnd[d] = data.Shape[d]
		pStep[d] = 1
	}
	for i := range starts {
		ax, err := normalizeAxis(axes[i], rank)
		if err != nil {
			return nil, err
		}
		if used[ax] != 0 {
			return nil, fmt.Errorf("Slice duplicate axis %d", ax)
		}
		used[ax] = 1
		step := steps[i]
		if step <= 0 {
			return nil, fmt.Errorf("Slice only supports positive steps, got %d", step)
		}
		if step > int64(math.MaxInt32) {
			return nil, fmt.Errorf("Slice step %d too large", step)
		}
		dim := data.Shape[ax]
		start := normalizeSliceBound(starts[i], dim)
		end := normalizeSliceBound(ends[i], dim)
		if end < start {
			end = start
		}
		pStart[ax] = start
		pEnd[ax] = end
		pStep[ax] = int(step)
	}
	outShape := w.allocInts(rank)
	for d := 0; d < rank; d++ {
		if used[d] == 0 {
			outShape[d] = data.Shape[d]
			continue
		}
		if pStart[d] >= pEnd[d] {
			outShape[d] = 0
		} else {
			outShape[d] = (pEnd[d] - pStart[d] + pStep[d] - 1) / pStep[d]
		}
	}
	out, err := w.newTensorUninit(data.DType, outShape)
	if err != nil {
		return nil, err
	}
	n := out.Numel()
	if n == 0 {
		return out, nil
	}
	inStrides := w.contiguousStrides(data.Shape)
	baseOffset := 0
	delta := w.allocInts(rank)
	for d := 0; d < rank; d++ {
		if used[d] != 0 {
			baseOffset += pStart[d] * inStrides[d]
			delta[d] = pStep[d] * inStrides[d]
		} else {
			delta[d] = inStrides[d]
		}
	}
	coords := w.allocIntsZero(rank)
	inOffset := baseOffset
	switch data.DType {
	case Float32:
		for outPos := 0; outPos < n; outPos++ {
			out.F32[outPos] = data.F32[inOffset]
			if outPos+1 == n {
				break
			}
			for d := rank - 1; d >= 0; d-- {
				coords[d]++
				inOffset += delta[d]
				if coords[d] < outShape[d] {
					break
				}
				coords[d] = 0
				inOffset -= delta[d] * outShape[d]
			}
		}
	case Int32:
		for outPos := 0; outPos < n; outPos++ {
			out.I32[outPos] = data.I32[inOffset]
			if outPos+1 == n {
				break
			}
			for d := rank - 1; d >= 0; d-- {
				coords[d]++
				inOffset += delta[d]
				if coords[d] < outShape[d] {
					break
				}
				coords[d] = 0
				inOffset -= delta[d] * outShape[d]
			}
		}
	case Int64:
		for outPos := 0; outPos < n; outPos++ {
			out.I64[outPos] = data.I64[inOffset]
			if outPos+1 == n {
				break
			}
			for d := rank - 1; d >= 0; d-- {
				coords[d]++
				inOffset += delta[d]
				if coords[d] < outShape[d] {
					break
				}
				coords[d] = 0
				inOffset -= delta[d] * outShape[d]
			}
		}
	}
	return out, nil
}

func axesFromInputOrAttr(w *workspace, st *step, ins []*Tensor, attrName string) ([]int64, bool, error) {
	if len(ins) > 1 && ins[1] != nil {
		v, err := w.intValues(ins[1])
		if err != nil {
			return nil, true, err
		}
		return v, true, nil
	}
	if vals, ok, err := attrInts(st.attrs, attrName); err != nil {
		return nil, true, err
	} else if ok {
		return vals, true, nil
	}
	return nil, false, nil
}

func evalSqueezeUnsqueeze(w *workspace, st *step, ins []*Tensor, unsqueeze bool) (*Tensor, error) {
	if len(ins) < 1 || ins[0] == nil {
		return nil, fmt.Errorf("%s requires input", st.opType)
	}
	x := ins[0]
	axes, hasAxes, err := axesFromInputOrAttr(w, st, ins, "axes")
	if err != nil {
		return nil, err
	}
	if unsqueeze {
		if !hasAxes {
			return nil, fmt.Errorf("Unsqueeze requires axes")
		}
		outRank := len(x.Shape) + len(axes)
		insAxes := w.allocInts(len(axes))
		for i, a := range axes {
			ax, err := normalizeInsertAxis(a, outRank)
			if err != nil {
				return nil, err
			}
			for j := 0; j < i; j++ {
				if insAxes[j] == ax {
					return nil, fmt.Errorf("Unsqueeze duplicate axis %d", ax)
				}
			}
			insAxes[i] = ax
		}
		sort.Ints(insAxes)
		outShape := w.allocInts(outRank)
		xi := 0
		ai := 0
		for d := 0; d < outRank; d++ {
			if ai < len(insAxes) && insAxes[ai] == d {
				outShape[d] = 1
				ai++
			} else {
				if xi >= len(x.Shape) {
					return nil, fmt.Errorf("Unsqueeze axes out of range")
				}
				outShape[d] = x.Shape[xi]
				xi++
			}
		}
		return w.view(x, outShape)
	}
	// Squeeze
	axesSorted := w.allocInts(len(x.Shape))
	count := 0
	if hasAxes {
		for _, a := range axes {
			ax, err := normalizeAxis(a, len(x.Shape))
			if err != nil {
				return nil, err
			}
			dup := false
			for j := 0; j < count; j++ {
				if axesSorted[j] == ax {
					dup = true
					break
				}
			}
			if dup {
				return nil, fmt.Errorf("Squeeze duplicate axis %d", ax)
			}
			if x.Shape[ax] != 1 {
				return nil, fmt.Errorf("Squeeze axis %d has dimension %d != 1", ax, x.Shape[ax])
			}
			axesSorted[count] = ax
			count++
		}
	} else {
		for d, dim := range x.Shape {
			if dim == 1 {
				axesSorted[count] = d
				count++
			}
		}
	}
	axesSorted = axesSorted[:count]
	sort.Ints(axesSorted)
	outShape := w.allocInts(len(x.Shape))
	ai := 0
	outN := 0
	for d, dim := range x.Shape {
		if ai < count && axesSorted[ai] == d {
			ai++
			continue
		}
		outShape[outN] = dim
		outN++
	}
	return w.view(x, outShape[:outN])
}

func evalFlatten(w *workspace, st *step, ins []*Tensor) (*Tensor, error) {
	if len(ins) < 1 || ins[0] == nil {
		return nil, fmt.Errorf("Flatten requires input")
	}
	x := ins[0]
	axisRaw := st.axis
	rank := len(x.Shape)
	axis := int(axisRaw)
	if axis < 0 {
		axis += rank
	}
	if axis < 0 || axis > rank {
		return nil, fmt.Errorf("Flatten axis %d out of range for rank %d", axisRaw, rank)
	}
	dim0, dim1 := 1, 1
	for _, d := range x.Shape[:axis] {
		dim0 *= d
	}
	for _, d := range x.Shape[axis:] {
		dim1 *= d
	}
	shape := w.allocInts(2)
	shape[0], shape[1] = dim0, dim1
	return w.view(x, shape)
}

func evalTranspose(w *workspace, st *step, ins []*Tensor) (*Tensor, error) {
	if len(ins) < 1 || ins[0] == nil {
		return nil, fmt.Errorf("Transpose requires input")
	}
	x := ins[0]
	rank := len(x.Shape)
	permRaw, ok, err := attrInts(st.attrs, "perm")
	if err != nil {
		return nil, err
	}
	perm := w.allocInts(rank)
	if !ok {
		for i := range perm {
			perm[i] = rank - 1 - i
		}
	} else {
		if len(permRaw) != rank {
			return nil, fmt.Errorf("Transpose perm length %d != rank %d", len(permRaw), rank)
		}
		for i, p := range permRaw {
			if p < 0 || int(p) >= rank {
				return nil, fmt.Errorf("Transpose perm[%d]=%d out of range", i, p)
			}
			for j := 0; j < i; j++ {
				if permRaw[j] == p {
					return nil, fmt.Errorf("Transpose duplicate perm axis %d", p)
				}
			}
			perm[i] = int(p)
		}
	}
	outShape := w.allocInts(rank)
	for i, p := range perm {
		outShape[i] = x.Shape[p]
	}
	out, err := w.newTensorUninit(x.DType, outShape)
	if err != nil {
		return nil, err
	}
	n := out.Numel()
	if n == 0 {
		return out, nil
	}
	inStrides := w.contiguousStrides(x.Shape)
	delta := w.allocInts(rank)
	for i, p := range perm {
		delta[i] = inStrides[p]
	}
	coords := w.allocIntsZero(rank)
	inOffset := 0
	switch x.DType {
	case Float32:
		for outPos := 0; outPos < n; outPos++ {
			out.F32[outPos] = x.F32[inOffset]
			if outPos+1 == n {
				break
			}
			for d := rank - 1; d >= 0; d-- {
				coords[d]++
				inOffset += delta[d]
				if coords[d] < outShape[d] {
					break
				}
				coords[d] = 0
				inOffset -= delta[d] * outShape[d]
			}
		}
	case Int32:
		for outPos := 0; outPos < n; outPos++ {
			out.I32[outPos] = x.I32[inOffset]
			if outPos+1 == n {
				break
			}
			for d := rank - 1; d >= 0; d-- {
				coords[d]++
				inOffset += delta[d]
				if coords[d] < outShape[d] {
					break
				}
				coords[d] = 0
				inOffset -= delta[d] * outShape[d]
			}
		}
	case Int64:
		for outPos := 0; outPos < n; outPos++ {
			out.I64[outPos] = x.I64[inOffset]
			if outPos+1 == n {
				break
			}
			for d := rank - 1; d >= 0; d-- {
				coords[d]++
				inOffset += delta[d]
				if coords[d] < outShape[d] {
					break
				}
				coords[d] = 0
				inOffset -= delta[d] * outShape[d]
			}
		}
	}
	return out, nil
}

func evalReduce(w *workspace, st *step, ins []*Tensor, mean bool) (*Tensor, error) {
	if len(ins) < 1 || ins[0] == nil {
		return nil, fmt.Errorf("%s requires input", st.opType)
	}
	x := ins[0]
	rank := len(x.Shape)
	axesVals, axesProvided, err := axesFromInputOrAttr(w, st, ins, "axes")
	if err != nil {
		return nil, err
	}
	keepdims := st.keepdims
	noopEmpty := st.noopEmpty
	if (!axesProvided || len(axesVals) == 0) && axesProvided && len(axesVals) == 0 && noopEmpty != 0 {
		return w.view(x, x.Shape)
	}
	axesCap := rank
	if len(axesVals) > axesCap {
		axesCap = len(axesVals)
	}
	axes := w.allocInts(axesCap)
	nAxes := 0
	if !axesProvided || len(axesVals) == 0 {
		for d := 0; d < rank; d++ {
			axes[nAxes] = d
			nAxes++
		}
	} else {
		for _, a := range axesVals {
			ax, err := normalizeAxis(a, rank)
			if err != nil {
				return nil, err
			}
			dup := false
			for j := 0; j < nAxes; j++ {
				if axes[j] == ax {
					dup = true
					break
				}
			}
			if dup {
				return nil, fmt.Errorf("%s duplicate axis %d", st.opType, ax)
			}
			axes[nAxes] = ax
			nAxes++
		}
	}
	axes = axes[:nAxes]
	reduced := w.allocIntsZero(rank)
	for _, a := range axes {
		reduced[a] = 1
	}
	outShapeBuf := w.allocInts(rank)
	inDimToOutDim := w.allocInts(rank)
	outN := 0
	for d := 0; d < rank; d++ {
		if reduced[d] != 0 {
			inDimToOutDim[d] = -1
			if keepdims != 0 {
				outShapeBuf[outN] = 1
				outN++
			}
		} else {
			inDimToOutDim[d] = outN
			outShapeBuf[outN] = x.Shape[d]
			outN++
		}
	}
	outShape := outShapeBuf[:outN]
	// Fast path for float32 reductions over a contiguous block of axes: the
	// reduced dimension becomes an inner loop with no per-element coordinate
	// update. This covers the common suffix/axis-0/axis-1 reductions used by
	// factorization-machine and embedding-pooling graphs.
	if x.DType == Float32 && rank > 0 && len(axes) > 0 {
		minAx, maxAx := axes[0], axes[0]
		for _, a := range axes[1:] {
			if a < minAx {
				minAx = a
			}
			if a > maxAx {
				maxAx = a
			}
		}
		contiguous := len(axes) == maxAx-minAx+1
		for d := minAx; contiguous && d <= maxAx; d++ {
			if reduced[d] == 0 {
				contiguous = false
			}
		}
		if contiguous {
			outer, red, inner := 1, 1, 1
			for d := 0; d < minAx; d++ {
				outer *= x.Shape[d]
			}
			for d := minAx; d <= maxAx; d++ {
				red *= x.Shape[d]
			}
			for d := maxAx + 1; d < rank; d++ {
				inner *= x.Shape[d]
			}
			out, err := w.newTensorUninit(Float32, outShape)
			if err != nil {
				return nil, err
			}
			if outer == 0 || red == 0 || inner == 0 {
				return out, nil
			}
			var inv float32
			if mean {
				inv = float32(1.0 / float64(red))
			}
			if inner == 1 {
				for o := 0; o < outer; o++ {
					base := o * red
					var sum float32
					for _, v := range x.F32[base : base+red] {
						sum += v
					}
					if mean {
						sum *= inv
					}
					out.F32[o] = sum
				}
				return out, nil
			}
			for o := 0; o < outer; o++ {
				dst := out.F32[o*inner : (o+1)*inner]
				srcBase := o * red * inner
				copy(dst, x.F32[srcBase:srcBase+inner])
				for r := 1; r < red; r++ {
					src := x.F32[srcBase+r*inner : srcBase+(r+1)*inner]
					j := 0
					for ; j+4 <= inner; j += 4 {
						dst[j] += src[j]
						dst[j+1] += src[j+1]
						dst[j+2] += src[j+2]
						dst[j+3] += src[j+3]
					}
					for ; j < inner; j++ {
						dst[j] += src[j]
					}
				}
				if mean {
					for j := range dst {
						dst[j] *= inv
					}
				}
			}
			return out, nil
		}
	}
	out, err := w.newTensor(x.DType, outShape)
	if err != nil {
		return nil, err
	}
	outStrides := w.contiguousStrides(outShape)
	outStrideForDim := w.allocIntsZero(rank)
	for d := 0; d < rank; d++ {
		if inDimToOutDim[d] >= 0 {
			outStrideForDim[d] = outStrides[inDimToOutDim[d]]
		}
	}
	inN := x.Numel()
	outN2 := out.Numel()
	if inN == 0 {
		return out, nil
	}
	coords := w.allocIntsZero(rank)
	outPos := 0
	switch x.DType {
	case Float32:
		for i := 0; i < inN; i++ {
			out.F32[outPos] += x.F32[i]
			for d := rank - 1; d >= 0; d-- {
				coords[d]++
				outPos += outStrideForDim[d]
				if coords[d] < x.Shape[d] {
					break
				}
				coords[d] = 0
				outPos -= outStrideForDim[d] * x.Shape[d]
			}
		}
		if mean && outN2 > 0 {
			count := inN / outN2
			if count > 0 {
				inv := float32(1.0 / float64(count))
				for i := range out.F32 {
					out.F32[i] *= inv
				}
			}
		}
	case Int64:
		if mean {
			return nil, fmt.Errorf("ReduceMean only supports float32 input")
		}
		for i := 0; i < inN; i++ {
			out.I64[outPos] += x.I64[i]
			for d := rank - 1; d >= 0; d-- {
				coords[d]++
				outPos += outStrideForDim[d]
				if coords[d] < x.Shape[d] {
					break
				}
				coords[d] = 0
				outPos -= outStrideForDim[d] * x.Shape[d]
			}
		}
	case Int32:
		if mean {
			return nil, fmt.Errorf("ReduceMean only supports float32 input")
		}
		for i := 0; i < inN; i++ {
			out.I32[outPos] += x.I32[i]
			for d := rank - 1; d >= 0; d-- {
				coords[d]++
				outPos += outStrideForDim[d]
				if coords[d] < x.Shape[d] {
					break
				}
				coords[d] = 0
				outPos -= outStrideForDim[d] * x.Shape[d]
			}
		}
	}
	return out, nil
}

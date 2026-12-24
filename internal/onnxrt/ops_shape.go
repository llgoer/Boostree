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

func evalGather(st *step, ins []*Tensor) (*Tensor, error) {
	if len(ins) < 2 || ins[0] == nil || ins[1] == nil {
		return nil, fmt.Errorf("Gather requires data and indices inputs")
	}
	data, indices := ins[0], ins[1]
	if len(data.Shape) == 0 {
		return nil, fmt.Errorf("Gather data must have rank >= 1")
	}
	axisRaw, err := attrInt(st.attrs, "axis", 0)
	if err != nil {
		return nil, err
	}
	axis, err := normalizeAxis(axisRaw, len(data.Shape))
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
	outShape := make([]int, 0, len(data.Shape)-1+len(indices.Shape))
	outShape = append(outShape, data.Shape[:axis]...)
	outShape = append(outShape, indices.Shape...)
	outShape = append(outShape, data.Shape[axis+1:]...)
	out, err := newTensor(data.DType, outShape)
	if err != nil {
		return nil, err
	}
	// Strided Gather over one axis; inner dimension is contiguous in both data
	// and output.
	if outer == 0 || indicesCount == 0 || inner == 0 {
		return out, nil
	}
	copySeg := func(dst, src, n int) {
		switch data.DType {
		case Float32:
			copy(out.F32[dst:dst+n], data.F32[src:src+n])
		case Int32:
			copy(out.I32[dst:dst+n], data.I32[src:src+n])
		case Int64:
			copy(out.I64[dst:dst+n], data.I64[src:src+n])
		}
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
			copySeg(dst, src, seg)
		}
	}
	return out, nil
}

func evalConcat(st *step, ins []*Tensor) (*Tensor, error) {
	if len(ins) == 0 {
		return nil, fmt.Errorf("Concat requires at least one input")
	}
	if _, ok := st.attrs["axis"]; !ok {
		return nil, fmt.Errorf("Concat requires axis attribute")
	}
	axisRaw, err := attrInt(st.attrs, "axis", 0)
	if err != nil {
		return nil, err
	}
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
	outShape := append([]int(nil), first.Shape...)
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
	out, err := newTensor(first.DType, outShape)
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

func evalReshape(st *step, ins []*Tensor) (*Tensor, error) {
	if len(ins) < 2 || ins[0] == nil || ins[1] == nil {
		return nil, fmt.Errorf("Reshape requires data and shape inputs")
	}
	vals, err := intValues(ins[1])
	if err != nil {
		return nil, err
	}
	allowZero, err := attrInt(st.attrs, "allowzero", 0)
	if err != nil {
		return nil, err
	}
	target := make([]int, len(vals))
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
	return ins[0].view(target)
}

func evalShape(st *step, ins []*Tensor) (*Tensor, error) {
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
	out := &Tensor{DType: Int64, Shape: []int{end - start}, I64: make([]int64, end-start)}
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

func evalSlice(st *step, ins []*Tensor) (*Tensor, error) {
	if len(ins) < 3 || ins[0] == nil || ins[1] == nil || ins[2] == nil {
		return nil, fmt.Errorf("Slice requires data, starts, ends inputs")
	}
	data := ins[0]
	if len(data.Shape) == 0 {
		return nil, fmt.Errorf("Slice input must have rank >= 1")
	}
	starts, err := intValues(ins[1])
	if err != nil {
		return nil, err
	}
	ends, err := intValues(ins[2])
	if err != nil {
		return nil, err
	}
	if len(starts) != len(ends) {
		return nil, fmt.Errorf("Slice starts length %d != ends length %d", len(starts), len(ends))
	}
	var axes, steps []int64
	if len(ins) > 3 && ins[3] != nil {
		axes, err = intValues(ins[3])
		if err != nil {
			return nil, err
		}
	}
	if len(ins) > 4 && ins[4] != nil {
		steps, err = intValues(ins[4])
		if err != nil {
			return nil, err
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
		return nil, fmt.Errorf("Slice parameter length mismatch: starts=%d axes=%d steps=%d", len(starts), len(axes), len(steps))
	}
	rank := len(data.Shape)
	type sliceParam struct {
		start, end, step int
		set              bool
	}
	params := make([]sliceParam, rank)
	seen := make(map[int]bool)
	for i := range starts {
		ax, err := normalizeAxis(axes[i], rank)
		if err != nil {
			return nil, err
		}
		if seen[ax] {
			return nil, fmt.Errorf("Slice duplicate axis %d", ax)
		}
		seen[ax] = true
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
		params[ax] = sliceParam{start: start, end: end, step: int(step), set: true}
	}
	outShape := make([]int, rank)
	for d := 0; d < rank; d++ {
		p := params[d]
		if !p.set {
			outShape[d] = data.Shape[d]
			continue
		}
		if p.start >= p.end {
			outShape[d] = 0
		} else {
			outShape[d] = (p.end - p.start + p.step - 1) / p.step
		}
	}
	out, err := newTensor(data.DType, outShape)
	if err != nil {
		return nil, err
	}
	n := out.Numel()
	if n == 0 {
		return out, nil
	}
	inStrides := contiguousStrides(data.Shape)
	baseOffset := 0
	delta := make([]int, rank)
	for d := 0; d < rank; d++ {
		if params[d].set {
			baseOffset += params[d].start * inStrides[d]
			delta[d] = params[d].step * inStrides[d]
		} else {
			delta[d] = inStrides[d]
		}
	}
	coords := make([]int, rank)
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

func axesFromInputOrAttr(st *step, ins []*Tensor, attrName string) ([]int64, bool, error) {
	if len(ins) > 1 && ins[1] != nil {
		v, err := intValues(ins[1])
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

func evalSqueezeUnsqueeze(st *step, ins []*Tensor, unsqueeze bool) (*Tensor, error) {
	if len(ins) < 1 || ins[0] == nil {
		return nil, fmt.Errorf("%s requires input", st.opType)
	}
	x := ins[0]
	axes, hasAxes, err := axesFromInputOrAttr(st, ins, "axes")
	if err != nil {
		return nil, err
	}
	if unsqueeze {
		if !hasAxes {
			return nil, fmt.Errorf("Unsqueeze requires axes")
		}
		outRank := len(x.Shape) + len(axes)
		insAxes := make([]int, len(axes))
		seen := make(map[int]bool)
		for i, a := range axes {
			ax, err := normalizeInsertAxis(a, outRank)
			if err != nil {
				return nil, err
			}
			if seen[ax] {
				return nil, fmt.Errorf("Unsqueeze duplicate axis %d", ax)
			}
			seen[ax] = true
			insAxes[i] = ax
		}
		sort.Ints(insAxes)
		outShape := make([]int, 0, outRank)
		xi := 0
		ai := 0
		for d := 0; d < outRank; d++ {
			if ai < len(insAxes) && insAxes[ai] == d {
				outShape = append(outShape, 1)
				ai++
			} else {
				if xi >= len(x.Shape) {
					return nil, fmt.Errorf("Unsqueeze axes out of range")
				}
				outShape = append(outShape, x.Shape[xi])
				xi++
			}
		}
		return x.view(outShape)
	}
	// Squeeze
	var axesSorted []int
	if hasAxes {
		seen := make(map[int]bool)
		for _, a := range axes {
			ax, err := normalizeAxis(a, len(x.Shape))
			if err != nil {
				return nil, err
			}
			if seen[ax] {
				return nil, fmt.Errorf("Squeeze duplicate axis %d", ax)
			}
			seen[ax] = true
			if x.Shape[ax] != 1 {
				return nil, fmt.Errorf("Squeeze axis %d has dimension %d != 1", ax, x.Shape[ax])
			}
			axesSorted = append(axesSorted, ax)
		}
	} else {
		for d, dim := range x.Shape {
			if dim == 1 {
				axesSorted = append(axesSorted, d)
			}
		}
	}
	sort.Ints(axesSorted)
	remove := make(map[int]bool, len(axesSorted))
	for _, a := range axesSorted {
		remove[a] = true
	}
	outShape := make([]int, 0, len(x.Shape))
	for d, dim := range x.Shape {
		if !remove[d] {
			outShape = append(outShape, dim)
		}
	}
	return x.view(outShape)
}

func evalFlatten(st *step, ins []*Tensor) (*Tensor, error) {
	if len(ins) < 1 || ins[0] == nil {
		return nil, fmt.Errorf("Flatten requires input")
	}
	x := ins[0]
	axisRaw, err := attrInt(st.attrs, "axis", 1)
	if err != nil {
		return nil, err
	}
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
	return x.view([]int{dim0, dim1})
}

func evalTranspose(st *step, ins []*Tensor) (*Tensor, error) {
	if len(ins) < 1 || ins[0] == nil {
		return nil, fmt.Errorf("Transpose requires input")
	}
	x := ins[0]
	rank := len(x.Shape)
	permRaw, ok, err := attrInts(st.attrs, "perm")
	if err != nil {
		return nil, err
	}
	perm := make([]int, rank)
	if !ok {
		for i := range perm {
			perm[i] = rank - 1 - i
		}
	} else {
		if len(permRaw) != rank {
			return nil, fmt.Errorf("Transpose perm length %d != rank %d", len(permRaw), rank)
		}
		seen := make(map[int]bool)
		for i, p := range permRaw {
			if p < 0 || int(p) >= rank {
				return nil, fmt.Errorf("Transpose perm[%d]=%d out of range", i, p)
			}
			if seen[int(p)] {
				return nil, fmt.Errorf("Transpose duplicate perm axis %d", p)
			}
			seen[int(p)] = true
			perm[i] = int(p)
		}
	}
	outShape := make([]int, rank)
	for i, p := range perm {
		outShape[i] = x.Shape[p]
	}
	out, err := newTensor(x.DType, outShape)
	if err != nil {
		return nil, err
	}
	n := out.Numel()
	if n == 0 {
		return out, nil
	}
	inStrides := contiguousStrides(x.Shape)
	delta := make([]int, rank)
	for i, p := range perm {
		delta[i] = inStrides[p]
	}
	coords := make([]int, rank)
	inOffset := 0
	switch x.DType {
	case Float32:
		for outPos := 0; outPos < n; outPos++ {
			out.F32[outPos] = x.F32[inOffset]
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

func evalReduce(st *step, ins []*Tensor, mean bool) (*Tensor, error) {
	if len(ins) < 1 || ins[0] == nil {
		return nil, fmt.Errorf("%s requires input", st.opType)
	}
	x := ins[0]
	rank := len(x.Shape)
	axesVals, axesProvided, err := axesFromInputOrAttr(st, ins, "axes")
	if err != nil {
		return nil, err
	}
	keepdims, err := attrInt(st.attrs, "keepdims", 1)
	if err != nil {
		return nil, err
	}
	noopEmpty, err := attrInt(st.attrs, "noop_with_empty_axes", 0)
	if err != nil {
		return nil, err
	}
	axes := make([]int, 0, len(axesVals))
	if !axesProvided || len(axesVals) == 0 {
		if axesProvided && len(axesVals) == 0 && noopEmpty != 0 {
			return x.view(x.Shape)
		}
		for d := 0; d < rank; d++ {
			axes = append(axes, d)
		}
	} else {
		seen := make(map[int]bool)
		for _, a := range axesVals {
			ax, err := normalizeAxis(a, rank)
			if err != nil {
				return nil, err
			}
			if seen[ax] {
				return nil, fmt.Errorf("%s duplicate axis %d", st.opType, ax)
			}
			seen[ax] = true
			axes = append(axes, ax)
		}
	}
	reduced := make([]bool, rank)
	for _, a := range axes {
		reduced[a] = true
	}
	outShape := make([]int, 0, rank)
	inDimToOutDim := make([]int, rank)
	for d := 0; d < rank; d++ {
		if reduced[d] {
			inDimToOutDim[d] = -1
			if keepdims != 0 {
				outShape = append(outShape, 1)
			}
		} else {
			inDimToOutDim[d] = len(outShape)
			outShape = append(outShape, x.Shape[d])
		}
	}
	out, err := newTensor(x.DType, outShape)
	if err != nil {
		return nil, err
	}
	outStrides := contiguousStrides(outShape)
	outStrideForDim := make([]int, rank)
	for d := 0; d < rank; d++ {
		if inDimToOutDim[d] >= 0 {
			outStrideForDim[d] = outStrides[inDimToOutDim[d]]
		}
	}
	inN := x.Numel()
	outN := out.Numel()
	if inN == 0 {
		return out, nil
	}
	coords := make([]int, rank)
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
		if mean && outN > 0 {
			var count int
			if outN > 0 {
				count = inN / outN
			}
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

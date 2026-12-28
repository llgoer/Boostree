package onnxrt

import (
	"fmt"
	"math"
)

func advanceOne(coords, shape, stride []int, off int) int {
	for d := len(shape) - 1; d >= 0; d-- {
		coords[d]++
		off += stride[d]
		if coords[d] < shape[d] {
			break
		}
		coords[d] = 0
		off -= stride[d] * shape[d]
	}
	return off
}

func advanceNAry(coords, shape, strides []int, nIns int, offsets []int) {
	rank := len(shape)
	for d := rank - 1; d >= 0; d-- {
		coords[d]++
		for i := 0; i < nIns; i++ {
			offsets[i] += strides[i*rank+d]
		}
		if coords[d] < shape[d] {
			break
		}
		coords[d] = 0
		for i := 0; i < nIns; i++ {
			offsets[i] -= strides[i*rank+d] * shape[d]
		}
	}
}

func evalGelu(w *workspace, st *step, x *Tensor) (*Tensor, error) {
	if x == nil || x.DType != Float32 {
		return nil, fmt.Errorf("Gelu requires float32 input")
	}
	approx, err := attrString(st.attrs, "approximate", "none")
	if err != nil {
		return nil, err
	}
	if approx != "none" && approx != "tanh" {
		return nil, fmt.Errorf("unsupported Gelu approximate %q", approx)
	}
	out, err := w.newTensorUninit(Float32, x.Shape)
	if err != nil {
		return nil, err
	}
	if approx == "none" {
		const invSqrt2 = 1.0 / 1.4142135623730950488016887242096980785696718753769
		for i, v := range x.F32 {
			f := float64(v)
			out.F32[i] = float32(0.5 * f * (1.0 + math.Erf(f*invSqrt2)))
		}
		return out, nil
	}
	const (
		sqrtTwoOverPi = 0.7978845608028654
		geluCoeff     = 0.044715
	)
	for i, v := range x.F32 {
		f := float64(v)
		inner := sqrtTwoOverPi * (f + geluCoeff*f*f*f)
		out.F32[i] = float32(0.5 * f * (1.0 + math.Tanh(inner)))
	}
	return out, nil
}

func softplusF64(x float64) float64 {
	if x > 20 {
		return x
	}
	if x < -20 {
		return math.Exp(x)
	}
	return math.Log1p(math.Exp(x))
}

func evalSoftmax(w *workspace, st *step, ins []*Tensor, logMode bool) (*Tensor, error) {
	if len(ins) < 1 || ins[0] == nil {
		return nil, fmt.Errorf("%s requires input", st.opType)
	}
	x := ins[0]
	if x.DType != Float32 {
		return nil, fmt.Errorf("%s only supports float32, got %s", st.opType, x.DType)
	}
	rank := len(x.Shape)
	if rank == 0 {
		return nil, fmt.Errorf("%s requires rank >= 1 input", st.opType)
	}
	legacy := st.opset > 0 && st.opset < 13
	defaultAxis := int64(-1)
	if legacy {
		defaultAxis = 1
	}
	axisRaw, err := attrInt(st.attrs, "axis", defaultAxis)
	if err != nil {
		return nil, err
	}
	axis, err := normalizeAxis(axisRaw, rank)
	if err != nil {
		return nil, err
	}
	outer := 1
	for _, d := range x.Shape[:axis] {
		outer *= d
	}
	var inner, tail int
	if legacy {
		inner = 1
		for _, d := range x.Shape[axis:] {
			inner *= d
		}
		tail = 1
	} else {
		inner = x.Shape[axis]
		tail = 1
		for _, d := range x.Shape[axis+1:] {
			tail *= d
		}
	}
	out, err := w.newTensorUninit(Float32, x.Shape)
	if err != nil {
		return nil, err
	}
	if outer == 0 || inner == 0 || tail == 0 {
		return out, nil
	}
	for o := 0; o < outer; o++ {
		baseO := o * inner * tail
		for t := 0; t < tail; t++ {
			base := baseO + t
			wmax := x.F32[base]
			for j := 1; j < inner; j++ {
				if v := x.F32[base+j*tail]; v > wmax {
					wmax = v
				}
			}
			var sum float64
			for j := 0; j < inner; j++ {
				sum += math.Exp(float64(x.F32[base+j*tail] - wmax))
			}
			if logMode {
				lse := float32(math.Log(sum)) + wmax
				for j := 0; j < inner; j++ {
					out.F32[base+j*tail] = x.F32[base+j*tail] - lse
				}
			} else {
				inv := float32(1.0 / sum)
				for j := 0; j < inner; j++ {
					out.F32[base+j*tail] = float32(math.Exp(float64(x.F32[base+j*tail]-wmax))) * inv
				}
			}
		}
	}
	return out, nil
}

func evalMinMax(w *workspace, st *step, ins []*Tensor, isMax bool) (*Tensor, error) {
	if len(ins) == 0 {
		return nil, fmt.Errorf("%s requires at least one input", st.opType)
	}
	first := ins[0]
	if first == nil {
		return nil, fmt.Errorf("%s input 0 is nil", st.opType)
	}
	if first.DType != Float32 && first.DType != Int32 && first.DType != Int64 {
		return nil, fmt.Errorf("%s unsupported dtype %s", st.opType, first.DType)
	}
	if len(ins) == 1 {
		return w.view(first, first.Shape)
	}
	outShape := first.Shape
	for i := 1; i < len(ins); i++ {
		t := ins[i]
		if t == nil {
			return nil, fmt.Errorf("%s input %d is nil", st.opType, i)
		}
		if t.DType != first.DType {
			return nil, fmt.Errorf("%s dtype mismatch: input %d is %s, input 0 is %s", st.opType, i, t.DType, first.DType)
		}
		var err error
		outShape, err = w.broadcastShape(outShape, t.Shape)
		if err != nil {
			return nil, err
		}
	}
	out, err := w.newTensorUninit(first.DType, outShape)
	if err != nil {
		return nil, err
	}
	n := out.Numel()
	if n == 0 {
		return out, nil
	}
	rank := len(outShape)
	allStrides := w.allocInts(len(ins) * rank)
	for i, t := range ins {
		st, err := w.broadcastStrides(t.Shape, outShape)
		if err != nil {
			return nil, err
		}
		copy(allStrides[i*rank:(i+1)*rank], st)
	}
	coords := w.allocIntsZero(rank)
	offsets := w.allocIntsZero(len(ins))
	switch first.DType {
	case Float32:
		for pos := 0; pos < n; pos++ {
			best := first.F32[offsets[0]]
			for i := 1; i < len(ins); i++ {
				v := ins[i].F32[offsets[i]]
				if isMax {
					if v > best {
						best = v
					}
				} else if v < best {
					best = v
				}
			}
			out.F32[pos] = best
			if pos+1 == n {
				break
			}
			advanceNAry(coords, outShape, allStrides, len(ins), offsets)
		}
	case Int64:
		for pos := 0; pos < n; pos++ {
			best := first.I64[offsets[0]]
			for i := 1; i < len(ins); i++ {
				v := ins[i].I64[offsets[i]]
				if isMax {
					if v > best {
						best = v
					}
				} else if v < best {
					best = v
				}
			}
			out.I64[pos] = best
			if pos+1 == n {
				break
			}
			advanceNAry(coords, outShape, allStrides, len(ins), offsets)
		}
	case Int32:
		for pos := 0; pos < n; pos++ {
			best := first.I32[offsets[0]]
			for i := 1; i < len(ins); i++ {
				v := ins[i].I32[offsets[i]]
				if isMax {
					if v > best {
						best = v
					}
				} else if v < best {
					best = v
				}
			}
			out.I32[pos] = best
			if pos+1 == n {
				break
			}
			advanceNAry(coords, outShape, allStrides, len(ins), offsets)
		}
	}
	return out, nil
}

func evalLayerNormalization(w *workspace, st *step, ins []*Tensor, outs []*Tensor) error {
	if len(ins) < 2 || ins[0] == nil || ins[1] == nil {
		return fmt.Errorf("LayerNormalization requires X and Scale inputs")
	}
	x, scale := ins[0], ins[1]
	var bias *Tensor
	if len(ins) > 2 && ins[2] != nil {
		bias = ins[2]
	}
	if x.DType != Float32 || scale.DType != Float32 || (bias != nil && bias.DType != Float32) {
		return fmt.Errorf("LayerNormalization only supports float32 inputs")
	}
	rank := len(x.Shape)
	if rank == 0 {
		return fmt.Errorf("LayerNormalization requires rank >= 1 input")
	}
	axisRaw, err := attrInt(st.attrs, "axis", -1)
	if err != nil {
		return err
	}
	axis, err := normalizeAxis(axisRaw, rank)
	if err != nil {
		return err
	}
	if _, err := attrFloat(st.attrs, "epsilon", 1e-5); err != nil {
		return err
	}
	eps, _ := attrFloat(st.attrs, "epsilon", 1e-5)
	normSize := 1
	for _, d := range x.Shape[axis:] {
		normSize *= d
	}
	if scale.Numel() != normSize {
		return fmt.Errorf("LayerNormalization scale has %d elements, want %d", scale.Numel(), normSize)
	}
	if bias != nil && bias.Numel() != normSize {
		return fmt.Errorf("LayerNormalization bias has %d elements, want %d", bias.Numel(), normSize)
	}
	outer := 1
	for _, d := range x.Shape[:axis] {
		outer *= d
	}
	out, err := w.newTensorUninit(Float32, x.Shape)
	if err != nil {
		return err
	}
	var meanT, invT *Tensor
	if len(outs) > 1 {
		if len(outs) != 3 {
			return fmt.Errorf("LayerNormalization supports 1 or 3 outputs, got %d", len(outs))
		}
		statShape := w.allocInts(rank)
		for d := 0; d < rank; d++ {
			if d < axis {
				statShape[d] = x.Shape[d]
			} else {
				statShape[d] = 1
			}
		}
		if meanT, err = w.newTensorUninit(Float32, statShape); err != nil {
			return err
		}
		if invT, err = w.newTensorUninit(Float32, statShape); err != nil {
			return err
		}
	}
	if outer > 0 && normSize > 0 {
		for o := 0; o < outer; o++ {
			base := o * normSize
			var sum float64
			for j := 0; j < normSize; j++ {
				sum += float64(x.F32[base+j])
			}
			mean := float32(sum / float64(normSize))
			var varSum float64
			for j := 0; j < normSize; j++ {
				d := float64(x.F32[base+j]) - float64(mean)
				varSum += d * d
			}
			variance := varSum / float64(normSize)
			inv := float32(1.0 / math.Sqrt(variance+float64(eps)))
			for j := 0; j < normSize; j++ {
				v := (x.F32[base+j] - mean) * inv
				v *= scale.F32[j]
				if bias != nil {
					v += bias.F32[j]
				}
				out.F32[base+j] = v
			}
			if meanT != nil {
				meanT.F32[o] = mean
				invT.F32[o] = inv
			}
		}
	}
	outs[0] = out
	if meanT != nil {
		outs[1] = meanT
		outs[2] = invT
	}
	return nil
}

func evalExpand(w *workspace, st *step, ins []*Tensor) (*Tensor, error) {
	if len(ins) < 2 || ins[0] == nil || ins[1] == nil {
		return nil, fmt.Errorf("Expand requires input and shape inputs")
	}
	x := ins[0]
	switch x.DType {
	case Float32, Int32, Int64:
	default:
		return nil, fmt.Errorf("Expand unsupported dtype %s", x.DType)
	}
	vals, err := w.intValues(ins[1])
	if err != nil {
		return nil, err
	}
	target := w.allocInts(len(vals))
	for i, v := range vals {
		if v < 0 {
			return nil, fmt.Errorf("Expand shape contains negative dim %d", v)
		}
		target[i] = int(v)
	}
	outShape, err := w.broadcastShape(x.Shape, target)
	if err != nil {
		return nil, fmt.Errorf("Expand: %w", err)
	}
	out, err := w.newTensorUninit(x.DType, outShape)
	if err != nil {
		return nil, err
	}
	n := out.Numel()
	if n == 0 {
		return out, nil
	}
	stx, err := w.broadcastStrides(x.Shape, outShape)
	if err != nil {
		return nil, err
	}
	rank := len(outShape)
	coords := w.allocIntsZero(rank)
	srcOff := 0
	switch x.DType {
	case Float32:
		for pos := 0; pos < n; pos++ {
			out.F32[pos] = x.F32[srcOff]
			if pos+1 == n {
				break
			}
			srcOff = advanceOne(coords, outShape, stx, srcOff)
		}
	case Int64:
		for pos := 0; pos < n; pos++ {
			out.I64[pos] = x.I64[srcOff]
			if pos+1 == n {
				break
			}
			srcOff = advanceOne(coords, outShape, stx, srcOff)
		}
	case Int32:
		for pos := 0; pos < n; pos++ {
			out.I32[pos] = x.I32[srcOff]
			if pos+1 == n {
				break
			}
			srcOff = advanceOne(coords, outShape, stx, srcOff)
		}
	}
	return out, nil
}

func evalTile(w *workspace, st *step, ins []*Tensor) (*Tensor, error) {
	if len(ins) < 2 || ins[0] == nil || ins[1] == nil {
		return nil, fmt.Errorf("Tile requires input and repeats inputs")
	}
	x := ins[0]
	switch x.DType {
	case Float32, Int32, Int64:
	default:
		return nil, fmt.Errorf("Tile unsupported dtype %s", x.DType)
	}
	repeats, err := w.intValues(ins[1])
	if err != nil {
		return nil, err
	}
	rank := len(x.Shape)
	if len(repeats) != rank {
		return nil, fmt.Errorf("Tile repeats length %d != input rank %d", len(repeats), rank)
	}
	outShape := w.allocInts(rank)
	for d, r := range repeats {
		if r < 0 {
			return nil, fmt.Errorf("Tile repeat[%d]=%d is negative", d, r)
		}
		outShape[d] = x.Shape[d] * int(r)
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
	coords := w.allocIntsZero(rank)
	for pos := 0; pos < n; pos++ {
		srcOff := 0
		for d := 0; d < rank; d++ {
			dim := x.Shape[d]
			if dim == 0 {
				continue
			}
			srcOff += (coords[d] % dim) * inStrides[d]
		}
		switch x.DType {
		case Float32:
			out.F32[pos] = x.F32[srcOff]
		case Int64:
			out.I64[pos] = x.I64[srcOff]
		case Int32:
			out.I32[pos] = x.I32[srcOff]
		}
		if pos+1 == n {
			break
		}
		for d := rank - 1; d >= 0; d-- {
			coords[d]++
			if coords[d] < outShape[d] {
				break
			}
			coords[d] = 0
		}
	}
	return out, nil
}

func evalGatherElements(w *workspace, st *step, ins []*Tensor) (*Tensor, error) {
	if len(ins) < 2 || ins[0] == nil || ins[1] == nil {
		return nil, fmt.Errorf("GatherElements requires data and indices inputs")
	}
	data, indices := ins[0], ins[1]
	if indices.DType != Int64 && indices.DType != Int32 {
		return nil, fmt.Errorf("GatherElements indices must be int32/int64, got %s", indices.DType)
	}
	if len(data.Shape) != len(indices.Shape) {
		return nil, fmt.Errorf("GatherElements rank mismatch: data rank %d, indices rank %d", len(data.Shape), len(indices.Shape))
	}
	rank := len(data.Shape)
	if rank == 0 {
		return nil, fmt.Errorf("GatherElements requires rank >= 1 inputs")
	}
	axisRaw, err := attrInt(st.attrs, "axis", 0)
	if err != nil {
		return nil, err
	}
	axis, err := normalizeAxis(axisRaw, rank)
	if err != nil {
		return nil, err
	}
	for d := 0; d < rank; d++ {
		if d != axis && indices.Shape[d] > data.Shape[d] {
			return nil, fmt.Errorf("GatherElements indices dim %d is %d, larger than data dim %d", d, indices.Shape[d], data.Shape[d])
		}
	}
	out, err := w.newTensorUninit(data.DType, indices.Shape)
	if err != nil {
		return nil, err
	}
	n := out.Numel()
	if n == 0 {
		return out, nil
	}
	dataStrides := w.contiguousStrides(data.Shape)
	baseStride := w.allocInts(rank)
	for d := 0; d < rank; d++ {
		if d == axis {
			baseStride[d] = 0
		} else {
			baseStride[d] = dataStrides[d]
		}
	}
	coords := w.allocIntsZero(rank)
	baseOff := 0
	dim := data.Shape[axis]
	for pos := 0; pos < n; pos++ {
		var idx int64
		if indices.DType == Int64 {
			idx = indices.I64[pos]
		} else {
			idx = int64(indices.I32[pos])
		}
		if idx < 0 {
			idx += int64(dim)
		}
		if idx < 0 || idx >= int64(dim) {
			return nil, fmt.Errorf("GatherElements index %d out of range [0,%d)", idx, dim)
		}
		srcOff := baseOff + int(idx)*dataStrides[axis]
		switch data.DType {
		case Float32:
			out.F32[pos] = data.F32[srcOff]
		case Int64:
			out.I64[pos] = data.I64[srcOff]
		case Int32:
			out.I32[pos] = data.I32[srcOff]
		}
		if pos+1 == n {
			break
		}
		for d := rank - 1; d >= 0; d-- {
			coords[d]++
			baseOff += baseStride[d]
			if coords[d] < indices.Shape[d] {
				break
			}
			coords[d] = 0
			baseOff -= baseStride[d] * indices.Shape[d]
		}
	}
	return out, nil
}

func splitEvenSizes(dim, n int, dst []int) {
	chunk := (dim + n - 1) / n
	remaining := dim
	for i := 0; i < n; i++ {
		if i == n-1 {
			dst[i] = remaining
			continue
		}
		if chunk > remaining {
			chunk = remaining
		}
		dst[i] = chunk
		remaining -= chunk
	}
}

func evalSplit(w *workspace, st *step, ins []*Tensor, outs []*Tensor) error {
	if len(ins) < 1 || ins[0] == nil {
		return fmt.Errorf("Split requires input")
	}
	x := ins[0]
	if len(x.Shape) == 0 {
		return fmt.Errorf("Split input must have rank >= 1")
	}
	nOut := len(outs)
	if nOut == 0 {
		return fmt.Errorf("Split requires at least one output")
	}
	axisRaw, err := attrInt(st.attrs, "axis", 0)
	if err != nil {
		return err
	}
	axis, err := normalizeAxis(axisRaw, len(x.Shape))
	if err != nil {
		return err
	}
	dim := x.Shape[axis]
	sizes := w.allocInts(nOut)
	var splitVals []int64
	fromInput := false
	if len(ins) > 1 && ins[1] != nil {
		splitVals, err = w.intValues(ins[1])
		if err != nil {
			return err
		}
		fromInput = true
	} else if vals, ok, err := attrInts(st.attrs, "split"); err != nil {
		return err
	} else if ok {
		splitVals = vals
	}
	if a, ok := st.attrs["num_outputs"]; ok && a.HasI {
		if fromInput || len(splitVals) > 0 {
			return fmt.Errorf("Split cannot specify both split and num_outputs")
		}
		if int(a.I) != nOut {
			return fmt.Errorf("Split num_outputs=%d does not match %d outputs", a.I, nOut)
		}
	}
	if len(splitVals) > 0 {
		if len(splitVals) != nOut {
			return fmt.Errorf("Split has %d outputs, split sizes has %d", nOut, len(splitVals))
		}
		sum := 0
		for i, v := range splitVals {
			if v < 0 {
				return fmt.Errorf("Split size[%d]=%d is negative", i, v)
			}
			sizes[i] = int(v)
			sum += int(v)
		}
		if sum != dim {
			return fmt.Errorf("Split sizes sum %d != axis dimension %d", sum, dim)
		}
	} else {
		splitEvenSizes(dim, nOut, sizes)
	}
	outer := 1
	for _, d := range x.Shape[:axis] {
		outer *= d
	}
	inner := 1
	for _, d := range x.Shape[axis+1:] {
		inner *= d
	}
	shape := w.cloneInts(x.Shape)
	offsetAxis := 0
	for i := 0; i < nOut; i++ {
		shape[axis] = sizes[i]
		out, err := w.newTensorUninit(x.DType, shape)
		if err != nil {
			return err
		}
		n := sizes[i] * inner
		if outer > 0 && n > 0 {
			for o := 0; o < outer; o++ {
				src := (o*dim + offsetAxis) * inner
				dst := o * n
				switch x.DType {
				case Float32:
					copy(out.F32[dst:dst+n], x.F32[src:src+n])
				case Int32:
					copy(out.I32[dst:dst+n], x.I32[src:src+n])
				case Int64:
					copy(out.I64[dst:dst+n], x.I64[src:src+n])
				}
			}
		}
		offsetAxis += sizes[i]
		outs[i] = out
	}
	return nil
}

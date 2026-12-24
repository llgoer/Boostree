package onnxrt

import (
	"fmt"
	"math"
)

func contiguousStrides(shape []int) []int {
	if len(shape) == 0 {
		return nil
	}
	st := make([]int, len(shape))
	s := 1
	for i := len(shape) - 1; i >= 0; i-- {
		st[i] = s
		s *= shape[i]
	}
	return st
}

func shapesEqual(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func broadcastShape(a, b []int) ([]int, error) {
	ra, rb := len(a), len(b)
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
			da = a[ia]
		}
		if ib >= 0 {
			db = b[ib]
		}
		switch {
		case da == db:
			out[i] = da
		case da == 1:
			out[i] = db
		case db == 1:
			out[i] = da
		default:
			return nil, fmt.Errorf("broadcast incompatible shapes %v and %v", a, b)
		}
	}
	return out, nil
}

func broadcastStrides(shape, outShape []int) ([]int, error) {
	outRank := len(outShape)
	off := outRank - len(shape)
	if off < 0 {
		return nil, fmt.Errorf("shape %v has higher rank than output %v", shape, outShape)
	}
	base := contiguousStrides(shape)
	st := make([]int, outRank)
	for i := 0; i < outRank; i++ {
		if i < off {
			st[i] = 0
			continue
		}
		sd := shape[i-off]
		od := outShape[i]
		if sd == od {
			st[i] = base[i-off]
		} else if sd == 1 {
			st[i] = 0
		} else {
			return nil, fmt.Errorf("cannot broadcast shape %v to %v", shape, outShape)
		}
	}
	return st, nil
}

func walkBroadcast(outShape, stA, stB []int, fn func(pos, offA, offB int)) {
	n := shapeNumel(outShape)
	if n <= 0 {
		return
	}
	r := len(outShape)
	if r == 0 {
		fn(0, 0, 0)
		return
	}
	coords := make([]int, r)
	offA, offB := 0, 0
	for pos := 0; pos < n; pos++ {
		fn(pos, offA, offB)
		for d := r - 1; d >= 0; d-- {
			coords[d]++
			offA += stA[d]
			offB += stB[d]
			if coords[d] < outShape[d] {
				break
			}
			coords[d] = 0
			offA -= stA[d] * outShape[d]
			offB -= stB[d] * outShape[d]
		}
	}
}

func applyBinaryFloat(op string, a, b float32) float32 {
	switch op {
	case "Add":
		return a + b
	case "Sub":
		return a - b
	case "Mul":
		return a * b
	case "Div":
		return a / b
	case "Pow":
		return float32(math.Pow(float64(a), float64(b)))
	default:
		return 0
	}
}

func evalBinaryElementwise(op string, a, b *Tensor) (*Tensor, error) {
	if a == nil || b == nil {
		return nil, fmt.Errorf("op %s requires two inputs", op)
	}
	if a.DType != b.DType {
		if op == "Pow" && a.DType == Float32 && (b.DType == Int64 || b.DType == Int32) {
			var err error
			b, err = castTensor(b, Float32)
			if err != nil {
				return nil, err
			}
		} else {
			return nil, fmt.Errorf("op %s dtype mismatch: %s vs %s", op, a.DType, b.DType)
		}
	}
	outShape, err := broadcastShape(a.Shape, b.Shape)
	if err != nil {
		return nil, err
	}
	if op == "Pow" && a.DType != Float32 {
		return nil, fmt.Errorf("Pow is only supported for float32 tensors (got %s)", a.DType)
	}
	out, err := newTensor(a.DType, outShape)
	if err != nil {
		return nil, err
	}
	n := out.Numel()
	if n == 0 {
		return out, nil
	}
	sameShape := shapesEqual(a.Shape, b.Shape)
	if sameShape && a.Numel() == n && b.Numel() == n {
		switch a.DType {
		case Float32:
			ad, bd, od := a.F32, b.F32, out.F32
			for i := 0; i < n; i++ {
				od[i] = applyBinaryFloat(op, ad[i], bd[i])
			}
		case Int64:
			ad, bd, od := a.I64, b.I64, out.I64
			for i := 0; i < n; i++ {
				av, bv := ad[i], bd[i]
				var v int64
				switch op {
				case "Add":
					v = av + bv
				case "Sub":
					v = av - bv
				case "Mul":
					v = av * bv
				case "Div":
					if bv == 0 {
						return nil, fmt.Errorf("integer division by zero")
					}
					v = av / bv
				}
				od[i] = v
			}
		case Int32:
			ad, bd, od := a.I32, b.I32, out.I32
			for i := 0; i < n; i++ {
				av, bv := ad[i], bd[i]
				var v int32
				switch op {
				case "Add":
					v = av + bv
				case "Sub":
					v = av - bv
				case "Mul":
					v = av * bv
				case "Div":
					if bv == 0 {
						return nil, fmt.Errorf("integer division by zero")
					}
					v = av / bv
				}
				od[i] = v
			}
		}
		return out, nil
	}
	stA, err := broadcastStrides(a.Shape, outShape)
	if err != nil {
		return nil, err
	}
	stB, err := broadcastStrides(b.Shape, outShape)
	if err != nil {
		return nil, err
	}
	var loopErr error
	switch a.DType {
	case Float32:
		ad, bd, od := a.F32, b.F32, out.F32
		walkBroadcast(outShape, stA, stB, func(pos, oa, ob int) {
			od[pos] = applyBinaryFloat(op, ad[oa], bd[ob])
		})
	case Int64:
		ad, bd, od := a.I64, b.I64, out.I64
		walkBroadcast(outShape, stA, stB, func(pos, oa, ob int) {
			if loopErr != nil {
				return
			}
			av, bv := ad[oa], bd[ob]
			var v int64
			switch op {
			case "Add":
				v = av + bv
			case "Sub":
				v = av - bv
			case "Mul":
				v = av * bv
			case "Div":
				if bv == 0 {
					loopErr = fmt.Errorf("integer division by zero")
					return
				}
				v = av / bv
			}
			od[pos] = v
		})
	case Int32:
		ad, bd, od := a.I32, b.I32, out.I32
		walkBroadcast(outShape, stA, stB, func(pos, oa, ob int) {
			if loopErr != nil {
				return
			}
			av, bv := ad[oa], bd[ob]
			var v int32
			switch op {
			case "Add":
				v = av + bv
			case "Sub":
				v = av - bv
			case "Mul":
				v = av * bv
			case "Div":
				if bv == 0 {
					loopErr = fmt.Errorf("integer division by zero")
					return
				}
				v = av / bv
			}
			od[pos] = v
		})
	}
	return out, loopErr
}

func scalarFloat64(t *Tensor) (float64, error) {
	if t == nil || t.Numel() != 1 {
		return 0, fmt.Errorf("expected scalar tensor, got %d elements", func() int {
			if t == nil {
				return 0
			}
			return t.Numel()
		}())
	}
	switch t.DType {
	case Float32:
		return float64(t.F32[0]), nil
	case Int64:
		return float64(t.I64[0]), nil
	case Int32:
		return float64(t.I32[0]), nil
	default:
		return 0, fmt.Errorf("unsupported scalar dtype %s", t.DType)
	}
}

func scalarInt64(t *Tensor) (int64, error) {
	if t == nil || t.Numel() != 1 {
		return 0, fmt.Errorf("expected scalar tensor")
	}
	switch t.DType {
	case Int64:
		return t.I64[0], nil
	case Int32:
		return int64(t.I32[0]), nil
	case Float32:
		return int64(math.Trunc(float64(t.F32[0]))), nil
	default:
		return 0, fmt.Errorf("unsupported scalar dtype %s", t.DType)
	}
}

func evalClip(st *step, ins []*Tensor) (*Tensor, error) {
	var x *Tensor
	if len(ins) < 1 || ins[0] == nil {
		return nil, fmt.Errorf("Clip requires input")
	}
	x = ins[0]
	var minT, maxT *Tensor
	if len(ins) > 1 && ins[1] != nil {
		minT = ins[1]
	}
	if len(ins) > 2 && ins[2] != nil {
		maxT = ins[2]
	}
	minSet, maxSet := minT != nil, maxT != nil
	var minF, maxF float64
	var minI, maxI int64
	if minT == nil {
		if a, ok := st.attrs["min"]; ok && a.HasF {
			minSet = true
			minF = float64(a.F)
			minI = int64(math.Trunc(minF))
		}
	}
	if maxT == nil {
		if a, ok := st.attrs["max"]; ok && a.HasF {
			maxSet = true
			maxF = float64(a.F)
			maxI = int64(math.Trunc(maxF))
		}
	}
	var err error
	if minT != nil {
		if minT.Numel() != 1 {
			return nil, fmt.Errorf("Clip min must be scalar, got shape %v", minT.Shape)
		}
		minF, err = scalarFloat64(minT)
		if err != nil {
			return nil, err
		}
		minI = int64(math.Trunc(minF))
	}
	if maxT != nil {
		if maxT.Numel() != 1 {
			return nil, fmt.Errorf("Clip max must be scalar, got shape %v", maxT.Shape)
		}
		maxF, err = scalarFloat64(maxT)
		if err != nil {
			return nil, err
		}
		maxI = int64(math.Trunc(maxF))
	}
	if minSet && maxSet && minF > maxF {
		return nil, fmt.Errorf("Clip min %v > max %v", minF, maxF)
	}
	out := &Tensor{DType: x.DType, Shape: append([]int(nil), x.Shape...)}
	n := x.Numel()
	switch x.DType {
	case Float32:
		out.F32 = make([]float32, n)
		for i := 0; i < n; i++ {
			v := x.F32[i]
			if minSet && float64(v) < minF {
				v = float32(minF)
			}
			if maxSet && float64(v) > maxF {
				v = float32(maxF)
			}
			out.F32[i] = v
		}
	case Int64:
		out.I64 = make([]int64, n)
		for i := 0; i < n; i++ {
			v := x.I64[i]
			if minSet && v < minI {
				v = minI
			}
			if maxSet && v > maxI {
				v = maxI
			}
			out.I64[i] = v
		}
	case Int32:
		out.I32 = make([]int32, n)
		for i := 0; i < n; i++ {
			v := int64(x.I32[i])
			if minSet && v < minI {
				v = minI
			}
			if maxSet && v > maxI {
				v = maxI
			}
			out.I32[i] = int32(v)
		}
	default:
		return nil, fmt.Errorf("Clip unsupported dtype %s", x.DType)
	}
	return out, nil
}

func evalUnaryFloat(op string, alpha float32, x *Tensor) (*Tensor, error) {
	if x == nil || x.DType != Float32 {
		return nil, fmt.Errorf("%s requires float32 input", op)
	}
	out := &Tensor{DType: Float32, Shape: append([]int(nil), x.Shape...), F32: make([]float32, x.Numel())}
	switch op {
	case "Relu":
		for i, v := range x.F32 {
			if v < 0 {
				v = 0
			}
			out.F32[i] = v
		}
	case "Sigmoid":
		for i, v := range x.F32 {
			out.F32[i] = sigmoid32(v)
		}
	case "Tanh":
		for i, v := range x.F32 {
			out.F32[i] = float32(math.Tanh(float64(v)))
		}
	case "LeakyRelu":
		for i, v := range x.F32 {
			if v < 0 {
				v = alpha * v
			}
			out.F32[i] = v
		}
	default:
		return nil, fmt.Errorf("unsupported unary op %s", op)
	}
	return out, nil
}

func sigmoid32(v float32) float32 {
	f := float64(v)
	if f >= 0 {
		return float32(1 / (1 + math.Exp(-f)))
	}
	e := math.Exp(f)
	return float32(e / (1 + e))
}

func castTensor(x *Tensor, target DType) (*Tensor, error) {
	if x == nil {
		return nil, fmt.Errorf("Cast requires input")
	}
	if x.DType == target {
		return x.view(x.Shape)
	}
	out := &Tensor{DType: target, Shape: append([]int(nil), x.Shape...)}
	n := x.Numel()
	switch target {
	case Float32:
		out.F32 = make([]float32, n)
		switch x.DType {
		case Int64:
			for i, v := range x.I64 {
				out.F32[i] = float32(v)
			}
		case Int32:
			for i, v := range x.I32 {
				out.F32[i] = float32(v)
			}
		}
	case Int64:
		out.I64 = make([]int64, n)
		switch x.DType {
		case Float32:
			for i, v := range x.F32 {
				out.I64[i] = float32ToInt64(v)
			}
		case Int32:
			for i, v := range x.I32 {
				out.I64[i] = int64(v)
			}
		}
	case Int32:
		out.I32 = make([]int32, n)
		switch x.DType {
		case Float32:
			for i, v := range x.F32 {
				out.I32[i] = int32(float32ToInt64(v))
			}
		case Int64:
			for i, v := range x.I64 {
				out.I32[i] = int32(v)
			}
		}
	}
	return out, nil
}

func float32ToInt64(v float32) int64 {
	f := float64(v)
	if math.IsNaN(f) {
		return 0
	}
	if f >= float64(math.MaxInt64) {
		return math.MaxInt64
	}
	if f <= float64(math.MinInt64) {
		return math.MinInt64
	}
	return int64(math.Trunc(f))
}

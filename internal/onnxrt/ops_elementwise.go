package onnxrt

import (
	"fmt"
	"math"
)

func (w *workspace) contiguousStrides(shape []int) []int {
	if len(shape) == 0 {
		return nil
	}
	st := w.allocInts(len(shape))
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

func (w *workspace) broadcastShape(a, b []int) ([]int, error) {
	ra, rb := len(a), len(b)
	r := ra
	if rb > r {
		r = rb
	}
	if r == 0 {
		return nil, nil
	}
	out := w.allocInts(r)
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

func (w *workspace) broadcastStrides(shape, outShape []int) ([]int, error) {
	outRank := len(outShape)
	off := outRank - len(shape)
	if off < 0 {
		return nil, fmt.Errorf("shape %v has higher rank than output %v", shape, outShape)
	}
	base := w.contiguousStrides(shape)
	st := w.allocInts(outRank)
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

// advanceBroadcast advances row-major coordinates and the corresponding input
// offsets. It returns the updated offsets without allocating.
func advanceBroadcast(coords, shape, stA, stB []int, offA, offB int) (int, int) {
	for d := len(shape) - 1; d >= 0; d-- {
		coords[d]++
		offA += stA[d]
		offB += stB[d]
		if coords[d] < shape[d] {
			break
		}
		coords[d] = 0
		offA -= stA[d] * shape[d]
		offB -= stB[d] * shape[d]
	}
	return offA, offB
}

func binaryFloatKind(op string) uint8 {
	switch op {
	case "Add":
		return 1
	case "Sub":
		return 2
	case "Mul":
		return 3
	case "Div":
		return 4
	case "Pow":
		return 5
	default:
		return 0
	}
}

// evalBinaryFloat32Fast handles the shapes that dominate inference graphs:
// scalar broadcast, same-shape elementwise, and rank-2 data with a trailing
// row vector broadcast. It returns false to fall back to the generic path.
func evalBinaryFloat32Fast(op string, out, a, b []float32, shapeA, shapeB []int, n int) bool {
	kind := binaryFloatKind(op)
	if kind == 0 {
		return false
	}
	na, nb := len(a), len(b)
	if na == 1 && nb == 1 {
		av, bv := a[0], b[0]
		switch kind {
		case 1:
			out[0] = av + bv
		case 2:
			out[0] = av - bv
		case 3:
			out[0] = av * bv
		case 4:
			out[0] = av / bv
		case 5:
			out[0] = float32(math.Pow(float64(av), float64(bv)))
		}
		return true
	}
	if na == 1 {
		av := a[0]
		switch kind {
		case 1:
			for i := 0; i < n; i++ {
				out[i] = av + b[i]
			}
		case 2:
			for i := 0; i < n; i++ {
				out[i] = av - b[i]
			}
		case 3:
			for i := 0; i < n; i++ {
				out[i] = av * b[i]
			}
		case 4:
			for i := 0; i < n; i++ {
				out[i] = av / b[i]
			}
		case 5:
			for i := 0; i < n; i++ {
				out[i] = float32(math.Pow(float64(av), float64(b[i])))
			}
		}
		return true
	}
	if nb == 1 {
		bv := b[0]
		switch kind {
		case 1:
			for i := 0; i < n; i++ {
				out[i] = a[i] + bv
			}
		case 2:
			for i := 0; i < n; i++ {
				out[i] = a[i] - bv
			}
		case 3:
			for i := 0; i < n; i++ {
				out[i] = a[i] * bv
			}
		case 4:
			for i := 0; i < n; i++ {
				out[i] = a[i] / bv
			}
		case 5:
			switch bv {
			case 2:
				// x*x in float32 matches float64 Pow(x, 2) after rounding.
				for i := 0; i < n; i++ {
					out[i] = a[i] * a[i]
				}
			case 1:
				copy(out[:n], a[:n])
			case 0:
				for i := 0; i < n; i++ {
					out[i] = 1
				}
			default:
				for i := 0; i < n; i++ {
					out[i] = float32(math.Pow(float64(a[i]), float64(bv)))
				}
			}
		}
		return true
	}
	if na == n && nb == n && shapesEqual(shapeA, shapeB) {
		switch kind {
		case 1:
			for i := 0; i < n; i++ {
				out[i] = a[i] + b[i]
			}
		case 2:
			for i := 0; i < n; i++ {
				out[i] = a[i] - b[i]
			}
		case 3:
			for i := 0; i < n; i++ {
				out[i] = a[i] * b[i]
			}
		case 4:
			for i := 0; i < n; i++ {
				out[i] = a[i] / b[i]
			}
		case 5:
			for i := 0; i < n; i++ {
				out[i] = float32(math.Pow(float64(a[i]), float64(b[i])))
			}
		}
		return true
	}
	// Rank-2 data with a width vector broadcast ([N,W] op [W] or [1,W]).
	rowVec := func(shape []int, width int) bool {
		if len(shape) == 1 {
			return shape[0] == width
		}
		if len(shape) == 2 {
			return shape[0] == 1 && shape[1] == width
		}
		return false
	}
	if len(shapeA) == 2 && rowVec(shapeB, shapeA[1]) && n == shapeA[0]*shapeA[1] {
		rows, cols := shapeA[0], shapeA[1]
		for r := 0; r < rows; r++ {
			base := r * cols
			switch kind {
			case 1:
				for j := 0; j < cols; j++ {
					out[base+j] = a[base+j] + b[j]
				}
			case 2:
				for j := 0; j < cols; j++ {
					out[base+j] = a[base+j] - b[j]
				}
			case 3:
				for j := 0; j < cols; j++ {
					out[base+j] = a[base+j] * b[j]
				}
			case 4:
				for j := 0; j < cols; j++ {
					out[base+j] = a[base+j] / b[j]
				}
			case 5:
				for j := 0; j < cols; j++ {
					out[base+j] = float32(math.Pow(float64(a[base+j]), float64(b[j])))
				}
			}
		}
		return true
	}
	if len(shapeB) == 2 && rowVec(shapeA, shapeB[1]) && n == shapeB[0]*shapeB[1] {
		rows, cols := shapeB[0], shapeB[1]
		for r := 0; r < rows; r++ {
			base := r * cols
			switch kind {
			case 1:
				for j := 0; j < cols; j++ {
					out[base+j] = a[j] + b[base+j]
				}
			case 2:
				for j := 0; j < cols; j++ {
					out[base+j] = a[j] - b[base+j]
				}
			case 3:
				for j := 0; j < cols; j++ {
					out[base+j] = a[j] * b[base+j]
				}
			case 4:
				for j := 0; j < cols; j++ {
					out[base+j] = a[j] / b[base+j]
				}
			case 5:
				for j := 0; j < cols; j++ {
					out[base+j] = float32(math.Pow(float64(a[j]), float64(b[base+j])))
				}
			}
		}
		return true
	}
	return false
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

func evalBinaryElementwise(w *workspace, op string, a, b *Tensor) (*Tensor, error) {
	if a == nil || b == nil {
		return nil, fmt.Errorf("op %s requires two inputs", op)
	}
	if a.DType != b.DType {
		if op == "Pow" && a.DType == Float32 && (b.DType == Int64 || b.DType == Int32) {
			var err error
			b, err = castTensor(w, b, Float32)
			if err != nil {
				return nil, err
			}
		} else {
			return nil, fmt.Errorf("op %s dtype mismatch: %s vs %s", op, a.DType, b.DType)
		}
	}
	outShape, err := w.broadcastShape(a.Shape, b.Shape)
	if err != nil {
		return nil, err
	}
	if op == "Pow" && a.DType != Float32 {
		return nil, fmt.Errorf("Pow is only supported for float32 tensors (got %s)", a.DType)
	}
	out, err := w.newTensorUninit(a.DType, outShape)
	if err != nil {
		return nil, err
	}
	n := out.Numel()
	if n == 0 {
		return out, nil
	}
	if a.DType == Float32 {
		if evalBinaryFloat32Fast(op, out.F32, a.F32, b.F32, a.Shape, b.Shape, n) {
			return out, nil
		}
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
	stA, err := w.broadcastStrides(a.Shape, outShape)
	if err != nil {
		return nil, err
	}
	stB, err := w.broadcastStrides(b.Shape, outShape)
	if err != nil {
		return nil, err
	}
	coords := w.allocIntsZero(len(outShape))
	oa, ob := 0, 0
	switch a.DType {
	case Float32:
		ad, bd, od := a.F32, b.F32, out.F32
		for pos := 0; pos < n; pos++ {
			od[pos] = applyBinaryFloat(op, ad[oa], bd[ob])
			if pos+1 == n {
				break
			}
			oa, ob = advanceBroadcast(coords, outShape, stA, stB, oa, ob)
		}
	case Int64:
		ad, bd, od := a.I64, b.I64, out.I64
		for pos := 0; pos < n; pos++ {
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
					return nil, fmt.Errorf("integer division by zero")
				}
				v = av / bv
			}
			od[pos] = v
			if pos+1 == n {
				break
			}
			oa, ob = advanceBroadcast(coords, outShape, stA, stB, oa, ob)
		}
	case Int32:
		ad, bd, od := a.I32, b.I32, out.I32
		for pos := 0; pos < n; pos++ {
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
					return nil, fmt.Errorf("integer division by zero")
				}
				v = av / bv
			}
			od[pos] = v
			if pos+1 == n {
				break
			}
			oa, ob = advanceBroadcast(coords, outShape, stA, stB, oa, ob)
		}
	}
	return out, nil
}

func scalarFloat64(t *Tensor) (float64, error) {
	if t == nil || t.Numel() != 1 {
		n := 0
		if t != nil {
			n = t.Numel()
		}
		return 0, fmt.Errorf("expected scalar tensor, got %d elements", n)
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

func evalClip(w *workspace, st *step, ins []*Tensor) (*Tensor, error) {
	if len(ins) < 1 || ins[0] == nil {
		return nil, fmt.Errorf("Clip requires input")
	}
	x := ins[0]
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
	if minT == nil && st.clipMinSet {
		minSet = true
		minF = float64(st.clipMin)
		minI = int64(math.Trunc(minF))
	}
	if maxT == nil && st.clipMaxSet {
		maxSet = true
		maxF = float64(st.clipMax)
		maxI = int64(math.Trunc(maxF))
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
	out, err := w.newTensorUninit(x.DType, x.Shape)
	if err != nil {
		return nil, err
	}
	n := x.Numel()
	switch x.DType {
	case Float32:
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

func evalUnaryFloat(w *workspace, op string, alpha float32, x *Tensor) (*Tensor, error) {
	if x == nil || x.DType != Float32 {
		return nil, fmt.Errorf("%s requires float32 input", op)
	}
	switch op {
	case "Relu", "Sigmoid", "Tanh", "LeakyRelu", "Erf", "HardSwish", "Swish", "Mish", "Softplus":
	default:
		return nil, fmt.Errorf("unsupported unary op %s", op)
	}
	out, err := w.newTensorUninit(Float32, x.Shape)
	if err != nil {
		return nil, err
	}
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
	case "Erf":
		for i, v := range x.F32 {
			out.F32[i] = float32(math.Erf(float64(v)))
		}
	case "HardSwish":
		for i, v := range x.F32 {
			t := v + 3
			if t < 0 {
				t = 0
			} else if t > 6 {
				t = 6
			}
			out.F32[i] = v * t / 6
		}
	case "Swish":
		for i, v := range x.F32 {
			out.F32[i] = v * sigmoid32(v)
		}
	case "Mish":
		for i, v := range x.F32 {
			out.F32[i] = float32(float64(v) * math.Tanh(softplusF64(float64(v))))
		}
	case "Softplus":
		for i, v := range x.F32 {
			out.F32[i] = float32(softplusF64(float64(v)))
		}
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

func castTensor(w *workspace, x *Tensor, target DType) (*Tensor, error) {
	if x == nil {
		return nil, fmt.Errorf("Cast requires input")
	}
	if x.DType == target {
		return w.view(x, x.Shape)
	}
	out, err := w.newTensorUninit(target, x.Shape)
	if err != nil {
		return nil, err
	}
	n := x.Numel()
	switch target {
	case Float32:
		switch x.DType {
		case Int64:
			for i := 0; i < n; i++ {
				out.F32[i] = float32(x.I64[i])
			}
		case Int32:
			for i := 0; i < n; i++ {
				out.F32[i] = float32(x.I32[i])
			}
		}
	case Int64:
		switch x.DType {
		case Float32:
			for i := 0; i < n; i++ {
				out.I64[i] = float32ToInt64(x.F32[i])
			}
		case Int32:
			for i := 0; i < n; i++ {
				out.I64[i] = int64(x.I32[i])
			}
		}
	case Int32:
		switch x.DType {
		case Float32:
			for i := 0; i < n; i++ {
				out.I32[i] = int32(float32ToInt64(x.F32[i]))
			}
		case Int64:
			for i := 0; i < n; i++ {
				out.I32[i] = int32(x.I64[i])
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

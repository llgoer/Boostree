package onnxrt

import (
	"fmt"
	"math"
)

func broadcastMatrixStrides(batchShape, outBatch []int, matrixSize int) ([]int, error) {
	st, err := broadcastStrides(batchShape, outBatch)
	if err != nil {
		return nil, err
	}
	for i := range st {
		st[i] *= matrixSize
	}
	return st, nil
}

func evalMatMul(ins []*Tensor) (*Tensor, error) {
	if len(ins) < 2 || ins[0] == nil || ins[1] == nil {
		return nil, fmt.Errorf("MatMul requires two inputs")
	}
	a, b := ins[0], ins[1]
	if a.DType != Float32 || b.DType != Float32 {
		return nil, fmt.Errorf("MatMul only supports float32 inputs (got %s and %s)", a.DType, b.DType)
	}
	aShape := append([]int(nil), a.Shape...)
	bShape := append([]int(nil), b.Shape...)
	squeezeA, squeezeB := false, false
	if len(aShape) == 1 {
		aShape = []int{1, aShape[0]}
		squeezeA = true
	}
	if len(bShape) == 1 {
		bShape = []int{bShape[0], 1}
		squeezeB = true
	}
	if len(aShape) < 2 || len(bShape) < 2 {
		return nil, fmt.Errorf("MatMul requires rank >= 1 inputs")
	}
	M := aShape[len(aShape)-2]
	K := aShape[len(aShape)-1]
	K2 := bShape[len(bShape)-2]
	N := bShape[len(bShape)-1]
	if K != K2 {
		return nil, fmt.Errorf("MatMul inner dimension mismatch: %d vs %d", K, K2)
	}
	batchA := aShape[:len(aShape)-2]
	batchB := bShape[:len(bShape)-2]
	batchOut, err := broadcastShape(batchA, batchB)
	if err != nil {
		return nil, err
	}
	outShape := make([]int, 0, len(batchOut)+2)
	outShape = append(outShape, batchOut...)
	if !squeezeA {
		outShape = append(outShape, M)
	}
	if !squeezeB {
		outShape = append(outShape, N)
	}
	out, err := newTensor(Float32, outShape)
	if err != nil {
		return nil, err
	}
	if M == 0 || N == 0 {
		return out, nil
	}
	matSize := M * N
	batchCount := shapeNumel(batchOut)
	if batchCount == 0 {
		return out, nil
	}
	stA, err := broadcastMatrixStrides(batchA, batchOut, M*K)
	if err != nil {
		return nil, err
	}
	stB, err := broadcastMatrixStrides(batchB, batchOut, K*N)
	if err != nil {
		return nil, err
	}
	coords := make([]int, len(batchOut))
	offA, offB := 0, 0
	for bi := 0; bi < batchCount; bi++ {
		outBase := bi * matSize
		for m := 0; m < M; m++ {
			aRow := offA + m*K
			for n := 0; n < N; n++ {
				var sum float32
				for k := 0; k < K; k++ {
					sum += a.F32[aRow+k] * b.F32[offB+k*N+n]
				}
				out.F32[outBase+m*N+n] = sum
			}
		}
		if bi+1 == batchCount {
			break
		}
		for d := len(batchOut) - 1; d >= 0; d-- {
			coords[d]++
			offA += stA[d]
			offB += stB[d]
			if coords[d] < batchOut[d] {
				break
			}
			coords[d] = 0
			offA -= stA[d] * batchOut[d]
			offB -= stB[d] * batchOut[d]
		}
	}
	return out, nil
}

func evalGemm(st *step, ins []*Tensor) (*Tensor, error) {
	if len(ins) < 2 || ins[0] == nil || ins[1] == nil {
		return nil, fmt.Errorf("Gemm requires A and B inputs")
	}
	a, b := ins[0], ins[1]
	if a.DType != Float32 || b.DType != Float32 {
		return nil, fmt.Errorf("Gemm only supports float32 inputs")
	}
	alpha, err := attrFloat(st.attrs, "alpha", 1)
	if err != nil {
		return nil, err
	}
	beta, err := attrFloat(st.attrs, "beta", 1)
	if err != nil {
		return nil, err
	}
	transA, err := attrInt(st.attrs, "transA", 0)
	if err != nil {
		return nil, err
	}
	transB, err := attrInt(st.attrs, "transB", 0)
	if err != nil {
		return nil, err
	}
	if len(a.Shape) != 2 || len(b.Shape) != 2 {
		return nil, fmt.Errorf("Gemm requires 2D A and B, got %v and %v", a.Shape, b.Shape)
	}
	M, K := a.Shape[0], a.Shape[1]
	if transA != 0 {
		M, K = a.Shape[1], a.Shape[0]
	}
	K2, N := b.Shape[0], b.Shape[1]
	if transB != 0 {
		K2, N = b.Shape[1], b.Shape[0]
	}
	if K != K2 {
		return nil, fmt.Errorf("Gemm inner dimension mismatch: %d vs %d", K, K2)
	}
	out, err := newTensor(Float32, []int{M, N})
	if err != nil {
		return nil, err
	}
	var c *Tensor
	if len(ins) > 2 && ins[2] != nil {
		c = ins[2]
		if c.DType != Float32 {
			return nil, fmt.Errorf("Gemm C must be float32, got %s", c.DType)
		}
	}
	var cStrides []int
	if c != nil {
		cStrides, err = broadcastStrides(c.Shape, []int{M, N})
		if err != nil {
			return nil, fmt.Errorf("Gemm C shape %v cannot broadcast to [%d,%d]: %w", c.Shape, M, N, err)
		}
	}
	if M == 0 || N == 0 || alpha == 0 && (c == nil || beta == 0) {
		return out, nil
	}
	for m := 0; m < M; m++ {
		for n := 0; n < N; n++ {
			var sum float32
			for k := 0; k < K; k++ {
				var av, bv float32
				if transA != 0 {
					av = a.F32[k*M+m]
				} else {
					av = a.F32[m*K+k]
				}
				if transB != 0 {
					bv = b.F32[n*K+k]
				} else {
					bv = b.F32[k*N+n]
				}
				sum += av * bv
			}
			y := alpha * sum
			if c != nil && beta != 0 {
				cOff := m*cStrides[0] + n*cStrides[1]
				y += beta * c.F32[cOff]
			}
			out.F32[m*N+n] = y
		}
	}
	return out, nil
}

func scalarTruthy(t *Tensor) (bool, error) {
	if t == nil {
		return false, nil
	}
	if t.Numel() != 1 {
		return false, fmt.Errorf("expected scalar boolean tensor, got shape %v", t.Shape)
	}
	switch t.DType {
	case Float32:
		return t.F32[0] != 0, nil
	case Int64:
		return t.I64[0] != 0, nil
	case Int32:
		return t.I32[0] != 0, nil
	default:
		return false, fmt.Errorf("unsupported scalar dtype %s", t.DType)
	}
}

func evalBatchNormalization(st *step, ins []*Tensor, outCount int) ([]*Tensor, error) {
	if len(ins) < 5 || ins[0] == nil || ins[1] == nil || ins[2] == nil || ins[3] == nil || ins[4] == nil {
		return nil, fmt.Errorf("BatchNormalization requires 5 inputs")
	}
	x, scale, bias, mean, variance := ins[0], ins[1], ins[2], ins[3], ins[4]
	for i, t := range []*Tensor{x, scale, bias, mean, variance} {
		if t.DType != Float32 {
			return nil, fmt.Errorf("BatchNormalization input %d must be float32, got %s", i, t.DType)
		}
	}
	if len(x.Shape) < 2 {
		return nil, fmt.Errorf("BatchNormalization input rank must be >= 2, got %v", x.Shape)
	}
	mode, err := attrInt(st.attrs, "training_mode", 0)
	if err != nil {
		return nil, err
	}
	if mode != 0 {
		return nil, fmt.Errorf("BatchNormalization training_mode=%d is not supported (eval inference only)", mode)
	}
	eps, err := attrFloat(st.attrs, "epsilon", 1e-5)
	if err != nil {
		return nil, err
	}
	C := x.Shape[1]
	if scale.Numel() != C || bias.Numel() != C || mean.Numel() != C || variance.Numel() != C {
		return nil, fmt.Errorf("BatchNormalization parameter length mismatch for C=%d (scale=%d bias=%d mean=%d var=%d)",
			C, scale.Numel(), bias.Numel(), mean.Numel(), variance.Numel())
	}
	out, err := newTensor(Float32, x.Shape)
	if err != nil {
		return nil, err
	}
	a := make([]float32, C)
	b := make([]float32, C)
	for c := 0; c < C; c++ {
		den := math.Sqrt(float64(variance.F32[c] + eps))
		ac := float32(float64(scale.F32[c]) / den)
		a[c] = ac
		b[c] = bias.F32[c] - mean.F32[c]*ac
	}
	rows := x.Shape[0]
	inner := 1
	for _, d := range x.Shape[2:] {
		inner *= d
	}
	n := x.Numel()
	if n > 0 && rows > 0 && C > 0 && inner > 0 {
		for r := 0; r < rows; r++ {
			for c := 0; c < C; c++ {
				ac, bc := a[c], b[c]
				base := (r*C + c) * inner
				for j := 0; j < inner; j++ {
					out.F32[base+j] = x.F32[base+j]*ac + bc
				}
			}
		}
	}
	outs := []*Tensor{out}
	if outCount > 1 {
		// Opset 15 defines optional running_mean/running_var outputs. In eval
		// inference they are unchanged inputs.
		if outCount != 3 {
			return nil, fmt.Errorf("BatchNormalization supports 1 or 3 outputs, got %d", outCount)
		}
		outs = append(outs, mean.Clone(), variance.Clone())
	}
	return outs, nil
}

func evalDropout(st *step, ins []*Tensor, outCount int) ([]*Tensor, error) {
	if len(ins) < 1 || ins[0] == nil {
		return nil, fmt.Errorf("Dropout requires input")
	}
	training := false
	if len(ins) > 2 && ins[2] != nil {
		v, err := scalarTruthy(ins[2])
		if err != nil {
			return nil, err
		}
		training = v
	}
	if a, ok := st.attrs["training_mode"]; ok && a.HasI && a.I != 0 {
		training = true
	}
	if training {
		return nil, fmt.Errorf("Dropout training_mode=true is not supported (eval inference only)")
	}
	if outCount > 1 {
		return nil, fmt.Errorf("Dropout mask output is not supported")
	}
	view, err := ins[0].view(ins[0].Shape)
	if err != nil {
		return nil, err
	}
	return []*Tensor{view}, nil
}

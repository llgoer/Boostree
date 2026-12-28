package onnxrt

import (
	"fmt"
	"math"
)

func (w *workspace) broadcastMatrixStrides(batchShape, outBatch []int, matrixSize int) ([]int, error) {
	st, err := w.broadcastStrides(batchShape, outBatch)
	if err != nil {
		return nil, err
	}
	for i := range st {
		st[i] *= matrixSize
	}
	return st, nil
}

func evalMatMul(w *workspace, ins []*Tensor) (*Tensor, error) {
	if len(ins) < 2 || ins[0] == nil || ins[1] == nil {
		return nil, fmt.Errorf("MatMul requires two inputs")
	}
	a, b := ins[0], ins[1]
	if a.DType != Float32 || b.DType != Float32 {
		return nil, fmt.Errorf("MatMul only supports float32 inputs (got %s and %s)", a.DType, b.DType)
	}
	// Common 2D case: k-major accumulation over contiguous B rows.
	if len(a.Shape) == 2 && len(b.Shape) == 2 {
		M, K, N := a.Shape[0], a.Shape[1], b.Shape[1]
		if b.Shape[0] != K {
			return nil, fmt.Errorf("MatMul inner dimension mismatch: %d vs %d", K, b.Shape[0])
		}
		outShape := w.allocInts(2)
		outShape[0], outShape[1] = M, N
		out, err := w.newTensorUninit(Float32, outShape)
		if err != nil {
			return nil, err
		}
		if M == 0 || N == 0 {
			return out, nil
		}
		if K == 0 {
			clear(out.F32)
			return out, nil
		}
		for m := 0; m < M; m++ {
			dst := out.F32[m*N : (m+1)*N]
			clear(dst)
			aRow := a.F32[m*K : (m+1)*K]
			for k := 0; k < K; k++ {
				av := aRow[k]
				bRow := b.F32[k*N : (k+1)*N]
				n := 0
				for ; n+4 <= N; n += 4 {
					dst[n] += av * bRow[n]
					dst[n+1] += av * bRow[n+1]
					dst[n+2] += av * bRow[n+2]
					dst[n+3] += av * bRow[n+3]
				}
				for ; n < N; n++ {
					dst[n] += av * bRow[n]
				}
			}
		}
		return out, nil
	}
	aShape := a.Shape
	bShape := b.Shape
	squeezeA, squeezeB := false, false
	if len(aShape) == 1 {
		sh := w.allocInts(2)
		sh[0], sh[1] = 1, aShape[0]
		aShape = sh
		squeezeA = true
	}
	if len(bShape) == 1 {
		sh := w.allocInts(2)
		sh[0], sh[1] = bShape[0], 1
		bShape = sh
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
	batchOut, err := w.broadcastShape(batchA, batchB)
	if err != nil {
		return nil, err
	}
	outShapeBuf := w.allocInts(len(batchOut) + 2)
	outN := 0
	for _, d := range batchOut {
		outShapeBuf[outN] = d
		outN++
	}
	if !squeezeA {
		outShapeBuf[outN] = M
		outN++
	}
	if !squeezeB {
		outShapeBuf[outN] = N
		outN++
	}
	out, err := w.newTensorUninit(Float32, outShapeBuf[:outN])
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
	stA, err := w.broadcastMatrixStrides(batchA, batchOut, M*K)
	if err != nil {
		return nil, err
	}
	stB, err := w.broadcastMatrixStrides(batchB, batchOut, K*N)
	if err != nil {
		return nil, err
	}
	coords := w.allocIntsZero(len(batchOut))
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
		offA, offB = advanceBroadcast(coords, batchOut, stA, stB, offA, offB)
	}
	return out, nil
}

// evalFusedGemm evaluates Gemm with an optional folded BatchNormalization
// affine transform and unary activation in a single pass.
func evalFusedGemm(w *workspace, st *step, ins []*Tensor) (*Tensor, error) {
	if len(ins) < 2 || ins[0] == nil || ins[1] == nil {
		return nil, fmt.Errorf("Gemm requires A and B inputs")
	}
	a, b := ins[0], ins[1]
	if a.DType != Float32 || b.DType != Float32 {
		return nil, fmt.Errorf("Gemm only supports float32 inputs")
	}
	alpha, beta := st.alpha, st.beta
	transA, transB := st.transA, st.transB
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
	outShape := w.allocInts(2)
	outShape[0], outShape[1] = M, N
	out, err := w.newTensorUninit(Float32, outShape)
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
	// Classify the bias layout up front; avoid per-element broadcast stride
	// allocations for scalar / column-vector / same-shape biases.
	var cScalar float32
	var cVec []float32
	var cStrides []int
	cMode := 0 // 0 none, 1 scalar, 2 column vector, 3 same shape, 4 generic
	if c != nil {
		switch {
		case c.Numel() == 1:
			cMode = 1
			if len(c.F32) > 0 {
				cScalar = c.F32[0]
			}
		case len(c.Shape) == 1 && c.Shape[0] == N:
			cMode = 2
			cVec = c.F32
		case len(c.Shape) == 2 && c.Shape[0] == 1 && c.Shape[1] == N:
			cMode = 2
			cVec = c.F32
		case len(c.Shape) == 2 && c.Shape[0] == M && c.Shape[1] == N:
			cMode = 3
			cVec = c.F32
		default:
			cStrides, err = w.broadcastStrides(c.Shape, outShape)
			if err != nil {
				return nil, fmt.Errorf("Gemm C shape %v cannot broadcast to [%d,%d]: %w", c.Shape, M, N, err)
			}
			cMode = 4
		}
	}
	useBN := st.fusedBN
	if useBN {
		if len(st.precompA) != N || len(st.precompB) != N {
			return nil, fmt.Errorf("fused BatchNormalization parameter length %d/%d does not match Gemm output width %d",
				len(st.precompA), len(st.precompB), N)
		}
	}
	if M == 0 || N == 0 {
		return out, nil
	}
	if alpha == 0 && (c == nil || beta == 0) && !useBN && st.fusedAct == "" {
		clear(out.F32)
		return out, nil
	}
	// Raw product. The usual layout (row-major A, row-major B) accumulates in
	// k-major order over contiguous B rows, preserving the per-output k order.
	// For transB=1 constant weights, a load-time transposed copy takes this
	// same path.
	bData := b.F32
	useBT := false
	if transA == 0 && transB != 0 && len(st.precompBT) == K*N {
		bData = st.precompBT
		useBT = true
	}
	if transA == 0 && (transB == 0 || useBT) {
		for m := 0; m < M; m++ {
			dst := out.F32[m*N : (m+1)*N]
			clear(dst)
			aRow := a.F32[m*K : (m+1)*K]
			for k := 0; k < K; k++ {
				av := aRow[k]
				bRow := bData[k*N : (k+1)*N]
				n := 0
				for ; n+4 <= N; n += 4 {
					dst[n] += av * bRow[n]
					dst[n+1] += av * bRow[n+1]
					dst[n+2] += av * bRow[n+2]
					dst[n+3] += av * bRow[n+3]
				}
				for ; n < N; n++ {
					dst[n] += av * bRow[n]
				}
			}
		}
	} else {
		for m := 0; m < M; m++ {
			for n := 0; n < N; n++ {
				var sum float32
				switch {
				case transA == 0 && transB != 0:
					aRow := a.F32[m*K : (m+1)*K]
					bRow := b.F32[n*K : (n+1)*K]
					for k := 0; k < K; k++ {
						sum += aRow[k] * bRow[k]
					}
				case transA != 0 && transB == 0:
					for k := 0; k < K; k++ {
						sum += a.F32[k*M+m] * b.F32[k*N+n]
					}
				default:
					for k := 0; k < K; k++ {
						sum += a.F32[k*M+m] * b.F32[n*K+k]
					}
				}
				out.F32[m*N+n] = sum
			}
		}
	}
	// Epilogue passes keep the original arithmetic order: alpha, bias, BN, act.
	if alpha != 1 {
		for i := range out.F32 {
			out.F32[i] *= alpha
		}
	}
	if c != nil && beta != 0 {
		switch cMode {
		case 1:
			add := beta * cScalar
			for i := range out.F32 {
				out.F32[i] += add
			}
		case 2:
			for m := 0; m < M; m++ {
				row := out.F32[m*N : (m+1)*N]
				for n := 0; n < N; n++ {
					row[n] += beta * cVec[n]
				}
			}
		case 3:
			for i := range out.F32 {
				out.F32[i] += beta * cVec[i]
			}
		default:
			for m := 0; m < M; m++ {
				row := out.F32[m*N : (m+1)*N]
				for n := 0; n < N; n++ {
					row[n] += beta * c.F32[m*cStrides[0]+n*cStrides[1]]
				}
			}
		}
	}
	if useBN {
		an, bn := st.precompA, st.precompB
		for m := 0; m < M; m++ {
			row := out.F32[m*N : (m+1)*N]
			for n := 0; n < N; n++ {
				row[n] = row[n]*an[n] + bn[n]
			}
		}
	}
	if st.fusedAct != "" {
		applyActF32Slice(st.fusedAct, st.fusedActAlpha, out.F32)
	}
	return out, nil
}

// applyActF32Slice applies a unary activation over a slice, dispatching on the
// activation once instead of per element.
func applyActF32Slice(op string, alpha float32, vals []float32) {
	switch op {
	case "Relu":
		for i, v := range vals {
			if v < 0 {
				vals[i] = 0
			}
		}
	case "Sigmoid":
		for i, v := range vals {
			vals[i] = sigmoid32(v)
		}
	case "Tanh":
		for i, v := range vals {
			vals[i] = float32(math.Tanh(float64(v)))
		}
	case "LeakyRelu":
		for i, v := range vals {
			if v < 0 {
				vals[i] = alpha * v
			}
		}
	case "Erf":
		for i, v := range vals {
			vals[i] = float32(math.Erf(float64(v)))
		}
	case "HardSwish":
		for i, v := range vals {
			t := v + 3
			if t < 0 {
				t = 0
			} else if t > 6 {
				t = 6
			}
			vals[i] = v * t / 6
		}
	case "Swish":
		for i, v := range vals {
			vals[i] = v * sigmoid32(v)
		}
	case "Mish":
		for i, v := range vals {
			vals[i] = float32(float64(v) * math.Tanh(softplusF64(float64(v))))
		}
	case "Softplus":
		for i, v := range vals {
			vals[i] = float32(softplusF64(float64(v)))
		}
	}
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

// precomputeBatchNorm folds constant BatchNormalization parameters into
// precomputed scale/offset vectors at load time (eval inference only).
func precomputeBatchNorm(steps []step, consts []*Tensor) {
	for si := range steps {
		st := &steps[si]
		if st.opType != "BatchNormalization" || len(st.inputs) < 5 {
			continue
		}
		scaleRef, biasRef, meanRef, varRef := st.inputs[1], st.inputs[2], st.inputs[3], st.inputs[4]
		if scaleRef.kind != refConst || biasRef.kind != refConst || meanRef.kind != refConst || varRef.kind != refConst {
			continue
		}
		if scaleRef.idx < 0 || biasRef.idx < 0 || meanRef.idx < 0 || varRef.idx < 0 ||
			scaleRef.idx >= len(consts) || biasRef.idx >= len(consts) || meanRef.idx >= len(consts) || varRef.idx >= len(consts) {
			continue
		}
		scale, bias, mean, variance := consts[scaleRef.idx], consts[biasRef.idx], consts[meanRef.idx], consts[varRef.idx]
		if scale == nil || bias == nil || mean == nil || variance == nil {
			continue
		}
		if scale.DType != Float32 || bias.DType != Float32 || mean.DType != Float32 || variance.DType != Float32 {
			continue
		}
		C := scale.Numel()
		if C <= 0 || bias.Numel() != C || mean.Numel() != C || variance.Numel() != C {
			continue
		}
		if st.trainingMode != 0 {
			continue
		}
		eps := st.epsilon
		a := make([]float32, C)
		b := make([]float32, C)
		for c := 0; c < C; c++ {
			den := math.Sqrt(float64(variance.F32[c] + eps))
			ac := float32(float64(scale.F32[c]) / den)
			a[c] = ac
			b[c] = bias.F32[c] - mean.F32[c]*ac
		}
		st.precompA = a
		st.precompB = b
	}
}

func evalBatchNormalization(w *workspace, st *step, ins []*Tensor, outs []*Tensor) error {
	if len(ins) < 5 || ins[0] == nil || ins[1] == nil || ins[2] == nil || ins[3] == nil || ins[4] == nil {
		return fmt.Errorf("BatchNormalization requires 5 inputs")
	}
	x, scale, bias, mean, variance := ins[0], ins[1], ins[2], ins[3], ins[4]
	params := [5]*Tensor{x, scale, bias, mean, variance}
	for i := range params {
		if params[i].DType != Float32 {
			return fmt.Errorf("BatchNormalization input %d must be float32, got %s", i, params[i].DType)
		}
	}
	if len(x.Shape) < 2 {
		return fmt.Errorf("BatchNormalization input rank must be >= 2, got %v", x.Shape)
	}
	if st.trainingMode != 0 {
		return fmt.Errorf("BatchNormalization training_mode=%d is not supported (eval inference only)", st.trainingMode)
	}
	eps := st.epsilon
	C := x.Shape[1]
	if scale.Numel() != C || bias.Numel() != C || mean.Numel() != C || variance.Numel() != C {
		return fmt.Errorf("BatchNormalization parameter length mismatch for C=%d (scale=%d bias=%d mean=%d var=%d)",
			C, scale.Numel(), bias.Numel(), mean.Numel(), variance.Numel())
	}
	out, err := w.newTensorUninit(Float32, x.Shape)
	if err != nil {
		return err
	}
	var a, b []float32
	if len(st.precompA) == C && len(st.precompB) == C {
		a, b = st.precompA, st.precompB
	} else {
		a = w.allocF32Raw(C)
		b = w.allocF32Raw(C)
		for c := 0; c < C; c++ {
			den := math.Sqrt(float64(variance.F32[c] + eps))
			ac := float32(float64(scale.F32[c]) / den)
			a[c] = ac
			b[c] = bias.F32[c] - mean.F32[c]*ac
		}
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
	outs[0] = out
	if len(outs) > 1 {
		// Opset 15 defines optional running_mean/running_var outputs. In eval
		// inference they are unchanged inputs.
		if len(outs) != 3 {
			return fmt.Errorf("BatchNormalization supports 1 or 3 outputs, got %d", len(outs))
		}
		if outs[1], err = w.cloneTensor(mean); err != nil {
			return err
		}
		if outs[2], err = w.cloneTensor(variance); err != nil {
			return err
		}
	}
	return nil
}

func evalDropout(w *workspace, st *step, ins []*Tensor, outCount int) (*Tensor, error) {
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
	if st.trainingMode != 0 {
		training = true
	}
	if training {
		return nil, fmt.Errorf("Dropout training_mode=true is not supported (eval inference only)")
	}
	if outCount > 1 {
		return nil, fmt.Errorf("Dropout mask output is not supported")
	}
	return w.view(ins[0], ins[0].Shape)
}

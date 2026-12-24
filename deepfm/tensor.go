// Package deepfm provides pure-Go inference for ONNX DeepFM models exported
// from common training pipelines.
package deepfm

import (
	"fmt"

	"github.com/llgoer/boostree/internal/onnxrt"
)

// DType is the element type of a public tensor.
type DType uint8

const (
	Float32 DType = iota + 1
	Int32
	Int64
)

func (d DType) String() string {
	switch d {
	case Float32:
		return "float32"
	case Int32:
		return "int32"
	case Int64:
		return "int64"
	default:
		return "unknown"
	}
}

// Tensor is a contiguous row-major input tensor. Data slices are borrowed from
// the caller; the caller must not mutate them while prediction is running.
type Tensor struct {
	DType DType
	Shape []int
	F32   []float32
	I32   []int32
	I64   []int64
}

func makeShape(shape []int, dataLen int) []int {
	if len(shape) == 0 {
		return []int{dataLen}
	}
	return append([]int(nil), shape...)
}

// Float32Tensor constructs a float32 tensor view.
func Float32Tensor(data []float32, shape ...int) Tensor {
	return Tensor{DType: Float32, Shape: makeShape(shape, len(data)), F32: data}
}

// Int32Tensor constructs an int32 tensor view.
func Int32Tensor(data []int32, shape ...int) Tensor {
	return Tensor{DType: Int32, Shape: makeShape(shape, len(data)), I32: data}
}

// Int64Tensor constructs an int64 tensor view.
func Int64Tensor(data []int64, shape ...int) Tensor {
	return Tensor{DType: Int64, Shape: makeShape(shape, len(data)), I64: data}
}

// Numel returns the number of elements implied by Shape, or -1 for an invalid
// shape.
func (t Tensor) Numel() int {
	if len(t.Shape) == 0 {
		return 1
	}
	n := 1
	for _, d := range t.Shape {
		if d < 0 {
			return -1
		}
		if d == 0 {
			return 0
		}
		n *= d
	}
	return n
}

func toInternalDType(d DType) (onnxrt.DType, error) {
	switch d {
	case Float32:
		return onnxrt.Float32, nil
	case Int32:
		return onnxrt.Int32, nil
	case Int64:
		return onnxrt.Int64, nil
	default:
		return 0, fmt.Errorf("unsupported tensor dtype %d", d)
	}
}

func fromInternalDType(d onnxrt.DType) DType {
	switch d {
	case onnxrt.Float32:
		return Float32
	case onnxrt.Int32:
		return Int32
	case onnxrt.Int64:
		return Int64
	default:
		return 0
	}
}

func toInternalTensor(t Tensor) (*onnxrt.Tensor, error) {
	d, err := toInternalDType(t.DType)
	if err != nil {
		return nil, err
	}
	out := &onnxrt.Tensor{
		DType: d,
		Shape: append([]int(nil), t.Shape...),
	}
	switch d {
	case onnxrt.Float32:
		out.F32 = t.F32
	case onnxrt.Int32:
		out.I32 = t.I32
	case onnxrt.Int64:
		out.I64 = t.I64
	}
	return out, nil
}

func toInternalFeeds(feeds []Tensor) ([]*onnxrt.Tensor, error) {
	out := make([]*onnxrt.Tensor, len(feeds))
	for i := range feeds {
		t, err := toInternalTensor(feeds[i])
		if err != nil {
			return nil, fmt.Errorf("input %d: %w", i, err)
		}
		out[i] = t
	}
	return out, nil
}

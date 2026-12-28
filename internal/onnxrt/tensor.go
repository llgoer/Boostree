package onnxrt

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/llgoer/boostree/internal/onnxproto"
)

// DType is the internal tensor element type supported by the ONNX subset.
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

// Tensor is a contiguous row-major tensor.
type Tensor struct {
	DType DType
	Shape []int
	F32   []float32
	I32   []int32
	I64   []int64

	// Inline shape storage reused when a workspace tensor header is reused,
	// avoiding arena allocation for the common ranks (<= 4).
	shapeSmall [4]int
	shapeAlloc []int

	// Cached element count for workspace-produced tensors.
	cachedNumel int
	numelValid  bool
}

func shapeNumel(shape []int) int {
	if len(shape) == 0 {
		return 1
	}
	n := 1
	for _, d := range shape {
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

func (t *Tensor) Numel() int {
	if t.numelValid {
		return t.cachedNumel
	}
	return shapeNumel(t.Shape)
}

func (t *Tensor) Clone() *Tensor {
	if t == nil {
		return nil
	}
	out := &Tensor{DType: t.DType, Shape: append([]int(nil), t.Shape...)}
	switch t.DType {
	case Float32:
		out.F32 = append([]float32(nil), t.F32...)
	case Int32:
		out.I32 = append([]int32(nil), t.I32...)
	case Int64:
		out.I64 = append([]int64(nil), t.I64...)
	}
	return out
}

func newTensor(dtype DType, shape []int) (*Tensor, error) {
	if shapeNumel(shape) < 0 {
		return nil, fmt.Errorf("invalid tensor shape %v", shape)
	}
	t := &Tensor{DType: dtype, Shape: append([]int(nil), shape...)}
	n := t.Numel()
	switch dtype {
	case Float32:
		t.F32 = make([]float32, n)
	case Int32:
		t.I32 = make([]int32, n)
	case Int64:
		t.I64 = make([]int64, n)
	default:
		return nil, fmt.Errorf("unsupported tensor dtype %d", dtype)
	}
	return t, nil
}

func sameDType(a, b DType) bool { return a == b }

func (t *Tensor) view(shape []int) (*Tensor, error) {
	if shapeNumel(shape) != t.Numel() {
		return nil, fmt.Errorf("reshape element count mismatch: shape %v has %d elements, input has %d", shape, shapeNumel(shape), t.Numel())
	}
	out := &Tensor{DType: t.DType, Shape: append([]int(nil), shape...)}
	switch t.DType {
	case Float32:
		out.F32 = t.F32
	case Int32:
		out.I32 = t.I32
	case Int64:
		out.I64 = t.I64
	}
	return out, nil
}

func decodeProtoTensor(pt onnxproto.Tensor, name string) (*Tensor, error) {
	if pt.ExternalData || pt.DataLocation != 0 {
		return nil, fmt.Errorf("external data tensor %q is not supported", name)
	}
	shape := make([]int, len(pt.Dims))
	for i, d := range pt.Dims {
		if d < 0 {
			return nil, fmt.Errorf("tensor %q has negative dimension %d", name, d)
		}
		shape[i] = int(d)
	}
	need := shapeNumel(shape)
	if need < 0 {
		return nil, fmt.Errorf("tensor %q has invalid shape %v", name, shape)
	}
	raw := pt.RawData
	requireLen := func(dataLen int) error {
		if dataLen != need {
			return fmt.Errorf("tensor %q has %d elements, shape %v requires %d", name, dataLen, shape, need)
		}
		return nil
	}
	switch pt.DataType {
	case onnxproto.DataTypeFloat:
		out := make([]float32, 0, need)
		if len(pt.FloatData) > 0 {
			out = append(out, pt.FloatData...)
		} else if len(raw) > 0 {
			if len(raw)%4 != 0 {
				return nil, fmt.Errorf("tensor %q float raw_data length %d is not a multiple of 4", name, len(raw))
			}
			for i := 0; i < len(raw); i += 4 {
				out = append(out, math.Float32frombits(binary.LittleEndian.Uint32(raw[i:])))
			}
		}
		if err := requireLen(len(out)); err != nil {
			return nil, err
		}
		return &Tensor{DType: Float32, Shape: shape, F32: out}, nil
	case onnxproto.DataTypeDouble:
		out := make([]float32, 0, need)
		if len(pt.DoubleData) > 0 {
			for _, v := range pt.DoubleData {
				out = append(out, float32(v))
			}
		} else if len(raw) > 0 {
			if len(raw)%8 != 0 {
				return nil, fmt.Errorf("tensor %q double raw_data length %d is not a multiple of 8", name, len(raw))
			}
			for i := 0; i < len(raw); i += 8 {
				out = append(out, float32(math.Float64frombits(binary.LittleEndian.Uint64(raw[i:]))))
			}
		}
		if err := requireLen(len(out)); err != nil {
			return nil, err
		}
		return &Tensor{DType: Float32, Shape: shape, F32: out}, nil
	case onnxproto.DataTypeInt64:
		out := make([]int64, 0, need)
		if len(pt.Int64Data) > 0 {
			out = append(out, pt.Int64Data...)
		} else if len(raw) > 0 {
			if len(raw)%8 != 0 {
				return nil, fmt.Errorf("tensor %q int64 raw_data length %d is not a multiple of 8", name, len(raw))
			}
			for i := 0; i < len(raw); i += 8 {
				out = append(out, int64(binary.LittleEndian.Uint64(raw[i:])))
			}
		}
		if err := requireLen(len(out)); err != nil {
			return nil, err
		}
		return &Tensor{DType: Int64, Shape: shape, I64: out}, nil
	case onnxproto.DataTypeUint64:
		out := make([]int64, 0, need)
		if len(pt.Uint64Data) > 0 {
			out = append(out, pt.Uint64Data...)
		} else if len(raw) > 0 {
			if len(raw)%8 != 0 {
				return nil, fmt.Errorf("tensor %q uint64 raw_data length %d is not a multiple of 8", name, len(raw))
			}
			for i := 0; i < len(raw); i += 8 {
				out = append(out, int64(binary.LittleEndian.Uint64(raw[i:])))
			}
		}
		if err := requireLen(len(out)); err != nil {
			return nil, err
		}
		return &Tensor{DType: Int64, Shape: shape, I64: out}, nil
	case onnxproto.DataTypeInt32:
		out := make([]int32, 0, need)
		if len(pt.Int32Data) > 0 {
			for _, v := range pt.Int32Data {
				out = append(out, int32(v))
			}
		} else if len(raw) > 0 {
			if len(raw)%4 != 0 {
				return nil, fmt.Errorf("tensor %q int32 raw_data length %d is not a multiple of 4", name, len(raw))
			}
			for i := 0; i < len(raw); i += 4 {
				out = append(out, int32(binary.LittleEndian.Uint32(raw[i:])))
			}
		}
		if err := requireLen(len(out)); err != nil {
			return nil, err
		}
		return &Tensor{DType: Int32, Shape: shape, I32: out}, nil
	case onnxproto.DataTypeUint8, onnxproto.DataTypeInt8, onnxproto.DataTypeUint16, onnxproto.DataTypeInt16, onnxproto.DataTypeBool:
		out := make([]int32, 0, need)
		if len(pt.Int32Data) > 0 {
			for _, v := range pt.Int32Data {
				out = append(out, int32(v))
			}
			if err := requireLen(len(out)); err != nil {
				return nil, err
			}
		} else if len(raw) > 0 {
			switch pt.DataType {
			case onnxproto.DataTypeUint8, onnxproto.DataTypeBool:
				for _, b := range raw {
					if pt.DataType == onnxproto.DataTypeBool && b != 0 {
						b = 1
					}
					out = append(out, int32(b))
				}
			case onnxproto.DataTypeInt8:
				for _, b := range raw {
					out = append(out, int32(int8(b)))
				}
			case onnxproto.DataTypeUint16:
				if len(raw)%2 != 0 {
					return nil, fmt.Errorf("tensor %q uint16 raw_data length %d is invalid", name, len(raw))
				}
				for i := 0; i < len(raw); i += 2 {
					out = append(out, int32(binary.LittleEndian.Uint16(raw[i:])))
				}
			case onnxproto.DataTypeInt16:
				if len(raw)%2 != 0 {
					return nil, fmt.Errorf("tensor %q int16 raw_data length %d is invalid", name, len(raw))
				}
				for i := 0; i < len(raw); i += 2 {
					out = append(out, int32(int16(binary.LittleEndian.Uint16(raw[i:]))))
				}
			}
			if err := requireLen(len(out)); err != nil {
				return nil, err
			}
		} else if err := requireLen(0); err != nil {
			return nil, err
		}
		return &Tensor{DType: Int32, Shape: shape, I32: out}, nil
	case onnxproto.DataTypeUint32:
		out := make([]int64, 0, need)
		if len(pt.Uint64Data) > 0 {
			out = append(out, pt.Uint64Data...)
		} else if len(raw) > 0 {
			if len(raw)%4 != 0 {
				return nil, fmt.Errorf("tensor %q uint32 raw_data length %d is invalid", name, len(raw))
			}
			for i := 0; i < len(raw); i += 4 {
				out = append(out, int64(binary.LittleEndian.Uint32(raw[i:])))
			}
		}
		if err := requireLen(len(out)); err != nil {
			return nil, err
		}
		return &Tensor{DType: Int64, Shape: shape, I64: out}, nil
	default:
		return nil, fmt.Errorf("tensor %q has unsupported ONNX data_type %d", name, pt.DataType)
	}
}

func elemTypeToDType(elem int32) (DType, error) {
	switch elem {
	case onnxproto.DataTypeFloat, onnxproto.DataTypeDouble:
		return Float32, nil
	case onnxproto.DataTypeInt32,
		onnxproto.DataTypeUint8, onnxproto.DataTypeInt8,
		onnxproto.DataTypeUint16, onnxproto.DataTypeInt16:
		return Int32, nil
	case onnxproto.DataTypeInt64, onnxproto.DataTypeUint64, onnxproto.DataTypeUint32:
		return Int64, nil
	default:
		return 0, fmt.Errorf("unsupported ONNX element type %d", elem)
	}
}

func dtypeSize(d DType) int {
	switch d {
	case Float32:
		return 4
	case Int32:
		return 4
	case Int64:
		return 8
	default:
		return 0
	}
}

func cloneIntSlice(s []int) []int {
	if s == nil {
		return nil
	}
	return append([]int(nil), s...)
}

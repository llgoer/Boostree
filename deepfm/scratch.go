package deepfm

import (
	"fmt"
	"sync"

	"github.com/llgoer/boostree/internal/onnxrt"
)

const (
	maxScratchInputs = 8
	maxScratchRank   = 8
)

// feedScratch converts public input tensors into onnxrt tensors without
// allocating. Shapes are borrowed from the caller; only unbatched PredictOne
// shapes are materialized in the embedded shape buffers.
type feedScratch struct {
	tensors [maxScratchInputs]onnxrt.Tensor
	ptrs    [maxScratchInputs]*onnxrt.Tensor
	shapes  [maxScratchInputs][maxScratchRank]int
}

var feedScratchPool = sync.Pool{
	New: func() any { return &feedScratch{} },
}

func (s *feedScratch) tensorFromPublic(dst *onnxrt.Tensor, d onnxrt.DType, shape []int, f Tensor) {
	*dst = onnxrt.Tensor{DType: d, Shape: shape}
	switch d {
	case onnxrt.Float32:
		dst.F32 = f.F32
	case onnxrt.Int32:
		dst.I32 = f.I32
	case onnxrt.Int64:
		dst.I64 = f.I64
	}
}

// convert builds onnxrt feeds from public tensors. It returns a slice backed by
// s.ptrs when len(feeds) <= maxScratchInputs, otherwise it falls back to an
// allocating conversion.
func (s *feedScratch) convert(feeds []Tensor) ([]*onnxrt.Tensor, error) {
	if len(feeds) > maxScratchInputs {
		return toInternalFeeds(feeds)
	}
	ptrs := s.ptrs[:len(feeds)]
	for i := range feeds {
		f := feeds[i]
		d, err := toInternalDType(f.DType)
		if err != nil {
			return nil, fmt.Errorf("input %d: %w", i, err)
		}
		t := &s.tensors[i]
		s.tensorFromPublic(t, d, f.Shape, f)
		ptrs[i] = t
	}
	return ptrs, nil
}

// convertOne normalizes single-row feeds (batched [1,...] or unbatched [...])
// against the model's cached input metadata without allocating.
func (s *feedScratch) convertOne(m *Model, feeds []Tensor) ([]*onnxrt.Tensor, error) {
	infos := m.inputMeta
	if len(feeds) != len(infos) {
		return nil, fmt.Errorf("input count mismatch: model expects %d inputs, got %d", len(infos), len(feeds))
	}
	if len(feeds) > maxScratchInputs {
		return nil, fmt.Errorf("input count mismatch: model expects %d inputs, got %d", len(infos), len(feeds))
	}
	ptrs := s.ptrs[:len(feeds)]
	for i := range feeds {
		f := feeds[i]
		info := infos[i]
		nf := f
		if info.HasShape && len(info.Shape) > 0 {
			switch {
			case len(f.Shape) == len(info.Shape):
				if f.Shape[0] != 1 {
					return nil, fmt.Errorf("PredictOne requires batch size 1 for input %q, got shape %v", info.Name, f.Shape)
				}
			case len(f.Shape) == len(info.Shape)-1:
				for d := 0; d < len(f.Shape); d++ {
					want := info.Shape[d+1]
					if want >= 0 && f.Shape[d] != want {
						return nil, fmt.Errorf("input %q shape %v does not match expected non-batch dims %v", info.Name, f.Shape, info.Shape[1:])
					}
				}
				newRank := len(f.Shape) + 1
				var newShape []int
				if newRank <= maxScratchRank {
					newShape = s.shapes[i][:newRank]
				} else {
					newShape = make([]int, newRank)
				}
				newShape[0] = 1
				copy(newShape[1:], f.Shape)
				nf.Shape = newShape
			default:
				return nil, fmt.Errorf("PredictOne input %q shape %v rank does not match expected %v", info.Name, f.Shape, info.Shape)
			}
		}
		d, err := toInternalDType(nf.DType)
		if err != nil {
			return nil, fmt.Errorf("input %d: %w", i, err)
		}
		t := &s.tensors[i]
		s.tensorFromPublic(t, d, nf.Shape, nf)
		ptrs[i] = t
	}
	return ptrs, nil
}

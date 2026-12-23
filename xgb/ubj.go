package xgb

import (
	"encoding/binary"
	"fmt"
	"math"
)

// parseUBJ parses the subset of UBJSON emitted and read by XGBoost
// (src/common/json.cc). XGBoost uses big-endian primitives, object keys
// encoded as 'L' + int64 length + bytes, length-optimized arrays
// ('[' + '#' + 'L' + count + values) and typed arrays
// ('[' + '$' + type + '#' + 'L' + count + payload).
func parseUBJ(data []byte) (any, error) {
	r := &ubjReader{data: data}
	v, err := r.parseValue()
	if err != nil {
		return nil, err
	}
	for r.pos < len(r.data) {
		c := r.data[r.pos]
		if c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == 0 {
			r.pos++
			continue
		}
		return nil, fmt.Errorf("trailing UBJSON data at offset %d", r.pos)
	}
	return v, nil
}

type ubjReader struct {
	data []byte
	pos  int
}

func (r *ubjReader) readByte() (byte, error) {
	if r.pos >= len(r.data) {
		return 0, fmt.Errorf("unexpected end of UBJSON data")
	}
	b := r.data[r.pos]
	r.pos++
	return b, nil
}

func (r *ubjReader) peekByte() (byte, error) {
	if r.pos >= len(r.data) {
		return 0, fmt.Errorf("unexpected end of UBJSON data")
	}
	return r.data[r.pos], nil
}

func (r *ubjReader) expectByte(want byte) error {
	got, err := r.readByte()
	if err != nil {
		return err
	}
	if got != want {
		return fmt.Errorf("unexpected UBJSON marker %q (want %q) at offset %d", got, want, r.pos-1)
	}
	return nil
}

func (r *ubjReader) readN(n int) ([]byte, error) {
	if n < 0 || r.pos+n > len(r.data) {
		return nil, fmt.Errorf("truncated UBJSON data (need %d bytes at offset %d)", n, r.pos)
	}
	b := r.data[r.pos : r.pos+n]
	r.pos += n
	return b, nil
}

func (r *ubjReader) readStringBody() (string, error) {
	if err := r.expectByte('L'); err != nil {
		return "", err
	}
	b, err := r.readN(8)
	if err != nil {
		return "", err
	}
	n := int64(binary.BigEndian.Uint64(b))
	if n < 0 || n > int64(len(r.data)-r.pos) {
		return "", fmt.Errorf("invalid UBJSON string length %d at offset %d", n, r.pos)
	}
	raw, err := r.readN(int(n))
	if err != nil {
		return "", err
	}
	return string(raw), nil
}

func (r *ubjReader) parseValue() (any, error) {
	c, err := r.readByte()
	if err != nil {
		return nil, err
	}
	switch c {
	case '{':
		return r.parseObject()
	case '[':
		return r.parseArray()
	case 'Z':
		return nil, nil
	case 'T':
		return true, nil
	case 'F':
		return false, nil
	case 'd':
		b, err := r.readN(4)
		if err != nil {
			return nil, err
		}
		return math.Float32frombits(binary.BigEndian.Uint32(b)), nil
	case 'D':
		b, err := r.readN(8)
		if err != nil {
			return nil, err
		}
		return math.Float64frombits(binary.BigEndian.Uint64(b)), nil
	case 'S':
		return r.readStringBody()
	case 'i':
		b, err := r.readN(1)
		if err != nil {
			return nil, err
		}
		return int32(int8(b[0])), nil
	case 'U':
		b, err := r.readN(1)
		if err != nil {
			return nil, err
		}
		return int32(b[0]), nil
	case 'I':
		b, err := r.readN(2)
		if err != nil {
			return nil, err
		}
		return int32(int16(binary.BigEndian.Uint16(b))), nil
	case 'l':
		b, err := r.readN(4)
		if err != nil {
			return nil, err
		}
		return int32(binary.BigEndian.Uint32(b)), nil
	case 'L':
		b, err := r.readN(8)
		if err != nil {
			return nil, err
		}
		return int64(binary.BigEndian.Uint64(b)), nil
	case 'C':
		b, err := r.readN(1)
		if err != nil {
			return nil, err
		}
		return int32(b[0]), nil
	case 'H':
		return nil, fmt.Errorf("UBJSON high-precision numbers are not supported by XGBoost")
	default:
		return nil, fmt.Errorf("unknown UBJSON marker %q (0x%02x) at offset %d", c, c, r.pos-1)
	}
}

func (r *ubjReader) parseObject() (map[string]any, error) {
	obj := make(map[string]any)
	for {
		c, err := r.peekByte()
		if err != nil {
			return nil, err
		}
		if c == '}' {
			r.pos++
			return obj, nil
		}
		key, err := r.readStringBody()
		if err != nil {
			return nil, err
		}
		val, err := r.parseValue()
		if err != nil {
			return nil, err
		}
		obj[key] = val
	}
}

func (r *ubjReader) parseArray() (any, error) {
	c, err := r.peekByte()
	if err != nil {
		return nil, err
	}
	if c == '$' {
		r.pos++ // '$'
		typ, err := r.readByte()
		if err != nil {
			return nil, err
		}
		if err := r.expectByte('#'); err != nil {
			return nil, err
		}
		if err := r.expectByte('L'); err != nil {
			return nil, err
		}
		nb, err := r.readN(8)
		if err != nil {
			return nil, err
		}
		n := int64(binary.BigEndian.Uint64(nb))
		if n < 0 {
			return nil, fmt.Errorf("negative UBJSON typed array length")
		}
		v, err := r.readTypedArray(typ, int(n))
		if err != nil {
			return nil, err
		}
		// XGBoost's writer omits the closing ']' after typed arrays; accept
		// standard UBJSON inputs that include it.
		if c2, err := r.peekByte(); err == nil && c2 == ']' {
			r.pos++
		}
		return v, nil
	}
	if c == '#' {
		r.pos++ // '#'
		if err := r.expectByte('L'); err != nil {
			return nil, err
		}
		nb, err := r.readN(8)
		if err != nil {
			return nil, err
		}
		n := int64(binary.BigEndian.Uint64(nb))
		if n < 0 || n > int64(len(r.data)-r.pos) {
			return nil, fmt.Errorf("invalid UBJSON array length %d", n)
		}
		out := make([]any, int(n))
		for i := range out {
			v, err := r.parseValue()
			if err != nil {
				return nil, err
			}
			out[i] = v
		}
		// XGBoost's writer omits the closing ']' after length-optimized
		// arrays; standard UBJSON readers may include it.
		if c2, err := r.peekByte(); err == nil && c2 == ']' {
			r.pos++
		}
		return out, nil
	}
	out := make([]any, 0)
	for {
		c, err := r.peekByte()
		if err != nil {
			return nil, err
		}
		if c == ']' {
			r.pos++
			return out, nil
		}
		v, err := r.parseValue()
		if err != nil {
			return nil, err
		}
		out = append(out, v)
	}
}

func (r *ubjReader) readTypedArray(typ byte, n int) (any, error) {
	elementSize := map[byte]int{
		'd': 4, 'D': 8, 'i': 1, 'U': 1, 'I': 2, 'l': 4, 'L': 8,
	}
	size, ok := elementSize[typ]
	if !ok {
		return nil, fmt.Errorf("unsupported UBJSON typed array type %q", typ)
	}
	if n < 0 || n > (len(r.data)-r.pos)/size {
		return nil, fmt.Errorf("invalid UBJSON typed array length %d", n)
	}
	raw, err := r.readN(n * size)
	if err != nil {
		return nil, err
	}
	switch typ {
	case 'd':
		out := make([]float32, n)
		for i := range out {
			out[i] = math.Float32frombits(binary.BigEndian.Uint32(raw[i*4:]))
		}
		return out, nil
	case 'D':
		out := make([]float64, n)
		for i := range out {
			out[i] = math.Float64frombits(binary.BigEndian.Uint64(raw[i*8:]))
		}
		return out, nil
	case 'i':
		out := make([]int32, n)
		for i := range out {
			out[i] = int32(int8(raw[i]))
		}
		return out, nil
	case 'U':
		out := make([]int32, n)
		for i := range out {
			out[i] = int32(raw[i])
		}
		return out, nil
	case 'I':
		out := make([]int32, n)
		for i := range out {
			out[i] = int32(int16(binary.BigEndian.Uint16(raw[i*2:])))
		}
		return out, nil
	case 'l':
		out := make([]int32, n)
		for i := range out {
			out[i] = int32(binary.BigEndian.Uint32(raw[i*4:]))
		}
		return out, nil
	case 'L':
		out := make([]int64, n)
		for i := range out {
			out[i] = int64(binary.BigEndian.Uint64(raw[i*8:]))
		}
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported UBJSON typed array type %q", typ)
	}
}

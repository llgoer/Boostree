package xgb

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
)

// LoadONNX loads an ONNX TreeEnsemble, TreeEnsembleClassifier or
// TreeEnsembleRegressor model from path.
func LoadONNX(path string) (*Model, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, wrapReadError(path, err)
	}
	m, err := LoadONNXBytes(data)
	if err != nil {
		return nil, withLoadErrorPath(path, err)
	}
	m.source = path
	return m, nil
}

// LoadONNXBytes parses an ONNX TreeEnsemble, TreeEnsembleClassifier or
// TreeEnsembleRegressor model from memory.
func LoadONNXBytes(data []byte) (*Model, error) {
	m, err := parseONNXModel(data)
	if err != nil {
		return nil, wrapLoadError("", FormatONNX, "load", fmt.Errorf("load xgboost ONNX model: %w", err))
	}
	return m, nil
}

// Minimal protobuf reader for the ONNX messages needed by the tree ensemble
// operators. ONNX uses standard protobuf wire types, so a small hand-written
// decoder avoids any external dependency.
type pbReader struct {
	data []byte
	pos  int
}

func (r *pbReader) done() bool { return r.pos >= len(r.data) }

func (r *pbReader) readVarint() (uint64, error) {
	if r.pos >= len(r.data) {
		return 0, fmt.Errorf("unexpected end of protobuf data")
	}
	v, n := binary.Uvarint(r.data[r.pos:])
	if n <= 0 {
		return 0, fmt.Errorf("invalid protobuf varint at offset %d", r.pos)
	}
	r.pos += n
	return v, nil
}

func (r *pbReader) readKey() (int, int, error) {
	v, err := r.readVarint()
	if err != nil {
		return 0, 0, err
	}
	field := int(v >> 3)
	wire := int(v & 7)
	if field <= 0 {
		return 0, 0, fmt.Errorf("invalid protobuf field number %d", field)
	}
	return field, wire, nil
}

func (r *pbReader) readLen() ([]byte, error) {
	n, err := r.readVarint()
	if err != nil {
		return nil, err
	}
	if n > uint64(len(r.data)-r.pos) {
		return nil, fmt.Errorf("invalid protobuf length %d at offset %d", n, r.pos)
	}
	b := r.data[r.pos : r.pos+int(n)]
	r.pos += int(n)
	return b, nil
}

func (r *pbReader) readFixed32() ([]byte, error) {
	if len(r.data)-r.pos < 4 {
		return nil, fmt.Errorf("unexpected end of protobuf data")
	}
	b := r.data[r.pos : r.pos+4]
	r.pos += 4
	return b, nil
}

func (r *pbReader) readFixed64() ([]byte, error) {
	if len(r.data)-r.pos < 8 {
		return nil, fmt.Errorf("unexpected end of protobuf data")
	}
	b := r.data[r.pos : r.pos+8]
	r.pos += 8
	return b, nil
}

func (r *pbReader) skip(wire int) error {
	switch wire {
	case 0:
		_, err := r.readVarint()
		return err
	case 1:
		_, err := r.readFixed64()
		return err
	case 2:
		_, err := r.readLen()
		return err
	case 5:
		_, err := r.readFixed32()
		return err
	default:
		return fmt.Errorf("unsupported protobuf wire type %d", wire)
	}
}

type onnxAttribute struct {
	name    string
	f       float32
	i       int64
	s       string
	floats  []float32
	ints    []int64
	strings []string
	t       *onnxTensor
}

type onnxTensor struct {
	dims       []int64
	dataType   int32
	rawData    []byte
	floatData  []float32
	int32Data  []int64
	int64Data  []int64
	doubleData []float64
	stringData []string
}

type onnxNode struct {
	name    string
	opType  string
	domain  string
	inputs  []string
	outputs []string
	attrs   map[string]*onnxAttribute
}

type onnxValueInfo struct {
	name string
	dims []int64
}

type onnxGraph struct {
	nodes   []onnxNode
	inputs  []onnxValueInfo
	outputs []onnxValueInfo
}

func parseONNXProto(data []byte) (*onnxGraph, error) {
	r := &pbReader{data: data}
	var graph onnxGraph
	foundGraph := false
	for !r.done() {
		field, wire, err := r.readKey()
		if err != nil {
			return nil, err
		}
		if field == 7 { // ModelProto.graph
			if wire != 2 {
				return nil, fmt.Errorf("invalid ONNX graph wire type %d", wire)
			}
			body, err := r.readLen()
			if err != nil {
				return nil, err
			}
			g, err := parseONNXGraph(body)
			if err != nil {
				return nil, err
			}
			graph = g
			foundGraph = true
			continue
		}
		if err := r.skip(wire); err != nil {
			return nil, err
		}
	}
	if !foundGraph {
		return nil, fmt.Errorf("ONNX model has no graph")
	}
	return &graph, nil
}

func parseONNXGraph(data []byte) (onnxGraph, error) {
	r := &pbReader{data: data}
	var g onnxGraph
	for !r.done() {
		field, wire, err := r.readKey()
		if err != nil {
			return g, err
		}
		switch field {
		case 1: // node
			if wire != 2 {
				return g, fmt.Errorf("invalid ONNX node wire type %d", wire)
			}
			body, err := r.readLen()
			if err != nil {
				return g, err
			}
			n, err := parseONNXNode(body)
			if err != nil {
				return g, err
			}
			g.nodes = append(g.nodes, n)
		case 11, 12: // input, output
			if wire != 2 {
				return g, fmt.Errorf("invalid ONNX value info wire type %d", wire)
			}
			body, err := r.readLen()
			if err != nil {
				return g, err
			}
			vi, err := parseONNXValueInfo(body)
			if err != nil {
				return g, err
			}
			if field == 11 {
				g.inputs = append(g.inputs, vi)
			} else {
				g.outputs = append(g.outputs, vi)
			}
		default:
			if err := r.skip(wire); err != nil {
				return g, err
			}
		}
	}
	return g, nil
}

func parseONNXNode(data []byte) (onnxNode, error) {
	r := &pbReader{data: data}
	n := onnxNode{attrs: make(map[string]*onnxAttribute)}
	for !r.done() {
		field, wire, err := r.readKey()
		if err != nil {
			return n, err
		}
		switch field {
		case 1, 2, 3, 4, 7: // input, output, name, op_type, domain
			if wire != 2 {
				return n, fmt.Errorf("invalid ONNX node string wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return n, err
			}
			s := string(b)
			switch field {
			case 1:
				n.inputs = append(n.inputs, s)
			case 2:
				n.outputs = append(n.outputs, s)
			case 3:
				n.name = s
			case 4:
				n.opType = s
			case 7:
				n.domain = s
			}
		case 5: // attribute
			if wire != 2 {
				return n, fmt.Errorf("invalid ONNX attribute wire type %d", wire)
			}
			body, err := r.readLen()
			if err != nil {
				return n, err
			}
			a, err := parseONNXAttribute(body)
			if err != nil {
				return n, err
			}
			n.attrs[a.name] = a
		default:
			if err := r.skip(wire); err != nil {
				return n, err
			}
		}
	}
	return n, nil
}

func countONNXRepeatedFields(data []byte) (floats, ints, stringsCount int, err error) {
	r := &pbReader{data: data}
	for !r.done() {
		field, wire, err := r.readKey()
		if err != nil {
			return 0, 0, 0, err
		}
		switch field {
		case 7: // floats
			switch wire {
			case 2:
				b, err := r.readLen()
				if err != nil {
					return 0, 0, 0, err
				}
				if len(b)%4 != 0 {
					return 0, 0, 0, fmt.Errorf("invalid packed float attribute length %d", len(b))
				}
				floats += len(b) / 4
			case 5:
				if _, err := r.readFixed32(); err != nil {
					return 0, 0, 0, err
				}
				floats++
			default:
				if err := r.skip(wire); err != nil {
					return 0, 0, 0, err
				}
			}
		case 8: // ints
			switch wire {
			case 2:
				b, err := r.readLen()
				if err != nil {
					return 0, 0, 0, err
				}
				br := &pbReader{data: b}
				for !br.done() {
					if _, err := br.readVarint(); err != nil {
						return 0, 0, 0, err
					}
					ints++
				}
			case 0:
				if _, err := r.readVarint(); err != nil {
					return 0, 0, 0, err
				}
				ints++
			default:
				if err := r.skip(wire); err != nil {
					return 0, 0, 0, err
				}
			}
		case 9: // strings
			if wire == 2 {
				if _, err := r.readLen(); err != nil {
					return 0, 0, 0, err
				}
				stringsCount++
			} else if err := r.skip(wire); err != nil {
				return 0, 0, 0, err
			}
		default:
			if err := r.skip(wire); err != nil {
				return 0, 0, 0, err
			}
		}
	}
	return floats, ints, stringsCount, nil
}

func parseONNXAttribute(data []byte) (*onnxAttribute, error) {
	nFloats, nInts, nStrings, err := countONNXRepeatedFields(data)
	if err != nil {
		return nil, err
	}
	r := &pbReader{data: data}
	a := &onnxAttribute{}
	if nFloats > 0 {
		a.floats = make([]float32, 0, nFloats)
	}
	if nInts > 0 {
		a.ints = make([]int64, 0, nInts)
	}
	if nStrings > 0 {
		a.strings = make([]string, 0, nStrings)
	}
	for !r.done() {
		field, wire, err := r.readKey()
		if err != nil {
			return nil, err
		}
		switch field {
		case 1: // name
			if wire != 2 {
				return nil, fmt.Errorf("invalid attribute name wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			a.name = string(b)
		case 2: // f
			if wire != 5 {
				return nil, fmt.Errorf("invalid attribute f wire type %d", wire)
			}
			b, err := r.readFixed32()
			if err != nil {
				return nil, err
			}
			a.f = math.Float32frombits(binary.LittleEndian.Uint32(b))
		case 3: // i
			if wire != 0 {
				return nil, fmt.Errorf("invalid attribute i wire type %d", wire)
			}
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			a.i = int64(v)
		case 4: // s
			if wire != 2 {
				return nil, fmt.Errorf("invalid attribute s wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			a.s = internONNXString(b)
		case 5: // t (TensorProto)
			if wire != 2 {
				return nil, fmt.Errorf("invalid attribute tensor wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			t, err := parseONNXTensorProto(b)
			if err != nil {
				return nil, err
			}
			a.t = t
		case 7: // repeated float floats (packed or repeated)
			switch wire {
			case 2:
				b, err := r.readLen()
				if err != nil {
					return nil, err
				}
				if len(b)%4 != 0 {
					return nil, fmt.Errorf("invalid packed float attribute length %d", len(b))
				}
				n := len(b) / 4
				if a.floats == nil {
					a.floats = make([]float32, n)
					for i := 0; i < n; i++ {
						a.floats[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
					}
				} else {
					for i := 0; i < n; i++ {
						a.floats = append(a.floats, math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:])))
					}
				}
			case 5:
				b, err := r.readFixed32()
				if err != nil {
					return nil, err
				}
				a.floats = append(a.floats, math.Float32frombits(binary.LittleEndian.Uint32(b)))
			default:
				return nil, fmt.Errorf("invalid attribute floats wire type %d", wire)
			}
		case 8: // repeated int64 ints (packed or repeated)
			switch wire {
			case 2:
				b, err := r.readLen()
				if err != nil {
					return nil, err
				}
				// Count first so the destination slice is allocated exactly
				// once instead of growing through repeated reallocations.
				count := 0
				cr := &pbReader{data: b}
				for !cr.done() {
					if _, err := cr.readVarint(); err != nil {
						return nil, err
					}
					count++
				}
				if a.ints == nil {
					a.ints = make([]int64, count)
					br := &pbReader{data: b}
					for i := 0; i < count; i++ {
						v, err := br.readVarint()
						if err != nil {
							return nil, err
						}
						a.ints[i] = int64(v)
					}
				} else {
					br := &pbReader{data: b}
					for !br.done() {
						v, err := br.readVarint()
						if err != nil {
							return nil, err
						}
						a.ints = append(a.ints, int64(v))
					}
				}
			case 0:
				v, err := r.readVarint()
				if err != nil {
					return nil, err
				}
				a.ints = append(a.ints, int64(v))
			default:
				return nil, fmt.Errorf("invalid attribute ints wire type %d", wire)
			}
		case 9: // repeated bytes strings
			if wire != 2 {
				return nil, fmt.Errorf("invalid attribute strings wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			a.strings = append(a.strings, internONNXString(b))
		default:
			if err := r.skip(wire); err != nil {
				return nil, err
			}
		}
	}
	return a, nil
}

func parseONNXTensorProto(data []byte) (*onnxTensor, error) {
	t := &onnxTensor{}
	r := &pbReader{data: data}
	readPackedVarints := func(b []byte, dst *[]int64) error {
		br := &pbReader{data: b}
		for !br.done() {
			v, err := br.readVarint()
			if err != nil {
				return err
			}
			*dst = append(*dst, int64(v))
		}
		return nil
	}
	for !r.done() {
		field, wire, err := r.readKey()
		if err != nil {
			return nil, err
		}
		switch field {
		case 1: // dims
			switch wire {
			case 0:
				v, err := r.readVarint()
				if err != nil {
					return nil, err
				}
				t.dims = append(t.dims, int64(v))
			case 2:
				b, err := r.readLen()
				if err != nil {
					return nil, err
				}
				if err := readPackedVarints(b, &t.dims); err != nil {
					return nil, err
				}
			default:
				return nil, fmt.Errorf("invalid tensor dims wire type %d", wire)
			}
		case 2: // data_type
			if wire != 0 {
				return nil, fmt.Errorf("invalid tensor data_type wire type %d", wire)
			}
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			t.dataType = int32(v)
		case 4: // float_data
			switch wire {
			case 5:
				b, err := r.readFixed32()
				if err != nil {
					return nil, err
				}
				t.floatData = append(t.floatData, math.Float32frombits(binary.LittleEndian.Uint32(b)))
			case 2:
				b, err := r.readLen()
				if err != nil {
					return nil, err
				}
				if len(b)%4 != 0 {
					return nil, fmt.Errorf("invalid packed float_data length %d", len(b))
				}
				for i := 0; i < len(b); i += 4 {
					t.floatData = append(t.floatData, math.Float32frombits(binary.LittleEndian.Uint32(b[i:])))
				}
			default:
				return nil, fmt.Errorf("invalid tensor float_data wire type %d", wire)
			}
		case 5: // int32_data
			switch wire {
			case 0:
				v, err := r.readVarint()
				if err != nil {
					return nil, err
				}
				t.int32Data = append(t.int32Data, int64(int32(v)))
			case 2:
				b, err := r.readLen()
				if err != nil {
					return nil, err
				}
				if err := readPackedVarints(b, &t.int32Data); err != nil {
					return nil, err
				}
			default:
				return nil, fmt.Errorf("invalid tensor int32_data wire type %d", wire)
			}
		case 6: // string_data
			if wire != 2 {
				return nil, fmt.Errorf("invalid tensor string_data wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			t.stringData = append(t.stringData, string(b))
		case 7: // int64_data
			switch wire {
			case 0:
				v, err := r.readVarint()
				if err != nil {
					return nil, err
				}
				t.int64Data = append(t.int64Data, int64(v))
			case 2:
				b, err := r.readLen()
				if err != nil {
					return nil, err
				}
				if err := readPackedVarints(b, &t.int64Data); err != nil {
					return nil, err
				}
			default:
				return nil, fmt.Errorf("invalid tensor int64_data wire type %d", wire)
			}
		case 9: // raw_data
			if wire != 2 {
				return nil, fmt.Errorf("invalid tensor raw_data wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			t.rawData = b
		case 10: // double_data
			switch wire {
			case 1:
				b, err := r.readFixed64()
				if err != nil {
					return nil, err
				}
				t.doubleData = append(t.doubleData, math.Float64frombits(binary.LittleEndian.Uint64(b)))
			case 2:
				b, err := r.readLen()
				if err != nil {
					return nil, err
				}
				if len(b)%8 != 0 {
					return nil, fmt.Errorf("invalid packed double_data length %d", len(b))
				}
				for i := 0; i < len(b); i += 8 {
					t.doubleData = append(t.doubleData, math.Float64frombits(binary.LittleEndian.Uint64(b[i:])))
				}
			default:
				return nil, fmt.Errorf("invalid tensor double_data wire type %d", wire)
			}
		case 11: // uint64_data
			switch wire {
			case 0:
				v, err := r.readVarint()
				if err != nil {
					return nil, err
				}
				t.int64Data = append(t.int64Data, int64(v))
			case 2:
				b, err := r.readLen()
				if err != nil {
					return nil, err
				}
				if err := readPackedVarints(b, &t.int64Data); err != nil {
					return nil, err
				}
			default:
				return nil, fmt.Errorf("invalid tensor uint64_data wire type %d", wire)
			}
		default:
			if err := r.skip(wire); err != nil {
				return nil, err
			}
		}
	}
	return t, nil
}

func onnxTensorFloats(t *onnxTensor, name string) ([]float32, error) {
	if t == nil {
		return nil, fmt.Errorf("attribute %s has no tensor value", name)
	}
	switch t.dataType {
	case 1: // FLOAT
		if len(t.floatData) > 0 {
			return append([]float32(nil), t.floatData...), nil
		}
		if len(t.rawData) > 0 {
			if len(t.rawData)%4 != 0 {
				return nil, fmt.Errorf("attribute %s float tensor raw_data length %d", name, len(t.rawData))
			}
			out := make([]float32, len(t.rawData)/4)
			for i := range out {
				out[i] = math.Float32frombits(binary.LittleEndian.Uint32(t.rawData[i*4:]))
			}
			return out, nil
		}
	case 11: // DOUBLE
		if len(t.doubleData) > 0 {
			out := make([]float32, len(t.doubleData))
			for i, v := range t.doubleData {
				out[i] = float32(v)
			}
			return out, nil
		}
		if len(t.rawData) > 0 {
			if len(t.rawData)%8 != 0 {
				return nil, fmt.Errorf("attribute %s double tensor raw_data length %d", name, len(t.rawData))
			}
			out := make([]float32, len(t.rawData)/8)
			for i := range out {
				out[i] = float32(math.Float64frombits(binary.LittleEndian.Uint64(t.rawData[i*8:])))
			}
			return out, nil
		}
	default:
		return nil, fmt.Errorf("attribute %s tensor data_type %d is not float", name, t.dataType)
	}
	return nil, nil
}

func onnxTensorInts(t *onnxTensor, name string) ([]int64, error) {
	if t == nil {
		return nil, fmt.Errorf("attribute %s has no tensor value", name)
	}
	if len(t.int64Data) > 0 {
		return append([]int64(nil), t.int64Data...), nil
	}
	if len(t.int32Data) > 0 {
		return append([]int64(nil), t.int32Data...), nil
	}
	readRaw := func(size int, convert func([]byte) int64) ([]int64, error) {
		if len(t.rawData)%size != 0 {
			return nil, fmt.Errorf("attribute %s int tensor raw_data length %d", name, len(t.rawData))
		}
		out := make([]int64, len(t.rawData)/size)
		for i := range out {
			out[i] = convert(t.rawData[i*size:])
		}
		return out, nil
	}
	switch t.dataType {
	case 2: // UINT8
		return readRaw(1, func(b []byte) int64 { return int64(b[0]) })
	case 3: // INT8
		return readRaw(1, func(b []byte) int64 { return int64(int8(b[0])) })
	case 4: // UINT16
		return readRaw(2, func(b []byte) int64 { return int64(binary.LittleEndian.Uint16(b)) })
	case 5: // INT16
		return readRaw(2, func(b []byte) int64 { return int64(int16(binary.LittleEndian.Uint16(b))) })
	case 6: // INT32
		return readRaw(4, func(b []byte) int64 { return int64(int32(binary.LittleEndian.Uint32(b))) })
	case 7: // INT64
		return readRaw(8, func(b []byte) int64 { return int64(binary.LittleEndian.Uint64(b)) })
	case 9: // BOOL
		return readRaw(1, func(b []byte) int64 {
			if b[0] != 0 {
				return 1
			}
			return 0
		})
	case 1: // FLOAT (some exporters use float tensors for modes)
		fl, err := onnxTensorFloats(t, name)
		if err != nil {
			return nil, err
		}
		out := make([]int64, len(fl))
		for i, v := range fl {
			out[i] = int64(v)
		}
		return out, nil
	default:
		return nil, fmt.Errorf("attribute %s tensor data_type %d is not integer", name, t.dataType)
	}
}

func onnxAttrFloatVectorOrTensor(attrs map[string]*onnxAttribute, name, tensorName, nodeType string) ([]float32, bool, error) {
	if a, ok := attrs[tensorName]; ok {
		v, err := onnxTensorFloats(a.t, tensorName)
		if err != nil {
			return nil, false, fmt.Errorf("invalid ONNX %s attribute %s: %w", nodeType, tensorName, err)
		}
		return v, true, nil
	}
	if a, ok := attrs[name]; ok {
		return a.floats, true, nil
	}
	return nil, false, nil
}

func parseONNXValueInfo(data []byte) (onnxValueInfo, error) {
	r := &pbReader{data: data}
	var vi onnxValueInfo
	for !r.done() {
		field, wire, err := r.readKey()
		if err != nil {
			return vi, err
		}
		switch field {
		case 1:
			if wire != 2 {
				return vi, fmt.Errorf("invalid value info name wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return vi, err
			}
			vi.name = string(b)
		case 2:
			if wire != 2 {
				return vi, fmt.Errorf("invalid value info type wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return vi, err
			}
			dims, err := parseONNXTypeProto(b)
			if err != nil {
				return vi, err
			}
			vi.dims = dims
		default:
			if err := r.skip(wire); err != nil {
				return vi, err
			}
		}
	}
	return vi, nil
}

func parseONNXTypeProto(data []byte) ([]int64, error) {
	r := &pbReader{data: data}
	var dims []int64
	for !r.done() {
		field, wire, err := r.readKey()
		if err != nil {
			return nil, err
		}
		if field == 1 { // tensor_type
			if wire != 2 {
				return nil, fmt.Errorf("invalid tensor type wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			tr := &pbReader{data: b}
			for !tr.done() {
				f, w, err := tr.readKey()
				if err != nil {
					return nil, err
				}
				if f == 2 { // shape
					if w != 2 {
						return nil, fmt.Errorf("invalid tensor shape wire type %d", w)
					}
					sb, err := tr.readLen()
					if err != nil {
						return nil, err
					}
					d, err := parseONNXTensorShape(sb)
					if err != nil {
						return nil, err
					}
					dims = d
				} else if err := tr.skip(w); err != nil {
					return nil, err
				}
			}
		} else if err := r.skip(wire); err != nil {
			return nil, err
		}
	}
	return dims, nil
}

func parseONNXTensorShape(data []byte) ([]int64, error) {
	r := &pbReader{data: data}
	var dims []int64
	for !r.done() {
		field, wire, err := r.readKey()
		if err != nil {
			return nil, err
		}
		if field == 1 { // dim
			if wire != 2 {
				return nil, fmt.Errorf("invalid tensor dim wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			dr := &pbReader{data: b}
			dim := int64(-1)
			for !dr.done() {
				f, w, err := dr.readKey()
				if err != nil {
					return nil, err
				}
				if f == 1 && w == 0 {
					v, err := dr.readVarint()
					if err != nil {
						return nil, err
					}
					dim = int64(v)
				} else if err := dr.skip(w); err != nil {
					return nil, err
				}
			}
			dims = append(dims, dim)
		} else if err := r.skip(wire); err != nil {
			return nil, err
		}
	}
	return dims, nil
}

func internONNXString(b []byte) string {
	switch string(b) {
	case "LEAF":
		return "LEAF"
	case "BRANCH_LT":
		return "BRANCH_LT"
	case "BRANCH_LEQ":
		return "BRANCH_LEQ"
	case "BRANCH_GTE":
		return "BRANCH_GTE"
	case "BRANCH_GT":
		return "BRANCH_GT"
	case "BRANCH_EQ":
		return "BRANCH_EQ"
	case "BRANCH_NEQ":
		return "BRANCH_NEQ"
	case "NONE":
		return "NONE"
	case "LOGISTIC":
		return "LOGISTIC"
	case "SOFTMAX":
		return "SOFTMAX"
	case "SOFTMAX_ZERO":
		return "SOFTMAX_ZERO"
	case "PROBIT":
		return "PROBIT"
	default:
		return string(b)
	}
}

func onnxAttrString(attrs map[string]*onnxAttribute, name, def string) (string, error) {
	v, ok := attrs[name]
	if !ok {
		return def, nil
	}
	if v.s != "" || len(v.strings) == 0 {
		return v.s, nil
	}
	return strings.Join(v.strings, ""), nil
}

func onnxAttrIntScalar(attrs map[string]*onnxAttribute, name string) (int64, bool) {
	v, ok := attrs[name]
	if !ok {
		return 0, false
	}
	if len(v.ints) > 0 {
		return v.ints[len(v.ints)-1], true
	}
	return v.i, true
}

func onnxProducerMap(graph *onnxGraph) map[string]*onnxNode {
	m := make(map[string]*onnxNode, len(graph.nodes))
	for i := range graph.nodes {
		n := &graph.nodes[i]
		for _, out := range n.outputs {
			m[out] = n
		}
	}
	return m
}

func resolveONNXSourceInput(name string, producers map[string]*onnxNode) string {
	seen := make(map[string]bool)
	for name != "" && !seen[name] {
		seen[name] = true
		p := producers[name]
		if p == nil {
			break
		}
		switch p.opType {
		case "Identity", "Cast":
			if len(p.inputs) > 0 {
				name = p.inputs[0]
				continue
			}
		}
		break
	}
	return name
}

func onnxInputFeatureCount(node *onnxNode, graph *onnxGraph, featureIDs []int64, opName string) (int, error) {
	inputName := ""
	if len(node.inputs) > 0 {
		inputName = node.inputs[0]
	}
	inputName = resolveONNXSourceInput(inputName, onnxProducerMap(graph))
	var inputDims []int64
	for _, vi := range graph.inputs {
		if vi.name == inputName {
			inputDims = vi.dims
			break
		}
	}
	if len(inputDims) == 0 && len(graph.inputs) > 0 {
		inputDims = graph.inputs[0].dims
	}
	numFeature := 0
	if len(inputDims) >= 2 && inputDims[1] > 0 {
		numFeature = int(inputDims[1])
	}
	for _, fid := range featureIDs {
		if fid < 0 {
			return 0, fmt.Errorf("invalid ONNX node feature id %d", fid)
		}
		if int(fid)+1 > numFeature {
			if len(inputDims) >= 2 && inputDims[1] > 0 {
				return 0, fmt.Errorf("ONNX node feature id %d exceeds input feature count %d", fid, numFeature)
			}
			numFeature = int(fid) + 1
		}
	}
	if numFeature <= 0 {
		return 0, fmt.Errorf("invalid ONNX %s: cannot determine feature count", opName)
	}
	return numFeature, nil
}

func parseONNXModel(data []byte) (*Model, error) {
	graph, err := parseONNXProto(data)
	if err != nil {
		return nil, fmt.Errorf("parse ONNX model: %w", err)
	}
	var treeNode *onnxNode
	var nodeSummary []string
	for i := range graph.nodes {
		n := &graph.nodes[i]
		nodeSummary = append(nodeSummary, fmt.Sprintf("%s(name=%q)", n.opType, n.name))
		switch n.opType {
		case "TreeEnsembleClassifier", "TreeEnsembleRegressor", "TreeEnsemble":
			if treeNode != nil {
				return nil, fmt.Errorf("unsupported ONNX model with multiple tree ensemble nodes: %s %q and %s %q",
					treeNode.opType, treeNode.name, n.opType, n.name)
			}
			treeNode = n
		case "Identity", "Cast", "ZipMap", "Reshape", "Flatten":
			// Stateless wrapper / output formatting nodes; the tree output tensor
			// semantics are preserved (ZipMap emits a map view of probabilities,
			// Reshape/Flatten preserve row-major feature order).
		case "Concat":
			if len(n.inputs) != 1 {
				return nil, fmt.Errorf("unsupported ONNX Concat node op_type=%q name=%q with %d inputs (only single-input pass-through Concat is supported)",
					n.opType, n.name, len(n.inputs))
			}
		default:
			return nil, fmt.Errorf("unsupported ONNX node op_type=%q name=%q (supported graph: one TreeEnsemble/TreeEnsembleClassifier/TreeEnsembleRegressor plus Identity/Cast/ZipMap/Reshape/Flatten or single-input Concat pass-through nodes)", n.opType, n.name)
		}
	}
	if treeNode == nil {
		return nil, fmt.Errorf("unsupported ONNX model: no TreeEnsemble/TreeEnsembleClassifier/TreeEnsembleRegressor node (found nodes: %s)", strings.Join(nodeSummary, ", "))
	}
	var m *Model
	switch treeNode.opType {
	case "TreeEnsembleClassifier":
		m, err = modelFromONNXClassifier(treeNode, graph)
	case "TreeEnsembleRegressor":
		m, err = modelFromONNXRegressor(treeNode, graph)
	case "TreeEnsemble":
		m, err = modelFromONNXTreEnsemble(treeNode, graph)
	}
	if err != nil {
		return nil, fmt.Errorf("%s node %q: %w", treeNode.opType, treeNode.name, err)
	}
	m.format = FormatONNX
	return m, nil
}

func modelFromONNXClassifier(node *onnxNode, graph *onnxGraph) (*Model, error) {
	attrs := node.attrs
	intAttr := func(name string) ([]int64, bool, error) {
		v, ok := attrs[name]
		if !ok {
			return nil, false, nil
		}
		return v.ints, true, nil
	}
	stringAttr := func(name string) ([]string, bool, error) {
		v, ok := attrs[name]
		if !ok {
			return nil, false, nil
		}
		return v.strings, true, nil
	}

	nodeTreeIDs, _, err := intAttr("nodes_treeids")
	if err != nil {
		return nil, err
	}
	nodeNodeIDs, _, err := intAttr("nodes_nodeids")
	if err != nil {
		return nil, err
	}
	nodeFeatureIDs, _, err := intAttr("nodes_featureids")
	if err != nil {
		return nil, err
	}
	nodeModes, okModes, _ := stringAttr("nodes_modes")
	if !okModes {
		return nil, fmt.Errorf("unsupported ONNX TreeEnsembleClassifier: missing nodes_modes")
	}
	nodeValues, _, err := onnxAttrFloatVectorOrTensor(attrs, "nodes_values", "nodes_values_as_tensor", "TreeEnsembleClassifier")
	if err != nil {
		return nil, err
	}
	nodeTrueIDs, _, err := intAttr("nodes_truenodeids")
	if err != nil {
		return nil, err
	}
	nodeFalseIDs, _, err := intAttr("nodes_falsenodeids")
	if err != nil {
		return nil, err
	}
	nodeMissingTrue, okMissing, _ := intAttr("nodes_missing_value_tracks_true")

	if len(nodeTreeIDs) == 0 {
		return nil, fmt.Errorf("invalid ONNX TreeEnsembleClassifier: no nodes")
	}
	nNodes := len(nodeTreeIDs)
	if len(nodeNodeIDs) != nNodes || len(nodeFeatureIDs) != nNodes || len(nodeModes) != nNodes ||
		len(nodeValues) != nNodes || len(nodeTrueIDs) != nNodes || len(nodeFalseIDs) != nNodes ||
		(okMissing && len(nodeMissingTrue) != nNodes) {
		return nil, fmt.Errorf("invalid ONNX TreeEnsembleClassifier: node attribute arrays have inconsistent lengths (nodes_treeids=%d, nodes_nodeids=%d, nodes_featureids=%d, nodes_modes=%d, nodes_values/nodes_values_as_tensor=%d, nodes_truenodeids=%d, nodes_falsenodeids=%d, nodes_missing_value_tracks_true=%d present=%v)",
			len(nodeTreeIDs), len(nodeNodeIDs), len(nodeFeatureIDs), len(nodeModes), len(nodeValues), len(nodeTrueIDs), len(nodeFalseIDs), len(nodeMissingTrue), okMissing)
	}
	if !okMissing {
		nodeMissingTrue = make([]int64, nNodes)
	}
	for i, mode := range nodeModes {
		switch mode {
		case "LEAF", "BRANCH_LT", "BRANCH_LEQ", "BRANCH_GT", "BRANCH_GTE", "BRANCH_EQ", "BRANCH_NEQ":
		default:
			return nil, fmt.Errorf("unsupported ONNX node mode %q (node tree %d id %d)", mode, nodeTreeIDs[i], nodeNodeIDs[i])
		}
	}

	classTreeIDs, _, err := intAttr("class_treeids")
	if err != nil {
		return nil, err
	}
	classNodeIDs, _, err := intAttr("class_nodeids")
	if err != nil {
		return nil, err
	}
	classIDs, _, err := intAttr("class_ids")
	if err != nil {
		return nil, err
	}
	classWeights, _, err := onnxAttrFloatVectorOrTensor(attrs, "class_weights", "class_weights_as_tensor", "TreeEnsembleClassifier")
	if err != nil {
		return nil, err
	}
	if len(classTreeIDs) == 0 {
		return nil, fmt.Errorf("invalid ONNX TreeEnsembleClassifier: no class leaf entries")
	}
	if len(classNodeIDs) != len(classTreeIDs) || len(classIDs) != len(classTreeIDs) ||
		len(classWeights) != len(classTreeIDs) {
		return nil, fmt.Errorf("invalid ONNX TreeEnsembleClassifier: class attribute arrays have inconsistent lengths")
	}

	baseValues, _, err := onnxAttrFloatVectorOrTensor(attrs, "base_values", "base_values_as_tensor", "TreeEnsembleClassifier")
	if err != nil {
		return nil, err
	}

	postTransform, err := onnxAttrString(attrs, "post_transform", "NONE")
	if err != nil {
		return nil, err
	}
	classLabelCount := 0
	var classLabels []int64
	if v, ok, _ := intAttr("classlabels_int64s"); ok {
		classLabelCount = len(v)
		classLabels = append([]int64(nil), v...)
	}
	if v, ok, _ := stringAttr("classlabels_strings"); ok && len(v) > classLabelCount {
		classLabelCount = len(v)
	}

	// Determine classes and output group layout.
	classSet := make(map[int64]bool)
	for _, cid := range classIDs {
		if cid < 0 {
			return nil, fmt.Errorf("invalid ONNX class id %d", cid)
		}
		classSet[cid] = true
	}
	classIDsSorted := make([]int64, 0, len(classSet))
	for cid := range classSet {
		classIDsSorted = append(classIDsSorted, cid)
	}
	sort.Slice(classIDsSorted, func(i, j int) bool { return classIDsSorted[i] < classIDsSorted[j] })
	maxClassID := classIDsSorted[len(classIDsSorted)-1]

	binary := len(classIDsSorted) == 1 && (classIDsSorted[0] == 0 || classIDsSorted[0] == 1) &&
		(classLabelCount == 2 || classLabelCount == 0)
	binaryClassID := int64(0)
	if binary {
		binaryClassID = classIDsSorted[0]
	}

	outputGroups := int(maxClassID + 1)
	if binary {
		outputGroups = 1
	} else if classLabelCount > outputGroups {
		outputGroups = classLabelCount
	}
	if outputGroups < 1 {
		return nil, fmt.Errorf("invalid ONNX classifier output groups %d", outputGroups)
	}

	objective, err := onnxObjective(postTransform, binary, outputGroups)
	if err != nil {
		return nil, err
	}

	numFeature, err := onnxInputFeatureCount(node, graph, nodeFeatureIDs, "classifier")
	if err != nil {
		return nil, err
	}

	baseScore := make([]float32, outputGroups)
	if len(baseValues) == 0 {
		// leave zeros
	} else if len(baseValues) == 1 {
		for i := range baseScore {
			baseScore[i] = baseValues[0]
		}
	} else if binary {
		idx := 0
		if binaryClassID == 1 && len(baseValues) > 1 {
			idx = 1
		}
		baseScore[0] = baseValues[idx]
	} else if len(baseValues) == outputGroups {
		copy(baseScore, baseValues)
	} else {
		return nil, fmt.Errorf("invalid ONNX base_values length %d for %d output groups", len(baseValues), outputGroups)
	}
	for _, v := range baseScore {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("invalid ONNX base value %v", v)
		}
	}

	// Group node entries by tree, preserving appearance order (the first node
	// for a tree is its root, matching ONNX TreeEnsemble reference behavior).
	nodeEntries := make(map[int64][]int)
	for i, tid := range nodeTreeIDs {
		nodeEntries[tid] = append(nodeEntries[tid], i)
	}
	treeIDs := make([]int64, 0, len(nodeEntries))
	for tid := range nodeEntries {
		treeIDs = append(treeIDs, tid)
	}
	sort.Slice(treeIDs, func(i, j int) bool { return treeIDs[i] < treeIDs[j] })

	// XGBoost/onnxmltools emits class leaf entries grouped by tree id. Use
	// ranges in that common case (only len(treeIDs) map entries) and fall back
	// to per-tree index lists for arbitrary ordering.
	classSorted := true
	for i := 1; i < len(classTreeIDs); i++ {
		if classTreeIDs[i] < classTreeIDs[i-1] {
			classSorted = false
			break
		}
	}
	var classRanges map[int64][2]int
	var classIndices map[int64][]int
	if classSorted {
		classRanges = make(map[int64][2]int, len(treeIDs))
		for i := 0; i < len(classTreeIDs); {
			tid := classTreeIDs[i]
			j := i + 1
			for j < len(classTreeIDs) && classTreeIDs[j] == tid {
				j++
			}
			classRanges[tid] = [2]int{i, j}
			i = j
		}
	} else {
		classIndices = make(map[int64][]int, len(treeIDs))
		for i, tid := range classTreeIDs {
			classIndices[tid] = append(classIndices[tid], i)
		}
	}

	trees := make([]*Tree, 0, len(treeIDs))
	treeInfo := make([]int32, 0, len(treeIDs))
	for _, tid := range treeIDs {
		indices := nodeEntries[tid]
		n := len(indices)
		tree := &Tree{
			Left:        make([]int32, n),
			Right:       make([]int32, n),
			SplitIndex:  make([]uint32, n),
			Value:       make([]float32, n),
			DefaultLeft: make([]bool, n),
		}

		// Fast path: node ids are dense 0..n-1 in appearance order.
		denseIDs := true
		for dense, srcIdx := range indices {
			if nodeNodeIDs[srcIdx] != int64(dense) {
				denseIDs = false
				break
			}
		}
		var nodeIdx map[int64]int
		if !denseIDs {
			nodeIdx = make(map[int64]int, n)
			for dense, srcIdx := range indices {
				nid := nodeNodeIDs[srcIdx]
				if _, dup := nodeIdx[nid]; dup {
					return nil, fmt.Errorf("invalid ONNX tree %d: duplicate node id %d", tid, nid)
				}
				nodeIdx[nid] = dense
			}
		}
		lookupNode := func(nid int64) (int, bool) {
			if denseIDs {
				if nid < 0 || nid >= int64(n) {
					return 0, false
				}
				return int(nid), true
			}
			v, ok := nodeIdx[nid]
			return v, ok
		}

		leafWeights := make([]float32, n)
		treeClassID := int64(-1)
		applyClassEntry := func(ci int) error {
			cid := classIDs[ci]
			if treeClassID < 0 {
				treeClassID = cid
			} else if treeClassID != cid {
				return fmt.Errorf("unsupported ONNX classifier: tree %d has leaves for multiple classes", tid)
			}
			dense, ok := lookupNode(classNodeIDs[ci])
			if !ok {
				return nil
			}
			leafWeights[dense] += classWeights[ci]
			return nil
		}
		if classSorted {
			if r, ok := classRanges[tid]; ok {
				for ci := r[0]; ci < r[1]; ci++ {
					if err := applyClassEntry(ci); err != nil {
						return nil, err
					}
				}
			}
		} else {
			for _, ci := range classIndices[tid] {
				if err := applyClassEntry(ci); err != nil {
					return nil, err
				}
			}
		}
		if treeClassID < 0 {
			treeClassID = 0
		}
		if binary {
			treeClassID = 0
		}

		for dense, srcIdx := range indices {
			nid := nodeNodeIDs[srcIdx]
			mode := nodeModes[srcIdx]
			switch mode {
			case "LEAF":
				tree.Left[dense] = -1
				tree.Right[dense] = -1
				tree.Value[dense] = leafWeights[dense]
			case "BRANCH_LT", "BRANCH_LEQ", "BRANCH_GT", "BRANCH_GTE", "BRANCH_EQ", "BRANCH_NEQ":
				trueID := nodeTrueIDs[srcIdx]
				falseID := nodeFalseIDs[srcIdx]
				left, okL := lookupNode(trueID)
				right, okR := lookupNode(falseID)
				if !okL || !okR {
					return nil, fmt.Errorf("invalid ONNX tree %d node %d: child id out of range", tid, nid)
				}
				fid := nodeFeatureIDs[srcIdx]
				if fid < 0 || int(fid) >= numFeature {
					return nil, fmt.Errorf("invalid ONNX tree %d node %d: feature id %d out of range [0,%d)", tid, nid, fid, numFeature)
				}
				tree.Left[dense] = int32(left)
				tree.Right[dense] = int32(right)
				tree.SplitIndex[dense] = uint32(fid)
				tree.Value[dense] = nodeValues[srcIdx]
				tree.DefaultLeft[dense] = nodeMissingTrue[srcIdx] != 0
				if op := onnxBranchOp(mode); op != splitOpLT {
					if tree.SplitOp == nil {
						tree.SplitOp = make([]uint8, n)
					}
					tree.SplitOp[dense] = op
				}
			default:
				return nil, fmt.Errorf("unsupported ONNX node mode %q in tree %d node %d", mode, tid, nid)
			}
		}
		if err := validateTreeGraph(tree); err != nil {
			return nil, fmt.Errorf("invalid ONNX tree %d: %w", tid, err)
		}
		if treeClassID < 0 || int(treeClassID) >= outputGroups {
			return nil, fmt.Errorf("invalid ONNX tree %d class id %d", tid, treeClassID)
		}
		trees = append(trees, tree)
		treeInfo = append(treeInfo, int32(treeClassID))
	}
	if len(trees) == 0 {
		return nil, fmt.Errorf("invalid ONNX TreeEnsembleClassifier: no trees")
	}
	if len(trees)%outputGroups != 0 {
		return nil, fmt.Errorf("invalid ONNX TreeEnsembleClassifier: %d trees not divisible by %d output groups", len(trees), outputGroups)
	}
	layers := len(trees) / outputGroups
	indptr := make([]int32, layers+1)
	for i := 1; i <= layers; i++ {
		indptr[i] = int32(i * outputGroups)
	}

	numClasses := 0
	if !binary {
		numClasses = outputGroups
	}
	attrsMap := map[string]string{
		"onnx_post_transform": postTransform,
	}
	m := &Model{
		Version:         [3]int{3, 0, 0},
		numFeatures:     numFeature,
		numClasses:      numClasses,
		numTargets:      1,
		outputGroups:    outputGroups,
		Objective:       objective,
		BoosterName:     "gbtree",
		Trees:           trees,
		TreeInfo:        treeInfo,
		IterationIndptr: indptr,
		NumParallelTree: 1,
		BaseScore:       baseScore,
		Attributes:      attrsMap,
		bestIteration:   -1,
		format:          FormatONNX,
		onnxTask:        "classifier",
		classLabels:     classLabels,
	}
	return m, nil
}

func onnxStringsAttr(attrs map[string]*onnxAttribute, name string) ([]string, bool) {
	v, ok := attrs[name]
	if !ok {
		return nil, false
	}
	if len(v.strings) > 0 {
		return v.strings, true
	}
	if v.s != "" {
		return []string{v.s}, true
	}
	return v.strings, true
}

func onnxNodeIndexer(tid int64, indices []int, nodeIDs []int64) (func(int64) (int, bool), error) {
	n := len(indices)
	denseIDs := true
	for dense, srcIdx := range indices {
		if nodeIDs[srcIdx] != int64(dense) {
			denseIDs = false
			break
		}
	}
	if denseIDs {
		return func(nid int64) (int, bool) {
			if nid < 0 || nid >= int64(n) {
				return 0, false
			}
			return int(nid), true
		}, nil
	}
	nodeIdx := make(map[int64]int, n)
	for dense, srcIdx := range indices {
		nid := nodeIDs[srcIdx]
		if _, dup := nodeIdx[nid]; dup {
			return nil, fmt.Errorf("invalid ONNX tree %d: duplicate node id %d", tid, nid)
		}
		nodeIdx[nid] = dense
	}
	return func(nid int64) (int, bool) {
		v, ok := nodeIdx[nid]
		return v, ok
	}, nil
}

func buildONNXTreeFromIndices(
	tid int64,
	indices []int,
	nodeIDs, featureIDs, trueIDs, falseIDs, missingTrue []int64,
	modes []string,
	values []float32,
	numFeature int,
	scalarLeaves []float32,
	vectorLeaves []float32,
	vectorSize int,
) (*Tree, error) {
	n := len(indices)
	tree := &Tree{
		Left:        make([]int32, n),
		Right:       make([]int32, n),
		SplitIndex:  make([]uint32, n),
		Value:       make([]float32, n),
		DefaultLeft: make([]bool, n),
	}
	if vectorSize > 1 {
		tree.LeafVectorSize = vectorSize
		tree.LeafValues = append([]float32(nil), vectorLeaves...)
	}
	lookupNode, err := onnxNodeIndexer(tid, indices, nodeIDs)
	if err != nil {
		return nil, err
	}
	for dense, srcIdx := range indices {
		nid := nodeIDs[srcIdx]
		mode := modes[srcIdx]
		switch mode {
		case "LEAF":
			tree.Left[dense] = -1
			tree.Right[dense] = -1
			if vectorSize <= 1 {
				tree.Value[dense] = scalarLeaves[dense]
			}
		case "BRANCH_LT", "BRANCH_LEQ", "BRANCH_GT", "BRANCH_GTE", "BRANCH_EQ", "BRANCH_NEQ":
			left, okL := lookupNode(trueIDs[srcIdx])
			right, okR := lookupNode(falseIDs[srcIdx])
			if !okL || !okR {
				return nil, fmt.Errorf("invalid ONNX tree %d node %d: child id out of range", tid, nid)
			}
			fid := featureIDs[srcIdx]
			if fid < 0 || int(fid) >= numFeature {
				return nil, fmt.Errorf("invalid ONNX tree %d node %d: feature id %d out of range [0,%d)", tid, nid, fid, numFeature)
			}
			tree.Left[dense] = int32(left)
			tree.Right[dense] = int32(right)
			tree.SplitIndex[dense] = uint32(fid)
			tree.Value[dense] = values[srcIdx]
			tree.DefaultLeft[dense] = missingTrue[srcIdx] != 0
			if op := onnxBranchOp(mode); op != splitOpLT {
				if tree.SplitOp == nil {
					tree.SplitOp = make([]uint8, n)
				}
				tree.SplitOp[dense] = op
			}
		default:
			return nil, fmt.Errorf("unsupported ONNX node mode %q in tree %d node %d", mode, tid, nid)
		}
	}
	if err := validateTreeGraph(tree); err != nil {
		return nil, fmt.Errorf("invalid ONNX tree %d: %w", tid, err)
	}
	return tree, nil
}

func modelFromONNXRegressor(node *onnxNode, graph *onnxGraph) (*Model, error) {
	attrs := node.attrs
	intAttr := func(name string) ([]int64, bool) {
		v, ok := attrs[name]
		if !ok {
			return nil, false
		}
		return v.ints, true
	}
	nodeTreeIDs, _ := intAttr("nodes_treeids")
	nodeNodeIDs, _ := intAttr("nodes_nodeids")
	nodeFeatureIDs, _ := intAttr("nodes_featureids")
	nodeModes, okModes := onnxStringsAttr(attrs, "nodes_modes")
	if !okModes {
		return nil, fmt.Errorf("invalid ONNX TreeEnsembleRegressor: missing nodes_modes")
	}
	nodeValues, _, err := onnxAttrFloatVectorOrTensor(attrs, "nodes_values", "nodes_values_as_tensor", "TreeEnsembleRegressor")
	if err != nil {
		return nil, err
	}
	nodeTrueIDs, _ := intAttr("nodes_truenodeids")
	nodeFalseIDs, _ := intAttr("nodes_falsenodeids")
	nodeMissingTrue, okMissing := intAttr("nodes_missing_value_tracks_true")
	if len(nodeTreeIDs) == 0 {
		return nil, fmt.Errorf("invalid ONNX TreeEnsembleRegressor: no nodes")
	}
	nNodes := len(nodeTreeIDs)
	if len(nodeNodeIDs) != nNodes || len(nodeFeatureIDs) != nNodes || len(nodeModes) != nNodes ||
		len(nodeValues) != nNodes || len(nodeTrueIDs) != nNodes || len(nodeFalseIDs) != nNodes ||
		(okMissing && len(nodeMissingTrue) != nNodes) {
		return nil, fmt.Errorf("invalid ONNX TreeEnsembleRegressor: node attribute arrays have inconsistent lengths (nodes_treeids=%d, nodes_nodeids=%d, nodes_featureids=%d, nodes_modes=%d, nodes_values/nodes_values_as_tensor=%d, nodes_truenodeids=%d, nodes_falsenodeids=%d, nodes_missing_value_tracks_true=%d present=%v)",
			len(nodeTreeIDs), len(nodeNodeIDs), len(nodeFeatureIDs), len(nodeModes), len(nodeValues), len(nodeTrueIDs), len(nodeFalseIDs), len(nodeMissingTrue), okMissing)
	}
	if !okMissing {
		nodeMissingTrue = make([]int64, nNodes)
	}
	for i, mode := range nodeModes {
		switch mode {
		case "LEAF", "BRANCH_LT", "BRANCH_LEQ", "BRANCH_GT", "BRANCH_GTE", "BRANCH_EQ", "BRANCH_NEQ":
		default:
			return nil, fmt.Errorf("unsupported ONNX node mode %q (node tree %d id %d)", mode, nodeTreeIDs[i], nodeNodeIDs[i])
		}
	}

	targetTreeIDs, _ := intAttr("target_treeids")
	targetNodeIDs, _ := intAttr("target_nodeids")
	targetIDs, _ := intAttr("target_ids")
	targetWeights, _, err := onnxAttrFloatVectorOrTensor(attrs, "target_weights", "target_weights_as_tensor", "TreeEnsembleRegressor")
	if err != nil {
		return nil, err
	}
	if len(targetTreeIDs) == 0 {
		return nil, fmt.Errorf("invalid ONNX TreeEnsembleRegressor: no target entries")
	}
	if len(targetNodeIDs) != len(targetTreeIDs) || len(targetIDs) != len(targetTreeIDs) || len(targetWeights) != len(targetTreeIDs) {
		return nil, fmt.Errorf("invalid ONNX TreeEnsembleRegressor: target attribute arrays have inconsistent lengths (target_treeids=%d, target_nodeids=%d, target_ids=%d, target_weights/target_weights_as_tensor=%d)",
			len(targetTreeIDs), len(targetNodeIDs), len(targetIDs), len(targetWeights))
	}

	nTargets := 0
	if v, ok := onnxAttrIntScalar(attrs, "n_targets"); ok {
		if v <= 0 {
			return nil, fmt.Errorf("invalid ONNX TreeEnsembleRegressor n_targets=%d", v)
		}
		nTargets = int(v)
	}
	maxTargetID := int64(-1)
	for _, tid := range targetIDs {
		if tid < 0 {
			return nil, fmt.Errorf("invalid ONNX target id %d", tid)
		}
		if tid > maxTargetID {
			maxTargetID = tid
		}
	}
	if nTargets == 0 {
		nTargets = int(maxTargetID) + 1
	}
	if nTargets <= 0 {
		return nil, fmt.Errorf("invalid ONNX TreeEnsembleRegressor output targets %d", nTargets)
	}
	if int(maxTargetID) >= nTargets {
		return nil, fmt.Errorf("invalid ONNX target id %d for n_targets=%d", maxTargetID, nTargets)
	}
	for _, ci := range targetIDs {
		if int(ci) >= nTargets {
			return nil, fmt.Errorf("invalid ONNX target id %d for n_targets=%d", ci, nTargets)
		}
	}

	baseValues, _, err := onnxAttrFloatVectorOrTensor(attrs, "base_values", "base_values_as_tensor", "TreeEnsembleRegressor")
	if err != nil {
		return nil, err
	}
	baseScore := make([]float32, nTargets)
	if len(baseValues) == 0 {
		// leave zeros
	} else if len(baseValues) == 1 {
		for i := range baseScore {
			baseScore[i] = baseValues[0]
		}
	} else if len(baseValues) == nTargets {
		copy(baseScore, baseValues)
	} else {
		return nil, fmt.Errorf("invalid ONNX base_values length %d for %d targets", len(baseValues), nTargets)
	}
	for _, v := range baseScore {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("invalid ONNX base value %v", v)
		}
	}

	aggregate, err := onnxAttrString(attrs, "aggregate_function", "SUM")
	if err != nil {
		return nil, err
	}
	if aggregate != "SUM" && aggregate != "AVERAGE" {
		return nil, fmt.Errorf("unsupported ONNX aggregate_function %q (supported: SUM, AVERAGE)", aggregate)
	}
	postTransform, err := onnxAttrString(attrs, "post_transform", "NONE")
	if err != nil {
		return nil, err
	}
	objective, err := onnxObjective(postTransform, false, nTargets)
	if err != nil {
		return nil, err
	}
	numFeature, err := onnxInputFeatureCount(node, graph, nodeFeatureIDs, "regressor")
	if err != nil {
		return nil, err
	}

	nodeEntries := make(map[int64][]int)
	for i, tid := range nodeTreeIDs {
		nodeEntries[tid] = append(nodeEntries[tid], i)
	}
	treeIDs := make([]int64, 0, len(nodeEntries))
	for tid := range nodeEntries {
		treeIDs = append(treeIDs, tid)
	}
	sort.Slice(treeIDs, func(i, j int) bool { return treeIDs[i] < treeIDs[j] })
	targetEntries := make(map[int64][]int)
	for i, tid := range targetTreeIDs {
		if _, ok := nodeEntries[tid]; !ok {
			return nil, fmt.Errorf("invalid ONNX TreeEnsembleRegressor: target tree id %d has no nodes", tid)
		}
		targetEntries[tid] = append(targetEntries[tid], i)
	}

	trees := make([]*Tree, 0, len(treeIDs))
	treeInfo := make([]int32, 0, len(treeIDs))
	for _, tid := range treeIDs {
		indices := nodeEntries[tid]
		n := len(indices)
		targetIdx := targetEntries[tid]
		if len(targetIdx) == 0 {
			return nil, fmt.Errorf("invalid ONNX TreeEnsembleRegressor: tree %d has no target leaf entries", tid)
		}
		lookupNode, err := onnxNodeIndexer(tid, indices, nodeNodeIDs)
		if err != nil {
			return nil, err
		}
		targetSet := make(map[int64]bool)
		for _, ci := range targetIdx {
			targetSet[targetIDs[ci]] = true
		}
		vectorSize := 1
		if len(targetSet) > 1 {
			vectorSize = nTargets
		}
		var scalarLeaves []float32
		var vectorLeaves []float32
		if vectorSize > 1 {
			vectorLeaves = make([]float32, n*vectorSize)
		} else {
			scalarLeaves = make([]float32, n)
		}
		for _, ci := range targetIdx {
			dense, ok := lookupNode(targetNodeIDs[ci])
			if !ok {
				return nil, fmt.Errorf("invalid ONNX TreeEnsembleRegressor tree %d: target node id %d not found", tid, targetNodeIDs[ci])
			}
			if vectorSize > 1 {
				vectorLeaves[dense*vectorSize+int(targetIDs[ci])] += targetWeights[ci]
			} else {
				scalarLeaves[dense] += targetWeights[ci]
			}
		}
		tree, err := buildONNXTreeFromIndices(tid, indices, nodeNodeIDs, nodeFeatureIDs, nodeTrueIDs, nodeFalseIDs,
			nodeMissingTrue, nodeModes, nodeValues, numFeature, scalarLeaves, vectorLeaves, vectorSize)
		if err != nil {
			return nil, err
		}
		for _, ci := range targetIdx {
			dense, _ := lookupNode(targetNodeIDs[ci])
			if tree.Left[dense] != -1 {
				return nil, fmt.Errorf("invalid ONNX TreeEnsembleRegressor tree %d node %d: target entry on non-leaf node", tid, targetNodeIDs[ci])
			}
		}
		trees = append(trees, tree)
		if vectorSize > 1 {
			treeInfo = append(treeInfo, 0)
		} else {
			var targetID int64
			for t := range targetSet {
				targetID = t
			}
			treeInfo = append(treeInfo, int32(targetID))
		}
	}
	if len(trees) == 0 {
		return nil, fmt.Errorf("invalid ONNX TreeEnsembleRegressor: no trees")
	}

	var weightDrop []float32
	if aggregate == "AVERAGE" {
		weightDrop = make([]float32, len(trees))
		w := float32(1.0 / float64(len(trees)))
		for i := range weightDrop {
			weightDrop[i] = w
		}
	}

	allVector := true
	anyVector := false
	for _, t := range trees {
		if t.isVectorLeaf() {
			anyVector = true
		} else {
			allVector = false
		}
	}
	var indptr []int32
	switch {
	case allVector || nTargets == 1:
		indptr = make([]int32, len(trees)+1)
		for i := range trees {
			indptr[i] = int32(i)
		}
		indptr[len(trees)] = int32(len(trees))
	case !anyVector && len(trees)%nTargets == 0:
		cyclic := true
		for i, g := range treeInfo {
			if int(g) != i%nTargets {
				cyclic = false
				break
			}
		}
		if cyclic {
			layers := len(trees) / nTargets
			indptr = make([]int32, layers+1)
			for i := 1; i <= layers; i++ {
				indptr[i] = int32(i * nTargets)
			}
		}
	}
	if indptr == nil {
		indptr = []int32{0, int32(len(trees))}
	}

	attrsMap := map[string]string{
		"onnx_post_transform":     postTransform,
		"onnx_aggregate_function": aggregate,
	}
	m := &Model{
		Version:         [3]int{3, 0, 0},
		numFeatures:     numFeature,
		numClasses:      0,
		numTargets:      nTargets,
		outputGroups:    nTargets,
		Objective:       objective,
		BoosterName:     "gbtree",
		Trees:           trees,
		TreeInfo:        treeInfo,
		IterationIndptr: indptr,
		NumParallelTree: 1,
		WeightDrop:      weightDrop,
		BaseScore:       baseScore,
		Attributes:      attrsMap,
		bestIteration:   -1,
		format:          FormatONNX,
		onnxTask:        "regressor",
	}
	return m, nil
}

func onnxTensorIntsAttr(attrs map[string]*onnxAttribute, name, nodeType string) ([]int64, bool, error) {
	a, ok := attrs[name]
	if !ok {
		return nil, false, nil
	}
	if a.t != nil {
		v, err := onnxTensorInts(a.t, name)
		if err != nil {
			return nil, false, fmt.Errorf("invalid ONNX %s attribute %s: %w", nodeType, name, err)
		}
		return v, true, nil
	}
	return a.ints, true, nil
}

func onnxTensorFloatsAttr(attrs map[string]*onnxAttribute, name, nodeType string) ([]float32, bool, error) {
	if a, ok := attrs[name]; ok {
		if a.t != nil {
			v, err := onnxTensorFloats(a.t, name)
			if err != nil {
				return nil, false, fmt.Errorf("invalid ONNX %s attribute %s: %w", nodeType, name, err)
			}
			return v, true, nil
		}
		return a.floats, true, nil
	}
	return nil, false, nil
}

func modelFromONNXTreEnsemble(node *onnxNode, graph *onnxGraph) (*Model, error) {
	const opType = "TreeEnsemble"
	attrs := node.attrs
	intAttr := func(name string) ([]int64, bool, error) { return onnxTensorIntsAttr(attrs, name, opType) }
	floatAttr := func(name string) ([]float32, bool, error) { return onnxTensorFloatsAttr(attrs, name, opType) }

	nodesTrueNode, ok, err := intAttr("nodes_truenodeids")
	if err != nil || !ok {
		if err == nil {
			err = fmt.Errorf("missing nodes_truenodeids")
		}
		return nil, err
	}
	nodesFalseNode, ok, err := intAttr("nodes_falsenodeids")
	if err != nil || !ok {
		if err == nil {
			err = fmt.Errorf("missing nodes_falsenodeids")
		}
		return nil, err
	}
	nodesTrueLeaf, ok, err := intAttr("nodes_trueleafs")
	if err != nil || !ok {
		if err == nil {
			err = fmt.Errorf("missing nodes_trueleafs")
		}
		return nil, err
	}
	nodesFalseLeaf, ok, err := intAttr("nodes_falseleafs")
	if err != nil || !ok {
		if err == nil {
			err = fmt.Errorf("missing nodes_falseleafs")
		}
		return nil, err
	}
	nodeFeatures, ok, err := intAttr("nodes_featureids")
	if err != nil || !ok {
		if err == nil {
			err = fmt.Errorf("missing nodes_featureids")
		}
		return nil, err
	}
	treeRoots, ok, err := intAttr("tree_roots")
	if err != nil || !ok || len(treeRoots) == 0 {
		if err == nil {
			err = fmt.Errorf("missing or empty tree_roots")
		}
		return nil, err
	}
	leafTargets, ok, err := intAttr("leaf_targetids")
	if err != nil || !ok {
		if err == nil {
			err = fmt.Errorf("missing leaf_targetids")
		}
		return nil, err
	}
	nodesSplits, ok, err := floatAttr("nodes_splits")
	if err != nil || !ok {
		if err == nil {
			err = fmt.Errorf("missing nodes_splits")
		}
		return nil, err
	}
	nodesModes, ok, err := intAttr("nodes_modes")
	if err != nil || !ok {
		if err == nil {
			err = fmt.Errorf("missing nodes_modes")
		}
		return nil, err
	}
	leafWeights, ok, err := floatAttr("leaf_weights")
	if err != nil || !ok {
		if err == nil {
			err = fmt.Errorf("missing leaf_weights")
		}
		return nil, err
	}
	nodeMissingTrue, okMissing, err := intAttr("nodes_missing_value_tracks_true")
	if err != nil {
		return nil, err
	}

	nNodes := len(nodesTrueNode)
	if nNodes == 0 {
		return nil, fmt.Errorf("invalid ONNX TreeEnsemble: no nodes")
	}
	if len(nodesFalseNode) != nNodes || len(nodesTrueLeaf) != nNodes || len(nodesFalseLeaf) != nNodes ||
		len(nodeFeatures) != nNodes || len(nodesSplits) != nNodes || len(nodesModes) != nNodes ||
		(okMissing && len(nodeMissingTrue) != nNodes) {
		return nil, fmt.Errorf("invalid ONNX TreeEnsemble: node attribute arrays have inconsistent lengths (nodes_truenodeids=%d, nodes_falsenodeids=%d, nodes_trueleafs=%d, nodes_falseleafs=%d, nodes_featureids=%d, nodes_splits=%d, nodes_modes=%d, nodes_missing_value_tracks_true=%d present=%v)",
			len(nodesTrueNode), len(nodesFalseNode), len(nodesTrueLeaf), len(nodesFalseLeaf), len(nodeFeatures), len(nodesSplits), len(nodesModes), len(nodeMissingTrue), okMissing)
	}
	if !okMissing {
		nodeMissingTrue = make([]int64, nNodes)
	}
	nLeaves := len(leafWeights)
	if nLeaves == 0 || len(leafTargets) != nLeaves {
		return nil, fmt.Errorf("invalid ONNX TreeEnsemble: leaf_weights/leaf_targetids length mismatch")
	}
	for i := 0; i < nNodes; i++ {
		if nodesTrueLeaf[i] != 0 && nodesTrueLeaf[i] != 1 || nodesFalseLeaf[i] != 0 && nodesFalseLeaf[i] != 1 {
			return nil, fmt.Errorf("invalid ONNX TreeEnsemble: node %d leaf flag is not 0/1", i)
		}
		if nodesModes[i] < 0 || nodesModes[i] > 6 {
			return nil, fmt.Errorf("invalid ONNX TreeEnsemble: node %d mode %d", i, nodesModes[i])
		}
	}

	nTargets := 0
	if v, ok := onnxAttrIntScalar(attrs, "n_targets"); ok {
		if v <= 0 {
			return nil, fmt.Errorf("invalid ONNX TreeEnsemble n_targets=%d", v)
		}
		nTargets = int(v)
	}
	maxTargetID := int64(-1)
	for _, tid := range leafTargets {
		if tid < 0 {
			return nil, fmt.Errorf("invalid ONNX TreeEnsemble leaf target id %d", tid)
		}
		if tid > maxTargetID {
			maxTargetID = tid
		}
	}
	if nTargets == 0 {
		nTargets = int(maxTargetID) + 1
	}
	if nTargets <= 0 || int(maxTargetID) >= nTargets {
		return nil, fmt.Errorf("invalid ONNX TreeEnsemble target layout: n_targets=%d max_target_id=%d", nTargets, maxTargetID)
	}

	aggregateCode, okAgg := onnxAttrIntScalar(attrs, "aggregate_function")
	if !okAgg {
		aggregateCode = 1 // SUM
	}
	var aggregate string
	switch aggregateCode {
	case 0:
		aggregate = "AVERAGE"
	case 1:
		aggregate = "SUM"
	case 2, 3:
		return nil, fmt.Errorf("unsupported ONNX aggregate_function code %d (MIN/MAX are not supported)", aggregateCode)
	default:
		return nil, fmt.Errorf("invalid ONNX aggregate_function code %d", aggregateCode)
	}
	postCode, okPost := onnxAttrIntScalar(attrs, "post_transform")
	if !okPost {
		postCode = 0 // NONE
	}
	var postTransform string
	switch postCode {
	case 0:
		postTransform = "NONE"
	case 1:
		// ONNX Runtime maps post_transform as 1=LOGISTIC, 2=SOFTMAX (the
		// order used by its POST_EVAL_TRANSFORM enum).
		postTransform = "LOGISTIC"
	case 2:
		postTransform = "SOFTMAX"
	case 3:
		postTransform = "SOFTMAX_ZERO"
	case 4:
		postTransform = "PROBIT"
	default:
		return nil, fmt.Errorf("invalid ONNX post_transform code %d", postCode)
	}
	objective, err := onnxObjective(postTransform, false, nTargets)
	if err != nil {
		return nil, err
	}

	membershipValues, okMembership, err := floatAttr("membership_values")
	if err != nil {
		return nil, err
	}
	var membershipSets [][]float32
	if okMembership {
		var current []float32
		for _, v := range membershipValues {
			if math.IsNaN(float64(v)) {
				membershipSets = append(membershipSets, current)
				current = nil
				continue
			}
			current = append(current, v)
		}
		if len(current) > 0 {
			membershipSets = append(membershipSets, current)
		}
		for i := range membershipSets {
			vals := membershipSets[i]
			sort.Slice(vals, func(a, b int) bool { return vals[a] < vals[b] })
		}
	}
	memberSetsByNode := make(map[int][]float32)
	{
		setIdx := 0
		for i, mode := range nodesModes {
			if mode != 6 {
				continue
			}
			if setIdx >= len(membershipSets) {
				return nil, fmt.Errorf("invalid ONNX TreeEnsemble: missing membership_values set for BRANCH_MEMBER node %d", i)
			}
			memberSetsByNode[i] = membershipSets[setIdx]
			setIdx++
		}
		if setIdx != len(membershipSets) {
			return nil, fmt.Errorf("invalid ONNX TreeEnsemble: membership_values has %d sets, but %d BRANCH_MEMBER nodes", len(membershipSets), setIdx)
		}
	}

	numFeature, err := onnxInputFeatureCount(node, graph, nodeFeatures, "TreeEnsemble")
	if err != nil {
		return nil, err
	}

	isLeaf := func(i int) bool {
		return nodesTrueLeaf[i] != 0 && nodesFalseLeaf[i] != 0 && nodesTrueNode[i] == nodesFalseNode[i]
	}

	trees := make([]*Tree, 0, len(treeRoots))
	treeInfo := make([]int32, 0, len(treeRoots))
	for ti, root64 := range treeRoots {
		if root64 < 0 || int(root64) >= nNodes {
			return nil, fmt.Errorf("invalid ONNX TreeEnsemble tree %d: root %d out of range", ti, root64)
		}
		root := int(root64)
		// Collect reachable nodes/leaves and target set for this tree.
		state := make(map[int]uint8)
		reachable := make(map[int]bool)
		targetSet := make(map[int64]bool)
		var collect func(int) error
		collect = func(gi int) error {
			if gi < 0 || gi >= nNodes {
				return fmt.Errorf("node %d out of range", gi)
			}
			if state[gi] == 1 {
				return fmt.Errorf("cycle at node %d", gi)
			}
			if state[gi] == 2 {
				return nil
			}
			state[gi] = 1
			reachable[gi] = true
			if isLeaf(gi) {
				leafID := nodesTrueNode[gi]
				if leafID < 0 || int(leafID) >= nLeaves {
					return fmt.Errorf("leaf id %d out of range", leafID)
				}
				targetSet[leafTargets[leafID]] = true
				state[gi] = 2
				return nil
			}
			if nodesTrueLeaf[gi] == 0 {
				if err := collect(int(nodesTrueNode[gi])); err != nil {
					return err
				}
			} else {
				leafID := nodesTrueNode[gi]
				if leafID < 0 || int(leafID) >= nLeaves {
					return fmt.Errorf("leaf id %d out of range", leafID)
				}
				targetSet[leafTargets[leafID]] = true
			}
			if nodesFalseLeaf[gi] == 0 {
				if err := collect(int(nodesFalseNode[gi])); err != nil {
					return err
				}
			} else {
				leafID := nodesFalseNode[gi]
				if leafID < 0 || int(leafID) >= nLeaves {
					return fmt.Errorf("leaf id %d out of range", leafID)
				}
				targetSet[leafTargets[leafID]] = true
			}
			state[gi] = 2
			return nil
		}
		if err := collect(root); err != nil {
			return nil, fmt.Errorf("invalid ONNX TreeEnsemble tree %d: %w", ti, err)
		}
		vectorSize := 1
		if len(targetSet) > 1 {
			vectorSize = nTargets
		}

		tree := &Tree{}
		denseOf := make(map[int]int)
		leafDense := make(map[int]int)
		buildState := make(map[int]uint8)
		appendNode := func() int {
			idx := len(tree.Left)
			tree.Left = append(tree.Left, 0)
			tree.Right = append(tree.Right, 0)
			tree.SplitIndex = append(tree.SplitIndex, 0)
			tree.Value = append(tree.Value, 0)
			tree.DefaultLeft = append(tree.DefaultLeft, false)
			tree.CatStart = append(tree.CatStart, int32(len(tree.Categories)))
			tree.CatEnd = append(tree.CatEnd, int32(len(tree.Categories)))
			if tree.SplitOp != nil {
				tree.SplitOp = append(tree.SplitOp, 0)
			}
			if tree.SplitType != nil {
				tree.SplitType = append(tree.SplitType, 0)
			}
			if tree.MemberStart != nil {
				tree.MemberStart = append(tree.MemberStart, int32(len(tree.MemberValues)))
				tree.MemberEnd = append(tree.MemberEnd, int32(len(tree.MemberValues)))
			}
			if vectorSize > 1 {
				for k := 0; k < vectorSize; k++ {
					tree.LeafValues = append(tree.LeafValues, 0)
				}
			}
			return idx
		}
		addLeaf := func(leafID int64) (int, error) {
			if leafID < 0 || int(leafID) >= nLeaves {
				return 0, fmt.Errorf("leaf id %d out of range", leafID)
			}
			if d, ok := leafDense[int(leafID)]; ok {
				return d, nil
			}
			d := appendNode()
			tree.Left[d] = -1
			tree.Right[d] = -1
			w := leafWeights[leafID]
			target := int(leafTargets[leafID])
			if vectorSize > 1 {
				if target < 0 || target >= vectorSize {
					return 0, fmt.Errorf("leaf target %d out of range", target)
				}
				tree.LeafVectorSize = vectorSize
				tree.LeafValues[d*vectorSize+target] = w
			} else {
				tree.Value[d] = w
			}
			leafDense[int(leafID)] = d
			return d, nil
		}
		var buildNode func(int) (int, error)
		buildNode = func(gi int) (int, error) {
			if gi < 0 || gi >= nNodes {
				return 0, fmt.Errorf("node %d out of range", gi)
			}
			if buildState[gi] == 1 {
				return 0, fmt.Errorf("cycle at node %d", gi)
			}
			if d, ok := denseOf[gi]; ok {
				return d, nil
			}
			if isLeaf(gi) {
				leafID := nodesTrueNode[gi]
				d, err := addLeaf(leafID)
				if err != nil {
					return 0, err
				}
				denseOf[gi] = d
				return d, nil
			}
			buildState[gi] = 1
			d := appendNode()
			denseOf[gi] = d
			resolveChild := func(leafFlag, id int64) (int, error) {
				if leafFlag != 0 {
					return addLeaf(id)
				}
				return buildNode(int(id))
			}
			trueChild, err := resolveChild(nodesTrueLeaf[gi], nodesTrueNode[gi])
			if err != nil {
				return 0, err
			}
			falseChild, err := resolveChild(nodesFalseLeaf[gi], nodesFalseNode[gi])
			if err != nil {
				return 0, err
			}
			fid := nodeFeatures[gi]
			if fid < 0 || int(fid) >= numFeature {
				return 0, fmt.Errorf("node feature id %d out of range", fid)
			}
			tree.SplitIndex[d] = uint32(fid)
			mode := nodesModes[gi]
			if mode == 6 { // BRANCH_MEMBER
				set := memberSetsByNode[gi]
				if tree.SplitType == nil {
					tree.SplitType = make([]uint8, len(tree.Left))
				}
				if tree.MemberStart == nil {
					tree.MemberStart = make([]int32, len(tree.Left))
					tree.MemberEnd = make([]int32, len(tree.Left))
				}
				base := int32(len(tree.MemberValues))
				tree.MemberValues = append(tree.MemberValues, set...)
				tree.MemberStart[d] = base
				tree.MemberEnd[d] = int32(len(tree.MemberValues))
				tree.SplitType[d] = 2
				// Tree.routeLeft returns true when not a member, so map ONNX
				// false branch to Left and true (member) branch to Right.
				tree.Left[d] = int32(falseChild)
				tree.Right[d] = int32(trueChild)
				tree.DefaultLeft[d] = nodeMissingTrue[gi] == 0
			} else {
				op := uint8(splitOpLT)
				switch mode {
				case 0:
					op = splitOpLE
				case 1:
					op = splitOpLT
				case 2:
					op = splitOpGE
				case 3:
					op = splitOpGT
				case 4:
					op = splitOpEQ
				case 5:
					op = splitOpNE
				default:
					return 0, fmt.Errorf("unsupported ONNX TreeEnsemble node mode %d (tree %d node %d)", mode, ti, gi)
				}
				tree.Left[d] = int32(trueChild)
				tree.Right[d] = int32(falseChild)
				tree.Value[d] = nodesSplits[gi]
				tree.DefaultLeft[d] = nodeMissingTrue[gi] != 0
				if op != splitOpLT {
					if tree.SplitOp == nil {
						tree.SplitOp = make([]uint8, len(tree.Left))
					}
					tree.SplitOp[d] = op
				}
			}
			buildState[gi] = 2
			return d, nil
		}
		if _, err := buildNode(root); err != nil {
			return nil, fmt.Errorf("invalid ONNX TreeEnsemble tree %d: %w", ti, err)
		}
		if err := validateTreeGraph(tree); err != nil {
			return nil, fmt.Errorf("invalid ONNX TreeEnsemble tree %d: %w", ti, err)
		}
		var targetID int64
		for t := range targetSet {
			targetID = t
		}
		if vectorSize > 1 {
			tree.LeafVectorSize = vectorSize
			treeInfo = append(treeInfo, 0)
		} else {
			treeInfo = append(treeInfo, int32(targetID))
		}
		trees = append(trees, tree)
	}

	if len(trees) == 0 {
		return nil, fmt.Errorf("invalid ONNX TreeEnsemble: no trees")
	}

	var weightDrop []float32
	if aggregate == "AVERAGE" {
		weightDrop = make([]float32, len(trees))
		w := float32(1.0 / float64(len(trees)))
		for i := range weightDrop {
			weightDrop[i] = w
		}
	}
	allVector := true
	anyVector := false
	for _, t := range trees {
		if t.isVectorLeaf() {
			anyVector = true
		} else {
			allVector = false
		}
	}
	var indptr []int32
	switch {
	case allVector || nTargets == 1:
		indptr = make([]int32, len(trees)+1)
		for i := range trees {
			indptr[i] = int32(i)
		}
		indptr[len(trees)] = int32(len(trees))
	case !anyVector && len(trees)%nTargets == 0:
		cyclic := true
		for i, g := range treeInfo {
			if int(g) != i%nTargets {
				cyclic = false
				break
			}
		}
		if cyclic {
			layers := len(trees) / nTargets
			indptr = make([]int32, layers+1)
			for i := 1; i <= layers; i++ {
				indptr[i] = int32(i * nTargets)
			}
		}
	}
	if indptr == nil {
		indptr = []int32{0, int32(len(trees))}
	}

	m := &Model{
		Version:         [3]int{3, 0, 0},
		numFeatures:     numFeature,
		numClasses:      0,
		numTargets:      nTargets,
		outputGroups:    nTargets,
		Objective:       objective,
		BoosterName:     "gbtree",
		Trees:           trees,
		TreeInfo:        treeInfo,
		IterationIndptr: indptr,
		NumParallelTree: 1,
		WeightDrop:      weightDrop,
		BaseScore:       make([]float32, nTargets),
		Attributes: map[string]string{
			"onnx_post_transform":     postTransform,
			"onnx_aggregate_function": aggregate,
			"onnx_op":                 opType,
		},
		bestIteration: -1,
		format:        FormatONNX,
		onnxTask:      "ensemble",
	}
	return m, nil
}

func onnxBranchOp(mode string) uint8 {
	switch mode {
	case "BRANCH_LEQ":
		return splitOpLE
	case "BRANCH_GT":
		return splitOpGT
	case "BRANCH_GTE":
		return splitOpGE
	case "BRANCH_EQ":
		return splitOpEQ
	case "BRANCH_NEQ":
		return splitOpNE
	default:
		return splitOpLT
	}
}

func onnxObjective(postTransform string, binary bool, outputGroups int) (Objective, error) {
	switch postTransform {
	case "LOGISTIC":
		if binary {
			return Objective{Name: "binary:logistic", kind: objectiveLogistic}, nil
		}
		return Objective{Name: "reg:logistic", kind: objectiveLogistic}, nil
	case "SOFTMAX", "SOFTMAX_ZERO":
		if postTransform == "SOFTMAX_ZERO" {
			return Objective{}, fmt.Errorf("unsupported ONNX post_transform %q", postTransform)
		}
		if outputGroups <= 1 {
			return Objective{}, fmt.Errorf("invalid SOFTMAX output groups %d", outputGroups)
		}
		return Objective{Name: "multi:softprob", kind: objectiveSoftmax, numClasses: outputGroups}, nil
	case "", "NONE":
		return Objective{Name: "identity", kind: objectiveIdentity}, nil
	default:
		return Objective{}, fmt.Errorf("unsupported ONNX post_transform %q", postTransform)
	}
}

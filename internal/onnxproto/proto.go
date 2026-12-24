// Package onnxproto implements the small subset of the ONNX protobuf wire
// format needed by Boostree's neural inference runtime. It intentionally has no
// external dependencies.
package onnxproto

import (
	"encoding/binary"
	"fmt"
	"math"
)

type pbReader struct {
	data []byte
	pos  int
}

func (r *pbReader) done() bool { return r.pos >= len(r.data) }

func (r *pbReader) readVarint() (uint64, error) {
	var v uint64
	for i := 0; i < 10; i++ {
		if r.pos >= len(r.data) {
			return 0, fmt.Errorf("unexpected end of protobuf varint")
		}
		b := r.data[r.pos]
		r.pos++
		if i == 9 && b > 1 {
			return 0, fmt.Errorf("protobuf varint overflow")
		}
		v |= uint64(b&0x7f) << (7 * i)
		if b < 0x80 {
			return v, nil
		}
	}
	return 0, fmt.Errorf("protobuf varint too long")
}

func (r *pbReader) readKey() (int, int, error) {
	v, err := r.readVarint()
	if err != nil {
		return 0, 0, err
	}
	return int(v >> 3), int(v & 7), nil
}

func (r *pbReader) readLen() ([]byte, error) {
	n, err := r.readVarint()
	if err != nil {
		return nil, err
	}
	if n > uint64(len(r.data)-r.pos) {
		return nil, fmt.Errorf("protobuf field length %d exceeds remaining %d bytes", n, len(r.data)-r.pos)
	}
	b := r.data[r.pos : r.pos+int(n)]
	r.pos += int(n)
	return b, nil
}

func (r *pbReader) readFixed32() (uint32, error) {
	if len(r.data)-r.pos < 4 {
		return 0, fmt.Errorf("unexpected end of protobuf fixed32")
	}
	v := binary.LittleEndian.Uint32(r.data[r.pos:])
	r.pos += 4
	return v, nil
}

func (r *pbReader) readFixed64() (uint64, error) {
	if len(r.data)-r.pos < 8 {
		return 0, fmt.Errorf("unexpected end of protobuf fixed64")
	}
	v := binary.LittleEndian.Uint64(r.data[r.pos:])
	r.pos += 8
	return v, nil
}

func (r *pbReader) skip(wire int) error {
	switch wire {
	case 0:
		_, err := r.readVarint()
		return err
	case 1:
		if len(r.data)-r.pos < 8 {
			return fmt.Errorf("unexpected end of protobuf fixed64")
		}
		r.pos += 8
		return nil
	case 2:
		_, err := r.readLen()
		return err
	case 5:
		if len(r.data)-r.pos < 4 {
			return fmt.Errorf("unexpected end of protobuf fixed32")
		}
		r.pos += 4
		return nil
	default:
		return fmt.Errorf("invalid protobuf wire type %d", wire)
	}
}

// Attribute corresponds to ONNX AttributeProto.
type Attribute struct {
	Name string

	F float32
	I int64
	S string
	T *Tensor

	Floats  []float32
	Ints    []int64
	Strings []string

	HasF       bool
	HasI       bool
	HasS       bool
	HasT       bool
	HasFloats  bool
	HasInts    bool
	HasStrings bool
}

// Tensor corresponds to ONNX TensorProto (raw fields are retained until
// decoded by the graph loader).
type Tensor struct {
	Name         string
	Dims         []int64
	DataType     int32
	FloatData    []float32
	DoubleData   []float64
	Int32Data    []int64
	Int64Data    []int64
	Uint64Data   []int64
	StringData   []string
	RawData      []byte
	ExternalData bool
	DataLocation int32
}

// Node corresponds to ONNX NodeProto.
type Node struct {
	Name    string
	OpType  string
	Domain  string
	Input   []string
	Output  []string
	Attrs   map[string]*Attribute
	Index   int
	RawJSON []byte
}

// ValueInfo corresponds to ONNX ValueInfoProto for tensor inputs/outputs.
type ValueInfo struct {
	Name     string
	ElemType int32
	Shape    []int // -1 denotes a symbolic/unknown dimension
	HasShape bool
}

// Graph corresponds to ONNX GraphProto.
type Graph struct {
	Name               string
	Nodes              []Node
	Initializers       []Tensor
	Inputs             []ValueInfo
	Outputs            []ValueInfo
	SparseInitializers bool
}

// Opset corresponds to ONNX OperatorSetIdProto.
type Opset struct {
	Domain  string
	Version int64
}

// Model corresponds to ONNX ModelProto.
type Model struct {
	IRVersion       int64
	ProducerName    string
	ProducerVersion string
	Opsets          []Opset
	Graph           *Graph
}

const (
	// TensorProto data types.
	DataTypeUndefined  = 0
	DataTypeFloat      = 1
	DataTypeUint8      = 2
	DataTypeInt8       = 3
	DataTypeUint16     = 4
	DataTypeInt16      = 5
	DataTypeInt32      = 6
	DataTypeInt64      = 7
	DataTypeString     = 8
	DataTypeBool       = 9
	DataTypeFloat16    = 10
	DataTypeDouble     = 11
	DataTypeUint32     = 12
	DataTypeUint64     = 13
	DataTypeComplex64  = 14
	DataTypeComplex128 = 15
	DataTypeBFloat16   = 16
)

// Parse decodes a serialized ModelProto.
func Parse(data []byte) (*Model, error) {
	if len(data) == 0 {
		return nil, fmt.Errorf("empty ONNX model")
	}
	m := &Model{}
	r := &pbReader{data: data}
	var graph *Graph
	for !r.done() {
		field, wire, err := r.readKey()
		if err != nil {
			return nil, err
		}
		switch field {
		case 1: // ir_version
			if wire != 0 {
				return nil, fmt.Errorf("invalid ONNX ir_version wire type %d", wire)
			}
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			m.IRVersion = int64(v)
		case 2: // producer_name
			if wire != 2 {
				return nil, fmt.Errorf("invalid ONNX producer_name wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			m.ProducerName = string(b)
		case 3: // producer_version
			if wire != 2 {
				return nil, fmt.Errorf("invalid ONNX producer_version wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			m.ProducerVersion = string(b)
		case 7: // graph
			if wire != 2 {
				return nil, fmt.Errorf("invalid ONNX graph wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			g, err := parseGraph(b)
			if err != nil {
				return nil, err
			}
			graph = g
		case 8: // opset_import
			if wire != 2 {
				return nil, fmt.Errorf("invalid ONNX opset_import wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			op, err := parseOpset(b)
			if err != nil {
				return nil, err
			}
			m.Opsets = append(m.Opsets, op)
		default:
			if err := r.skip(wire); err != nil {
				return nil, err
			}
		}
	}
	if graph == nil {
		return nil, fmt.Errorf("ONNX model has no graph")
	}
	m.Graph = graph
	return m, nil
}

func parseOpset(data []byte) (Opset, error) {
	var op Opset
	r := &pbReader{data: data}
	for !r.done() {
		field, wire, err := r.readKey()
		if err != nil {
			return op, err
		}
		switch field {
		case 1:
			if wire != 2 {
				return op, fmt.Errorf("invalid opset domain wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return op, err
			}
			op.Domain = string(b)
		case 2:
			if wire != 0 {
				return op, fmt.Errorf("invalid opset version wire type %d", wire)
			}
			v, err := r.readVarint()
			if err != nil {
				return op, err
			}
			op.Version = int64(v)
		default:
			if err := r.skip(wire); err != nil {
				return op, err
			}
		}
	}
	return op, nil
}

func parseGraph(data []byte) (*Graph, error) {
	g := &Graph{}
	r := &pbReader{data: data}
	for !r.done() {
		field, wire, err := r.readKey()
		if err != nil {
			return nil, err
		}
		switch field {
		case 1: // node
			if wire != 2 {
				return nil, fmt.Errorf("invalid graph node wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			n, err := parseNode(b)
			if err != nil {
				return nil, err
			}
			n.Index = len(g.Nodes)
			g.Nodes = append(g.Nodes, n)
		case 2: // name
			if wire != 2 {
				return nil, fmt.Errorf("invalid graph name wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			g.Name = string(b)
		case 5: // initializer
			if wire != 2 {
				return nil, fmt.Errorf("invalid graph initializer wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			t, err := parseTensor(b)
			if err != nil {
				return nil, err
			}
			g.Initializers = append(g.Initializers, t)
		case 11: // input
			if wire != 2 {
				return nil, fmt.Errorf("invalid graph input wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			vi, err := parseValueInfo(b)
			if err != nil {
				return nil, err
			}
			g.Inputs = append(g.Inputs, vi)
		case 12: // output
			if wire != 2 {
				return nil, fmt.Errorf("invalid graph output wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			vi, err := parseValueInfo(b)
			if err != nil {
				return nil, err
			}
			g.Outputs = append(g.Outputs, vi)
		case 15: // sparse_initializer
			g.SparseInitializers = true
			if err := r.skip(wire); err != nil {
				return nil, err
			}
		default:
			if err := r.skip(wire); err != nil {
				return nil, err
			}
		}
	}
	return g, nil
}

func parseNode(data []byte) (Node, error) {
	n := Node{Attrs: make(map[string]*Attribute)}
	r := &pbReader{data: data}
	for !r.done() {
		field, wire, err := r.readKey()
		if err != nil {
			return n, err
		}
		switch field {
		case 1: // input
			if wire != 2 {
				return n, fmt.Errorf("invalid node input wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return n, err
			}
			n.Input = append(n.Input, string(b))
		case 2: // output
			if wire != 2 {
				return n, fmt.Errorf("invalid node output wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return n, err
			}
			n.Output = append(n.Output, string(b))
		case 3: // name
			if wire != 2 {
				return n, fmt.Errorf("invalid node name wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return n, err
			}
			n.Name = string(b)
		case 4: // op_type
			if wire != 2 {
				return n, fmt.Errorf("invalid node op_type wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return n, err
			}
			n.OpType = string(b)
		case 5: // attribute
			if wire != 2 {
				return n, fmt.Errorf("invalid node attribute wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return n, err
			}
			a, err := parseAttribute(b)
			if err != nil {
				return n, err
			}
			if a.Name != "" {
				n.Attrs[a.Name] = a
			}
		case 7: // domain
			if wire != 2 {
				return n, fmt.Errorf("invalid node domain wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return n, err
			}
			n.Domain = string(b)
		default:
			if err := r.skip(wire); err != nil {
				return n, err
			}
		}
	}
	return n, nil
}

func parseAttribute(data []byte) (*Attribute, error) {
	a := &Attribute{}
	r := &pbReader{data: data}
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
			a.Name = string(b)
		case 2: // f
			if wire != 5 {
				return nil, fmt.Errorf("invalid attribute f wire type %d", wire)
			}
			v, err := r.readFixed32()
			if err != nil {
				return nil, err
			}
			a.F = math.Float32frombits(v)
			a.HasF = true
		case 3: // i
			if wire != 0 {
				return nil, fmt.Errorf("invalid attribute i wire type %d", wire)
			}
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			a.I = int64(v)
			a.HasI = true
		case 4: // s
			if wire != 2 {
				return nil, fmt.Errorf("invalid attribute s wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			a.S = string(b)
			a.HasS = true
		case 5: // t
			if wire != 2 {
				return nil, fmt.Errorf("invalid attribute tensor wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			t, err := parseTensor(b)
			if err != nil {
				return nil, err
			}
			a.T = &t
			a.HasT = true
		case 7: // floats
			switch wire {
			case 2:
				b, err := r.readLen()
				if err != nil {
					return nil, err
				}
				if len(b)%4 != 0 {
					return nil, fmt.Errorf("invalid packed attribute floats length %d", len(b))
				}
				for i := 0; i < len(b); i += 4 {
					a.Floats = append(a.Floats, math.Float32frombits(binary.LittleEndian.Uint32(b[i:])))
				}
			case 5:
				v, err := r.readFixed32()
				if err != nil {
					return nil, err
				}
				a.Floats = append(a.Floats, math.Float32frombits(v))
			default:
				return nil, fmt.Errorf("invalid attribute floats wire type %d", wire)
			}
			a.HasFloats = true
		case 8: // ints
			switch wire {
			case 2:
				b, err := r.readLen()
				if err != nil {
					return nil, err
				}
				br := &pbReader{data: b}
				for !br.done() {
					v, err := br.readVarint()
					if err != nil {
						return nil, err
					}
					a.Ints = append(a.Ints, int64(v))
				}
			case 0:
				v, err := r.readVarint()
				if err != nil {
					return nil, err
				}
				a.Ints = append(a.Ints, int64(v))
			default:
				return nil, fmt.Errorf("invalid attribute ints wire type %d", wire)
			}
			a.HasInts = true
		case 9: // strings
			if wire != 2 {
				return nil, fmt.Errorf("invalid attribute strings wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			a.Strings = append(a.Strings, string(b))
			a.HasStrings = true
		default:
			if err := r.skip(wire); err != nil {
				return nil, err
			}
		}
	}
	return a, nil
}

func parseTensor(data []byte) (Tensor, error) {
	var t Tensor
	r := &pbReader{data: data}
	readPackedInts := func(b []byte, dst *[]int64) error {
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
			return t, err
		}
		switch field {
		case 1: // dims
			switch wire {
			case 0:
				v, err := r.readVarint()
				if err != nil {
					return t, err
				}
				t.Dims = append(t.Dims, int64(v))
			case 2:
				b, err := r.readLen()
				if err != nil {
					return t, err
				}
				br := &pbReader{data: b}
				for !br.done() {
					v, err := br.readVarint()
					if err != nil {
						return t, err
					}
					t.Dims = append(t.Dims, int64(v))
				}
			default:
				return t, fmt.Errorf("invalid tensor dims wire type %d", wire)
			}
		case 2: // data_type
			if wire != 0 {
				return t, fmt.Errorf("invalid tensor data_type wire type %d", wire)
			}
			v, err := r.readVarint()
			if err != nil {
				return t, err
			}
			t.DataType = int32(v)
		case 4: // float_data
			switch wire {
			case 5:
				v, err := r.readFixed32()
				if err != nil {
					return t, err
				}
				t.FloatData = append(t.FloatData, math.Float32frombits(v))
			case 2:
				b, err := r.readLen()
				if err != nil {
					return t, err
				}
				if len(b)%4 != 0 {
					return t, fmt.Errorf("invalid packed float_data length %d", len(b))
				}
				for i := 0; i < len(b); i += 4 {
					t.FloatData = append(t.FloatData, math.Float32frombits(binary.LittleEndian.Uint32(b[i:])))
				}
			default:
				return t, fmt.Errorf("invalid tensor float_data wire type %d", wire)
			}
		case 5: // int32_data
			switch wire {
			case 0:
				v, err := r.readVarint()
				if err != nil {
					return t, err
				}
				t.Int32Data = append(t.Int32Data, int64(int32(v)))
			case 2:
				b, err := r.readLen()
				if err != nil {
					return t, err
				}
				br := &pbReader{data: b}
				for !br.done() {
					v, err := br.readVarint()
					if err != nil {
						return t, err
					}
					t.Int32Data = append(t.Int32Data, int64(int32(v)))
				}
			default:
				return t, fmt.Errorf("invalid tensor int32_data wire type %d", wire)
			}
		case 6: // string_data
			if wire != 2 {
				return t, fmt.Errorf("invalid tensor string_data wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return t, err
			}
			t.StringData = append(t.StringData, string(b))
		case 7: // int64_data
			switch wire {
			case 0:
				v, err := r.readVarint()
				if err != nil {
					return t, err
				}
				t.Int64Data = append(t.Int64Data, int64(v))
			case 2:
				b, err := r.readLen()
				if err != nil {
					return t, err
				}
				if err := readPackedInts(b, &t.Int64Data); err != nil {
					return t, err
				}
			default:
				return t, fmt.Errorf("invalid tensor int64_data wire type %d", wire)
			}
		case 8: // name
			if wire != 2 {
				return t, fmt.Errorf("invalid tensor name wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return t, err
			}
			t.Name = string(b)
		case 9: // raw_data
			if wire != 2 {
				return t, fmt.Errorf("invalid tensor raw_data wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return t, err
			}
			t.RawData = append([]byte(nil), b...)
		case 10: // double_data
			switch wire {
			case 1:
				v, err := r.readFixed64()
				if err != nil {
					return t, err
				}
				t.DoubleData = append(t.DoubleData, math.Float64frombits(v))
			case 2:
				b, err := r.readLen()
				if err != nil {
					return t, err
				}
				if len(b)%8 != 0 {
					return t, fmt.Errorf("invalid packed double_data length %d", len(b))
				}
				for i := 0; i < len(b); i += 8 {
					t.DoubleData = append(t.DoubleData, math.Float64frombits(binary.LittleEndian.Uint64(b[i:])))
				}
			default:
				return t, fmt.Errorf("invalid tensor double_data wire type %d", wire)
			}
		case 11: // uint64_data
			switch wire {
			case 0:
				v, err := r.readVarint()
				if err != nil {
					return t, err
				}
				t.Uint64Data = append(t.Uint64Data, int64(v))
			case 2:
				b, err := r.readLen()
				if err != nil {
					return t, err
				}
				if err := readPackedInts(b, &t.Uint64Data); err != nil {
					return t, err
				}
			default:
				return t, fmt.Errorf("invalid tensor uint64_data wire type %d", wire)
			}
		case 13: // external_data
			t.ExternalData = true
			if err := r.skip(wire); err != nil {
				return t, err
			}
		case 14: // data_location
			if wire != 0 {
				return t, fmt.Errorf("invalid tensor data_location wire type %d", wire)
			}
			v, err := r.readVarint()
			if err != nil {
				return t, err
			}
			t.DataLocation = int32(v)
		default:
			if err := r.skip(wire); err != nil {
				return t, err
			}
		}
	}
	return t, nil
}

func parseValueInfo(data []byte) (ValueInfo, error) {
	var vi ValueInfo
	r := &pbReader{data: data}
	for !r.done() {
		field, wire, err := r.readKey()
		if err != nil {
			return vi, err
		}
		switch field {
		case 1: // name
			if wire != 2 {
				return vi, fmt.Errorf("invalid value_info name wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return vi, err
			}
			vi.Name = string(b)
		case 2: // type
			if wire != 2 {
				return vi, fmt.Errorf("invalid value_info type wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return vi, err
			}
			elem, shape, hasShape, err := parseTypeProto(b)
			if err != nil {
				return vi, err
			}
			vi.ElemType = elem
			vi.Shape = shape
			vi.HasShape = hasShape
		default:
			if err := r.skip(wire); err != nil {
				return vi, err
			}
		}
	}
	return vi, nil
}

func parseTypeProto(data []byte) (int32, []int, bool, error) {
	var elem int32
	var shape []int
	hasShape := false
	r := &pbReader{data: data}
	for !r.done() {
		field, wire, err := r.readKey()
		if err != nil {
			return 0, nil, false, err
		}
		if field == 1 { // tensor_type
			if wire != 2 {
				return 0, nil, false, fmt.Errorf("invalid tensor_type wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return 0, nil, false, err
			}
			tr := &pbReader{data: b}
			for !tr.done() {
				f, w, err := tr.readKey()
				if err != nil {
					return 0, nil, false, err
				}
				switch f {
				case 1: // elem_type
					if w != 0 {
						return 0, nil, false, fmt.Errorf("invalid tensor elem_type wire type %d", w)
					}
					v, err := tr.readVarint()
					if err != nil {
						return 0, nil, false, err
					}
					elem = int32(v)
				case 2: // shape
					if w != 2 {
						return 0, nil, false, fmt.Errorf("invalid tensor shape wire type %d", w)
					}
					sb, err := tr.readLen()
					if err != nil {
						return 0, nil, false, err
					}
					s, err := parseShape(sb)
					if err != nil {
						return 0, nil, false, err
					}
					shape = s
					hasShape = true
				default:
					if err := tr.skip(w); err != nil {
						return 0, nil, false, err
					}
				}
			}
		} else if err := r.skip(wire); err != nil {
			return 0, nil, false, err
		}
	}
	return elem, shape, hasShape, nil
}

func parseShape(data []byte) ([]int, error) {
	shape := make([]int, 0)
	r := &pbReader{data: data}
	for !r.done() {
		field, wire, err := r.readKey()
		if err != nil {
			return nil, err
		}
		if field == 1 { // dim
			if wire != 2 {
				return nil, fmt.Errorf("invalid shape dim wire type %d", wire)
			}
			b, err := r.readLen()
			if err != nil {
				return nil, err
			}
			d, err := parseShapeDim(b)
			if err != nil {
				return nil, err
			}
			shape = append(shape, d)
		} else if err := r.skip(wire); err != nil {
			return nil, err
		}
	}
	return shape, nil
}

func parseShapeDim(data []byte) (int, error) {
	r := &pbReader{data: data}
	dim := -1
	for !r.done() {
		field, wire, err := r.readKey()
		if err != nil {
			return 0, err
		}
		switch field {
		case 1: // dim_value
			if wire != 0 {
				return 0, fmt.Errorf("invalid dim_value wire type %d", wire)
			}
			v, err := r.readVarint()
			if err != nil {
				return 0, err
			}
			dim = int(int64(v))
		case 2: // dim_param
			if wire != 2 {
				return 0, fmt.Errorf("invalid dim_param wire type %d", wire)
			}
			if _, err := r.readLen(); err != nil {
				return 0, err
			}
			dim = -1
		default:
			if err := r.skip(wire); err != nil {
				return 0, err
			}
		}
	}
	return dim, nil
}

package pickle

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"unicode/utf8"
)

func isNumpyMultiarrayModule(module string) bool {
	return module == "numpy.core.multiarray" || module == "numpy._core.multiarray"
}

// NumpyArrayRaw represent numpy ndarray parsed from pickle
type NumpyArrayRaw struct {
	Type  NumpyDType
	Shape []int
	// For plain data objects array data are stored in NumpyRawBytes
	Data NumpyRawBytes
	// But in case when data objects are python objects, they are parsed to []interface{}
	DataList []interface{}
}

func (a *NumpyArrayRaw) Reduce(reduce Reduce) (err error) {
	global, ok := reduce.Callable.(Global)
	if !ok {
		return fmt.Errorf("expected Global object (got %T)", reduce.Callable)
	}
	if (global.Module == "numpy._core.numeric" || global.Module == "numpy.core.numeric") && global.Name == "_frombuffer" {
		// Protocol 5 NumPy array reconstruction:
		// _frombuffer(buffer, dtype, shape, order)
		if len(reduce.Args) != 4 {
			return fmt.Errorf("not expected _frombuffer tuple: %#v", reduce.Args)
		}
		switch x := reduce.Args[0].(type) {
		case Build, Reduce:
			if err = ParseClass(&a.Data, x); err != nil {
				return err
			}
		case Bytes:
			a.Data = []byte(x)
		case Unicode:
			a.Data = []byte(x)
		case []byte:
			a.Data = x
		default:
			return fmt.Errorf("unexpected _frombuffer buffer type %T", reduce.Args[0])
		}
		if err = ParseClass(&a.Type, reduce.Args[1]); err != nil {
			return err
		}
		a.Shape, err = shapeFromAny(reduce.Args[2])
		if err != nil {
			return err
		}
		order, err := toString(reduce.Args[3])
		if err != nil {
			return err
		}
		if order == "F" {
			return fmt.Errorf("fortran-ordered numpy arrays are not supported")
		}
		return nil
	}
	if !isNumpyMultiarrayModule(global.Module) || global.Name != "_reconstruct" {
		return fmt.Errorf("not expected numpy reconstruct callable %s.%s", global.Module, global.Name)
	}

	if len(reduce.Args) != 3 {
		return fmt.Errorf("not expected tuple: %#v", reduce.Args)
	}
	_, err = toGlobal(reduce.Args[0], "numpy", "ndarray")
	if err != nil {
		return
	}
	return
}

func (a *NumpyArrayRaw) Build(build Build) (err error) {
	// version : int, optional pickle version. If omitted defaults to 0.
	// shape : tuple
	// dtype : data-type
	// isFortran : bool
	// rawdata : string or list
	args, err := toTuple(build.Args, 5)
	if err != nil {
		return
	}
	if _, err = toInt(args[0]); err != nil {
		return fmt.Errorf("expected int object for pickle version (got %T)", args[0])
	}
	shapeTuple, ok := args[1].(Tuple)
	if !ok {
		return fmt.Errorf("expected Tuple object for shape (got %T)", args[1])
	}
	a.Shape = make([]int, 0, len(shapeTuple))
	for _, dimElement := range shapeTuple {
		dim, err := toInt(dimElement)
		if err != nil {
			return fmt.Errorf("expected int shape dimension: %w", err)
		}
		a.Shape = append(a.Shape, dim)
	}
	// parse dtype
	err = ParseClass(&a.Type, args[2])
	if err != nil {
		return
	}
	isFortran, err := toBool(args[3])
	if err != nil {
		return fmt.Errorf("expected bool/int for isFortran: %w", err)
	}
	if isFortran {
		return fmt.Errorf("fortran-ordered numpy arrays are not supported")
	}

	switch x := args[4].(type) {
	case Build, Reduce:
		err = ParseClass(&a.Data, args[4])
	case Bytes:
		a.Data = []byte(x)
	case Unicode:
		a.Data = []byte(x)
	case []byte:
		a.Data = x
	case NumpyRawBytes:
		a.Data = x
	case List:
		a.DataList = []interface{}(x)
	case Tuple:
		a.DataList = []interface{}(x)
	case Set:
		a.DataList = []interface{}(x)
	case None:
		// empty array
	default:
		err = fmt.Errorf("unexpected ndarray data type %T", args[4])
	}
	if err != nil {
		return
	}
	if a.Type.IsObject() && len(a.DataList) == 0 && len(a.Data) > 0 {
		// Some NumPy versions serialize object arrays using a byte buffer only
		// for empty arrays; keep data and let object-array callers validate.
	}
	return
}

// Len returns the product of the array shape dimensions.
func (a *NumpyArrayRaw) Len() int {
	if len(a.Shape) == 0 {
		return 0
	}
	n := 1
	for _, d := range a.Shape {
		if d < 0 {
			return 0
		}
		n *= d
	}
	return n
}

// FieldOffset returns the byte offset and dtype metadata of a structured field.
func (a *NumpyArrayRaw) Field(name string) (NumpyField, bool) {
	return a.Type.Field(name)
}

// FieldInt64 reads a field at the given element index as signed integer.
func (a *NumpyArrayRaw) FieldInt64(index int, name string) (int64, error) {
	f, ok := a.Type.Field(name)
	if !ok {
		return 0, fmt.Errorf("field %q not found in dtype %s", name, a.Type.Type)
	}
	itemSize := a.Type.Itemsize
	if itemSize <= 0 {
		return 0, fmt.Errorf("invalid itemsize %d for dtype %s", itemSize, a.Type.Type)
	}
	start := index*itemSize + f.Offset
	return readSignedInt(a.Data, start, f.Type)
}

// FieldFloat64 reads a field at the given element index as float64.
func (a *NumpyArrayRaw) FieldFloat64(index int, name string) (float64, error) {
	f, ok := a.Type.Field(name)
	if !ok {
		return 0, fmt.Errorf("field %q not found in dtype %s", name, a.Type.Type)
	}
	itemSize := a.Type.Itemsize
	if itemSize <= 0 {
		return 0, fmt.Errorf("invalid itemsize %d for dtype %s", itemSize, a.Type.Type)
	}
	start := index*itemSize + f.Offset
	return readFloat64(a.Data, start, f.Type)
}

// FieldBool reads a one-byte field at the given element index.
func (a *NumpyArrayRaw) FieldBool(index int, name string) (bool, error) {
	f, ok := a.Type.Field(name)
	if !ok {
		return false, fmt.Errorf("field %q not found in dtype %s", name, a.Type.Type)
	}
	itemSize := a.Type.Itemsize
	if itemSize <= 0 {
		return false, fmt.Errorf("invalid itemsize %d for dtype %s", itemSize, a.Type.Type)
	}
	start := index*itemSize + f.Offset
	if start < 0 || start >= len(a.Data) {
		return false, fmt.Errorf("field %q index %d out of range", name, index)
	}
	return a.Data[start] != 0, nil
}

// FieldBytes returns the raw bytes of a field at the given element index.
func (a *NumpyArrayRaw) FieldBytes(index int, name string) ([]byte, error) {
	f, ok := a.Type.Field(name)
	if !ok {
		return nil, fmt.Errorf("field %q not found in dtype %s", name, a.Type.Type)
	}
	itemSize := a.Type.Itemsize
	if itemSize <= 0 {
		return nil, fmt.Errorf("invalid itemsize %d for dtype %s", itemSize, a.Type.Type)
	}
	size := f.Type.Size()
	if size <= 0 {
		size = f.Type.Itemsize
	}
	start := index*itemSize + f.Offset
	if start < 0 || start+size > len(a.Data) {
		return nil, fmt.Errorf("field %q index %d out of range", name, index)
	}
	return a.Data[start : start+size], nil
}

// Float64Slice converts a flat ndarray of numeric dtype into []float64.
func (a *NumpyArrayRaw) Float64Slice() ([]float64, error) {
	if len(a.Shape) == 0 {
		return nil, nil
	}
	n := a.Len()
	itemsize := a.Type.Itemsize
	if itemsize <= 0 {
		itemsize = a.Type.Size()
	}
	if itemsize <= 0 {
		itemsize = typeItemsize(a.Type.BaseType())
	}
	if itemsize <= 0 {
		itemsize = 8
	}
	if len(a.Data) < n*itemsize {
		return nil, fmt.Errorf("ndarray data too short: need %d bytes, got %d", n*itemsize, len(a.Data))
	}
	base := a.Type.BaseType()
	out := make([]float64, n)
	switch {
	case len(base) > 0 && (base[0] == 'i' || base[0] == 'u'):
		for i := 0; i < n; i++ {
			start := i * itemsize
			v, err := readSignedInt(a.Data, start, NumpyDType{Type: base, LittleEndinan: a.Type.LittleEndinan, Itemsize: itemsize})
			if err != nil {
				return nil, err
			}
			out[i] = float64(v)
		}
	case base == "?" || base == "b1" || base == "bool":
		for i := 0; i < n; i++ {
			if a.Data[i*itemsize] != 0 {
				out[i] = 1
			}
		}
	case len(base) > 0 && base[0] == 'f':
		for i := 0; i < n; i++ {
			start := i * itemsize
			v, err := readFloat64(a.Data, start, NumpyDType{Type: base, LittleEndinan: a.Type.LittleEndinan, Itemsize: itemsize})
			if err != nil {
				return nil, err
			}
			out[i] = v
		}
	default:
		for i := 0; i < n; i++ {
			out[i] = utilFloat64FromBytes(a.Data[i*itemsize:(i+1)*itemsize], a.Type.LittleEndinan)
		}
	}
	return out, nil
}

type NumpyRawBytes []byte
type NumpyElementFunc func([]byte) error

func (b *NumpyRawBytes) Reduce(reduce Reduce) (err error) {
	global, ok := reduce.Callable.(Global)
	if !ok {
		return fmt.Errorf("expected Global object (got %T)", reduce.Callable)
	}
	if global.Module != "_codecs" || global.Name != "encode" {
		return fmt.Errorf("not expected Global %s.%s", global.Module, global.Name)
	}
	if len(reduce.Args) != 2 {
		return fmt.Errorf("not expected tuple: %#v", reduce.Args)
	}
	encoding := "latin1"
	if s, e := toString(reduce.Args[1]); e == nil {
		encoding = strings.ToLower(s)
	}
	switch x := reduce.Args[0].(type) {
	case Unicode:
		if encoding == "latin1" || encoding == "latin-1" || encoding == "iso-8859-1" {
			raw, err := latin1FromUnicode(x)
			if err != nil {
				return err
			}
			*b = raw
		} else {
			*b = []byte(x)
		}
	case Bytes:
		*b = []byte(x)
	case []byte:
		*b = x
	default:
		raw, err := toBytes(reduce.Args[0], -1)
		if err != nil {
			return err
		}
		*b = raw
	}
	return nil
}

func latin1FromUnicode(u Unicode) ([]byte, error) {
	out := make([]byte, 0, len(u))
	for len(u) > 0 {
		r, size := utf8.DecodeRune(u)
		if r == utf8.RuneError && size == 1 {
			// Invalid UTF-8: preserve the raw byte as Latin-1.
			out = append(out, u[0])
			u = u[1:]
			continue
		}
		if r > 0xff {
			return nil, fmt.Errorf("codec can't encode character U+%04X with latin1", r)
		}
		out = append(out, byte(r))
		u = u[size:]
	}
	return out, nil
}

func (b *NumpyRawBytes) Build(build Build) (err error) {
	return
}

// Iterate iterates over bytes chunks of length `length` and call `parse` function on each
func (b *NumpyRawBytes) Iterate(length int, parse NumpyElementFunc) (err error) {
	if length <= 0 {
		return fmt.Errorf("invalid element length %d", length)
	}
	if len(*b)%length != 0 {
		return fmt.Errorf("unexpected raw bytes length (got %d)", len(*b))
	}
	size := len(*b) / length
	for i := 0; i < size; i++ {
		err = parse((*b)[i*length : (i+1)*length])
		if err != nil {
			return
		}
	}
	return
}

// NumpyField describes one field of a structured NumPy dtype.
type NumpyField struct {
	Name   string
	Offset int
	Type   NumpyDType
}

// NumpyDType describes a NumPy dtype, including structured dtypes.
type NumpyDType struct {
	LittleEndinan bool
	Endian        string
	Type          string
	Itemsize      int
	Subarray      *NumpyDType
	SubarrayShape []int
	Fields        []NumpyField
	fieldMap      map[string]NumpyField
}

func (d *NumpyDType) Reduce(reduce Reduce) error {
	global, ok := reduce.Callable.(Global)
	if !ok {
		return fmt.Errorf("expected Global object (got %T)", reduce.Callable)
	}
	if global.Module != "numpy" || global.Name != "dtype" {
		return fmt.Errorf("not expected Global %s.%s", global.Module, global.Name)
	}
	if len(reduce.Args) != 3 {
		return fmt.Errorf("not expected tuple: %#v", reduce.Args)
	}
	typeStr, err := toString(reduce.Args[0])
	if err != nil {
		return err
	}
	d.Type = typeStr
	d.Endian = "|"
	d.LittleEndinan = true
	if strings.HasPrefix(typeStr, "<") || strings.HasPrefix(typeStr, ">") || strings.HasPrefix(typeStr, "=") || strings.HasPrefix(typeStr, "|") {
		d.Endian = typeStr[:1]
		d.LittleEndinan = d.Endian != ">"
		d.Type = typeStr[1:]
	}
	align, err := toBool(reduce.Args[1])
	if err != nil {
		return err
	}
	copyFlag, err := toBool(reduce.Args[2])
	if err != nil {
		return err
	}
	_ = align
	_ = copyFlag
	return nil
}

func (d *NumpyDType) Build(build Build) error {
	// version, endian, subarray, names, fields, elsize, alignment, flags
	tuple, err := toTuple(build.Args, 8)
	if err != nil {
		return err
	}
	if endianObj := tuple[1]; endianObj != nil {
		if _, isNone := endianObj.(None); !isNone {
			endian, err := toString(endianObj)
			if err != nil {
				return err
			}
			if len(endian) > 0 {
				d.Endian = endian[:1]
				if d.Endian == ">" {
					d.LittleEndinan = false
				} else if d.Endian == "<" || d.Endian == "=" {
					d.LittleEndinan = true
				}
			}
		}
	}
	// subarray: None or (dtype, shape)
	if subObj := tuple[2]; subObj != nil {
		if _, isNone := subObj.(None); !isNone {
			if subTuple, ok := subObj.(Tuple); ok && len(subTuple) == 2 {
				sub := &NumpyDType{}
				if err := ParseClass(sub, subTuple[0]); err != nil {
					return fmt.Errorf("subarray dtype: %w", err)
				}
				shape, err := shapeFromAny(subTuple[1])
				if err != nil {
					return fmt.Errorf("subarray shape: %w", err)
				}
				d.Subarray = sub
				d.SubarrayShape = shape
			} else {
				return fmt.Errorf("unexpected subarray state %T", subObj)
			}
		}
	}
	// names
	var names []string
	if namesObj := tuple[3]; namesObj != nil {
		if _, isNone := namesObj.(None); !isNone {
			names, err = stringSliceFromAny(namesObj)
			if err != nil {
				return fmt.Errorf("dtype names: %w", err)
			}
		}
	}
	// fields: map name -> (dtype, offset[, title])
	if fieldsObj := tuple[4]; fieldsObj != nil {
		if _, isNone := fieldsObj.(None); !isNone {
			fieldsDict, err := toDict(fieldsObj)
			if err != nil {
				return fmt.Errorf("dtype fields: %w", err)
			}
			if len(names) == 0 {
				for name := range fieldsDict {
					names = append(names, name)
				}
				sort.Strings(names)
			}
			d.Fields = make([]NumpyField, 0, len(names))
			d.fieldMap = make(map[string]NumpyField, len(names))
			for _, name := range names {
				v, ok := fieldsDict[name]
				if !ok {
					return fmt.Errorf("dtype field %q not found", name)
				}
				ft, ok := v.(Tuple)
				if !ok || len(ft) < 2 {
					return fmt.Errorf("unexpected dtype field %q state %T", name, v)
				}
				var fieldType NumpyDType
				if err := ParseClass(&fieldType, ft[0]); err != nil {
					return fmt.Errorf("dtype field %q type: %w", name, err)
				}
				offset, err := toInt(ft[1])
				if err != nil {
					return fmt.Errorf("dtype field %q offset: %w", name, err)
				}
				f := NumpyField{Name: name, Offset: offset, Type: fieldType}
				d.Fields = append(d.Fields, f)
				d.fieldMap[name] = f
			}
		}
	}
	if elsize, err := toInt(tuple[5]); err == nil && elsize > 0 {
		d.Itemsize = elsize
	}
	if d.Itemsize <= 0 {
		d.Itemsize = d.inferItemsize()
	}
	return nil
}

func (d *NumpyDType) inferItemsize() int {
	if d.Subarray != nil {
		n := 1
		for _, s := range d.SubarrayShape {
			n *= s
		}
		return n * d.Subarray.Size()
	}
	if len(d.Fields) > 0 {
		max := 0
		for _, f := range d.Fields {
			end := f.Offset + f.Type.Size()
			if end > max {
				max = end
			}
		}
		return max
	}
	return typeItemsize(d.Type)
}

// Size returns the number of bytes occupied by this dtype.
func (d *NumpyDType) Size() int {
	if d.Itemsize > 0 {
		return d.Itemsize
	}
	return d.inferItemsize()
}

// IsObject reports whether the dtype is a numpy object dtype.
func (d *NumpyDType) IsObject() bool {
	return d.Type == "O" || d.Type == "O8" || d.Type == "object"
}

// BaseType returns the scalar base type (following subarray wrappers).
func (d *NumpyDType) BaseType() string {
	if d.Subarray != nil {
		return d.Subarray.BaseType()
	}
	return d.Type
}

// Field returns structured field metadata by name.
func (d *NumpyDType) Field(name string) (NumpyField, bool) {
	if d.fieldMap != nil {
		f, ok := d.fieldMap[name]
		return f, ok
	}
	for _, f := range d.Fields {
		if f.Name == name {
			return f, true
		}
	}
	return NumpyField{}, false
}

func typeItemsize(t string) int {
	if len(t) == 0 {
		return 0
	}
	if t[0] == 'V' || t[0] == 'S' || t[0] == 'U' {
		var n int
		if _, err := fmt.Sscanf(t[1:], "%d", &n); err == nil {
			return n
		}
	}
	if len(t) >= 2 {
		switch t[0] {
		case 'i', 'u', 'f', 'c', 'O', 'b':
			var n int
			if _, err := fmt.Sscanf(t[1:], "%d", &n); err == nil && n > 0 {
				return n
			}
		}
	}
	switch t {
	case "i8", "u8", "f8", "int64", "uint64", "float64":
		return 8
	case "i4", "u4", "f4", "int32", "uint32", "float32":
		return 4
	case "i2", "u2", "f2", "int16", "uint16", "float16":
		return 2
	case "i1", "u1", "b1", "int8", "uint8", "bool", "?":
		return 1
	}
	return 0
}

func readSignedInt(data []byte, start int, dt NumpyDType) (int64, error) {
	size := dt.Size()
	if size <= 0 {
		size = typeItemsize(dt.Type)
	}
	if size <= 0 {
		return 0, fmt.Errorf("unknown integer dtype %q", dt.Type)
	}
	if start < 0 || start+size > len(data) {
		return 0, fmt.Errorf("read integer out of range (start=%d size=%d len=%d)", start, size, len(data))
	}
	b := data[start : start+size]
	var u uint64
	if dt.LittleEndinan {
		for i := size - 1; i >= 0; i-- {
			u = (u << 8) | uint64(b[i])
		}
	} else {
		for i := 0; i < size; i++ {
			u = (u << 8) | uint64(b[i])
		}
	}
	if size < 8 && len(dt.BaseType()) > 0 && dt.BaseType()[0] == 'i' {
		var signByte byte
		if dt.LittleEndinan {
			signByte = b[size-1]
		} else {
			signByte = b[0]
		}
		if signByte&0x80 != 0 {
			u |= ^uint64(0) << (uint(size) * 8)
		}
	}
	return int64(u), nil
}

func readFloat64(data []byte, start int, dt NumpyDType) (float64, error) {
	size := dt.Size()
	base := dt.BaseType()
	if size == 4 || base == "f4" || base == "float32" {
		if start < 0 || start+4 > len(data) {
			return 0, fmt.Errorf("read float32 out of range")
		}
		u := binaryUint32(data[start:start+4], dt.LittleEndinan)
		return float64(math.Float32frombits(u)), nil
	}
	if size == 0 {
		size = 8
	}
	if start < 0 || start+size > len(data) {
		return 0, fmt.Errorf("read float out of range")
	}
	b := data[start : start+size]
	return utilFloat64FromBytes(b, dt.LittleEndinan), nil
}

func binaryUint32(b []byte, little bool) uint32 {
	if little {
		return uint32(b[0]) | uint32(b[1])<<8 | uint32(b[2])<<16 | uint32(b[3])<<24
	}
	return uint32(b[3]) | uint32(b[2])<<8 | uint32(b[1])<<16 | uint32(b[0])<<24
}

func shapeFromAny(obj any) ([]int, error) {
	var elems []interface{}
	switch x := obj.(type) {
	case Tuple:
		elems = []interface{}(x)
	case List:
		elems = []interface{}(x)
	default:
		return nil, fmt.Errorf("expected tuple/list shape (got %T)", obj)
	}
	out := make([]int, 0, len(elems))
	for _, el := range elems {
		v, err := toInt(el)
		if err != nil {
			return nil, err
		}
		out = append(out, v)
	}
	return out, nil
}

func stringSliceFromAny(obj any) ([]string, error) {
	var elems []interface{}
	switch x := obj.(type) {
	case Tuple:
		elems = []interface{}(x)
	case List:
		elems = []interface{}(x)
	default:
		return nil, fmt.Errorf("expected tuple/list (got %T)", obj)
	}
	out := make([]string, 0, len(elems))
	for _, el := range elems {
		s, err := toString(el)
		if err != nil {
			return nil, err
		}
		out = append(out, s)
	}
	return out, nil
}

// NumpyScalarRaw represents a numpy scalar value from pickle.
type NumpyScalarRaw struct {
	Type NumpyDType
	Data NumpyRawBytes
}

func (s *NumpyScalarRaw) Reduce(reduce Reduce) (err error) {
	global, ok := reduce.Callable.(Global)
	if !ok {
		return fmt.Errorf("expected Global object (got %T)", reduce.Callable)
	}
	if !isNumpyMultiarrayModule(global.Module) || global.Name != "scalar" {
		return fmt.Errorf("not expected numpy scalar callable %s.%s", global.Module, global.Name)
	}
	if len(reduce.Args) != 2 {
		return fmt.Errorf("not expected tuple: %#v", reduce.Args)
	}
	if err = ParseClass(&s.Type, reduce.Args[0]); err != nil {
		return
	}
	switch x := reduce.Args[1].(type) {
	case Build, Reduce:
		if err = ParseClass(&s.Data, reduce.Args[1]); err != nil {
			return
		}
	case Bytes:
		s.Data = []byte(x)
	case Unicode:
		s.Data = []byte(x)
	case []byte:
		s.Data = x
	default:
		return fmt.Errorf("unexpected numpy scalar data type %T", reduce.Args[1])
	}
	return
}

func (s *NumpyScalarRaw) Build(build Build) (err error) {
	return
}

// Int64 reads the scalar as signed integer.
func (s *NumpyScalarRaw) Int64() (int64, error) {
	return readSignedInt(s.Data, 0, s.Type)
}

// Float64 reads the scalar as float64.
func (s *NumpyScalarRaw) Float64() (float64, error) {
	return readFloat64(s.Data, 0, s.Type)
}

func utilFloat64FromBytes(b []byte, little bool) float64 {
	if len(b) < 8 {
		return 0
	}
	if little {
		return math.Float64frombits(uint64(b[0]) | uint64(b[1])<<8 | uint64(b[2])<<16 | uint64(b[3])<<24 |
			uint64(b[4])<<32 | uint64(b[5])<<40 | uint64(b[6])<<48 | uint64(b[7])<<56)
	}
	return math.Float64frombits(uint64(b[0])<<56 | uint64(b[1])<<48 | uint64(b[2])<<40 | uint64(b[3])<<32 |
		uint64(b[4])<<24 | uint64(b[5])<<16 | uint64(b[6])<<8 | uint64(b[7]))
}

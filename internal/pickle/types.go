package pickle

import (
	"fmt"
	"math"
	"math/big"
	"sync"
)

// None is python None
type None struct{}

// Tuple is python tuple
type Tuple []interface{}

// List is python list
type List []interface{}

// Set represents a pickle set/frozenset (rarely needed by model states).
type Set []interface{}

// Dict represents python's dict.
// For our purpose it's sufficient to have only string keys.
type Dict map[string]interface{}

// Unicode represents strings in raw bytes format
type Unicode []byte

// Bytes represents Python bytes objects (pickle protocol 3+ BINBYTES opcodes).
type Bytes []byte

// Bool represents an explicit Python bool (NEWTRUE/NEWFALSE).
type Bool bool

// Global is result of GLOBAL pickle command (usually class full name)
type Global struct {
	Module string
	Name   string
}

// Reduce is result of REDUCE pickle command (usually class __init__ call)
type Reduce struct {
	Callable interface{}
	Args     Tuple
	// ref is shared by copies of a Reduce stored in the pickle memo. Python
	// memoizes an object right after REDUCE and then applies BUILD in place; the
	// shared ref lets later memo lookups observe that Build state.
	ref *reduceRef
}

type reduceRef struct {
	built *Build
}

func newReduce(callable interface{}, args Tuple) Reduce {
	return Reduce{Callable: callable, Args: args, ref: &reduceRef{}}
}

// Build is result of BUILD pickle command (usually class __setstate__ call)
type Build struct {
	Object interface{}
	// Args are usually represented like Tuple (arguments for custom __setstate__) or Dict (class members)
	Args interface{}
}

// PythonClass is interface to restore python class representation in Go struct.
// Pickle restore python classes in two steps: 1. REDUCE (like __init__ call). 2. BUILD (like __setstate__ call)
type PythonClass interface {
	Reduce(reduce Reduce) error
	Build(build Build) error
}

func toGlobal(obj interface{}, module, name string) (Global, error) {
	def := Global{}
	global, ok := obj.(Global)
	if !ok {
		// Older protocol 0 copy_reg._reconstructor may wrap the class in args,
		// but callers of toGlobal pass the direct Global. Keep the strict type check.
		return def, fmt.Errorf("expected Global object (got %T)", obj)
	}
	if module != "" && global.Module != module {
		return def, fmt.Errorf("not expected Global Module (want \"%s\", got \"%s\") ", module, global.Module)
	}
	if name != "" && global.Name != name {
		return def, fmt.Errorf("not expected Global Name (want \"%s\", got \"%s\")", name, global.Name)
	}
	return global, nil
}

func toTuple(obj interface{}, length int) (Tuple, error) {
	tuple, ok := obj.(Tuple)
	if !ok {
		return nil, fmt.Errorf("expected Tuple object (got %T)", obj)
	}
	if length > -1 && len(tuple) != length {
		return nil, fmt.Errorf("expected Tuple with length %d (got %d)", length, len(tuple))
	}
	return tuple, nil
}

func toList(obj interface{}, length int) (List, error) {
	list, ok := obj.(List)
	if !ok {
		return nil, fmt.Errorf("expected List object (got %T)", obj)
	}
	if length > -1 && len(list) != length {
		return nil, fmt.Errorf("expected List with length %d (got %d)", length, len(list))
	}
	return list, nil
}

func toUnicode(obj interface{}, length int) (Unicode, error) {
	var unicode Unicode
	switch x := obj.(type) {
	case Unicode:
		unicode = x
	case Bytes:
		unicode = Unicode(x)
	case string:
		unicode = Unicode(x)
	case []byte:
		unicode = Unicode(x)
	default:
		return nil, fmt.Errorf("expected Unicode object (got %T)", obj)
	}
	if length > -1 && len(unicode) != length {
		return nil, fmt.Errorf("expected Unicode with length %d (got %d)", length, len(unicode))
	}
	return unicode, nil
}

func toBytes(obj interface{}, length int) ([]byte, error) {
	var b []byte
	switch x := obj.(type) {
	case Bytes:
		b = []byte(x)
	case Unicode:
		b = []byte(x)
	case string:
		b = []byte(x)
	case []byte:
		b = x
	default:
		return nil, fmt.Errorf("expected bytes object (got %T)", obj)
	}
	if length > -1 && len(b) != length {
		return nil, fmt.Errorf("expected bytes with length %d (got %d)", length, len(b))
	}
	return b, nil
}

var (
	internMu  sync.RWMutex
	internMap = make(map[string]string)
)

func internBytes(b []byte) string {
	if len(b) == 0 {
		return ""
	}
	internMu.RLock()
	if s, ok := internMap[string(b)]; ok {
		internMu.RUnlock()
		return s
	}
	internMu.RUnlock()
	s := string(b)
	internMu.Lock()
	if existing, ok := internMap[s]; ok {
		internMu.Unlock()
		return existing
	}
	internMap[s] = s
	internMu.Unlock()
	return s
}

func toString(obj interface{}) (string, error) {
	switch x := obj.(type) {
	case string:
		return x, nil
	case Unicode:
		return internBytes(x), nil
	case Bytes:
		return internBytes(x), nil
	case []byte:
		return internBytes(x), nil
	default:
		return "", fmt.Errorf("expected string (got %T)", obj)
	}
}

func toInt(obj interface{}) (int, error) {
	switch x := obj.(type) {
	case int:
		return x, nil
	case int8:
		return int(x), nil
	case int16:
		return int(x), nil
	case int32:
		return int(x), nil
	case int64:
		return int(x), nil
	case uint:
		return int(x), nil
	case uint8:
		return int(x), nil
	case uint16:
		return int(x), nil
	case uint32:
		return int(x), nil
	case uint64:
		if x > math.MaxInt {
			return 0, fmt.Errorf("uint64 %d overflows int", x)
		}
		return int(x), nil
	case Bool:
		if x {
			return 1, nil
		}
		return 0, nil
	case bool:
		if x {
			return 1, nil
		}
		return 0, nil
	case *big.Int:
		if !x.IsInt64() {
			return 0, fmt.Errorf("big int overflows int64")
		}
		return int(x.Int64()), nil
	default:
		return 0, fmt.Errorf("expected int (got %T)", obj)
	}
}

func toFloat(obj interface{}) (float64, error) {
	switch x := obj.(type) {
	case float64:
		return x, nil
	case float32:
		return float64(x), nil
	case int:
		return float64(x), nil
	case int64:
		return float64(x), nil
	case int32:
		return float64(x), nil
	case *big.Int:
		f, _ := new(big.Float).SetInt(x).Float64()
		return f, nil
	default:
		return 0, fmt.Errorf("expected float (got %T)", obj)
	}
}

func toBool(obj interface{}) (bool, error) {
	switch x := obj.(type) {
	case bool:
		return x, nil
	case Bool:
		return bool(x), nil
	case int:
		return x != 0, nil
	case int64:
		return x != 0, nil
	default:
		return false, fmt.Errorf("expected bool (got %T)", obj)
	}
}

func toDict(obj interface{}) (Dict, error) {
	dict, ok := obj.(Dict)
	if !ok {
		return nil, fmt.Errorf("expected Dict object (got %T)", obj)
	}
	return dict, nil
}

func toBuild(obj interface{}) (Build, error) {
	def := Build{}
	build, ok := obj.(Build)
	if !ok {
		return def, fmt.Errorf("expected Build object (got %T)", obj)
	}
	return build, nil
}

func toReduce(obj interface{}) (Reduce, error) {
	def := Reduce{}
	reduce, ok := obj.(Reduce)
	if !ok {
		return def, fmt.Errorf("expected Reduce object (got %T)", obj)
	}
	return reduce, nil
}

func (d *Dict) value(key string) (interface{}, error) {
	value, found := (*d)[key]
	if !found {
		return nil, fmt.Errorf("key \"%s\" not found", key)
	}
	return value, nil
}

func (d *Dict) has(key string) bool {
	_, found := (*d)[key]
	return found
}

func (d *Dict) toInt(key string) (int, error) {
	value, err := d.value(key)
	if err != nil {
		return 0, err
	}
	return toInt(value)
}

func (d *Dict) toFloat(key string) (float64, error) {
	value, err := d.value(key)
	if err != nil {
		return 0, err
	}
	return toFloat(value)
}

func (d *Dict) toBool(key string) (bool, error) {
	value, err := d.value(key)
	if err != nil {
		return false, err
	}
	return toBool(value)
}

func (d *Dict) toString(key string) (string, error) {
	value, err := d.value(key)
	if err != nil {
		return "", err
	}
	return toString(value)
}

// ParseClass calls PythonClass's Reduce and Build methods
func ParseClass(entity PythonClass, obj interface{}) (err error) {
	if obj == nil {
		return fmt.Errorf("cannot parse nil object")
	}
	build, hasBuild := obj.(Build)
	var reduce Reduce
	if hasBuild {
		reduce, err = toReduce(build.Object)
		if err != nil {
			return err
		}
		err = entity.Reduce(reduce)
		if err != nil {
			return err
		}
		err = entity.Build(build)
		if err != nil {
			return err
		}
		return nil
	}
	reduce, err = toReduce(obj)
	if err != nil {
		return err
	}
	if err = entity.Reduce(reduce); err != nil {
		return err
	}
	if reduce.ref != nil && reduce.ref.built != nil {
		if err = entity.Build(*reduce.ref.built); err != nil {
			return err
		}
	}
	return nil
}

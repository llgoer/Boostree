package pickle

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"math/big"
	"strconv"
	"unicode/utf8"
)

const (
	defaultMaxObjects = 5_000_000
	defaultMaxBytes   = 1 << 31
)

// Decoder implements decoding pickle file from `reader`. It supports Python
// pickle protocols 0 through 5 for the subset of opcodes needed to restore
// scikit-learn / NumPy model state. Main method is `Decode`.
type Decoder struct {
	reader     *bufio.Reader
	machine    *machine
	proto      int
	nObjects   int
	bytesRead  int64
	maxObjects int
	maxBytes   int64
}

// NewDecoder creates decoder from io.Reader
func NewDecoder(r io.Reader) *Decoder {
	return &Decoder{
		reader:     bufio.NewReader(r),
		machine:    newPickleMachine(),
		maxObjects: defaultMaxObjects,
		maxBytes:   defaultMaxBytes,
	}
}

// SetLimits configures decoder safety limits. Values <= 0 leave defaults.
func (d *Decoder) SetLimits(maxObjects int, maxBytes int64) {
	if maxObjects > 0 {
		d.maxObjects = maxObjects
	}
	if maxBytes > 0 {
		d.maxBytes = maxBytes
	}
}

// Decode reads pickle commands in loop and return top most result object on the
// machine's stack
func (d *Decoder) Decode() (interface{}, error) {
loop:
	for {
		b, err := d.reader.ReadByte()
		if err != nil {
			return nil, err
		}
		if err := d.countBytes(1); err != nil {
			return nil, err
		}
		if err := d.countObject(); err != nil {
			return nil, err
		}

		switch b {
		case opMark:
			d.machine.pushMark()
		case opStop:
			break loop
		case opPop:
			if len(d.machine.stack) == 0 {
				return nil, fmt.Errorf("pickle: POP on empty stack")
			}
			d.machine.pop()
		case opPopMark:
			if len(d.machine.marks) == 0 {
				return nil, fmt.Errorf("pickle: POP_MARK without mark")
			}
			d.machine.popMark()
		case opDup:
			if len(d.machine.stack) == 0 {
				return nil, fmt.Errorf("pickle: DUP on empty stack")
			}
			d.machine.push(d.machine.top())
		case opProto:
			proto, err := d.reader.ReadByte()
			if err != nil {
				return nil, err
			}
			if err := d.countBytes(1); err != nil {
				return nil, err
			}
			d.proto = int(proto)
		case opFrame:
			// FRAME declares a length-delimited frame. The buffered reader does
			// not need to enforce it to decode values; consume the 8-byte length.
			buf, err := d.readExact(8)
			if err != nil {
				return nil, err
			}
			_ = buf
		case opPut:
			line, err := d.readLine()
			if err != nil {
				return nil, err
			}
			id, err := strconv.ParseUint(string(line), 10, 64)
			if err != nil {
				return nil, fmt.Errorf("pickle: invalid PUT id %q", line)
			}
			d.machine.putMemoryID(id)
		case opGet:
			line, err := d.readLine()
			if err != nil {
				return nil, err
			}
			id, err := strconv.ParseUint(string(line), 10, 64)
			if err != nil {
				return nil, fmt.Errorf("pickle: invalid GET id %q", line)
			}
			obj, ok := d.machine.getMemoryID(id)
			if !ok {
				return nil, fmt.Errorf("pickle: memo key %d not found", id)
			}
			d.machine.push(obj)
		case opBinPut:
			id, err := d.readByte()
			if err != nil {
				return nil, err
			}
			d.machine.putMemoryID(uint64(id))
		case opLongBinPut:
			id, err := d.readUint32()
			if err != nil {
				return nil, err
			}
			d.machine.putMemoryID(uint64(id))
		case opBinGet:
			id, err := d.readByte()
			if err != nil {
				return nil, err
			}
			obj, ok := d.machine.getMemoryID(uint64(id))
			if !ok {
				return nil, fmt.Errorf("pickle: memo key %d not found", id)
			}
			d.machine.push(obj)
		case opLongBinGet:
			id, err := d.readUint32()
			if err != nil {
				return nil, err
			}
			obj, ok := d.machine.getMemoryID(uint64(id))
			if !ok {
				return nil, fmt.Errorf("pickle: memo key %d not found", id)
			}
			d.machine.push(obj)
		case opMemoize:
			d.machine.memoize()
		case opGlobal:
			module, err := d.readLine()
			if err != nil {
				return nil, err
			}
			name, err := d.readLine()
			if err != nil {
				return nil, err
			}
			d.machine.push(Global{Module: string(module), Name: string(name)})
		case opStackGlobal:
			if len(d.machine.stack) < 2 {
				return nil, fmt.Errorf("pickle: STACK_GLOBAL requires 2 stack items")
			}
			nameObj := d.machine.pop()
			moduleObj := d.machine.pop()
			module, err := toString(moduleObj)
			if err != nil {
				return nil, fmt.Errorf("pickle: STACK_GLOBAL module: %w", err)
			}
			name, err := toString(nameObj)
			if err != nil {
				return nil, fmt.Errorf("pickle: STACK_GLOBAL name: %w", err)
			}
			d.machine.push(Global{Module: module, Name: name})
		case opInt:
			line, err := d.readLine()
			if err != nil {
				return nil, err
			}
			if string(line) == "00" {
				d.machine.push(0)
				continue
			}
			if string(line) == "01" {
				d.machine.push(1)
				continue
			}
			v, err := strconv.ParseInt(string(line), 10, 64)
			if err != nil {
				return nil, fmt.Errorf("pickle: invalid INT %q: %w", line, err)
			}
			d.machine.push(int(v))
		case opLong:
			line, err := d.readLine()
			if err != nil {
				return nil, err
			}
			if len(line) < 2 || line[len(line)-1] != 'L' {
				return nil, fmt.Errorf("unexpected long format: %s", line)
			}
			text := string(line[:len(line)-1])
			if v, e := strconv.ParseInt(text, 10, 64); e == nil {
				d.machine.push(int(v))
			} else {
				bi := new(big.Int)
				if _, ok := bi.SetString(text, 10); !ok {
					return nil, fmt.Errorf("unexpected long format: %s", line)
				}
				d.machine.push(bi)
			}
		case opLong1:
			n, err := d.readByte()
			if err != nil {
				return nil, err
			}
			buf, err := d.readExact(int(n))
			if err != nil {
				return nil, err
			}
			v, err := decodeLongLE(buf)
			if err != nil {
				return nil, err
			}
			d.machine.push(v)
		case opLong4:
			n, err := d.readUint32()
			if err != nil {
				return nil, err
			}
			if n > 1<<24 {
				return nil, fmt.Errorf("pickle: LONG4 too large (%d)", n)
			}
			buf, err := d.readExact(int(n))
			if err != nil {
				return nil, err
			}
			v, err := decodeLongLE(buf)
			if err != nil {
				return nil, err
			}
			d.machine.push(v)
		case opFloat:
			line, err := d.readLine()
			if err != nil {
				return nil, err
			}
			v, err := strconv.ParseFloat(string(line), 64)
			if err != nil {
				return nil, err
			}
			d.machine.push(v)
		case opBinFloat:
			buf, err := d.readExact(8)
			if err != nil {
				return nil, err
			}
			d.machine.push(math.Float64frombits(binary.BigEndian.Uint64(buf)))
		case opBinInt:
			v, err := d.readUint32()
			if err != nil {
				return nil, err
			}
			d.machine.push(int(int32(v)))
		case opBinInt1:
			v, err := d.readByte()
			if err != nil {
				return nil, err
			}
			d.machine.push(int(v))
		case opBinInt2:
			buf, err := d.readExact(2)
			if err != nil {
				return nil, err
			}
			d.machine.push(int(binary.LittleEndian.Uint16(buf)))
		case opNone:
			d.machine.push(None{})
		case opNewTrue:
			d.machine.push(true)
		case opNewFalse:
			d.machine.push(false)
		case opUnicode:
			line, err := d.readLine()
			if err != nil {
				return nil, err
			}
			d.machine.push(decodeUnicode(line))
		case opString:
			line, err := d.readLine()
			if err != nil {
				return nil, err
			}
			d.machine.push(Unicode(decodePythonString(line)))
		case opBinString:
			n, err := d.readUint32()
			if err != nil {
				return nil, err
			}
			buf, err := d.readExact(int(n))
			if err != nil {
				return nil, err
			}
			d.machine.push(Bytes(buf))
		case opShortBinString:
			n, err := d.readByte()
			if err != nil {
				return nil, err
			}
			buf, err := d.readExact(int(n))
			if err != nil {
				return nil, err
			}
			d.machine.push(Bytes(buf))
		case opBinUnicode:
			n, err := d.readUint32()
			if err != nil {
				return nil, err
			}
			buf, err := d.readExact(int(n))
			if err != nil {
				return nil, err
			}
			d.machine.push(Unicode(buf))
		case opShortBinUnicode:
			n, err := d.readByte()
			if err != nil {
				return nil, err
			}
			buf, err := d.readExact(int(n))
			if err != nil {
				return nil, err
			}
			d.machine.push(Unicode(buf))
		case opBinUnicode8:
			n, err := d.readUint64()
			if err != nil {
				return nil, err
			}
			if n > uint64(d.maxBytes) {
				return nil, fmt.Errorf("pickle: unicode too large (%d)", n)
			}
			buf, err := d.readExact(int(n))
			if err != nil {
				return nil, err
			}
			d.machine.push(Unicode(buf))
		case opBinBytes:
			n, err := d.readUint32()
			if err != nil {
				return nil, err
			}
			buf, err := d.readExact(int(n))
			if err != nil {
				return nil, err
			}
			d.machine.push(Bytes(buf))
		case opShortBinBytes:
			n, err := d.readByte()
			if err != nil {
				return nil, err
			}
			buf, err := d.readExact(int(n))
			if err != nil {
				return nil, err
			}
			d.machine.push(Bytes(buf))
		case opBinBytes8:
			n, err := d.readUint64()
			if err != nil {
				return nil, err
			}
			if n > uint64(d.maxBytes) {
				return nil, fmt.Errorf("pickle: bytes too large (%d)", n)
			}
			buf, err := d.readExact(int(n))
			if err != nil {
				return nil, err
			}
			d.machine.push(Bytes(buf))
		case opByteArray8:
			n, err := d.readUint64()
			if err != nil {
				return nil, err
			}
			if n > uint64(d.maxBytes) {
				return nil, fmt.Errorf("pickle: bytearray too large (%d)", n)
			}
			buf, err := d.readExact(int(n))
			if err != nil {
				return nil, err
			}
			d.machine.push(Bytes(buf))
		case opTuple:
			objs := d.machine.popMark()
			d.machine.push(append(Tuple{}, objs...))
		case opEmptyTuple:
			d.machine.push(Tuple{})
		case opTuple1:
			if len(d.machine.stack) < 1 {
				return nil, fmt.Errorf("pickle: stack underflow")
			}
			d.machine.push(Tuple{d.machine.pop()})
		case opTuple2:
			if len(d.machine.stack) < 2 {
				return nil, fmt.Errorf("pickle: stack underflow")
			}
			b := d.machine.pop()
			a := d.machine.pop()
			d.machine.push(Tuple{a, b})
		case opTuple3:
			if len(d.machine.stack) < 3 {
				return nil, fmt.Errorf("pickle: stack underflow")
			}
			c := d.machine.pop()
			b := d.machine.pop()
			a := d.machine.pop()
			d.machine.push(Tuple{a, b, c})
		case opList:
			objs := d.machine.popMark()
			d.machine.push(append(List{}, objs...))
		case opEmptyList:
			// Give each empty list a unique backing array so memo references
			// can be updated when APPENDS/APPEND fills it later.
			d.machine.push(make(List, 0, 4))
		case opAppend:
			el := d.machine.pop()
			if len(d.machine.stack) == 0 {
				return nil, fmt.Errorf("pickle: APPEND without list")
			}
			obj := d.machine.pop()
			list, err := toList(obj, -1)
			if err != nil {
				return nil, err
			}
			oldList := list
			list = append(list, el)
			d.machine.replaceListRefs(oldList, list)
			d.machine.push(list)
		case opAppends:
			els := d.machine.popMark()
			if len(d.machine.stack) == 0 {
				return nil, fmt.Errorf("pickle: APPENDS without list")
			}
			obj := d.machine.pop()
			list, err := toList(obj, -1)
			if err != nil {
				return nil, err
			}
			oldList := list
			list = append(list, els...)
			d.machine.replaceListRefs(oldList, list)
			d.machine.push(list)
		case opEmptyDict:
			d.machine.push(make(Dict))
		case opDict:
			objs := d.machine.popMark()
			dict, err := dictFromPairs(objs)
			if err != nil {
				return nil, err
			}
			d.machine.push(dict)
		case opSetitem:
			v := d.machine.pop()
			k := d.machine.pop()
			if len(d.machine.stack) == 0 {
				return nil, fmt.Errorf("pickle: SETITEM without dict")
			}
			if err := setDictItem(d.machine.top(), k, v); err != nil {
				return nil, err
			}
		case opSetitems:
			objs := d.machine.popMark()
			if len(d.machine.stack) == 0 {
				return nil, fmt.Errorf("pickle: SETITEMS without dict")
			}
			dict, err := toDict(d.machine.top())
			if err != nil {
				return nil, err
			}
			if len(objs)%2 != 0 {
				return nil, fmt.Errorf("pickle: SETITEMS expected even number of objects (got %d)", len(objs))
			}
			for i := 0; i < len(objs); i += 2 {
				key, err := toString(objs[i])
				if err != nil {
					return nil, err
				}
				dict[key] = objs[i+1]
			}
		case opEmptySet:
			d.machine.push(Set{})
		case opAddItems:
			els := d.machine.popMark()
			obj := d.machine.pop()
			set, ok := obj.(Set)
			if !ok {
				return nil, fmt.Errorf("pickle: ADDITEMS expected set (got %T)", obj)
			}
			set = append(set, els...)
			d.machine.push(set)
		case opFrozenSet:
			objs := d.machine.popMark()
			d.machine.push(append(Set{}, objs...))
		case opReduce:
			if len(d.machine.stack) < 2 {
				return nil, fmt.Errorf("pickle: REDUCE requires 2 stack items")
			}
			args := d.machine.pop()
			callable := d.machine.pop()
			argsTuple, err := toTuple(args, -1)
			if err != nil {
				return nil, fmt.Errorf("pickle: REDUCE args: %w", err)
			}
			d.machine.push(newReduce(callable, argsTuple))
		case opNewObj:
			if len(d.machine.stack) < 2 {
				return nil, fmt.Errorf("pickle: NEWOBJ requires 2 stack items")
			}
			args := d.machine.pop()
			class := d.machine.pop()
			argsTuple, err := toTuple(args, -1)
			if err != nil {
				return nil, fmt.Errorf("pickle: NEWOBJ args: %w", err)
			}
			d.machine.push(newReduce(class, argsTuple))
		case opNewObjEx:
			if len(d.machine.stack) < 3 {
				return nil, fmt.Errorf("pickle: NEWOBJ_EX requires 3 stack items")
			}
			kwargs := d.machine.pop()
			args := d.machine.pop()
			class := d.machine.pop()
			if d, ok := kwargs.(Dict); ok && len(d) > 0 {
				return nil, fmt.Errorf("pickle: NEWOBJ_EX with keyword arguments is not supported")
			}
			argsTuple, err := toTuple(args, -1)
			if err != nil {
				return nil, fmt.Errorf("pickle: NEWOBJ_EX args: %w", err)
			}
			d.machine.push(newReduce(class, argsTuple))
		case opInst:
			module, err := d.readLine()
			if err != nil {
				return nil, err
			}
			name, err := d.readLine()
			if err != nil {
				return nil, err
			}
			var objs []interface{}
			if len(d.machine.marks) > 0 {
				objs = d.machine.popMark()
			} else if len(d.machine.stack) > 0 {
				objs = []interface{}{d.machine.pop()}
			}
			d.machine.push(newReduce(
				Global{Module: string(module), Name: string(name)},
				append(Tuple{}, objs...),
			))
		case opObj:
			if len(d.machine.marks) == 0 {
				return nil, fmt.Errorf("pickle: OBJ without mark")
			}
			objs := d.machine.popMark()
			if len(objs) == 0 {
				return nil, fmt.Errorf("pickle: OBJ without class")
			}
			d.machine.push(newReduce(objs[0], append(Tuple{}, objs[1:]...)))
		case opBuild:
			if len(d.machine.stack) < 2 {
				return nil, fmt.Errorf("pickle: BUILD requires 2 stack items")
			}
			args := d.machine.pop()
			obj := d.machine.pop()
			b := Build{Object: obj, Args: args}
			if r, ok := obj.(Reduce); ok && r.ref != nil {
				r.ref.built = &b
			}
			d.machine.push(b)
		case opExt1, opExt2, opExt4:
			n := 1
			if b == opExt2 {
				n = 2
			} else if b == opExt4 {
				n = 4
			}
			if _, err := d.readExact(n); err != nil {
				return nil, err
			}
			return nil, fmt.Errorf("pickle: extension registry opcode 0x%02x is not supported", b)
		case opPersID:
			if _, err := d.readLine(); err != nil {
				return nil, err
			}
			return nil, fmt.Errorf("pickle: persistent IDs are not supported")
		case opBinPersID:
			return nil, fmt.Errorf("pickle: persistent IDs are not supported")
		case opNextBuffer, opReadOnlyBuffer:
			return nil, fmt.Errorf("pickle: out-of-band buffers are not supported")
		default:
			return nil, fmt.Errorf("unknown op code: 0x%02x", b)
		}
	}
	if len(d.machine.stack) == 0 {
		return nil, fmt.Errorf("pickle: empty result")
	}
	return d.machine.back(), nil
}

func (d *Decoder) countBytes(n int) error {
	d.bytesRead += int64(n)
	if d.bytesRead > d.maxBytes {
		return fmt.Errorf("pickle: size limit exceeded (%d bytes)", d.maxBytes)
	}
	return nil
}

func (d *Decoder) countObject() error {
	d.nObjects++
	if d.nObjects > d.maxObjects {
		return fmt.Errorf("pickle: object limit exceeded (%d)", d.maxObjects)
	}
	return nil
}

func (d *Decoder) readExact(n int) ([]byte, error) {
	if n < 0 {
		return nil, fmt.Errorf("pickle: negative length %d", n)
	}
	if int64(n) > d.maxBytes {
		return nil, fmt.Errorf("pickle: allocation exceeds limit (%d bytes)", n)
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(d.reader, buf); err != nil {
		return nil, err
	}
	if err := d.countBytes(n); err != nil {
		return nil, err
	}
	return buf, nil
}

func (d *Decoder) readByte() (byte, error) {
	b, err := d.reader.ReadByte()
	if err != nil {
		return 0, err
	}
	if err := d.countBytes(1); err != nil {
		return 0, err
	}
	return b, nil
}

func (d *Decoder) readUint32() (uint32, error) {
	var buf [4]byte
	if _, err := io.ReadFull(d.reader, buf[:]); err != nil {
		return 0, err
	}
	if err := d.countBytes(4); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(buf[:]), nil
}

func (d *Decoder) readUint64() (uint64, error) {
	var buf [8]byte
	if _, err := io.ReadFull(d.reader, buf[:]); err != nil {
		return 0, err
	}
	if err := d.countBytes(8); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(buf[:]), nil
}

func (d *Decoder) readLine() ([]byte, error) {
	line, err := d.reader.ReadBytes('\n')
	if err != nil {
		return nil, err
	}
	if err := d.countBytes(len(line)); err != nil {
		return nil, err
	}
	if len(line) > 0 && line[len(line)-1] == '\n' {
		line = line[:len(line)-1]
	}
	return line, nil
}

func (d *Decoder) popN(n int) ([]interface{}, error) {
	if len(d.machine.stack) < n {
		return nil, fmt.Errorf("pickle: stack underflow (need %d, have %d)", n, len(d.machine.stack))
	}
	out := make([]interface{}, n)
	for i := n - 1; i >= 0; i-- {
		out[i] = d.machine.pop()
	}
	return out, nil
}

func dictFromPairs(objs []interface{}) (Dict, error) {
	if len(objs)%2 != 0 {
		return nil, fmt.Errorf("dict: expected event number of objects (got %d)", len(objs))
	}
	dict := make(Dict)
	for i := 0; i < len(objs); i += 2 {
		key, err := toString(objs[i])
		if err != nil {
			return nil, fmt.Errorf("dict key: %w", err)
		}
		dict[key] = objs[i+1]
	}
	return dict, nil
}

func setDictItem(obj interface{}, k, v interface{}) error {
	dict, err := toDict(obj)
	if err != nil {
		return err
	}
	key, err := toString(k)
	if err != nil {
		return err
	}
	dict[key] = v
	return nil
}

func decodeLongLE(buf []byte) (interface{}, error) {
	if len(buf) == 0 {
		return 0, nil
	}
	if len(buf) <= 8 {
		var u uint64
		for i := len(buf) - 1; i >= 0; i-- {
			u = (u << 8) | uint64(buf[i])
		}
		if len(buf) < 8 && buf[len(buf)-1]&0x80 != 0 {
			u |= ^uint64(0) << (uint(len(buf)) * 8)
		}
		return int(int64(u)), nil
	}
	// Arbitrary precision Python long: decode little-endian two's complement.
	be := make([]byte, len(buf))
	for i := range buf {
		be[len(buf)-1-i] = buf[i]
	}
	bi := new(big.Int).SetBytes(be)
	if buf[len(buf)-1]&0x80 != 0 {
		mod := new(big.Int).Lsh(big.NewInt(1), uint(len(buf)*8))
		bi.Sub(bi, mod)
	}
	return bi, nil
}

// decodeUnicode decodes Python's raw-unicode-escape representation used by
// protocol-0 UNICODE opcodes. Non-ASCII bytes are treated as Latin-1 code
// points and encoded as UTF-8, matching Python's raw_unicode_escape codec.
func decodeUnicode(rawString []byte) Unicode {
	out := make([]byte, 0, len(rawString))
	for i := 0; i < len(rawString); {
		b := rawString[i]
		if b == '\\' && i+1 < len(rawString) {
			switch rawString[i+1] {
			case 'u':
				if i+6 <= len(rawString) {
					if v, err := strconv.ParseUint(string(rawString[i+2:i+6]), 16, 32); err == nil {
						out = utf8.AppendRune(out, rune(v))
						i += 6
						continue
					}
				}
			case 'U':
				if i+10 <= len(rawString) {
					if v, err := strconv.ParseUint(string(rawString[i+2:i+10]), 16, 32); err == nil {
						out = utf8.AppendRune(out, rune(v))
						i += 10
						continue
					}
				}
			case 'x':
				if i+4 <= len(rawString) {
					if v, err := strconv.ParseUint(string(rawString[i+2:i+4]), 16, 32); err == nil {
						out = utf8.AppendRune(out, rune(v))
						i += 4
						continue
					}
				}
			case '\\':
				out = append(out, '\\')
				i += 2
				continue
			case 'n':
				out = append(out, '\n')
				i += 2
				continue
			case 't':
				out = append(out, '\t')
				i += 2
				continue
			case 'r':
				out = append(out, '\r')
				i += 2
				continue
			}
		}
		if b < utf8.RuneSelf {
			out = append(out, b)
		} else {
			out = utf8.AppendRune(out, rune(b))
		}
		i++
	}
	return Unicode(out)
}

func decodePythonString(raw []byte) []byte {
	raw = bytes.TrimSpace(raw)
	if len(raw) < 2 {
		return raw
	}
	quote := raw[0]
	if (quote == '\'' || quote == '"') && raw[len(raw)-1] == quote {
		raw = raw[1 : len(raw)-1]
	}
	// Basic Python string escapes used by protocol 0 scripts.
	raw = bytes.ReplaceAll(raw, []byte(`\n`), []byte{'\n'})
	raw = bytes.ReplaceAll(raw, []byte(`\t`), []byte{'\t'})
	raw = bytes.ReplaceAll(raw, []byte(`\r`), []byte{'\r'})
	raw = bytes.ReplaceAll(raw, []byte(`\\`), []byte{'\\'})
	raw = bytes.ReplaceAll(raw, []byte(`\'`), []byte{'\''})
	raw = bytes.ReplaceAll(raw, []byte(`\"`), []byte{'"'})
	return raw
}

// Codes below are taken from https://github.com/kisielk/og-rek
// Thanks to authors!
// Opcodes
const (
	// Protocol 0

	opMark            byte = '(' // push special markobject on stack
	opStop            byte = '.' // every pickle ends with STOP
	opPop             byte = '0' // discard topmost stack item
	opPopMark         byte = '1' // discard stack top through topmost markobject
	opDup             byte = '2' // duplicate top stack item
	opFloat           byte = 'F' // push float object; decimal string argument
	opInt             byte = 'I' // push integer or bool; decimal string argument
	opBinInt          byte = 'J' // push four-byte signed int
	opBinInt1         byte = 'K' // push 1-byte unsigned int
	opLong            byte = 'L' // push long; decimal string argument
	opBinInt2         byte = 'M' // push 2-byte unsigned int
	opNone            byte = 'N' // push None
	opPersID          byte = 'P' // push persistent object; id is taken from string arg
	opBinPersID       byte = 'Q' // push persistent object; id is taken from stack
	opReduce          byte = 'R' // apply callable to argtuple, both on stack
	opString          byte = 'S' // push string; NL-terminated string argument
	opBinString       byte = 'T' // push bytes; counted binary string argument
	opShortBinString  byte = 'U' // push bytes; counted binary string argument (<256 bytes)
	opUnicode         byte = 'V' // push Unicode string; raw-unicode-escaped"d argument
	opBinUnicode      byte = 'X' // push Unicode string; counted UTF-8 string argument
	opAppend          byte = 'a' // append stack top to list below it
	opBuild           byte = 'b' // call __setstate__ or __dict__.update()
	opGlobal          byte = 'c' // push self.find_class(modname, name); 2 string args
	opDict            byte = 'd' // build dict from stack items
	opAppends         byte = 'e' // extend list on stack by topmost stack slice
	opGet             byte = 'g' // push item from memo on stack; index is string arg
	opBinGet          byte = 'h' // push item from memo on stack; index is 1-byte arg
	opInst            byte = 'i' // build & push class instance
	opLongBinGet      byte = 'j' // push item from memo on stack; index is 4-byte arg
	opList            byte = 'l' // build list from topmost stack items
	opObj             byte = 'o' // build & push class instance
	opPut             byte = 'p' // store stack top in memo; index is string arg
	opBinPut          byte = 'q' // store stack top in memo; index is 1-byte arg
	opLongBinPut      byte = 'r' // store stack top in memo; index is 4-byte arg
	opSetitem         byte = 's' // add key+value pair to dict
	opTuple           byte = 't' // build tuple from topmost stack items
	opSetitems        byte = 'u' // modify dict by adding topmost key+value pairs
	opEmptyDict       byte = '}'
	opEmptyList       byte = ']'
	opEmptyTuple      byte = ')'
	opBinFloat        byte = 'G' // push float; big-endian 8 bytes
	opNewTrue         byte = 0x88
	opNewFalse        byte = 0x89
	opLong1           byte = 0x8a
	opLong4           byte = 0x8b
	opShortBinUnicode byte = 0x8c
	opBinUnicode8     byte = 0x8d
	opBinBytes8       byte = 0x8e
	opEmptySet        byte = 0x8f
	opAddItems        byte = 0x90
	opFrozenSet       byte = 0x91
	opNewObjEx        byte = 0x92
	opStackGlobal     byte = 0x93
	opMemoize         byte = 0x94
	opFrame           byte = 0x95
	opByteArray8      byte = 0x96
	opNextBuffer      byte = 0x97
	opReadOnlyBuffer  byte = 0x98
	opBinBytes        byte = 'B'
	opShortBinBytes   byte = 'C'
	opExt1            byte = 0x82
	opExt2            byte = 0x83
	opExt4            byte = 0x84
	opTuple1          byte = 0x85
	opTuple2          byte = 0x86
	opTuple3          byte = 0x87
	opProto           byte = 0x80
	opNewObj          byte = 0x81
)

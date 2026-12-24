package pickle

import "reflect"

// machine represents pickle abstract machine with stack, marks and
// memory. It's used to represent unpickled object state while reading pickle file
// command by command.
type machine struct {
	stack    []interface{}
	memory   map[uint64]interface{}
	marks    []int
	memoNext uint64
}

func newPickleMachine() *machine {
	return &machine{
		stack:  make([]interface{}, 0),
		memory: make(map[uint64]interface{}),
	}
}

func (m *machine) pushMark() {
	m.marks = append(m.marks, len(m.stack))
}

func (m *machine) popMark() []interface{} {
	if len(m.marks) == 0 {
		panic("pickle: popMark without mark")
	}
	idx := m.marks[len(m.marks)-1]
	m.marks = m.marks[:len(m.marks)-1]
	markedObjects := m.stack[idx:len(m.stack)]
	m.stack = m.stack[:idx]
	return markedObjects
}

func (m *machine) push(obj interface{}) {
	m.stack = append(m.stack, obj)
}

func (m *machine) pop() interface{} {
	if len(m.stack) == 0 {
		panic("pickle: pop from empty stack")
	}
	obj := m.stack[len(m.stack)-1]
	m.stack = m.stack[:len(m.stack)-1]
	return obj
}

func (m *machine) back() interface{} {
	if len(m.stack) == 0 {
		return nil
	}
	return m.stack[len(m.stack)-1]
}

func (m *machine) top() interface{} {
	if len(m.stack) == 0 {
		return nil
	}
	return m.stack[len(m.stack)-1]
}

func (m *machine) putMemoryID(id uint64) {
	m.memory[id] = m.top()
	if id >= m.memoNext {
		m.memoNext = id + 1
	}
}

func (m *machine) getMemoryID(id uint64) (interface{}, bool) {
	obj, ok := m.memory[id]
	return obj, ok
}

func (m *machine) memoize() uint64 {
	id := m.memoNext
	m.memoNext++
	m.memory[id] = m.top()
	return id
}

// replaceListRefs updates stack and memo references that point at the old
// slice header after append/APPENDS. Pickle protocol 4 may memoize an empty
// list before filling it; without this, BINGET returns the stale empty slice.
func (m *machine) replaceListRefs(oldList, newList List) {
	oldPtr := listDataPtr(oldList)
	if oldPtr == 0 {
		return
	}
	matches := func(v interface{}) bool {
		l, ok := v.(List)
		if !ok || len(l) != len(oldList) {
			return false
		}
		return listDataPtr(l) == oldPtr
	}
	for i, v := range m.stack {
		if matches(v) {
			m.stack[i] = newList
		}
	}
	for id, v := range m.memory {
		if matches(v) {
			m.memory[id] = newList
		}
	}
}

func listDataPtr(l List) uintptr {
	if cap(l) == 0 {
		return 0
	}
	return reflect.ValueOf(l[:1]).Pointer()
}

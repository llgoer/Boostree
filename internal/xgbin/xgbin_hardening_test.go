package xgbin

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"strings"
	"testing"
)

func readerFromBytes(b []byte) *bufio.Reader {
	return bufio.NewReader(bytes.NewReader(b))
}

func TestReadStringRejectsOversizedLength(t *testing.T) {
	var buf bytes.Buffer
	_ = binary.Write(&buf, binary.LittleEndian, maxBinaryStringLen+1)
	_, err := ReadString(readerFromBytes(buf.Bytes()))
	if err == nil || !strings.Contains(err.Error(), "exceeds limit") {
		t.Fatalf("expected oversized string error, got %v", err)
	}
}

func TestReadSlicesRejectOversizedLength(t *testing.T) {
	var buf bytes.Buffer
	_ = binary.Write(&buf, binary.LittleEndian, maxBinarySliceElems+1)
	if _, err := ReadFloat32Slice(readerFromBytes(buf.Bytes())); err == nil {
		t.Fatal("expected float32 slice limit error")
	}
	if _, err := ReadInt32Slice(readerFromBytes(buf.Bytes())); err == nil {
		t.Fatal("expected int32 slice limit error")
	}
}

func TestReadFloat32SliceShortPayloadDoesNotPreallocateHuge(t *testing.T) {
	var buf bytes.Buffer
	const declared = uint64(64 * 1024 * 1024) // below the limit, but no payload follows
	_ = binary.Write(&buf, binary.LittleEndian, declared)
	_, err := ReadFloat32Slice(readerFromBytes(buf.Bytes()))
	if err == nil {
		t.Fatal("expected EOF error for truncated slice payload")
	}
}

func TestReadGBTreeModelRejectsInvalidNumTrees(t *testing.T) {
	param := GBTreeModelParam{}
	param.NumTrees = maxBinaryNumTrees + 1
	var buf bytes.Buffer
	_ = binary.Write(&buf, binary.LittleEndian, param)
	if _, err := ReadGBTreeModel(readerFromBytes(buf.Bytes())); err == nil {
		t.Fatal("expected invalid num_trees error")
	}
}

func TestReadTreeModelRejectsInvalidNumNodes(t *testing.T) {
	for _, n := range []int32{0, -1, maxBinaryTreeNodes + 1} {
		param := TreeParam{}
		param.NumNodes = n
		var buf bytes.Buffer
		_ = binary.Write(&buf, binary.LittleEndian, param)
		if _, err := ReadTreeModel(readerFromBytes(buf.Bytes())); err == nil {
			t.Fatalf("expected invalid num_nodes error for %d", n)
		}
	}
}

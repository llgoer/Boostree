package predinput

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseDense(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "data.tsv")
	if err := os.WriteFile(path, []byte("0.5\t1\nnan\t2\n-3\t4\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	d, err := Parse(path, 2, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if d.IsCSR || d.Rows != 3 || d.Cols != 2 || len(d.Dense) != 6 {
		t.Fatalf("unexpected data: %+v", d)
	}
	if d.Dense[0] != 0.5 || d.Dense[1] != 1 || !math.IsNaN(float64(d.Dense[2])) || d.Dense[5] != 4 {
		t.Fatalf("dense=%v", d.Dense)
	}

	// Feature count is validated against the model width.
	if _, err := Parse(path, 3, 0, false); err == nil || !strings.Contains(err.Error(), "feature count mismatch") {
		t.Fatalf("expected feature count mismatch, got %v", err)
	}

	// limit caps rows.
	lim, err := Parse(path, 2, 2, false)
	if err != nil {
		t.Fatal(err)
	}
	if lim.Rows != 2 || len(lim.Dense) != 4 {
		t.Fatalf("limited rows=%d dense=%d", lim.Rows, len(lim.Dense))
	}

	// CSV/whitespace and invalid values.
	csv := filepath.Join(dir, "data.csv")
	if err := os.WriteFile(csv, []byte("1,2\n3,4\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cd, err := Parse(csv, 2, 0, false)
	if err != nil || cd.Rows != 2 || cd.Dense[3] != 4 {
		t.Fatalf("csv parse: %+v err=%v", cd, err)
	}
	bad := filepath.Join(dir, "bad.tsv")
	if err := os.WriteFile(bad, []byte("1\tx\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Parse(bad, 2, 0, false); err == nil {
		t.Fatal("expected invalid float error")
	}
	ragged := filepath.Join(dir, "ragged.tsv")
	if err := os.WriteFile(ragged, []byte("1\t2\n3\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Parse(ragged, 2, 0, false); err == nil {
		t.Fatal("expected ragged column error")
	}
	empty := filepath.Join(dir, "empty.tsv")
	if err := os.WriteFile(empty, []byte("\n\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Parse(empty, 2, 0, false); err == nil {
		t.Fatal("expected empty file error")
	}
}

func TestParseLibsvm(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "data.libsvm")
	if err := os.WriteFile(path, []byte("1 1:0.5 3:2\n0 2:-1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	d, err := Parse(path, 3, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if !d.IsCSR || d.Rows != 2 || d.Cols != 3 || len(d.Indptr) != 3 {
		t.Fatalf("unexpected libsvm data: %+v", d)
	}
	if d.Indptr[0] != 0 || d.Indptr[1] != 2 || d.Indptr[2] != 3 {
		t.Fatalf("indptr=%v", d.Indptr)
	}
	if len(d.CSRCols) != 3 || d.CSRCols[0] != 0 || d.CSRCols[1] != 2 || d.CSRCols[2] != 1 {
		t.Fatalf("cols=%v", d.CSRCols)
	}
	if d.CSRVals[0] != 0.5 || d.CSRVals[1] != 2 || d.CSRVals[2] != -1 {
		t.Fatalf("vals=%v", d.CSRVals)
	}

	// Zero-based indices.
	if _, err := Parse(path, 3, 0, true); err == nil {
		t.Fatal("expected out-of-range column for zero-based mode")
	}
	zero := filepath.Join(dir, "zero.libsvm")
	if err := os.WriteFile(zero, []byte("1 0:0.5 2:2\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	zd, err := Parse(zero, 3, 0, true)
	if err != nil {
		t.Fatal(err)
	}
	if zd.CSRCols[0] != 0 || zd.CSRCols[1] != 2 {
		t.Fatalf("zero-based cols=%v", zd.CSRCols)
	}

	// Malformed lines.
	for _, content := range []string{"1\n", "1 1x2\n", "1 0:2\n"} {
		p := filepath.Join(dir, "bad.libsvm")
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := Parse(p, 2, 0, false); err == nil {
			t.Fatalf("expected error for %q", content)
		}
	}
}

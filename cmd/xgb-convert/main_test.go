package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/llgoer/boostree/xgb"
)

func writeConvertData(t *testing.T, dir string, ncols int) string {
	t.Helper()
	var b strings.Builder
	rows := 4
	for r := 0; r < rows; r++ {
		for c := 0; c < ncols; c++ {
			if c > 0 {
				b.WriteByte('\t')
			}
			if r == rows-1 {
				b.WriteString("nan")
				continue
			}
			v := float64((r+1)*(c+1)) * 0.25
			b.WriteString(fmt.Sprintf("%g", v))
		}
		b.WriteByte('\n')
	}
	path := filepath.Join(dir, "data.tsv")
	if err := os.WriteFile(path, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestConvertONNXToJSONAndBackWithVerify(t *testing.T) {
	cases := []string{
		"onnx_binary.onnx",
		"onnx_regressor.onnx",
		"onnx_multiclass.onnx",
	}
	for _, name := range cases {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			inPath := filepath.Join("..", "..", "xgb", "testdata", name)
			src, err := xgb.Load(inPath)
			if err != nil {
				t.Fatal(err)
			}
			dataPath := writeConvertData(t, dir, src.NumFeatures())

			jsonPath := filepath.Join(dir, "model.xgb.json")
			if err := run(convertOptions{
				in: inPath, out: jsonPath, to: "xgbjson", verify: true, data: dataPath, tol: 1e-5,
			}); err != nil {
				t.Fatalf("onnx -> xgbjson: %v", err)
			}
			jm, err := xgb.Load(jsonPath)
			if err != nil {
				t.Fatalf("load converted json: %v", err)
			}
			if jm.Format() != xgb.FormatJSON {
				t.Fatalf("converted json format=%v", jm.Format())
			}

			onnxPath := filepath.Join(dir, "model.onnx")
			if err := run(convertOptions{
				in: jsonPath, out: onnxPath, to: "onnx", verify: true, data: dataPath, tol: 1e-5,
			}); err != nil {
				t.Fatalf("xgbjson -> onnx: %v", err)
			}
			om, err := xgb.Load(onnxPath)
			if err != nil {
				t.Fatalf("load converted onnx: %v", err)
			}
			if om.Format() != xgb.FormatONNX {
				t.Fatalf("converted onnx format=%v", om.Format())
			}
			if om.NumFeatures() != src.NumFeatures() || om.TransformedOutputGroups() != src.TransformedOutputGroups() {
				t.Fatalf("converted model shape changed: features=%d groups=%d", om.NumFeatures(), om.TransformedOutputGroups())
			}
		})
	}
}

func TestConvertInfersOutputFormatFromExtension(t *testing.T) {
	dir := t.TempDir()
	inPath := filepath.Join("..", "..", "xgb", "testdata", "onnx_regressor.onnx")
	outPath := filepath.Join(dir, "inferred.onnx")
	if err := run(convertOptions{in: inPath, out: outPath}); err != nil {
		t.Fatalf("infer onnx output: %v", err)
	}
	m, err := xgb.Load(outPath)
	if err != nil {
		t.Fatal(err)
	}
	if m.Format() != xgb.FormatONNX {
		t.Fatalf("format=%v want ONNX", m.Format())
	}
}

func TestConvertErrors(t *testing.T) {
	dir := t.TempDir()
	inPath := filepath.Join("..", "..", "xgb", "testdata", "onnx_regressor.onnx")
	outPath := filepath.Join(dir, "out.json")

	if err := run(convertOptions{in: "", out: outPath}); err == nil {
		t.Fatal("expected missing -in error")
	}
	if err := run(convertOptions{in: inPath, out: ""}); err == nil {
		t.Fatal("expected missing -out error")
	}
	if err := run(convertOptions{in: inPath, out: outPath, to: "bogus"}); err == nil {
		t.Fatal("expected unsupported -to error")
	}
	if err := run(convertOptions{in: filepath.Join(dir, "missing.onnx"), out: outPath}); err == nil {
		t.Fatal("expected missing input error")
	}
	if err := run(convertOptions{in: inPath, out: outPath, verify: true}); err == nil {
		t.Fatal("expected -verify without -data error")
	}

	// Wrong feature count in verification data.
	badData := filepath.Join(dir, "bad.tsv")
	if err := os.WriteFile(badData, []byte("1\t2\n3\t4\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	err := run(convertOptions{in: inPath, out: outPath, verify: true, data: badData, tol: 1e-5})
	if err == nil || !strings.Contains(err.Error(), "feature count mismatch") {
		t.Fatalf("expected feature count mismatch error, got %v", err)
	}
}

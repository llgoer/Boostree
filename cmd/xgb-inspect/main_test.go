package main

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/llgoer/boostree/xgb"
)

func TestInspectFileSupportedONNX(t *testing.T) {
	path := filepath.Join("..", "..", "xgb", "testdata", "onnx_binary.onnx")
	out, code := inspectFile(path, xgb.LoadOptions{}, true, nil)
	if code != 0 || !out.Supported {
		t.Fatalf("expected supported, code=%d out=%+v", code, out)
	}
	if out.Format != "onnx" || out.SupportLevel != xgb.SupportStable.String() {
		t.Fatalf("format=%q level=%q", out.Format, out.SupportLevel)
	}
	if out.Booster != "gbtree" || out.Objective != "binary:logistic" || out.NumFeatures != 2 {
		t.Fatalf("unexpected metadata: %+v", out)
	}
	if out.OutputGroups != 1 || out.TransformedOutputGroups != 1 {
		t.Fatalf("groups raw=%d transformed=%d", out.OutputGroups, out.TransformedOutputGroups)
	}
	if out.Output == nil || out.Output.Kind != string(xgb.OutputPositiveProbability) ||
		out.Output.Groups != 1 || out.Output.RawGroups != 1 {
		t.Fatalf("Output=%+v", out.Output)
	}
	if len(out.Output.ClassLabels) != 2 || out.Output.ClassLabels[0] != 0 || out.Output.ClassLabels[1] != 1 {
		t.Fatalf("ClassLabels=%v", out.Output.ClassLabels)
	}
	if out.Features == nil || out.Features.NumFeatures != 2 || out.Features.MissingPolicy != string(xgb.MissingNaNOnly) {
		t.Fatalf("Features=%+v", out.Features)
	}
	if out.TreeStats == nil || out.TreeStats.NumTrees != 2 || len(out.TreeStats.PerTree) != 2 {
		t.Fatalf("TreeStats=%+v", out.TreeStats)
	}
}

func TestInspectFileUnsupportedAndMissing(t *testing.T) {
	bad := filepath.Join("..", "..", "xgb", "testdata", "onnx_regressor_bad_node.onnx")
	out, code := inspectFile(bad, xgb.LoadOptions{}, false, nil)
	if code == 0 || out.Supported {
		t.Fatalf("expected unsupported, code=%d out=%+v", code, out)
	}
	if out.Format != "onnx" {
		t.Fatalf("format=%q", out.Format)
	}
	for _, want := range []string{`op_type="Add"`, `name="bad_add"`} {
		if !strings.Contains(out.Error, want) {
			t.Fatalf("Error=%q missing %s", out.Error, want)
		}
	}
	if out.Hint == "" {
		t.Fatal("expected hint")
	}

	missing := filepath.Join(t.TempDir(), "missing.json")
	out, code = inspectFile(missing, xgb.LoadOptions{}, false, nil)
	if code == 0 || out.Supported || out.Error == "" || out.Hint == "" {
		t.Fatalf("unexpected missing-file output: code=%d out=%+v", code, out)
	}
}

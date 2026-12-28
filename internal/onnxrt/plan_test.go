package onnxrt

import (
	"os"
	"path/filepath"
	"testing"
)

func loadTestModel(t *testing.T, name string) *Model {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("..", "..", "deepfm", "testdata", name))
	if err != nil {
		t.Fatalf("read fixture %s: %v", name, err)
	}
	m, err := LoadBytes(data, LoadOptions{})
	if err != nil {
		t.Fatalf("load fixture %s: %v", name, err)
	}
	return m
}

func TestFuseGemmChains(t *testing.T) {
	m := loadTestModel(t, "fixture_app_bn.onnx")
	if len(m.steps) >= m.NodeCount {
		t.Fatalf("expected step count (%d) below node count (%d) after folding/fusion", len(m.steps), m.NodeCount)
	}
	fused := 0
	for _, s := range m.steps {
		if s.fusedBN && s.fusedAct != "" {
			fused++
		}
	}
	if fused < 2 {
		t.Fatalf("expected at least 2 Gemm+BN+activation fused steps, got %d", fused)
	}
	if !m.parallelSafe {
		t.Fatalf("expected fixture_app_bn to be parallel-safe")
	}
}

func TestParallelSafeRejectsBatchReduce(t *testing.T) {
	m := loadTestModel(t, "extra_batch_reduce.onnx")
	if m.parallelSafe {
		t.Fatalf("expected batch-axis ReduceMean graph to be marked not parallel-safe")
	}
}

func TestParallelSafeAcceptsShapeOps(t *testing.T) {
	for _, name := range []string{"fixture_app_bn_single.onnx", "extra_shape_ops.onnx", "extra_ln3_expand.onnx", "extra_split_even.onnx"} {
		if _, err := os.Stat(filepath.Join("..", "..", "deepfm", "testdata", name)); err != nil {
			continue
		}
		m := loadTestModel(t, name)
		if !m.parallelSafe {
			t.Errorf("%s: expected parallel-safe, got false", name)
		}
	}
}

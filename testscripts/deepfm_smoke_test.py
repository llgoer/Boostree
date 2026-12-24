"""End-to-end smoke test: standalone DeepFM export + ONNX Runtime vs. Boostree
pure-Go `deepfm` package.

Run from repository root:
    python testscripts/deepfm_smoke_test.py [--keep]
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import onnxruntime as ort
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
import deepfm_train_export as m  # noqa: E402

GO_DIR_NAME = "tmp_deepfm_smoke_go"

GO_HARNESS = r'''package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"

	"github.com/llgoer/boostree/deepfm"
)

type fixture struct {
	Name     string    `json:"name"`
	TwoModel string    `json:"two_model"`
	Single   string    `json:"single_model"`
	N        int       `json:"n"`
	Fields   int       `json:"num_fields"`
	Numeric  int       `json:"numeric_dim"`
	Cat      []int64   `json:"cat"`
	Num      []float32 `json:"num"`
	Expected []float32 `json:"expected"`
}

type plattCase struct {
	Probs    []float32 `json:"probs"`
	A        float64   `json:"a"`
	B        float64   `json:"b"`
	Expected []float32 `json:"expected"`
}

type spec struct {
	Fixtures []fixture   `json:"fixtures"`
	Platt    []plattCase `json:"platt"`
}

func maxDiff(a, b []float32) (float64, int) {
	if len(a) != len(b) {
		return math.Inf(1), -1
	}
	worst := 0.0
	idx := 0
	for i := range a {
		d := math.Abs(float64(a[i] - b[i]))
		if d > worst {
			worst = d
			idx = i
		}
	}
	return worst, idx
}

func checkClose(label string, got, want []float32, tol float64) error {
	worst, idx := maxDiff(got, want)
	if idx < 0 {
		return fmt.Errorf("%s: length mismatch got=%d want=%d", label, len(got), len(want))
	}
	fmt.Printf("  %-42s max_abs_diff=%.3g\n", label, worst)
	if worst > tol {
		return fmt.Errorf("%s: max_abs_diff %.3g > %.3g at index %d (got=%v want=%v)",
			label, worst, tol, idx, got[idx], want[idx])
	}
	return nil
}

func main() {
	if len(os.Args) != 2 {
		fmt.Fprintln(os.Stderr, "usage: smoke <spec.json>")
		os.Exit(2)
	}
	raw, err := os.ReadFile(os.Args[1])
	if err != nil {
		panic(err)
	}
	var s spec
	if err := json.Unmarshal(raw, &s); err != nil {
		panic(err)
	}

	for _, f := range s.Fixtures {
		fmt.Printf("fixture %s\n", f.Name)
		catData := make([]int64, f.N*f.Fields)
		copy(catData, f.Cat)
		numData := make([]float32, f.N*f.Numeric)
		copy(numData, f.Num)

		// Two-input model.
		two, err := deepfm.Load(f.TwoModel, deepfm.LoadOptions{})
		if err != nil {
			panic(fmt.Errorf("%s: load two-input: %w", f.Name, err))
		}
		info := two.Info()
		if len(info.Inputs) != 2 {
			panic(fmt.Errorf("%s: expected 2 inputs, got %d", f.Name, len(info.Inputs)))
		}
		if info.Inputs[0].Kind != deepfm.InputSparseField {
			panic(fmt.Errorf("%s: input0 kind=%v want sparse field", f.Name, info.Inputs[0].Kind))
		}
		if info.Inputs[1].Kind != deepfm.InputDenseFloat {
			panic(fmt.Errorf("%s: input1 kind=%v want dense float", f.Name, info.Inputs[1].Kind))
		}

		catBatch := deepfm.Int64Tensor(catData, f.N, f.Fields)
		numBatch := deepfm.Float32Tensor(numData, f.N, f.Numeric)
		feeds := []deepfm.Tensor{catBatch, numBatch}

		if err := two.ValidateInputs(feeds); err != nil {
			panic(fmt.Errorf("%s: ValidateInputs: %w", f.Name, err))
		}
		shape, err := two.OutputShape(feeds)
		if err != nil {
			panic(fmt.Errorf("%s: OutputShape: %w", f.Name, err))
		}
		if len(shape) != 2 || shape[0] != f.N || shape[1] != 1 {
			panic(fmt.Errorf("%s: OutputShape=%v want [%d 1]", f.Name, shape, f.N))
		}

		got := make([]float32, f.N)
		if err := two.Predict(feeds, got, deepfm.PredictOptions{}); err != nil {
			panic(fmt.Errorf("%s: Predict: %w", f.Name, err))
		}
		if err := checkClose("two-input batch Predict", got, f.Expected, 1e-4); err != nil {
			panic(err)
		}

		// PredictOne: unbatched and batched [1, ...] inputs for every row.
		one := make([]float32, 1)
		for r := 0; r < f.N; r++ {
			catRow := make([]int64, f.Fields)
			copy(catRow, f.Cat[r*f.Fields:(r+1)*f.Fields])
			numRow := make([]float32, f.Numeric)
			copy(numRow, f.Num[r*f.Numeric:(r+1)*f.Numeric])

			uCat := deepfm.Int64Tensor(catRow, f.Fields)
			uNum := deepfm.Float32Tensor(numRow, f.Numeric)
			if err := two.PredictOne([]deepfm.Tensor{uCat, uNum}, one, deepfm.PredictOptions{}); err != nil {
				panic(fmt.Errorf("%s: PredictOne unbatched row %d: %w", f.Name, r, err))
			}
			if err := checkClose(fmt.Sprintf("PredictOne unbatched row %d", r), one, f.Expected[r:r+1], 1e-4); err != nil {
				panic(err)
			}

			bCat := deepfm.Int64Tensor(catRow, 1, f.Fields)
			bNum := deepfm.Float32Tensor(numRow, 1, f.Numeric)
			if err := two.PredictOne([]deepfm.Tensor{bCat, bNum}, one, deepfm.PredictOptions{}); err != nil {
				panic(fmt.Errorf("%s: PredictOne batched row %d: %w", f.Name, r, err))
			}
			if err := checkClose(fmt.Sprintf("PredictOne batched row %d", r), one, f.Expected[r:r+1], 1e-4); err != nil {
				panic(err)
			}
		}

		// Single-input model.
		single, err := deepfm.Load(f.Single, deepfm.LoadOptions{})
		if err != nil {
			panic(fmt.Errorf("%s: load single-input: %w", f.Name, err))
		}
		denseData := make([]float32, f.N*(f.Fields+f.Numeric))
		for r := 0; r < f.N; r++ {
			off := r * (f.Fields + f.Numeric)
			for c := 0; c < f.Fields; c++ {
				denseData[off+c] = float32(f.Cat[r*f.Fields+c])
			}
			copy(denseData[off+f.Fields:], f.Num[r*f.Numeric:(r+1)*f.Numeric])
		}
		denseBatch := deepfm.Float32Tensor(denseData, f.N, f.Fields+f.Numeric)
		gotSingle := make([]float32, f.N)
		if err := single.Predict([]deepfm.Tensor{denseBatch}, gotSingle, deepfm.PredictOptions{}); err != nil {
			panic(fmt.Errorf("%s: single Predict: %w", f.Name, err))
		}
		if err := checkClose("single-input batch Predict", gotSingle, f.Expected, 1e-4); err != nil {
			panic(err)
		}
		for r := 0; r < f.N; r++ {
			row := make([]float32, f.Fields+f.Numeric)
			copy(row, denseData[r*(f.Fields+f.Numeric):(r+1)*(f.Fields+f.Numeric)])
			u := deepfm.Float32Tensor(row, len(row))
			if err := single.PredictOne([]deepfm.Tensor{u}, one, deepfm.PredictOptions{}); err != nil {
				panic(fmt.Errorf("%s: single PredictOne row %d: %w", f.Name, r, err))
			}
			if err := checkClose(fmt.Sprintf("single PredictOne row %d", r), one, f.Expected[r:r+1], 1e-4); err != nil {
				panic(err)
			}
		}

		// Feature count mismatch must fail before running the graph.
		bad := deepfm.Float32Tensor(make([]float32, f.Fields+f.Numeric+1), f.Fields+f.Numeric+1)
		if err := single.PredictOne([]deepfm.Tensor{bad}, one, deepfm.PredictOptions{}); err == nil {
			panic(fmt.Errorf("%s: expected feature count mismatch error", f.Name))
		}
		fmt.Println("  feature-count mismatch rejected: ok")
	}

	for i, p := range s.Platt {
		got := deepfm.ApplyPlatt(p.Probs, p.A, p.B)
		if err := checkClose(fmt.Sprintf("Platt case %d", i), got, p.Expected, 1e-6); err != nil {
			panic(err)
		}
	}

	fmt.Println("SMOKE TEST PASSED")
}
'''


def build_and_export(out_dir, name, field_dims, base_dim, app_raw_dim, app_pca_dim,
                     embed_dim, hidden, use_bn, prior_shift, cat, num):
    torch.manual_seed(20261225)
    model, _ = m.build_model_from_numeric_fit(
        cat, num,
        field_dims=field_dims,
        base_numeric_dim=base_dim,
        app_raw_dim=app_raw_dim,
        embed_dim=embed_dim,
        hidden=hidden,
        use_bn=use_bn,
        app_pca_dim=app_pca_dim,
        prior_shift=prior_shift,
    )
    model.eval()

    info = m.export_onnx_models(
        model, out_dir,
        model_name=name,
        n_fields=len(field_dims),
        numeric_dim=base_dim + app_raw_dim,
        sample_cat=cat[:3],
        sample_num=num[:3],
        opset=17,
        layout="both",
    )
    two_path = os.path.join(out_dir, info["two_input"]["file"])
    single_path = os.path.join(out_dir, info["single_input"]["file"])

    sess_two = ort.InferenceSession(two_path, providers=["CPUExecutionProvider"])
    x_cat = np.asarray(cat, dtype=np.int64)
    x_num = np.asarray(num, dtype=np.float32)
    out_two = sess_two.run(None, {"x_cat": x_cat, "x_num": x_num})[0].reshape(-1).astype(np.float32)

    sess_single = ort.InferenceSession(single_path, providers=["CPUExecutionProvider"])
    dense = np.concatenate([x_cat.astype(np.float32), x_num], axis=1)
    out_single = sess_single.run(None, {sess_single.get_inputs()[0].name: dense})[0].reshape(-1).astype(np.float32)
    if not np.allclose(out_two, out_single, atol=1e-4):
        raise RuntimeError(f"{name}: ONNX two/single layouts disagree")

    return {
        "name": name,
        "two_model": two_path,
        "single_model": single_path,
        "n": int(x_cat.shape[0]),
        "num_fields": int(x_cat.shape[1]),
        "numeric_dim": int(x_num.shape[1]),
        "cat": x_cat.reshape(-1).tolist(),
        "num": x_num.reshape(-1).tolist(),
        "expected": out_two.tolist(),
    }


def main():
    keep = "--keep" in sys.argv[1:]
    work = tempfile.mkdtemp(prefix="boostree_deepfm_smoke_")
    go_dir = os.path.join(ROOT, GO_DIR_NAME)
    try:
        fixtures = []

        # 1) Extra numerics (PCA) + BatchNorm + prior logit shift.
        cat, num, _ = m.make_synthetic_data(12, field_dims=(4, 6, 10), base_numeric_dim=3, app_raw_dim=5, seed=101)
        fixtures.append(build_and_export(
            work, "smoke_app_bn", [4, 6, 10], 3, 5, 2, 4, [16, 8],
            True, 0.35, cat, num))

        # 2) Base-only without BatchNorm, no prior shift.
        cat, num, _ = m.make_synthetic_data(9, field_dims=(3, 5), base_numeric_dim=2, app_raw_dim=0, seed=202)
        fixtures.append(build_and_export(
            work, "smoke_base_nobn", [3, 5], 2, 0, 0, 4, [8],
            False, 0.0, cat, num))

        # 3) Base-only with BatchNorm.
        cat, num, _ = m.make_synthetic_data(10, field_dims=(5, 7, 9), base_numeric_dim=4, app_raw_dim=0, seed=303)
        fixtures.append(build_and_export(
            work, "smoke_base_bn", [5, 7, 9], 4, 0, 0, 4, [12, 6],
            True, 0.0, cat, num))

        # Platt calibration parity (edge values + random probabilities).
        rng = np.random.RandomState(404)
        probs = np.concatenate([
            np.array([0.0, 1.0, 1e-18, 1.0 - 1e-18, 0.5], dtype=np.float32),
            rng.uniform(0.0, 1.0, size=64).astype(np.float32),
        ])
        platt_cases = []
        for a, b in [(1.0, 0.0), (0.8, -0.3), (1.7, 0.25)]:
            params = {"a": a, "b": b}
            platt_cases.append({
                "probs": probs.tolist(),
                "a": a,
                "b": b,
                "expected": m.apply_platt(probs, params).astype(np.float32).tolist(),
            })

        spec_path = os.path.join(work, "spec.json")
        with open(spec_path, "w", encoding="utf-8") as f:
            json.dump({"fixtures": fixtures, "platt": platt_cases}, f)

        os.makedirs(go_dir, exist_ok=True)
        with open(os.path.join(go_dir, "main.go"), "w", encoding="utf-8") as f:
            f.write(GO_HARNESS)

        print("Running Go deepfm harness ...")
        proc = subprocess.run(
            ["go", "run", "./" + GO_DIR_NAME, spec_path],
            cwd=ROOT,
            text=True,
        )
        if proc.returncode != 0:
            raise SystemExit(f"Go harness failed with exit code {proc.returncode}")
        print("ALL TESTS PASSED")
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)
            shutil.rmtree(go_dir, ignore_errors=True)
        else:
            print("kept:", work, go_dir)


if __name__ == "__main__":
    main()

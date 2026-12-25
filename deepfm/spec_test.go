package deepfm

import (
	"math"
	"path/filepath"
	"testing"
)

func TestInputSpecAndValidateFeatureLayout(t *testing.T) {
	fixtures := loadFixtures(t)
	if len(fixtures) == 0 {
		t.Fatal("no fixtures")
	}
	for name, fx := range fixtures {
		t.Run(name, func(t *testing.T) {
			two, err := Load(filepath.Join("testdata", fx.TwoFile), LoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			catCols := fx.CatShape[1]
			numCols := fx.NumShape[1]

			spec := two.InputSpec()
			if spec.Layout != InputTwoInput || spec.SparseName != "x_cat" || spec.DenseName != "x_num" ||
				spec.Fields != catCols || spec.Numerics != numCols {
				t.Fatalf("unexpected two-input spec: %+v (want fields=%d numerics=%d)", spec, catCols, numCols)
			}
			if err := two.ValidateFeatureLayout(catCols, numCols); err != nil {
				t.Fatalf("matching layout: %v", err)
			}
			if err := two.ValidateFeatureLayout(catCols+1, numCols); err == nil {
				t.Fatal("expected field count mismatch")
			}
			if err := two.ValidateFeatureLayout(catCols, numCols+1); err == nil {
				t.Fatal("expected numeric feature count mismatch")
			}
			if err := two.ValidateFeatureLayout(-1, numCols); err == nil {
				t.Fatal("expected negative layout error")
			}

			single, err := Load(filepath.Join("testdata", fx.SingleFile), LoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			sspec := single.InputSpec()
			if sspec.Layout != InputSingleInput || sspec.DenseName != fx.SingleInputName ||
				sspec.Fields != 0 || sspec.Numerics != catCols+numCols {
				t.Fatalf("unexpected single-input spec: %+v (want numerics=%d)", sspec, catCols+numCols)
			}
			if err := single.ValidateFeatureLayout(catCols, numCols); err != nil {
				t.Fatalf("matching single-input layout: %v", err)
			}
			// All features may also be supplied as numerics.
			if err := single.ValidateFeatureLayout(0, catCols+numCols); err != nil {
				t.Fatalf("matching flattened layout: %v", err)
			}
			if err := single.ValidateFeatureLayout(0, catCols+numCols+1); err == nil {
				t.Fatal("expected flattened feature count mismatch")
			}
			if err := single.ValidateFeatureLayout(catCols, -1); err == nil {
				t.Fatal("expected negative numerics error")
			}
		})
	}
}

func TestDeepFMOutputSpecDetectsSigmoid(t *testing.T) {
	fixtures := loadFixtures(t)
	for name, fx := range fixtures {
		t.Run(name, func(t *testing.T) {
			for _, file := range []string{fx.TwoFile, fx.SingleFile} {
				m, err := Load(filepath.Join("testdata", file), LoadOptions{})
				if err != nil {
					t.Fatal(err)
				}
				spec := m.OutputSpec()
				if spec.Kind != DeepFMOutputProbability {
					t.Fatalf("%s: OutputSpec.Kind=%q want %q", file, spec.Kind, DeepFMOutputProbability)
				}
				if spec.Platt != nil {
					t.Fatalf("%s: unexpected Platt metadata: %+v", file, spec.Platt)
				}
			}
		})
	}
}

func TestPlattParamsValidateAndApply(t *testing.T) {
	if err := ValidatePlatt(PlattParams{A: 1.2, B: -0.3}); err != nil {
		t.Fatalf("valid Platt params rejected: %v", err)
	}
	for _, bad := range []PlattParams{
		{A: math.NaN(), B: 0},
		{A: math.Inf(1), B: 0},
		{A: 1, B: math.Inf(-1)},
		{A: 1, B: math.NaN()},
	} {
		if err := ValidatePlatt(bad); err == nil {
			t.Fatalf("expected invalid Platt params error for %+v", bad)
		}
	}

	probs := []float32{0.2, 0.8, 0.5, 0, 1}
	params := PlattParams{A: 1.5, B: -0.2}
	got, err := params.Apply(probs)
	if err != nil {
		t.Fatal(err)
	}
	want := ApplyPlatt(probs, params.A, params.B)
	if len(got) != len(want) {
		t.Fatalf("len=%d want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("Apply[%d]=%v want %v", i, got[i], want[i])
		}
	}

	inplace := append([]float32(nil), probs...)
	if err := params.ApplyInPlace(inplace); err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if inplace[i] != want[i] {
			t.Fatalf("ApplyInPlace[%d]=%v want %v", i, inplace[i], want[i])
		}
	}
	if err := (PlattParams{A: math.NaN()}).ApplyInPlace(inplace); err == nil {
		t.Fatal("expected error for invalid Platt params")
	}
}

func TestOutputSpecCalibrateInPlace(t *testing.T) {
	const plattA, plattB = 1.4, -0.15
	platt := &PlattParams{A: plattA, B: plattB}

	t.Run("logit applies sigmoid then Platt once", func(t *testing.T) {
		scores := []float32{0.3, -1.2, 2.0}
		spec := OutputSpec{Kind: DeepFMOutputLogit}
		if err := spec.CalibrateInPlace(scores, platt); err != nil {
			t.Fatal(err)
		}
		for i, z := range []float32{0.3, -1.2, 2.0} {
			p := float32(1.0 / (1.0 + math.Exp(-float64(z))))
			want := applyPlattValue(float64(p), plattA, plattB)
			if scores[i] != want {
				t.Fatalf("index %d: got %v want %v", i, scores[i], want)
			}
		}
	})

	t.Run("probability applies Platt only", func(t *testing.T) {
		probs := []float32{0.2, 0.8}
		spec := OutputSpec{Kind: DeepFMOutputProbability}
		if err := spec.CalibrateInPlace(probs, platt); err != nil {
			t.Fatal(err)
		}
		for i, p := range []float64{0.2, 0.8} {
			want := applyPlattValue(p, plattA, plattB)
			if probs[i] != want {
				t.Fatalf("index %d: got %v want %v", i, probs[i], want)
			}
		}
	})

	t.Run("nil platt leaves probabilities and sigmoids logits", func(t *testing.T) {
		probs := []float32{0.25, 0.75}
		if err := (OutputSpec{Kind: DeepFMOutputProbability}).CalibrateInPlace(probs, nil); err != nil {
			t.Fatal(err)
		}
		if probs[0] != 0.25 || probs[1] != 0.75 {
			t.Fatalf("probabilities changed: %v", probs)
		}
		logits := []float32{0, 1}
		if err := (OutputSpec{Kind: DeepFMOutputLogit}).CalibrateInPlace(logits, nil); err != nil {
			t.Fatal(err)
		}
		if logits[0] != 0.5 {
			t.Fatalf("sigmoid(0)=%v want 0.5", logits[0])
		}
		want1 := float32(1.0 / (1.0 + math.Exp(-1.0)))
		if math.Abs(float64(logits[1]-want1)) > 1e-6 {
			t.Fatalf("sigmoid(1)=%v want %v", logits[1], want1)
		}
	})

	t.Run("spec Platt used when argument is nil and explicit param wins", func(t *testing.T) {
		spec := OutputSpec{Kind: DeepFMOutputProbability, Platt: platt}
		scores := []float32{0.4}
		if err := spec.CalibrateInPlace(scores, nil); err != nil {
			t.Fatal(err)
		}
		want := applyPlattValue(0.4, plattA, plattB)
		if scores[0] != want {
			t.Fatalf("spec platt: got %v want %v", scores[0], want)
		}
		override := &PlattParams{A: 1, B: 0}
		scores2 := []float32{0.4}
		if err := spec.CalibrateInPlace(scores2, override); err != nil {
			t.Fatal(err)
		}
		if math.Abs(float64(scores2[0]-0.4)) > 1e-6 {
			t.Fatalf("override platt should be identity: got %v", scores2[0])
		}
	})

	t.Run("invalid kind", func(t *testing.T) {
		if err := (OutputSpec{Kind: "score"}).CalibrateInPlace([]float32{0.1}, nil); err == nil {
			t.Fatal("expected invalid output kind error")
		}
	})
}

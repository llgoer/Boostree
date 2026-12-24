package evalmetrics

import (
	"math"
	"testing"
)

func TestNormalizeAndDefaults(t *testing.T) {
	for in, want := range map[string]string{
		"auc": "auc", "ROC_AUC": "auc", "logloss": "logloss", "log_loss": "logloss",
		"rmse": "rmse", "mae": "mae", "acc": "accuracy", "mlogloss": "mlogloss", "brier": "brier",
	} {
		got, err := NormalizeMetric(in)
		if err != nil || got != want {
			t.Fatalf("NormalizeMetric(%q)=%q,%v want %q", in, got, err, want)
		}
	}
	if _, err := NormalizeMetric("nope"); err == nil {
		t.Fatal("expected error")
	}
	if DefaultMetric("binary:logistic") != "logloss" || DefaultMetric("multi:softprob") != "mlogloss" || DefaultMetric("reg:squarederror") != "rmse" {
		t.Fatal("unexpected default metrics")
	}
	if !HigherIsBetter("auc") || !HigherIsBetter("accuracy") || HigherIsBetter("logloss") {
		t.Fatal("unexpected direction")
	}
}

func TestBinaryMetrics(t *testing.T) {
	s := Series{Labels: []float64{0, 0, 1, 1}, Preds: []float64{0.1, 0.4, 0.35, 0.8}, Rows: 4, Width: 1, Objective: "binary:logistic"}
	if v, err := Compute("auc", s, nil); err != nil || math.Abs(v-0.75) > 1e-9 {
		t.Fatalf("auc=%v err=%v want 0.75", v, err)
	}
	p := []float64{0.2, 0.8}
	y := []float64{0, 1}
	ll, err := Compute("logloss", Series{Labels: y, Preds: p, Rows: 2, Width: 1}, nil)
	wantLL := -(math.Log(1-0.2) + math.Log(0.8)) / 2
	if err != nil || math.Abs(ll-wantLL) > 1e-12 {
		t.Fatalf("logloss=%v err=%v want %v", ll, err, wantLL)
	}
	brier, err := Compute("brier", Series{Labels: y, Preds: p, Rows: 2, Width: 1}, nil)
	if err != nil || math.Abs(brier-(0.04+0.04)/2) > 1e-12 {
		t.Fatalf("brier=%v err=%v", brier, err)
	}
	acc, err := Compute("accuracy", Series{Labels: []float64{0, 1, 1}, Preds: []float64{0.2, 0.7, 0.4}, Rows: 3, Width: 1, Objective: "binary:logistic"}, nil)
	if err != nil || math.Abs(acc-2.0/3.0) > 1e-12 {
		t.Fatalf("accuracy=%v err=%v", acc, err)
	}
	if _, err := Compute("logloss", Series{Labels: []float64{0, 1}, Preds: []float64{0.2, 0.8}, Rows: 2, Width: 1}, nil); err != nil {
		t.Fatal(err)
	}
	if _, err := Compute("auc", Series{Labels: []float64{0, 0}, Preds: []float64{0.2, 0.8}, Rows: 2, Width: 1}, nil); err == nil {
		t.Fatal("expected auc single-class error")
	}
}

func TestRegressionMetrics(t *testing.T) {
	s := Series{Labels: []float64{1, 2, 3}, Preds: []float64{2, 2, 5}, Rows: 3, Width: 1}
	rmse, err := Compute("rmse", s, nil)
	if err != nil || math.Abs(rmse-math.Sqrt(5.0/3.0)) > 1e-12 {
		t.Fatalf("rmse=%v err=%v", rmse, err)
	}
	mae, err := Compute("mae", s, nil)
	if err != nil || math.Abs(mae-1.0) > 1e-12 {
		t.Fatalf("mae=%v err=%v", mae, err)
	}
	if _, err := Compute("accuracy", Series{Labels: []float64{1}, Preds: []float64{1}, Rows: 1, Width: 1, Objective: "reg:squarederror"}, nil); err == nil {
		t.Fatal("expected accuracy regression error")
	}
}

func TestMulticlassMetrics(t *testing.T) {
	s := Series{
		Labels:    []float64{0, 2, 1},
		Preds:     []float64{0.7, 0.2, 0.1, 0.1, 0.2, 0.7, 0.2, 0.5, 0.3},
		Rows:      3,
		Width:     3,
		Objective: "multi:softprob",
	}
	acc, err := Compute("accuracy", s, nil)
	if err != nil || math.Abs(acc-1.0) > 1e-12 {
		t.Fatalf("acc=%v err=%v", acc, err)
	}
	ml, err := Compute("mlogloss", s, nil)
	want := -(math.Log(0.7) + math.Log(0.7) + math.Log(0.5)) / 3
	if err != nil || math.Abs(ml-want) > 1e-12 {
		t.Fatalf("mlogloss=%v err=%v want %v", ml, err, want)
	}
	if _, err := Compute("rmse", s, nil); err == nil {
		t.Fatal("expected width error")
	}
}

func TestCompareModels(t *testing.T) {
	labels := []float64{0, 0, 1, 1, 0, 1}
	base := Series{Labels: labels, Preds: []float64{0.6, 0.45, 0.4, 0.55, 0.5, 0.52}, Rows: 6, Width: 1}
	cand := Series{Labels: labels, Preds: []float64{0.1, 0.2, 0.8, 0.9, 0.3, 0.7}, Rows: 6, Width: 1}
	res, err := CompareModels("auc", base, cand, 200, 42)
	if err != nil {
		t.Fatal(err)
	}
	if res.Baseline >= res.Candidate || !res.HigherIsBetter {
		t.Fatalf("expected candidate auc higher: %+v", res)
	}
	if res.WinRate < 0.7 || res.CI95Low < 0 {
		t.Fatalf("unexpected bootstrap result: %+v", res)
	}
	same, err := CompareModels("auc", base, base, 50, 7)
	if err != nil {
		t.Fatal(err)
	}
	if same.DeltaMean != 0 || same.PValue != 1 || same.WinRate != 0.5 || same.CI95Low != 0 {
		t.Fatalf("unexpected identical comparison: %+v", same)
	}
	noBoot, err := CompareModels("auc", base, cand, 0, 1)
	if err != nil || noBoot.Bootstrap != 0 || noBoot.DeltaMean != res.Candidate-res.Baseline {
		t.Fatalf("unexpected no-bootstrap result: %+v err=%v", noBoot, err)
	}
	if _, err := CompareModels("auc", base, Series{Labels: labels[:5], Preds: cand.Preds, Rows: 5, Width: 1}, 10, 1); err == nil {
		t.Fatal("expected row mismatch error")
	}
}

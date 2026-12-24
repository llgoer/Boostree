package boostree

import (
	"bufio"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func loadSklearn110TSV(t *testing.T, path string) ([]float64, int, int) {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open %s: %v", path, err)
	}
	defer f.Close()
	var vals []float64
	rows, cols := 0, 0
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		fields := strings.Split(line, "\t")
		if cols == 0 {
			cols = len(fields)
		}
		if len(fields) != cols {
			t.Fatalf("%s: inconsistent columns in row %d (%d != %d)", path, rows, len(fields), cols)
		}
		for _, field := range fields {
			v, err := strconv.ParseFloat(strings.TrimSpace(field), 64)
			if err != nil {
				t.Fatalf("%s: parse %q: %v", path, field, err)
			}
			vals = append(vals, v)
		}
		rows++
	}
	if err := sc.Err(); err != nil {
		t.Fatalf("scan %s: %v", path, err)
	}
	return vals, rows, cols
}

func assertFloatSlicesApprox(t *testing.T, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("length mismatch: got %d want %d", len(got), len(want))
	}
	maxDiff := 0.0
	maxIdx := -1
	for i := range got {
		g, w := got[i], want[i]
		if math.IsNaN(g) && math.IsNaN(w) {
			continue
		}
		d := math.Abs(g - w)
		if d > maxDiff {
			maxDiff = d
			maxIdx = i
		}
	}
	if maxDiff > tol {
		t.Fatalf("max diff %g > %g at index %d (got=%g want=%g)", maxDiff, tol, maxIdx, got[maxIdx], want[maxIdx])
	}
}

type skCase struct {
	name          string
	expected      string // margin|proba|predict
	loadTransform bool
	column        int // model output column to select, -1 means all
	wantColumn    int // expected output column to select, -1 means all
	useRawModel   bool
	deriveArgmax  bool
}

func runSKCase(t *testing.T, c skCase) {
	t.Helper()
	base := filepath.Join("testdata", "sklearn110", c.name)
	xVals, rows, cols := loadSklearn110TSV(t, base+".x.tsv")
	want, wantRows, wantCols := loadSklearn110TSV(t, base+"."+c.expected+".tsv")
	if wantRows != rows {
		t.Fatalf("%s: expected rows %d != input rows %d", c.name, wantRows, rows)
	}

	model, err := SKEnsembleFromFile(base+".model", c.loadTransform)
	if err != nil {
		t.Fatalf("%s: load: %v", c.name, err)
	}
	if model.Name() == "" {
		t.Fatalf("%s: empty model name", c.name)
	}
	if model.NFeatures() != cols {
		t.Fatalf("%s: NFeatures=%d want %d", c.name, model.NFeatures(), cols)
	}
	got := make([]float64, rows*model.NOutputGroups())
	if err := model.PredictDense(xVals, rows, cols, got, 0, 1); err != nil {
		t.Fatalf("%s: predict: %v", c.name, err)
	}

	if c.column >= 0 || c.wantColumn >= 0 {
		mCol := c.column
		if mCol < 0 {
			mCol = 0
		}
		wCol := c.wantColumn
		if wCol < 0 {
			wCol = 0
		}
		sel := make([]float64, 0, rows)
		wantSel := make([]float64, 0, rows)
		for i := 0; i < rows; i++ {
			if mCol >= model.NOutputGroups() {
				t.Fatalf("%s: column %d out of range (%d outputs)", c.name, mCol, model.NOutputGroups())
			}
			if wCol >= wantCols {
				t.Fatalf("%s: expected column %d out of range (%d columns)", c.name, wCol, wantCols)
			}
			sel = append(sel, got[i*model.NOutputGroups()+mCol])
			wantSel = append(wantSel, want[i*wantCols+wCol])
		}
		assertFloatSlicesApprox(t, sel, wantSel, 1e-6)
		return
	}
	if c.deriveArgmax {
		if wantCols == 1 {
			// Expected predictions are class indices; compare argmax against them.
			for i := 0; i < rows; i++ {
				best := 0
				for k := 1; k < model.NOutputGroups(); k++ {
					if got[i*model.NOutputGroups()+k] > got[i*model.NOutputGroups()+best] {
						best = k
					}
				}
				if math.Abs(float64(best)-want[i]) > 1e-9 {
					t.Fatalf("%s row %d: argmax=%d want %g", c.name, i, best, want[i])
				}
			}
			return
		}
	}
	if wantCols == 1 && model.NOutputGroups() == 1 {
		assertFloatSlicesApprox(t, got, want, 1e-6)
		return
	}
	// Compare all output values row-major. Expected width should match model outputs.
	if wantCols != model.NOutputGroups() {
		t.Fatalf("%s: expected width %d != model NOutputGroups %d", c.name, wantCols, model.NOutputGroups())
	}
	assertFloatSlicesApprox(t, got, want, 1e-6)
}

func TestSklearn110GBDT(t *testing.T) {
	// Binary logistic: raw margin + transformed positive-class probability.
	runSKCase(t, skCase{name: "gbdt_binary_p4", expected: "margin"})
	runSKCase(t, skCase{name: "gbdt_binary_p4", expected: "proba", loadTransform: true, column: 0, wantColumn: 1})
	// Protocol 0 modern pickle.
	runSKCase(t, skCase{name: "gbdt_binary_p0", expected: "margin"})
	runSKCase(t, skCase{name: "gbdt_binary_p0", expected: "proba", loadTransform: true, column: 0, wantColumn: 1})
	runSKCase(t, skCase{name: "gbdt_binary_p5", expected: "margin"})
	runSKCase(t, skCase{name: "gbdt_binary_p5", expected: "proba", loadTransform: true, column: 0, wantColumn: 1})
	// Multiclass raw margins + softmax probabilities.
	runSKCase(t, skCase{name: "gbdt_multiclass_p4", expected: "margin"})
	runSKCase(t, skCase{name: "gbdt_multiclass_p4", expected: "proba", loadTransform: true})
	// Exponential loss (inverse is sigmoid(2 * margin)).
	runSKCase(t, skCase{name: "gbdt_exponential_p4", expected: "margin"})
	runSKCase(t, skCase{name: "gbdt_exponential_p4", expected: "proba", loadTransform: true, column: 0, wantColumn: 1})
	// Early stopping produces fewer actual trees than n_estimators.
	runSKCase(t, skCase{name: "gbdt_early_stopping_p4", expected: "margin"})
	runSKCase(t, skCase{name: "gbdt_early_stopping_p4", expected: "proba", loadTransform: true, column: 0, wantColumn: 1})
	// GBDT regression and init="zero".
	runSKCase(t, skCase{name: "gbdt_regressor_p4", expected: "predict"})
	runSKCase(t, skCase{name: "gbdt_regressor_p4", expected: "predict", loadTransform: true})
	runSKCase(t, skCase{name: "gbdt_regressor_zero_p4", expected: "predict"})
}

func TestSklearn110TreeAndForest(t *testing.T) {
	runSKCase(t, skCase{name: "tree_classifier_cat_p4", expected: "proba"})
	runSKCase(t, skCase{name: "extra_tree_classifier_cat_hash_p4", expected: "proba"})
	runSKCase(t, skCase{name: "rf_classifier_cat_p4", expected: "proba"})
	runSKCase(t, skCase{name: "extra_trees_classifier_cat_p4", expected: "proba"})
	runSKCase(t, skCase{name: "rf_multiclass_p4", expected: "proba"})
	runSKCase(t, skCase{name: "rf_regressor_p4", expected: "predict"})
	runSKCase(t, skCase{name: "extra_trees_regressor_p4", expected: "predict"})
	runSKCase(t, skCase{name: "dt_regressor_nan_p4", expected: "predict"})
}

func TestSklearn110HGB(t *testing.T) {
	runSKCase(t, skCase{name: "hgb_classifier_p4", expected: "margin"})
	runSKCase(t, skCase{name: "hgb_classifier_p4", expected: "proba", loadTransform: true, column: 0, wantColumn: 1})
	runSKCase(t, skCase{name: "hgb_classifier_cat_p4", expected: "margin"})
	runSKCase(t, skCase{name: "hgb_classifier_cat_p4", expected: "proba", loadTransform: true, column: 0, wantColumn: 1})
	runSKCase(t, skCase{name: "hgb_classifier_cat2_p4", expected: "margin"})
	runSKCase(t, skCase{name: "hgb_classifier_cat2_p4", expected: "proba", loadTransform: true, column: 0, wantColumn: 1})
	runSKCase(t, skCase{name: "hgb_multiclass_p4", expected: "margin"})
	runSKCase(t, skCase{name: "hgb_multiclass_p4", expected: "proba", loadTransform: true})
	// Poisson regression: raw margin via loadTransformation=false, exp(raw) via true.
	runSKCase(t, skCase{name: "hgb_regressor_poisson_p4", expected: "margin"})
	runSKCase(t, skCase{name: "hgb_regressor_poisson_p4", expected: "predict", loadTransform: true})
	runSKCase(t, skCase{name: "hgb_regressor_linear_p4", expected: "predict"})
}

func TestSklearn110OptionsAndErrors(t *testing.T) {
	base := filepath.Join("testdata", "sklearn110", "gbdt_binary_p4.model")
	if _, err := SKEnsembleFromFileWithOptions(base, SKLoadOptions{MaxTrees: 1}); err == nil {
		t.Fatalf("expected MaxTrees error")
	}
	if _, err := SKEnsembleFromFileWithOptions(base, SKLoadOptions{MaxNodes: 1}); err == nil {
		t.Fatalf("expected MaxNodes error")
	}
	if _, err := SKEnsembleFromFile(filepath.Join("testdata", "sklearn110", "does-not-exist.model"), false); err == nil {
		t.Fatalf("expected file error")
	}
	for _, tc := range []struct {
		file string
		want string
	}{
		{"hgb_bad_scaler_p4.model", "StandardScaler"},
		{"hgb_bad_function_p4.model", "log1p"},
	} {
		_, err := SKEnsembleFromFile(filepath.Join("testdata", "sklearn110", tc.file), false)
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Fatalf("%s: expected unsupported transformer error containing %q, got %v", tc.file, tc.want, err)
		}
	}
}

func TestSklearn110PredictCSR(t *testing.T) {
	base := filepath.Join("testdata", "sklearn110", "gbdt_binary_p4")
	xVals, rows, cols := loadSklearn110TSV(t, base+".x.tsv")
	want, _, _ := loadSklearn110TSV(t, base+".margin.tsv")
	indptr := make([]int, rows+1)
	var indices []int
	var values []float64
	for i := 0; i < rows; i++ {
		indptr[i] = len(indices)
		for j := 0; j < cols; j++ {
			v := xVals[i*cols+j]
			if v != 0 {
				indices = append(indices, j)
				values = append(values, v)
			}
		}
	}
	indptr[rows] = len(indices)
	model, err := SKEnsembleFromFile(base+".model", false)
	if err != nil {
		t.Fatal(err)
	}
	got := make([]float64, rows)
	if err := model.PredictCSR(indptr, indices, values, got, 0, 2); err != nil {
		t.Fatal(err)
	}
	assertFloatSlicesApprox(t, got, want, 1e-6)
}

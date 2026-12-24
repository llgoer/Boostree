package xgb

import (
	"math"
	"strings"
	"testing"
)

func i64s(vals ...int64) []int64 { return vals }

func sampleSplitTree() map[string]any {
	tr := testTree(
		[]int{1, -1, -1},
		[]int{2, -1, -1},
		[]int{0, 0, 0},
		[]float64{0.5, 1, 2},
		[]int{1, 0, 0},
		[]int{0, 0, 0},
	)
	tr["sum_hessian"] = toAnySlice(f64s(10, 4, 6))
	tr["loss_changes"] = toAnySlice(f64s(5, 0, 0))
	return tr
}

func sampleModelData(t *testing.T, opts LoadOptions) *Model {
	t.Helper()
	data := makeTreeModel(t, treeSpec{
		numFeature: 2,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{sampleSplitTree()},
	})
	m, err := LoadBytesWithOptions(data, opts)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestTreeStatsAndInspect(t *testing.T) {
	m := sampleModelData(t, LoadOptions{})
	st := m.TreeStats()
	if st.NumTrees != 1 || st.TotalNodes != 3 || st.TotalLeaves != 2 || st.MaxDepth != 1 {
		t.Fatalf("unexpected forest stats: %+v", st)
	}
	if st.MinLeaves != 2 || st.MaxLeaves != 2 {
		t.Fatalf("unexpected leaf stats: %+v", st)
	}
	if len(st.Trees) != 1 || st.Trees[0].Depth != 1 || st.Trees[0].Nodes != 3 || st.Trees[0].Leaves != 2 {
		t.Fatalf("unexpected tree stats: %+v", st.Trees)
	}
}

func TestProfileWalkAndDense(t *testing.T) {
	m := sampleModelData(t, LoadOptions{})
	ws, err := m.ProfileWalk([]float32{0.2, 0}, PredictOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if ws.Trees != 1 || ws.Steps != 2 {
		t.Fatalf("ProfileWalk=%+v want trees=1 steps=2", ws)
	}
	ws, err = m.ProfileWalk([]float32{0.9, 0}, PredictOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if ws.Steps != 2 {
		t.Fatalf("ProfileWalk steps=%d want 2", ws.Steps)
	}

	input := []float32{0.2, 0, 0.9, 0}
	out := make([]float32, 2)
	prof, err := m.ProfileDense(input, 2, 2, out, PredictOptions{Workers: 1})
	if err != nil {
		t.Fatal(err)
	}
	if prof.Rows != 2 || prof.TreesPerSample != 1 || prof.TotalWalkSteps != 4 {
		t.Fatalf("unexpected profile: %+v", prof)
	}
	if prof.Elapsed < 0 {
		t.Fatalf("negative elapsed time: %v", prof.Elapsed)
	}
	if math.Abs(prof.AvgStepsPerTree-2) > 1e-9 {
		t.Fatalf("AvgStepsPerTree=%v want 2", prof.AvgStepsPerTree)
	}
	if out[0] != 1 || out[1] != 2 {
		t.Fatalf("raw predictions=%v want [1 2]", out)
	}
}

func TestDumpTextDOTAndNamedImportance(t *testing.T) {
	m := sampleModelData(t, LoadOptions{})
	text := m.DumpText()
	for _, want := range []string{"booster[0]:", "0:[f0 < 0.5]", "yes=1,no=2,missing=1", "1:leaf=1", "2:leaf=2"} {
		if !strings.Contains(text, want) {
			t.Fatalf("DumpText missing %q:\n%s", want, text)
		}
	}
	named := m.DumpTextWithNames([]string{"age", "score"})
	if !strings.Contains(named, "age < 0.5") {
		t.Fatalf("DumpTextWithNames missing override:\n%s", named)
	}
	dot := m.DumpDOT()
	for _, want := range []string{"digraph boostree", "t0_n0", "label=\"no\"", "shape=ellipse"} {
		if !strings.Contains(dot, want) {
			t.Fatalf("DumpDOT missing %q:\n%s", want, dot)
		}
	}
	res, err := m.FeatureImportanceNamed(ImportanceWeight)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Names) != 2 || res.Names[0] != "f0" || res.Scores[0] != 1 || res.Scores[1] != 0 {
		t.Fatalf("FeatureImportanceNamed=%+v", res)
	}
}

func TestExpectedValue(t *testing.T) {
	m := sampleModelData(t, LoadOptions{KeepStats: true})
	ev, err := m.ExpectedValue()
	if err != nil {
		t.Fatal(err)
	}
	// Tree leaf means weighted by sum_hessian: (4*1 + 6*2)/10 = 1.6.
	if len(ev) != 1 || math.Abs(ev[0]-1.6) > 1e-5 {
		t.Fatalf("ExpectedValue=%v want [1.6]", ev)
	}

	// Without statistics the same model reports an actionable error.
	mNoStats := sampleModelData(t, LoadOptions{})
	if _, err := mNoStats.ExpectedValue(); err == nil {
		t.Fatal("expected error without stats")
	} else if !strings.Contains(err.Error(), "KeepStats") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestDumpTextCategoricalAndVectorLeaf(t *testing.T) {
	// Categorical tree: root 0 splits feature 0 on categories {1,2}, left/right leaves 1/2.
	tr := testTree(
		[]int{1, -1, -1},
		[]int{2, -1, -1},
		[]int{0, 0, 0},
		[]float64{1e-45, 5, 6},
		[]int{0, 0, 0},
		[]int{1, 0, 0},
	)
	tr["categories"] = toAnySlice(i32s(1, 2))
	tr["categories_nodes"] = toAnySlice(i32s(0))
	tr["categories_segments"] = toAnySlice(i64s(0))
	tr["categories_sizes"] = toAnySlice(i64s(2))
	data := makeTreeModel(t, treeSpec{
		numFeature: 1,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{tr},
	})
	m, err := LoadBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	text := m.DumpText()
	if !strings.Contains(text, "f0 not in {1,2}") {
		t.Fatalf("categorical dump missing condition:\n%s", text)
	}
}

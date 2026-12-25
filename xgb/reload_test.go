package xgb

import (
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
)

func writeTempModel(t *testing.T, name string, data []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func constantModel(t *testing.T, value float64) []byte {
	t.Helper()
	return makeTreeModel(t, treeSpec{
		numFeature: 2,
		objective:  "reg:squarederror",
		baseScore:  "0",
		trees:      []map[string]any{constantTree(value)},
	})
}

func TestReloadableBasicAndFailure(t *testing.T) {
	p1 := writeTempModel(t, "m1.json", constantModel(t, 1))
	p2 := writeTempModel(t, "m2.json", constantModel(t, 2))

	r, err := NewReloadable(p1, LoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	in := []float32{0, 0}
	out := make([]float32, 1)
	if err := r.PredictOne(in, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	if out[0] != 1 {
		t.Fatalf("initial prediction=%v want 1", out[0])
	}
	if err := r.ValidateFeatureCount(2); err != nil {
		t.Fatal(err)
	}
	if err := r.ValidateFeatureCount(3); err == nil {
		t.Fatal("expected feature count mismatch")
	}
	if r.NumFeatures() != 2 || r.OutputGroups() != 1 || r.TransformedOutputGroups() != 1 {
		t.Fatalf("unexpected metadata: features=%d groups=%d transformed=%d",
			r.NumFeatures(), r.OutputGroups(), r.TransformedOutputGroups())
	}

	if err := r.Reload(p2); err != nil {
		t.Fatal(err)
	}
	if err := r.PredictOne(in, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	if out[0] != 2 {
		t.Fatalf("reloaded prediction=%v want 2", out[0])
	}

	// Failed reload keeps the previous model.
	if err := r.Reload(filepath.Join(t.TempDir(), "missing.json")); err == nil {
		t.Fatal("expected reload error")
	}
	if err := r.PredictOne(in, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	if out[0] != 2 {
		t.Fatalf("prediction after failed reload=%v want 2", out[0])
	}

	if err := r.ReloadBytes(constantModel(t, 3)); err != nil {
		t.Fatal(err)
	}
	if err := r.PredictOne(in, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	if out[0] != 3 {
		t.Fatalf("prediction after ReloadBytes=%v want 3", out[0])
	}
}

func TestReloadableConcurrentPredict(t *testing.T) {
	paths := []string{
		writeTempModel(t, "a.json", constantModel(t, 1)),
		writeTempModel(t, "b.json", constantModel(t, 2)),
	}
	r, err := NewReloadable(paths[0], LoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var stop atomic.Bool
	var wg sync.WaitGroup
	errCh := make(chan error, 8)
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			in := []float32{0, 0}
			out := make([]float32, 1)
			for !stop.Load() {
				if err := r.PredictOne(in, out, PredictOptions{}); err != nil {
					select {
					case errCh <- err:
					default:
					}
					return
				}
				if out[0] != 1 && out[0] != 2 {
					select {
					case errCh <- errUnexpected(out[0]):
					default:
					}
					return
				}
			}
		}()
	}
	for i := 0; i < 50; i++ {
		if err := r.Reload(paths[i%2]); err != nil {
			stop.Store(true)
			wg.Wait()
			t.Fatal(err)
		}
	}
	stop.Store(true)
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatal(err)
	}
}

type errUnexpected float32

func (e errUnexpected) Error() string { return "unexpected prediction value" }

func TestReloadableNil(t *testing.T) {
	var r *Reloadable
	if r.Model() != nil {
		t.Fatal("nil reloadable Model should be nil")
	}
	if err := r.Reload("x"); err == nil {
		t.Fatal("expected error")
	}
	if err := r.PredictOne(nil, nil, PredictOptions{}); err == nil {
		t.Fatal("expected error")
	}
	if NewReloadableFromModel(nil, LoadOptions{}) != nil {
		t.Fatal("expected nil")
	}
	if snap := r.Snapshot(); snap.Model != nil || snap.LastError != nil {
		t.Fatalf("unexpected nil snapshot: %+v", snap)
	}
	if r.LastError() != nil {
		t.Fatal("nil LastError should be nil")
	}
}

func TestReloadableSnapshotVersionAndLastError(t *testing.T) {
	p1 := writeTempModel(t, "s1.json", constantModel(t, 1))
	p2 := writeTempModel(t, "s2.json", constantModel(t, 2))

	r, err := NewReloadable(p1, LoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	snap := r.Snapshot()
	if snap.Model == nil || snap.Source != p1 || snap.Version != "" || snap.LastError != nil || snap.LoadedAt.IsZero() {
		t.Fatalf("initial snapshot: %+v", snap)
	}
	if snap.Info.Format != FormatJSON || snap.Info.NumFeatures != 2 || snap.Info.Output.Kind != OutputRegression {
		t.Fatalf("initial snapshot info: %+v", snap.Info)
	}
	firstLoaded := snap.LoadedAt

	out := make([]float32, 1)
	in := []float32{0, 0}
	if err := r.PredictOne(in, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}

	snap2, err := r.ReloadWithVersion(p2, "v2")
	if err != nil {
		t.Fatal(err)
	}
	if snap2.Source != p2 || snap2.Version != "v2" || snap2.LastError != nil || snap2.Model == nil {
		t.Fatalf("reloaded snapshot: %+v", snap2)
	}
	if snap2.LoadedAt.Before(firstLoaded) {
		t.Fatalf("LoadedAt went backwards: %v < %v", snap2.LoadedAt, firstLoaded)
	}
	if err := r.PredictOne(in, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	if out[0] != 2 {
		t.Fatalf("prediction after ReloadWithVersion=%v want 2", out[0])
	}

	// Failed reload keeps the old model and metadata, and records LastError.
	badPath := filepath.Join(t.TempDir(), "missing.json")
	snap3, err := r.ReloadWithVersion(badPath, "v3")
	if err == nil {
		t.Fatal("expected reload error")
	}
	if snap3.Version != "v2" || snap3.Source != p2 || snap3.LastError == nil {
		t.Fatalf("snapshot after failed reload: %+v", snap3)
	}
	if snap3.Model != snap2.Model {
		t.Fatal("failed reload must keep the previous model")
	}
	if r.LastError() == nil {
		t.Fatal("expected LastError after failed reload")
	}
	got := r.Snapshot()
	if got.Version != "v2" || got.Source != p2 || got.LastError == nil {
		t.Fatalf("Snapshot after failed reload: %+v", got)
	}
	if err := r.PredictOne(in, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	if out[0] != 2 {
		t.Fatalf("prediction after failed reload=%v want 2", out[0])
	}

	snap4, err := r.ReloadBytesWithVersion(constantModel(t, 3), "v4")
	if err != nil {
		t.Fatal(err)
	}
	if snap4.Version != "v4" || snap4.Source != "" || snap4.LastError != nil {
		t.Fatalf("bytes snapshot: %+v", snap4)
	}
	if r.LastError() != nil {
		t.Fatal("LastError should clear after successful reload")
	}
	if err := r.PredictOne(in, out, PredictOptions{}); err != nil {
		t.Fatal(err)
	}
	if out[0] != 3 {
		t.Fatalf("prediction after ReloadBytesWithVersion=%v want 3", out[0])
	}

	// Plain Reload clears Version and records the new source.
	if err := r.Reload(p1); err != nil {
		t.Fatal(err)
	}
	got = r.Snapshot()
	if got.Source != p1 || got.Version != "" || got.LastError != nil {
		t.Fatalf("snapshot after plain Reload: %+v", got)
	}

	// Forwarded contract helpers.
	if r.Info().NumFeatures != 2 || r.Info().OutputGroups != 1 {
		t.Fatalf("Info=%+v", r.Info())
	}
	if r.OutputSpec().Kind != OutputRegression {
		t.Fatalf("OutputSpec=%+v", r.OutputSpec())
	}
	if r.FeatureSpec().MissingPolicy != MissingNaNOnly {
		t.Fatalf("FeatureSpec=%+v", r.FeatureSpec())
	}
	if err := r.ValidateFeatureSchema(FeatureSchema{Names: []string{"a", "b"}}); err != nil {
		t.Fatalf("ValidateFeatureSchema: %v", err)
	}
	if err := r.ValidateFeatureSchema(FeatureSchema{Names: []string{"a"}}); err == nil {
		t.Fatal("expected schema count mismatch")
	}
}

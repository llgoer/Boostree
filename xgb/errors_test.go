package xgb

import (
	"errors"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadErrorStructured(t *testing.T) {
	cases := []struct {
		name   string
		data   []byte
		format Format
		level  SupportLevel
		hint   string
	}{
		{name: "empty", data: nil, format: FormatAuto, level: SupportUnsupported, hint: "supported:"},
		{name: "legacy binary", data: []byte("binf\x00\x01"), format: FormatAuto, level: SupportUnsupported, hint: "legacy XGBoost binary"},
		{name: "malformed onnx", data: []byte{0x08, 0x06}, format: FormatONNX, level: SupportStable, hint: "supported graph:"},
		{name: "malformed json", data: []byte(`{"version":[1,7,0]}`), format: FormatJSON, level: SupportStable, hint: "verify the file"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := LoadBytes(tc.data)
			if err == nil {
				t.Fatal("expected error")
			}
			var le *LoadError
			if !errors.As(err, &le) {
				t.Fatalf("error %T %v is not *LoadError", err, err)
			}
			if le.Format != tc.format {
				t.Fatalf("Format=%v want %v", le.Format, tc.format)
			}
			if le.Level != tc.level {
				t.Fatalf("Level=%v want %v", le.Level, tc.level)
			}
			if !strings.Contains(le.Hint, tc.hint) {
				t.Fatalf("Hint=%q does not contain %q", le.Hint, tc.hint)
			}
			if !strings.Contains(err.Error(), "hint:") {
				t.Fatalf("Error()=%q missing hint line", err.Error())
			}
			if le.Err == nil {
				t.Fatalf("expected underlying Err")
			}
		})
	}
}

func TestLoadErrorPathAndReadErrors(t *testing.T) {
	_, err := Load(filepath.Join(t.TempDir(), "missing.json"))
	if err == nil {
		t.Fatal("expected error")
	}
	var le *LoadError
	if !errors.As(err, &le) {
		t.Fatalf("error %T not *LoadError", err)
	}
	if le.Op != "read" || le.Path == "" {
		t.Fatalf("unexpected read error: %+v", le)
	}

	bad := filepath.Join(t.TempDir(), "bad.model")
	if err := writeFileAtomic(bad, []byte("not a model"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err = Load(bad)
	if err == nil {
		t.Fatal("expected error")
	}
	if !errors.As(err, &le) {
		t.Fatalf("error %T not *LoadError", err)
	}
	if le.Path != bad {
		t.Fatalf("Path=%q want %q", le.Path, bad)
	}
}

func TestLoadONNXErrorHint(t *testing.T) {
	_, err := LoadONNXBytes([]byte{0x08, 0x06})
	var le *LoadError
	if !errors.As(err, &le) {
		t.Fatalf("error %T not *LoadError", err)
	}
	if le.Format != FormatONNX || le.Level != SupportStable {
		t.Fatalf("unexpected error metadata: %+v", le)
	}
	if !strings.Contains(le.Hint, "docs/compatibility-matrix.md") {
		t.Fatalf("Hint=%q", le.Hint)
	}
}

func TestSupportTable(t *testing.T) {
	table := SupportTable()
	if len(table) != 3 {
		t.Fatalf("SupportTable len=%d want 3", len(table))
	}
	for _, s := range table {
		if s.Name == "" || s.Summary == "" || s.Hint == "" {
			t.Fatalf("incomplete support entry: %+v", s)
		}
		if s.Level != SupportStable {
			t.Fatalf("%s level=%v want stable", s.Name, s.Level)
		}
	}
	if SupportOf(FormatAuto).Level != SupportUnsupported {
		t.Fatal("FormatAuto should be unsupported")
	}
}

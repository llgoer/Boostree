package pickle

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

func TestDecoderLimitsAndTruncation(t *testing.T) {
	path := filepath.Join("..", "..", "testdata", "sklearn110", "gbdt_binary_p5.model")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Skipf("fixture unavailable: %v", err)
	}

	d := NewDecoder(bytes.NewReader(data))
	d.SetLimits(1000, 8)
	if _, err := d.Decode(); err == nil {
		t.Fatalf("expected byte limit error")
	}

	d = NewDecoder(bytes.NewReader(data))
	d.SetLimits(2, int64(len(data)))
	if _, err := d.Decode(); err == nil {
		t.Fatalf("expected object limit error")
	}

	// Truncated input must return an error, not panic.
	d = NewDecoder(bytes.NewReader(data[:len(data)/2]))
	if _, err := d.Decode(); err == nil {
		t.Fatalf("expected truncated pickle error")
	}
}

func TestParseModernGBDTProtocol5(t *testing.T) {
	path := filepath.Join("..", "..", "testdata", "sklearn110", "gbdt_binary_p5.model")
	f, err := os.Open(path)
	if err != nil {
		t.Skipf("fixture unavailable: %v", err)
	}
	defer f.Close()
	res, err := NewDecoder(f).Decode()
	if err != nil {
		t.Fatal(err)
	}
	gb, err := ParseGradientBoostingModel(res)
	if err != nil {
		t.Fatal(err)
	}
	if !gb.IsClassifier || gb.NEstimators == 0 || len(gb.Estimators) == 0 {
		t.Fatalf("unexpected parsed model: %+v", gb)
	}
	if gb.LinkClass != "LogitLink" {
		t.Fatalf("unexpected link class %q", gb.LinkClass)
	}
}

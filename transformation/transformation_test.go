package transformation

import (
	"math"
	"testing"
)

func TestTransformTypeNames(t *testing.T) {
	cases := map[TransformType]string{
		Raw:         "raw",
		Logistic:    "logistic",
		Softmax:     "softmax",
		LeafIndex:   "leaf_index",
		Exponential: "exponential",
		Custom:      "custom",
	}
	for typ, want := range cases {
		if got := typ.Name(); got != want {
			t.Fatalf("TransformType(%d).Name()=%q want %q", typ, got, want)
		}
	}
	if got := TransformType(99).Name(); got != "unknown" {
		t.Fatalf("unknown type name=%q", got)
	}
	if got := (&TransformExponential{}).Name(); got != "exponential" {
		t.Fatalf("TransformExponential.Name()=%q", got)
	}
	out := make([]float64, 1)
	if err := (&TransformExponential{}).Transform([]float64{1}, out, 0); err != nil {
		t.Fatal(err)
	}
	if math.Abs(out[0]-math.E) > 1e-12 {
		t.Fatalf("exponential transform=%v", out[0])
	}
}

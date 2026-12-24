package deepfm

import (
	"math"
)

// ApplyPlatt applies the Platt calibration used by deepfm_pctcvr_train.py:
// z = clip(log(p/(1-p)), -50, 50); z = a*z + b; sigmoid(z).
// It returns a newly allocated slice.
func ApplyPlatt(probs []float32, a, b float64) []float32 {
	out := make([]float32, len(probs))
	for i, p := range probs {
		out[i] = applyPlattValue(float64(p), a, b)
	}
	return out
}

// ApplyPlattInPlace applies Platt calibration in place.
func ApplyPlattInPlace(probs []float32, a, b float64) {
	for i, p := range probs {
		probs[i] = applyPlattValue(float64(p), a, b)
	}
}

func applyPlattValue(p, a, b float64) float32 {
	if p < 1e-15 {
		p = 1e-15
	} else if p > 1.0-1e-15 {
		p = 1.0 - 1e-15
	}
	z := math.Log(p / (1.0 - p))
	if z > 50 {
		z = 50
	} else if z < -50 {
		z = -50
	}
	z = a*z + b
	return float32(1.0 / (1.0 + math.Exp(-z)))
}

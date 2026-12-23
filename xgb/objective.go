package xgb

import (
	"fmt"
	"math"
)

type objectiveKind int

const (
	objectiveIdentity objectiveKind = iota
	objectiveLogistic
	objectiveLogitRaw
	objectiveSoftmax
	objectiveSoftmaxClass
	objectiveExponential
	objectiveHinge
	objectiveSquaredLog1p
	objectiveQuantile
	objectiveExpectile
)

const kRtEps float32 = 1e-6

// Objective describes the objective transform used by XGBoost.
type Objective struct {
	Name       string
	kind       objectiveKind
	numClasses int
	// alphas holds quantile_alpha / expectile_alpha for the specialized
	// regression objectives.
	alphas []float32
	// requiredTargets is the expected num_target when the objective fixes the
	// number of outputs (e.g. reg:normal has two). Zero means unrestricted.
	requiredTargets int
}

func validateObjectiveAlphas(label string, alphas []float32) error {
	if len(alphas) == 0 {
		return fmt.Errorf("objective %s requires a non-empty alpha list", label)
	}
	for i, a := range alphas {
		if math.IsNaN(float64(a)) || a < 0 || a > 1 {
			return fmt.Errorf("%s alpha[%d]=%v out of range [0,1]", label, i, a)
		}
		if i > 0 && a < alphas[i-1] {
			return fmt.Errorf("%s alpha must be sorted in ascending order", label)
		}
	}
	return nil
}

func newObjective(name string, numClasses int, alphas []float32) (Objective, error) {
	obj := Objective{Name: name, numClasses: numClasses}
	switch name {
	case "binary:logistic", "reg:logistic":
		obj.kind = objectiveLogistic
	case "binary:logitraw":
		obj.kind = objectiveLogitRaw
	case "multi:softprob":
		obj.kind = objectiveSoftmax
	case "multi:softmax":
		obj.kind = objectiveSoftmaxClass
	case "count:poisson", "reg:gamma", "reg:tweedie", "survival:aft", "survival:cox":
		obj.kind = objectiveExponential
	case "binary:hinge":
		obj.kind = objectiveHinge
	case "reg:squaredlog1perror":
		obj.kind = objectiveSquaredLog1p
	case "reg:quantileerror":
		if err := validateObjectiveAlphas("reg:quantileerror", alphas); err != nil {
			return Objective{}, err
		}
		obj.kind = objectiveQuantile
		obj.alphas = append([]float32(nil), alphas...)
	case "reg:expectileerror":
		if err := validateObjectiveAlphas("reg:expectileerror", alphas); err != nil {
			return Objective{}, err
		}
		obj.kind = objectiveExpectile
		obj.alphas = append([]float32(nil), alphas...)
	case "reg:normal":
		obj.kind = objectiveIdentity
		obj.requiredTargets = 2
	case "reg:squarederror", "reg:linear", "reg:absoluteerror", "reg:pseudohubererror",
		"reg:squaredlogerror",
		"rank:pairwise", "rank:ndcg", "rank:map":
		obj.kind = objectiveIdentity
	default:
		return Objective{}, fmt.Errorf("unsupported xgboost objective %q", name)
	}
	return obj, nil
}

func (o Objective) hasAlphas() bool {
	return o.kind == objectiveQuantile || o.kind == objectiveExpectile
}

func (o Objective) baseScoreToMargin(v float32) float32 {
	switch o.kind {
	case objectiveLogistic:
		// LogisticProbToMargin in XGBoost:
		//   clamp(value, kRtEps, 1-kRtEps), then logit.
		const eps float32 = 1e-6
		if v < eps {
			v = eps
		} else if v > 1-eps {
			v = 1 - eps
		}
		return float32(-math.Log(float64(1.0/v - 1.0)))
	case objectiveLogitRaw:
		// LogisticRaw (binary:logitraw) does not implement ProbToMargin; the
		// stored base score is already a raw margin.
		return v
	case objectiveExponential:
		switch o.Name {
		case "reg:gamma", "survival:aft":
			// GammaProbToMargin / AFTProbToMargin are plain log.
			return float32(math.Log(float64(v)))
		default:
			// Poisson/Tweedie/Cox clamp away from zero before taking log.
			const eps float32 = 1e-6
			if v < eps {
				v = eps
			}
			return float32(math.Log(float64(v)))
		}
	case objectiveSquaredLog1p:
		return float32(math.Log1p(float64(v)))
	default:
		return v
	}
}

// baseScoresToMargin converts the stored base_score vector into margin space.
// Most objectives convert element-wise; expectile performs the vector-level
// reverse SoftPlusInv recurrence from ExpectileRegression::ProbToMargin.
func (o Objective) baseScoresToMargin(stored []float32) ([]float32, error) {
	if err := o.validateBaseScores(stored); err != nil {
		return nil, err
	}
	out := make([]float32, len(stored))
	if o.kind == objectiveExpectile {
		copy(out, stored)
		for j := len(out) - 1; j > 0; j-- {
			out[j] = softPlusInv32(out[j] - out[j-1] - kRtEps)
		}
	} else {
		for i, v := range stored {
			out[i] = o.baseScoreToMargin(v)
		}
	}
	for i, v := range out {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("base_score[%d]=%v converts to a non-finite margin for objective %q", i, stored[i], o.Name)
		}
	}
	return out, nil
}

func (o Objective) validateBaseScores(stored []float32) error {
	switch o.kind {
	case objectiveLogistic:
		// LogisticProbToMargin in XGBoost 3.x requires probabilities in [0,1].
		for i, v := range stored {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v < 0 || v > 1 {
				return fmt.Errorf("base_score[%d]=%v out of range [0,1] for objective %q", i, v, o.Name)
			}
		}
	case objectiveExponential:
		if o.Name == "reg:gamma" {
			// GammaProbToMargin requires strictly positive values before log.
			for i, v := range stored {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v <= 0 {
					return fmt.Errorf("base_score[%d]=%v must be > 0 for objective %q", i, v, o.Name)
				}
			}
		}
	case objectiveSquaredLog1p:
		// SquaredLog1p ProbToMargin requires base_score > -1.
		for i, v := range stored {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v <= -1 {
				return fmt.Errorf("base_score[%d]=%v must be > -1 for objective %q", i, v, o.Name)
			}
		}
	}
	return nil
}

func softPlus32(x float32) float32 {
	if x > 0 {
		return float32(float64(x) + math.Log1p(math.Exp(-float64(x))))
	}
	return float32(math.Log1p(math.Exp(float64(x))))
}

func softPlusInv32(x float32) float32 {
	if x < kRtEps {
		x = kRtEps
	}
	return float32(float64(x) + math.Log(-math.Expm1(-float64(x))))
}

func sortFloat32Asc(s []float32) {
	for i := 1; i < len(s); i++ {
		v := s[i]
		j := i - 1
		for j >= 0 && s[j] > v {
			s[j+1] = s[j]
			j--
		}
		s[j+1] = v
	}
}

// Transform applies the objective's PredTransform to row-major raw predictions.
func (o Objective) Transform(raw []float32, rows int, out []float32) error {
	return o.transform(raw, rows, out, 1)
}

func (o Objective) transform(raw []float32, rows int, out []float32, workers int) error {
	shapeErr := func() error {
		return fmt.Errorf("output length mismatch: got %d want %d", len(out), len(raw))
	}
	switch o.kind {
	case objectiveIdentity, objectiveLogitRaw:
		if len(out) != len(raw) {
			return shapeErr()
		}
		copy(out, raw)
		return nil
	case objectiveLogistic:
		if len(out) != len(raw) {
			return shapeErr()
		}
		if workers > 1 && len(raw) >= 8192 {
			transformElementsParallel(o.kind, raw, out, workers)
			return nil
		}
		for i, v := range raw {
			out[i] = sigmoid32(v)
		}
		return nil
	case objectiveExponential:
		if len(out) != len(raw) {
			return shapeErr()
		}
		if workers > 1 && len(raw) >= 8192 {
			transformElementsParallel(o.kind, raw, out, workers)
			return nil
		}
		for i, v := range raw {
			out[i] = float32(math.Exp(float64(v)))
		}
		return nil
	case objectiveHinge:
		if len(out) != len(raw) {
			return shapeErr()
		}
		if workers > 1 && len(raw) >= 8192 {
			transformElementsParallel(o.kind, raw, out, workers)
			return nil
		}
		for i, v := range raw {
			if v > 0 {
				out[i] = 1
			} else {
				out[i] = 0
			}
		}
		return nil
	case objectiveSquaredLog1p:
		if len(out) != len(raw) {
			return shapeErr()
		}
		if workers > 1 && len(raw) >= 8192 {
			transformElementsParallel(o.kind, raw, out, workers)
			return nil
		}
		lo := math.Nextafter32(-1, 0)
		hi := float32(math.MaxFloat32)
		for i, v := range raw {
			x := float32(math.Expm1(float64(v)))
			if x < lo {
				x = lo
			} else if x > hi {
				x = hi
			}
			out[i] = x
		}
		return nil
	case objectiveSoftmax:
		if o.numClasses <= 0 {
			return fmt.Errorf("invalid softmax num_classes=%d", o.numClasses)
		}
		if len(raw) != rows*o.numClasses || len(out) != len(raw) {
			return fmt.Errorf("softmax shape mismatch: rows=%d classes=%d raw=%d out=%d", rows, o.numClasses, len(raw), len(out))
		}
		if workers > 1 && rows >= 128 {
			transformRowsParallel(o, raw, out, rows, workers)
			return nil
		}
		o.transformRowRange(raw, out, 0, rows)
		return nil
	case objectiveSoftmaxClass:
		if o.numClasses <= 0 {
			return fmt.Errorf("invalid softmax num_classes=%d", o.numClasses)
		}
		if len(raw) != rows*o.numClasses || len(out) != rows {
			return fmt.Errorf("softmax shape mismatch: rows=%d classes=%d raw=%d out=%d", rows, o.numClasses, len(raw), len(out))
		}
		if workers > 1 && rows >= 128 {
			transformRowsParallel(o, raw, out, rows, workers)
			return nil
		}
		o.transformRowRange(raw, out, 0, rows)
		return nil
	case objectiveQuantile:
		n := len(o.alphas)
		if n <= 0 {
			return fmt.Errorf("invalid quantile alpha count %d", n)
		}
		if len(raw) != rows*n || len(out) != len(raw) {
			return fmt.Errorf("quantile shape mismatch: rows=%d alphas=%d raw=%d out=%d", rows, n, len(raw), len(out))
		}
		copy(out, raw)
		if workers > 1 && rows >= 128 {
			transformRowsParallel(o, out, out, rows, workers)
			return nil
		}
		o.transformRowRange(out, out, 0, rows)
		return nil
	case objectiveExpectile:
		n := len(o.alphas)
		if n <= 0 {
			return fmt.Errorf("invalid expectile alpha count %d", n)
		}
		if len(raw) != rows*n || len(out) != len(raw) {
			return fmt.Errorf("expectile shape mismatch: rows=%d alphas=%d raw=%d out=%d", rows, n, len(raw), len(out))
		}
		copy(out, raw)
		if workers > 1 && rows >= 128 {
			transformRowsParallel(o, out, out, rows, workers)
			return nil
		}
		o.transformRowRange(out, out, 0, rows)
		return nil
	default:
		return fmt.Errorf("unsupported objective transform")
	}
}

func (o Objective) transformRowRange(raw, out []float32, start, end int) {
	switch o.kind {
	case objectiveSoftmax:
		classes := o.numClasses
		for row := start; row < end; row++ {
			offset := row * classes
			wmax := raw[offset]
			for k := 1; k < classes; k++ {
				if raw[offset+k] > wmax {
					wmax = raw[offset+k]
				}
			}
			wsum := 0.0
			for k := 0; k < classes; k++ {
				e := float32(math.Exp(float64(raw[offset+k] - wmax)))
				out[offset+k] = e
				wsum += float64(e)
			}
			denom := float32(wsum)
			for k := 0; k < classes; k++ {
				out[offset+k] /= denom
			}
		}
	case objectiveSoftmaxClass:
		classes := o.numClasses
		for row := start; row < end; row++ {
			offset := row * classes
			best := 0
			bestVal := raw[offset]
			for k := 1; k < classes; k++ {
				if raw[offset+k] > bestVal {
					bestVal = raw[offset+k]
					best = k
				}
			}
			out[row] = float32(best)
		}
	case objectiveQuantile:
		n := len(o.alphas)
		for row := start; row < end; row++ {
			sortFloat32Asc(out[row*n : (row+1)*n])
		}
	case objectiveExpectile:
		n := len(o.alphas)
		for row := start; row < end; row++ {
			off := row * n
			pred := out[off]
			for j := 1; j < n; j++ {
				pred += kRtEps + softPlus32(out[off+j])
				out[off+j] = pred
			}
		}
	}
}

func transformElementsParallel(kind objectiveKind, raw, out []float32, workers int) {
	n := len(raw)
	chunks := workers
	if chunks > 64 {
		chunks = 64
	}
	parallelFor(chunks, workers, func(ci int) {
		start := ci * n / chunks
		end := (ci + 1) * n / chunks
		if start >= end {
			return
		}
		switch kind {
		case objectiveLogistic:
			for i := start; i < end; i++ {
				out[i] = sigmoid32(raw[i])
			}
		case objectiveExponential:
			for i := start; i < end; i++ {
				out[i] = float32(math.Exp(float64(raw[i])))
			}
		case objectiveHinge:
			for i := start; i < end; i++ {
				if raw[i] > 0 {
					out[i] = 1
				} else {
					out[i] = 0
				}
			}
		case objectiveSquaredLog1p:
			lo := math.Nextafter32(-1, 0)
			hi := float32(math.MaxFloat32)
			for i := start; i < end; i++ {
				x := float32(math.Expm1(float64(raw[i])))
				if x < lo {
					x = lo
				} else if x > hi {
					x = hi
				}
				out[i] = x
			}
		}
	})
}

func transformRowsParallel(o Objective, raw, out []float32, rows, workers int) {
	chunks := workers
	if chunks > 64 {
		chunks = 64
	}
	parallelFor(chunks, workers, func(ci int) {
		start := ci * rows / chunks
		end := (ci + 1) * rows / chunks
		if start < end {
			o.transformRowRange(raw, out, start, end)
		}
	})
}

func sigmoid32(x float32) float32 {
	// Matches XGBoost src/common/math.h Sigmoid(float).
	const eps float32 = 1e-16
	t := -x
	if t > 88.7 {
		t = 88.7
	}
	return float32(1.0 / (float32(math.Exp(float64(t))) + 1.0 + eps))
}

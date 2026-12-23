package transformation

import (
	"fmt"
	"math"

	"github.com/llgoer/boostree/util"
)

// TransformMulticlassOVA applies LightGBM's multiclassova output transform:
// an independent logistic transform per class with a shared sigmoid slope.
type TransformMulticlassOVA struct {
	NClasses int
	Sigmoid  float64
}

func (t *TransformMulticlassOVA) Transform(rawPredictions []float64, outputPredictions []float64, startIndex int) error {
	if len(rawPredictions) != t.NClasses {
		return fmt.Errorf("expected len(rawPredictions) = %d (got %d)", t.NClasses, len(rawPredictions))
	}
	s := t.Sigmoid
	if s == 0 {
		s = 1
	}
	for i, v := range rawPredictions {
		outputPredictions[startIndex+i] = util.Sigmoid(s * v)
	}
	return nil
}

func (t *TransformMulticlassOVA) NOutputGroups() int {
	return t.NClasses
}

func (t *TransformMulticlassOVA) Type() TransformType {
	return Custom
}

func (t *TransformMulticlassOVA) Name() string {
	return "logistic_ova"
}

// TransformLog1pExp implements LightGBM's cross_entropy_lambda output
// transform: log(1 + exp(x)).
type TransformLog1pExp struct{}

func (t *TransformLog1pExp) Transform(rawPredictions []float64, outputPredictions []float64, startIndex int) error {
	if len(rawPredictions) != 1 {
		return fmt.Errorf("expected len(rawPredictions) = 1 (got %d)", len(rawPredictions))
	}
	outputPredictions[startIndex] = math.Log1p(math.Exp(rawPredictions[0]))
	return nil
}

func (t *TransformLog1pExp) NOutputGroups() int {
	return 1
}

func (t *TransformLog1pExp) Type() TransformType {
	return Custom
}

func (t *TransformLog1pExp) Name() string {
	return "log1p_exp"
}

// TransformSqrt implements LightGBM's `regression sqrt` output transform:
// sign(x) * x * x.
type TransformSqrt struct{}

func (t *TransformSqrt) Transform(rawPredictions []float64, outputPredictions []float64, startIndex int) error {
	if len(rawPredictions) != 1 {
		return fmt.Errorf("expected len(rawPredictions) = 1 (got %d)", len(rawPredictions))
	}
	x := rawPredictions[0]
	sign := 0.0
	if x > 0 {
		sign = 1
	} else if x < 0 {
		sign = -1
	}
	outputPredictions[startIndex] = sign * x * x
	return nil
}

func (t *TransformSqrt) NOutputGroups() int {
	return 1
}

func (t *TransformSqrt) Type() TransformType {
	return Custom
}

func (t *TransformSqrt) Name() string {
	return "sqrt"
}

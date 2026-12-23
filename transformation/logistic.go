package transformation

import (
	"fmt"

	"github.com/llgoer/boostree/util"
)

// TransformLogistic applies the logistic transform. Sigmoid scales the raw
// prediction before the logistic function, matching LightGBM's
// `binary sigmoid:<value>` objective. A zero Sigmoid defaults to 1.
type TransformLogistic struct {
	Sigmoid float64
}

func (t *TransformLogistic) Transform(rawPredictions []float64, outputPredictions []float64, startIndex int) error {
	if len(rawPredictions) != 1 {
		return fmt.Errorf("expected len(rawPredictions) = 1 (got %d)", len(rawPredictions))
	}
	s := t.Sigmoid
	if s == 0 {
		s = 1
	}
	outputPredictions[startIndex] = util.Sigmoid(s * rawPredictions[0])
	return nil
}

func (t *TransformLogistic) NOutputGroups() int {
	return 1
}

func (t *TransformLogistic) Type() TransformType {
	return Logistic
}

func (t *TransformLogistic) Name() string {
	return Logistic.Name()
}

// Package evalmetrics implements lightweight evaluation metrics and paired
// bootstrap comparison used by the compare command.
package evalmetrics

import (
	"fmt"
	"math"
	"sort"
	"strings"
)

// NormalizeMetric maps aliases to a canonical metric name.
func NormalizeMetric(name string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "auc", "roc_auc", "auc_roc":
		return "auc", nil
	case "logloss", "log_loss", "binary_logloss":
		return "logloss", nil
	case "rmse":
		return "rmse", nil
	case "mae":
		return "mae", nil
	case "accuracy", "acc", "error":
		return "accuracy", nil
	case "mlogloss", "mlog_loss", "multi_logloss":
		return "mlogloss", nil
	case "brier", "brier_score":
		return "brier", nil
	default:
		return "", fmt.Errorf("unsupported metric %q (supported: auc, logloss, rmse, mae, accuracy, mlogloss, brier)", name)
	}
}

// DefaultMetric picks a sensible metric for an objective name.
func DefaultMetric(objective string) string {
	switch objective {
	case "binary:logistic", "reg:logistic", "binary:logitraw":
		return "logloss"
	case "multi:softprob", "multi:softmax":
		return "mlogloss"
	default:
		return "rmse"
	}
}

// HigherIsBetter reports whether larger values of metric indicate better
// performance.
func HigherIsBetter(metric string) bool {
	switch metric {
	case "auc", "accuracy":
		return true
	default:
		return false
	}
}

// Series holds predictions and labels in row-major form. Width is the number of
// prediction values per row (1 for regression/binary, num_class for multiclass
// probabilities).
type Series struct {
	Labels    []float64
	Preds     []float64
	Rows      int
	Width     int
	Objective string
}

// Compute evaluates metric over the supplied row indices (nil means all rows).
func Compute(metric string, s Series, idx []int) (float64, error) {
	name, err := NormalizeMetric(metric)
	if err != nil {
		return 0, err
	}
	rows := s.Rows
	if rows <= 0 {
		return 0, fmt.Errorf("metric %s: no rows", name)
	}
	if len(s.Labels) < rows {
		return 0, fmt.Errorf("metric %s: labels length %d < rows %d", name, len(s.Labels), rows)
	}
	width := s.Width
	if width < 1 {
		width = 1
	}
	if len(s.Preds) < rows*width {
		return 0, fmt.Errorf("metric %s: predictions length %d < rows*width %d", name, len(s.Preds), rows*width)
	}
	rowIndices := idx
	if rowIndices == nil {
		rowIndices = make([]int, rows)
		for i := range rowIndices {
			rowIndices[i] = i
		}
	}
	if len(rowIndices) == 0 {
		return 0, fmt.Errorf("metric %s: empty sample", name)
	}
	switch name {
	case "auc":
		return computeAUC(s, rowIndices, width)
	case "logloss":
		return computeLogLoss(s, rowIndices, width)
	case "brier":
		return computeBrier(s, rowIndices, width)
	case "rmse":
		return computeRMSE(s, rowIndices, width)
	case "mae":
		return computeMAE(s, rowIndices, width)
	case "accuracy":
		return computeAccuracy(s, rowIndices, width)
	case "mlogloss":
		return computeMLogLoss(s, rowIndices, width)
	default:
		return 0, fmt.Errorf("unsupported metric %q", metric)
	}
}

func computeLogLoss(s Series, idx []int, width int) (float64, error) {
	if width != 1 {
		return 0, fmt.Errorf("logloss requires one prediction per row (got width %d)", width)
	}
	const eps = 1e-15
	var sum float64
	for _, r := range idx {
		y := s.Labels[r]
		if math.IsNaN(y) || y < 0 || y > 1 {
			return 0, fmt.Errorf("logloss: label %v at row %d not in [0,1]", y, r)
		}
		p := float64(s.Preds[r])
		if math.IsNaN(p) {
			return 0, fmt.Errorf("logloss: NaN prediction at row %d", r)
		}
		if p < eps {
			p = eps
		} else if p > 1-eps {
			p = 1 - eps
		}
		sum += -(y*math.Log(p) + (1-y)*math.Log(1-p))
	}
	return sum / float64(len(idx)), nil
}

func computeBrier(s Series, idx []int, width int) (float64, error) {
	if width != 1 {
		return 0, fmt.Errorf("brier requires one prediction per row (got width %d)", width)
	}
	var sum float64
	for _, r := range idx {
		y := s.Labels[r]
		p := float64(s.Preds[r])
		d := p - y
		sum += d * d
	}
	return sum / float64(len(idx)), nil
}

func computeMLogLoss(s Series, idx []int, width int) (float64, error) {
	if width <= 1 {
		return 0, fmt.Errorf("mlogloss requires multiclass probabilities per row (got width %d)", width)
	}
	const eps = 1e-15
	var sum float64
	for _, r := range idx {
		label := int(math.Round(s.Labels[r]))
		if float64(label) != s.Labels[r] || label < 0 || label >= width {
			return 0, fmt.Errorf("mlogloss: label %v at row %d not in [0,%d)", s.Labels[r], r, width)
		}
		p := float64(s.Preds[r*width+label])
		if math.IsNaN(p) {
			return 0, fmt.Errorf("mlogloss: NaN prediction at row %d", r)
		}
		if p < eps {
			p = eps
		} else if p > 1-eps {
			p = 1 - eps
		}
		sum += -math.Log(p)
	}
	return sum / float64(len(idx)), nil
}

func computeAccuracy(s Series, idx []int, width int) (float64, error) {
	if width > 1 {
		var correct int
		for _, r := range idx {
			best := 0
			bestV := math.Inf(-1)
			for c := 0; c < width; c++ {
				v := float64(s.Preds[r*width+c])
				if v > bestV {
					bestV = v
					best = c
				}
			}
			label := int(math.Round(s.Labels[r]))
			if float64(label) == s.Labels[r] && label == best {
				correct++
			}
		}
		return float64(correct) / float64(len(idx)), nil
	}
	if strings.HasPrefix(s.Objective, "multi:") {
		// Width 1 with a multi objective means the caller supplied class ids.
		var correct int
		for _, r := range idx {
			if float64(s.Preds[r]) == s.Labels[r] {
				correct++
			}
		}
		return float64(correct) / float64(len(idx)), nil
	}
	if strings.HasPrefix(s.Objective, "reg:") || strings.HasPrefix(s.Objective, "reg:squarederror") {
		// Accuracy is not meaningful for regression models unless the user
		// still wants a 0.5 threshold; reject to avoid misleading output.
		if !strings.Contains(s.Objective, "logistic") && !strings.Contains(s.Objective, "hinge") {
			return 0, fmt.Errorf("accuracy is not supported for regression objective %q", s.Objective)
		}
	}
	var correct int
	for _, r := range idx {
		pred := 0
		v := float64(s.Preds[r])
		if strings.Contains(s.Objective, "hinge") {
			if v > 0 {
				pred = 1
			}
		} else if v >= 0.5 {
			pred = 1
		}
		if float64(pred) == s.Labels[r] {
			correct++
		}
	}
	return float64(correct) / float64(len(idx)), nil
}

func computeRMSE(s Series, idx []int, width int) (float64, error) {
	if width != 1 {
		return 0, fmt.Errorf("rmse requires one prediction per row (got width %d)", width)
	}
	var sum float64
	for _, r := range idx {
		d := float64(s.Preds[r]) - s.Labels[r]
		sum += d * d
	}
	return math.Sqrt(sum / float64(len(idx))), nil
}

func computeMAE(s Series, idx []int, width int) (float64, error) {
	if width != 1 {
		return 0, fmt.Errorf("mae requires one prediction per row (got width %d)", width)
	}
	var sum float64
	for _, r := range idx {
		sum += math.Abs(float64(s.Preds[r]) - s.Labels[r])
	}
	return sum / float64(len(idx)), nil
}

func computeAUC(s Series, idx []int, width int) (float64, error) {
	if width != 1 {
		return 0, fmt.Errorf("auc requires one score per row (got width %d)", width)
	}
	type pair struct {
		score float64
		label float64
	}
	pairs := make([]pair, 0, len(idx))
	var pos, neg int
	for _, r := range idx {
		y := s.Labels[r]
		if y != 0 && y != 1 {
			return 0, fmt.Errorf("auc: label %v at row %d must be 0 or 1", y, r)
		}
		score := float64(s.Preds[r])
		if math.IsNaN(score) {
			return 0, fmt.Errorf("auc: NaN score at row %d", r)
		}
		if y == 1 {
			pos++
		} else {
			neg++
		}
		pairs = append(pairs, pair{score: score, label: y})
	}
	if pos == 0 || neg == 0 {
		return 0, fmt.Errorf("auc requires both positive and negative labels")
	}
	sort.SliceStable(pairs, func(i, j int) bool { return pairs[i].score < pairs[j].score })
	// Average ranks for ties.
	rankSumPos := 0.0
	for i := 0; i < len(pairs); {
		j := i + 1
		for j < len(pairs) && pairs[j].score == pairs[i].score {
			j++
		}
		avgRank := float64(i+1+j) / 2.0
		for k := i; k < j; k++ {
			if pairs[k].label == 1 {
				rankSumPos += avgRank
			}
		}
		i = j
	}
	return (rankSumPos - float64(pos)*(float64(pos)+1)/2.0) / (float64(pos) * float64(neg)), nil
}

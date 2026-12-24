package evalmetrics

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
)

// BootstrapResult summarizes paired bootstrap comparison of two models.
type BootstrapResult struct {
	Metric         string
	Bootstrap      int
	HigherIsBetter bool
	Baseline       float64
	Candidate      float64
	DeltaMean      float64
	CI95Low        float64
	CI95High       float64
	WinRate        float64 // fraction of resamples where candidate is better
	PValue         float64 // two-sided bootstrap sign p-value
}

// CompareModels computes baseline/candidate metrics and a paired bootstrap
// distribution of (candidate - baseline) using row resampling.
func CompareModels(metric string, baseline, candidate Series, bootstrap int, seed int64) (BootstrapResult, error) {
	name, err := NormalizeMetric(metric)
	if err != nil {
		return BootstrapResult{}, err
	}
	if baseline.Rows != candidate.Rows {
		return BootstrapResult{}, fmt.Errorf("compare: row count mismatch (%d vs %d)", baseline.Rows, candidate.Rows)
	}
	if baseline.Width != candidate.Width {
		return BootstrapResult{}, fmt.Errorf("compare: prediction width mismatch (%d vs %d)", baseline.Width, candidate.Width)
	}
	if baseline.Rows == 0 {
		return BootstrapResult{}, fmt.Errorf("compare: no rows")
	}
	base, err := Compute(name, baseline, nil)
	if err != nil {
		return BootstrapResult{}, fmt.Errorf("baseline: %w", err)
	}
	cand, err := Compute(name, candidate, nil)
	if err != nil {
		return BootstrapResult{}, fmt.Errorf("candidate: %w", err)
	}
	res := BootstrapResult{
		Metric:         name,
		Bootstrap:      bootstrap,
		HigherIsBetter: HigherIsBetter(name),
		Baseline:       base,
		Candidate:      cand,
	}
	if bootstrap <= 0 {
		res.DeltaMean = cand - base
		res.CI95Low = res.DeltaMean
		res.CI95High = res.DeltaMean
		if res.HigherIsBetter {
			if res.DeltaMean > 0 {
				res.WinRate = 1
			} else if res.DeltaMean == 0 {
				res.WinRate = 0.5
			}
		} else {
			if res.DeltaMean < 0 {
				res.WinRate = 1
			} else if res.DeltaMean == 0 {
				res.WinRate = 0.5
			}
		}
		res.PValue = 1
		return res, nil
	}
	rng := rand.New(rand.NewSource(seed))
	rows := baseline.Rows
	idx := make([]int, rows)
	deltas := make([]float64, 0, bootstrap)
	var wins float64
	var sum float64
	le, ge := 0, 0
	for b := 0; b < bootstrap; b++ {
		var bv, cv float64
		var sampleErr error
		sampled := false
		for attempt := 0; attempt < 100; attempt++ {
			for i := range idx {
				idx[i] = rng.Intn(rows)
			}
			bv, sampleErr = Compute(name, baseline, idx)
			if sampleErr != nil {
				continue
			}
			cv, sampleErr = Compute(name, candidate, idx)
			if sampleErr != nil {
				continue
			}
			sampled = true
			break
		}
		if !sampled {
			return BootstrapResult{}, fmt.Errorf("bootstrap %d: unable to draw a valid resample: %w", b, sampleErr)
		}
		d := cv - bv
		deltas = append(deltas, d)
		sum += d
		if d > 0 {
			ge++
		} else if d < 0 {
			le++
		} else {
			ge++
			le++
		}
		better := d < 0
		if res.HigherIsBetter {
			better = d > 0
		}
		if better {
			wins++
		} else if d == 0 {
			wins += 0.5
		}
	}
	sort.Float64s(deltas)
	res.DeltaMean = sum / float64(bootstrap)
	res.CI95Low = percentileSorted(deltas, 0.025)
	res.CI95High = percentileSorted(deltas, 0.975)
	res.WinRate = wins / float64(bootstrap)
	// Haldane-style correction avoids a zero p-value for finite resamples.
	p := 2.0 * float64(minInt(le, ge)+1) / float64(bootstrap+2)
	if p > 1 {
		p = 1
	}
	res.PValue = p
	return res, nil
}

func percentileSorted(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return math.NaN()
	}
	if p <= 0 {
		return sorted[0]
	}
	if p >= 1 {
		return sorted[len(sorted)-1]
	}
	pos := p * float64(len(sorted)-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo == hi {
		return sorted[lo]
	}
	frac := pos - float64(lo)
	return sorted[lo]*(1-frac) + sorted[hi]*frac
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

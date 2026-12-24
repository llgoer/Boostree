// Command compare evaluates two or more models on the same labeled dataset and
// reports metric differences with a paired bootstrap confidence interval.
//
// Supported input data: dense CSV/TSV with numeric feature and label columns
// (header optional; label column defaults to the last column).
package main

import (
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/llgoer/boostree/internal/evalmetrics"
	"github.com/llgoer/boostree/xgb"
)

type dataset struct {
	features []float32
	labels   []float64
	rows     int
	cols     int
}

type comparisonJSON struct {
	Path      string  `json:"path"`
	Value     float64 `json:"value"`
	Delta     float64 `json:"delta"`
	DeltaMean float64 `json:"delta_mean"`
	CI95Low   float64 `json:"ci95_low"`
	CI95High  float64 `json:"ci95_high"`
	WinRate   float64 `json:"win_rate"`
	PValue    float64 `json:"p_value"`
}

type reportJSON struct {
	Metric         string           `json:"metric"`
	HigherIsBetter bool             `json:"higher_is_better"`
	Rows           int              `json:"rows"`
	Bootstrap      int              `json:"bootstrap"`
	Baseline       string           `json:"baseline"`
	BaselineValue  float64          `json:"baseline_value"`
	Comparisons    []comparisonJSON `json:"comparisons"`
}

func main() {
	modelsFlag := flag.String("models", "", "comma-separated model paths; first model is the baseline (at least 2)")
	dataPath := flag.String("data", "", "labeled CSV/TSV file")
	metricFlag := flag.String("metric", "", "metric: auc|logloss|rmse|mae|accuracy|mlogloss|brier (default: inferred from baseline objective)")
	labelCol := flag.String("label-col", "", "label column name or 0-based index (default: last column)")
	delimFlag := flag.String("delim", "", "field delimiter: auto|,|tab (default auto)")
	noHeader := flag.Bool("no-header", false, "treat the first row as data even if it contains non-numeric fields")
	bootstrap := flag.Int("bootstrap", 200, "paired bootstrap resamples (0 disables bootstrap)")
	seed := flag.Int64("seed", 42, "bootstrap random seed")
	workers := flag.Int("workers", 0, "prediction workers (0 = auto)")
	limit := flag.Int("limit", 0, "optional maximum number of rows")
	jsonOut := flag.Bool("json", false, "emit JSON output")
	flag.Usage = func() {
		fmt.Fprintf(flag.CommandLine.Output(), "usage: %s -models M1,M2[,...] -data PATH [flags]\n", os.Args[0])
		flag.PrintDefaults()
	}
	flag.Parse()
	if strings.TrimSpace(*modelsFlag) == "" || strings.TrimSpace(*dataPath) == "" {
		flag.Usage()
		os.Exit(2)
	}
	var modelPaths []string
	for _, p := range strings.Split(*modelsFlag, ",") {
		if p = strings.TrimSpace(p); p != "" {
			modelPaths = append(modelPaths, p)
		}
	}
	if len(modelPaths) < 2 {
		fmt.Fprintln(os.Stderr, "compare: -models requires at least two model paths")
		os.Exit(2)
	}
	if *bootstrap < 0 {
		fmt.Fprintln(os.Stderr, "compare: -bootstrap must be >= 0")
		os.Exit(2)
	}

	ds, err := loadDataset(*dataPath, *labelCol, *delimFlag, *noHeader, *limit)
	if err != nil {
		fmt.Fprintf(os.Stderr, "load data: %v\n", err)
		os.Exit(1)
	}

	models := make([]*xgb.Model, len(modelPaths))
	for i, p := range modelPaths {
		m, err := xgb.LoadWithOptions(p, xgb.LoadOptions{})
		if err != nil {
			fmt.Fprintf(os.Stderr, "load model %s: %v\n", p, err)
			os.Exit(1)
		}
		if err := m.ValidateFeatureCount(ds.cols); err != nil {
			fmt.Fprintf(os.Stderr, "model %s: %v\n", p, err)
			os.Exit(1)
		}
		models[i] = m
	}

	metricName := strings.TrimSpace(*metricFlag)
	if metricName == "" {
		metricName = evalmetrics.DefaultMetric(models[0].ObjectiveName())
	}
	metricName, err = evalmetrics.NormalizeMetric(metricName)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}

	series := make([]evalmetrics.Series, len(models))
	for i, m := range models {
		s, err := buildSeries(m, ds, metricName, *workers)
		if err != nil {
			fmt.Fprintf(os.Stderr, "model %s: %v\n", modelPaths[i], err)
			os.Exit(1)
		}
		series[i] = s
	}
	baseVal, err := evalmetrics.Compute(metricName, series[0], nil)
	if err != nil {
		fmt.Fprintf(os.Stderr, "baseline metric: %v\n", err)
		os.Exit(1)
	}

	report := reportJSON{
		Metric:         metricName,
		HigherIsBetter: evalmetrics.HigherIsBetter(metricName),
		Rows:           ds.rows,
		Bootstrap:      *bootstrap,
		Baseline:       modelPaths[0],
		BaselineValue:  baseVal,
	}
	for i := 1; i < len(models); i++ {
		res, err := evalmetrics.CompareModels(metricName, series[0], series[i], *bootstrap, *seed)
		if err != nil {
			fmt.Fprintf(os.Stderr, "compare %s: %v\n", modelPaths[i], err)
			os.Exit(1)
		}
		report.Comparisons = append(report.Comparisons, comparisonJSON{
			Path:      modelPaths[i],
			Value:     res.Candidate,
			Delta:     res.Candidate - res.Baseline,
			DeltaMean: res.DeltaMean,
			CI95Low:   res.CI95Low,
			CI95High:  res.CI95High,
			WinRate:   res.WinRate,
			PValue:    res.PValue,
		})
	}

	if *jsonOut {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(report)
		return
	}
	fmt.Printf("metric=%s higher_is_better=%v rows=%d bootstrap=%d\n",
		report.Metric, report.HigherIsBetter, report.Rows, report.Bootstrap)
	fmt.Printf("baseline %s = %.9g\n", report.Baseline, report.BaselineValue)
	for _, c := range report.Comparisons {
		fmt.Printf("candidate %s = %.9g\n", c.Path, c.Value)
		fmt.Printf("  delta(candidate-baseline)=%.9g mean=%.9g ci95=[%.9g, %.9g] win_rate=%.4f p_value=%.4g\n",
			c.Delta, c.DeltaMean, c.CI95Low, c.CI95High, c.WinRate, c.PValue)
	}
}

// buildSeries produces predictions suitable for metric in row-major form.
func buildSeries(m *xgb.Model, ds dataset, metric string, workers int) (evalmetrics.Series, error) {
	objective := m.ObjectiveName()
	opt := xgb.PredictOptions{Workers: workers}
	s := evalmetrics.Series{Labels: ds.labels, Rows: ds.rows, Objective: objective}

	multi := objective == "multi:softprob" || objective == "multi:softmax"
	needsProbs := metric == "mlogloss" || (metric == "accuracy" && multi) ||
		(objective == "multi:softprob" && metric != "accuracy")
	if metric == "mlogloss" && !multi {
		return s, fmt.Errorf("mlogloss requires a multiclass objective (got %q)", objective)
	}
	if multi {
		classes := m.OutputGroups()
		if classes < 2 {
			return s, fmt.Errorf("multiclass objective %q has %d output groups", objective, classes)
		}
		if needsProbs && objective == "multi:softmax" {
			raw := make([]float32, ds.rows*classes)
			if err := m.PredictRaw(ds.features, ds.rows, ds.cols, raw, opt); err != nil {
				return s, err
			}
			probs := make([]float32, len(raw))
			for r := 0; r < ds.rows; r++ {
				softmaxRow(raw[r*classes:(r+1)*classes], probs[r*classes:(r+1)*classes])
			}
			s.Width = classes
			s.Preds = float64s(probs)
			return s, nil
		}
		if needsProbs {
			out := make([]float32, ds.rows*classes)
			if err := m.Predict(ds.features, ds.rows, ds.cols, out, opt); err != nil {
				return s, err
			}
			s.Width = classes
			s.Preds = float64s(out)
			return s, nil
		}
		// multi:softmax with accuracy: Predict returns class ids (width 1).
		if metric != "accuracy" {
			return s, fmt.Errorf("metric %q is not supported for multi:softmax; use mlogloss or accuracy", metric)
		}
		out := make([]float32, ds.rows)
		if err := m.Predict(ds.features, ds.rows, ds.cols, out, opt); err != nil {
			return s, err
		}
		s.Width = 1
		s.Preds = float64s(out)
		return s, nil
	}

	if m.TransformedOutputGroups() != 1 {
		return s, fmt.Errorf("metric %q requires a single output group (model has %d)", metric, m.TransformedOutputGroups())
	}
	out := make([]float32, ds.rows)
	if err := m.Predict(ds.features, ds.rows, ds.cols, out, opt); err != nil {
		return s, err
	}
	s.Width = 1
	s.Preds = float64s(out)
	return s, nil
}

func softmaxRow(logits []float32, out []float32) {
	maxV := math.Inf(-1)
	for _, v := range logits {
		if float64(v) > maxV {
			maxV = float64(v)
		}
	}
	var sum float64
	for i, v := range logits {
		e := math.Exp(float64(v) - maxV)
		out[i] = float32(e)
		sum += e
	}
	if sum == 0 {
		for i := range out {
			out[i] = float32(1.0 / float64(len(out)))
		}
		return
	}
	for i := range out {
		out[i] = float32(float64(out[i]) / sum)
	}
}

func float64s(vals []float32) []float64 {
	out := make([]float64, len(vals))
	for i, v := range vals {
		out[i] = float64(v)
	}
	return out
}

func loadDataset(path, labelCol, delimFlag string, noHeader bool, limit int) (dataset, error) {
	var ds dataset
	raw, err := os.ReadFile(path)
	if err != nil {
		return ds, err
	}
	delim, err := chooseDelimiter(path, delimFlag, raw)
	if err != nil {
		return ds, err
	}
	r := csv.NewReader(strings.NewReader(string(raw)))
	r.Comma = delim
	r.FieldsPerRecord = -1
	r.LazyQuotes = true
	r.TrimLeadingSpace = true
	records, err := r.ReadAll()
	if err != nil {
		return ds, err
	}
	if len(records) == 0 {
		return ds, fmt.Errorf("empty data file")
	}
	// Drop completely empty records.
	filtered := records[:0]
	for _, rec := range records {
		if len(rec) == 0 {
			continue
		}
		empty := true
		for _, f := range rec {
			if strings.TrimSpace(f) != "" {
				empty = false
				break
			}
		}
		if !empty {
			filtered = append(filtered, rec)
		}
	}
	records = filtered
	if len(records) == 0 {
		return ds, fmt.Errorf("no rows in data file")
	}

	header := []string(nil)
	start := 0
	if !noHeader && !rowAllNumeric(records[0]) {
		header = records[0]
		start = 1
	}
	if len(records) <= start {
		return ds, fmt.Errorf("no data rows")
	}
	ncols := len(records[start])
	if ncols < 2 {
		return ds, fmt.Errorf("data needs at least 2 columns (features + label), got %d", ncols)
	}
	for i := start; i < len(records); i++ {
		if len(records[i]) != ncols {
			return ds, fmt.Errorf("row %d has %d fields, want %d", i+1, len(records[i]), ncols)
		}
	}

	labelIdx := ncols - 1
	colSpec := strings.TrimSpace(labelCol)
	if colSpec != "" {
		if idx, err := strconv.Atoi(colSpec); err == nil {
			if idx < 0 || idx >= ncols {
				return ds, fmt.Errorf("label column index %d out of range [0,%d)", idx, ncols)
			}
			labelIdx = idx
		} else {
			if header == nil {
				return ds, fmt.Errorf("label column %q requires a header row", colSpec)
			}
			found := -1
			for i, h := range header {
				if strings.EqualFold(strings.TrimSpace(h), colSpec) {
					found = i
					break
				}
			}
			if found < 0 {
				return ds, fmt.Errorf("label column %q not found in header", colSpec)
			}
			labelIdx = found
		}
	} else if header != nil {
		for i, h := range header {
			name := strings.ToLower(strings.TrimSpace(h))
			if name == "label" || name == "y" || name == "target" {
				labelIdx = i
				break
			}
		}
	}

	featureCols := ncols - 1
	rows := 0
	maxRows := len(records) - start
	if limit > 0 && limit < maxRows {
		maxRows = limit
	}
	ds.features = make([]float32, 0, maxRows*featureCols)
	ds.labels = make([]float64, 0, maxRows)
	for i := start; i < start+maxRows; i++ {
		rec := records[i]
		for c := 0; c < ncols; c++ {
			val := strings.TrimSpace(rec[c])
			if c == labelIdx {
				if val == "" {
					return ds, fmt.Errorf("row %d: empty label", i+1)
				}
				label, err := parseFloat(val)
				if err != nil {
					return ds, fmt.Errorf("row %d label column %d: %w", i+1, c, err)
				}
				ds.labels = append(ds.labels, label)
				continue
			}
			var f float32
			if val == "" {
				f = float32(math.NaN())
			} else {
				v, err := parseFloat(val)
				if err != nil {
					return ds, fmt.Errorf("row %d column %d: %w", i+1, c, err)
				}
				f = float32(v)
			}
			ds.features = append(ds.features, f)
		}
		rows++
	}
	ds.rows = rows
	ds.cols = featureCols
	return ds, nil
}

func chooseDelimiter(path, flagVal string, raw []byte) (rune, error) {
	switch strings.ToLower(strings.TrimSpace(flagVal)) {
	case "", "auto":
		switch strings.ToLower(filepath.Ext(path)) {
		case ".tsv":
			return '\t', nil
		case ".csv":
			return ',', nil
		}
		line := string(raw)
		if i := strings.IndexByte(line, '\n'); i >= 0 {
			line = line[:i]
		}
		if strings.Count(line, "\t") > strings.Count(line, ",") {
			return '\t', nil
		}
		return ',', nil
	case ",", "comma", "csv":
		return ',', nil
	case "tab", `\t`, "tsv":
		return '\t', nil
	case ";", "semicolon":
		return ';', nil
	default:
		return 0, fmt.Errorf("unsupported delimiter %q", flagVal)
	}
}

func rowAllNumeric(rec []string) bool {
	if len(rec) == 0 {
		return false
	}
	for _, f := range rec {
		s := strings.TrimSpace(f)
		if s == "" {
			return false
		}
		if _, err := parseFloat(s); err != nil {
			return false
		}
	}
	return true
}

func parseFloat(s string) (float64, error) {
	v, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
	if err != nil {
		return 0, fmt.Errorf("invalid number %q", s)
	}
	return v, nil
}

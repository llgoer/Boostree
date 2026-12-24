// Command verify compares Boostree xgb predictions with a reference tensor
// (for example, output saved from onnxruntime, Python XGBoost, or a previous
// golden run).
//
// Supported input data:
//   - dense .tsv/.csv/.txt (numeric feature columns, no label column)
//   - .libsvm (one label followed by feature:value pairs; 1-based columns by
//     default, pass -libsvm-zero-based for 0-based files)
//
// The reference file is a whitespace/comma/tab separated flattening of
// rows*output_groups values in row-major order.
package main

import (
	"bufio"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/llgoer/boostree/xgb"
)

type parsedData struct {
	dense   []float32
	rows    int
	cols    int
	isCSR   bool
	indptr  []int
	csrCols []int
	csrVals []float32
}

func main() {
	modelPath := flag.String("model", "", "model path (.json, .ubj, .onnx)")
	dataPath := flag.String("data", "", "input data path (.tsv/.csv/.txt or .libsvm)")
	refPath := flag.String("ref", "", "reference predictions path")
	raw := flag.Bool("raw", false, "compare raw margins (default compares transformed output)")
	tol := flag.Float64("tol", 1e-5, "maximum allowed absolute difference")
	limit := flag.Int("limit", 0, "optional maximum number of rows")
	workers := flag.Int("workers", 0, "prediction workers (0 = auto)")
	libsvmZero := flag.Bool("libsvm-zero-based", false, "libsvm feature indices are 0-based")
	kvs := flag.Bool("keep-stats", false, "load training statistics")
	flag.Usage = func() {
		fmt.Fprintf(flag.CommandLine.Output(), "usage: %s -model M -data D -ref R [options]\n", os.Args[0])
		flag.PrintDefaults()
	}
	flag.Parse()
	if *modelPath == "" || *dataPath == "" || *refPath == "" {
		flag.Usage()
		os.Exit(2)
	}
	m, err := xgb.LoadWithOptions(*modelPath, xgb.LoadOptions{KeepStats: *kvs})
	if err != nil {
		fmt.Fprintf(os.Stderr, "load model: %v\n", err)
		os.Exit(1)
	}
	data, err := parseInput(*dataPath, m, *libsvmZero, *limit)
	if err != nil {
		fmt.Fprintf(os.Stderr, "load data: %v\n", err)
		os.Exit(1)
	}
	ref, err := readFloatFile(*refPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "load reference: %v\n", err)
		os.Exit(1)
	}
	groups := m.TransformedOutputGroups()
	if *raw {
		groups = m.OutputGroups()
	}
	wantLen := data.rows * groups
	if len(ref) != wantLen {
		fmt.Fprintf(os.Stderr, "reference length %d != rows*output_groups %d*%d=%d\n",
			len(ref), data.rows, groups, wantLen)
		os.Exit(1)
	}
	out := make([]float32, wantLen)
	opt := xgb.PredictOptions{OutputMargin: *raw, Workers: *workers}
	if data.isCSR {
		err = m.PredictCSR(data.indptr, data.csrCols, data.csrVals, data.rows, m.NumFeatures(), out, opt)
	} else {
		err = m.Predict(data.dense, data.rows, data.cols, out, opt)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "predict: %v\n", err)
		os.Exit(1)
	}
	maxAbs := 0.0
	mismatches := 0
	firstMismatch := -1
	for i := range out {
		got := float64(out[i])
		want := ref[i]
		diff := math.Abs(got - want)
		if math.IsNaN(got) && math.IsNaN(want) {
			continue
		}
		if diff > maxAbs {
			maxAbs = diff
		}
		if math.IsNaN(diff) || diff > *tol {
			mismatches++
			if firstMismatch < 0 {
				firstMismatch = i
			}
		}
	}
	fmt.Printf("rows=%d cols=%d groups=%d raw=%v max_abs_diff=%.9g mismatches=%d\n",
		data.rows, data.cols, groups, *raw, maxAbs, mismatches)
	if mismatches > 0 {
		fmt.Fprintf(os.Stderr, "first mismatch at index %d: got=%v want=%v (tolerance %g)\n",
			firstMismatch, out[firstMismatch], ref[firstMismatch], *tol)
		os.Exit(1)
	}
}

func parseInput(path string, m *xgb.Model, libsvmZero bool, limit int) (parsedData, error) {
	ext := strings.ToLower(filepath.Ext(path))
	if ext == ".libsvm" {
		return parseLibsvm(path, m.NumFeatures(), libsvmZero, limit)
	}
	return parseDense(path, m, limit)
}

func parseDense(path string, m *xgb.Model, limit int) (parsedData, error) {
	f, err := os.Open(path)
	if err != nil {
		return parsedData{}, err
	}
	defer f.Close()
	var d parsedData
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 16*1024*1024)
	lineNo := 0
	for sc.Scan() {
		if limit > 0 && d.rows >= limit {
			break
		}
		line := strings.TrimSpace(sc.Text())
		lineNo++
		if line == "" {
			continue
		}
		sep := "\t"
		if strings.Contains(line, ",") {
			sep = ","
		}
		var fields []string
		if sep == "," {
			fields = strings.Split(line, sep)
		} else {
			fields = strings.Split(line, sep)
			if len(fields) == 1 {
				fields = strings.Fields(line)
			}
		}
		if d.cols == 0 {
			d.cols = len(fields)
			if err := m.ValidateFeatureCount(d.cols); err != nil {
				return parsedData{}, fmt.Errorf("line %d: %w", lineNo, err)
			}
		} else if len(fields) != d.cols {
			return parsedData{}, fmt.Errorf("line %d: got %d columns, expected %d", lineNo, len(fields), d.cols)
		}
		for _, field := range fields {
			v, err := parseFloatToken(strings.TrimSpace(field))
			if err != nil {
				return parsedData{}, fmt.Errorf("line %d column %d: %w", lineNo, len(d.dense)%d.cols, err)
			}
			d.dense = append(d.dense, v)
		}
		d.rows++
	}
	if err := sc.Err(); err != nil {
		return parsedData{}, err
	}
	if d.rows == 0 {
		return parsedData{}, fmt.Errorf("empty data file")
	}
	return d, nil
}

func parseLibsvm(path string, ncols int, zeroBased bool, limit int) (parsedData, error) {
	f, err := os.Open(path)
	if err != nil {
		return parsedData{}, err
	}
	defer f.Close()
	d := parsedData{isCSR: true, cols: ncols}
	d.indptr = append(d.indptr, 0)
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 16*1024*1024)
	lineNo := 0
	for sc.Scan() {
		if limit > 0 && d.rows >= limit {
			break
		}
		line := strings.TrimSpace(sc.Text())
		lineNo++
		if line == "" {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			return parsedData{}, fmt.Errorf("line %d: too few columns", lineNo)
		}
		// fields[0] is the libsvm label and is ignored by verification.
		for _, tok := range fields[1:] {
			colStr, valStr, ok := strings.Cut(tok, ":")
			if !ok {
				return parsedData{}, fmt.Errorf("line %d: invalid feature token %q", lineNo, tok)
			}
			col, err := strconv.Atoi(colStr)
			if err != nil {
				return parsedData{}, fmt.Errorf("line %d: invalid column %q", lineNo, colStr)
			}
			if !zeroBased {
				col--
			}
			if col < 0 || col >= ncols {
				return parsedData{}, fmt.Errorf("line %d: feature column %d out of range [0,%d)", lineNo, col, ncols)
			}
			v, err := parseFloatToken(valStr)
			if err != nil {
				return parsedData{}, fmt.Errorf("line %d column %d: %w", lineNo, col, err)
			}
			d.csrCols = append(d.csrCols, col)
			d.csrVals = append(d.csrVals, v)
		}
		d.indptr = append(d.indptr, len(d.csrVals))
		d.rows++
	}
	if err := sc.Err(); err != nil {
		return parsedData{}, err
	}
	if d.rows == 0 {
		return parsedData{}, fmt.Errorf("empty data file")
	}
	return d, nil
}

func readFloatFile(path string) ([]float64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []float64
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 16*1024*1024)
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		for _, tok := range strings.FieldsFunc(line, func(r rune) bool {
			return r == ' ' || r == '\t' || r == ',' || r == ';'
		}) {
			if tok == "" {
				continue
			}
			v, err := strconv.ParseFloat(tok, 64)
			if err != nil {
				return nil, fmt.Errorf("line %d: invalid float %q: %w", lineNo, tok, err)
			}
			out = append(out, v)
		}
	}
	return out, sc.Err()
}

func parseFloatToken(s string) (float32, error) {
	switch strings.ToLower(s) {
	case "nan", "na", "?", "null":
		return float32(math.NaN()), nil
	}
	v, err := strconv.ParseFloat(s, 32)
	if err != nil {
		return 0, fmt.Errorf("invalid float %q: %w", s, err)
	}
	return float32(v), nil
}

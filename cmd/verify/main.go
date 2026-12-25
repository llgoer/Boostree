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
// rows*TransformedOutputGroups() values (or rows*OutputGroups() with -raw) in
// row-major order.
package main

import (
	"bufio"
	"flag"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"

	"github.com/llgoer/boostree/internal/predinput"
	"github.com/llgoer/boostree/xgb"
)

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
	data, err := predinput.Parse(*dataPath, m.NumFeatures(), *limit, *libsvmZero)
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
	wantLen := data.Rows * groups
	if len(ref) != wantLen {
		fmt.Fprintf(os.Stderr, "reference length %d != rows*output_groups %d*%d=%d\n",
			len(ref), data.Rows, groups, wantLen)
		os.Exit(1)
	}
	out := make([]float32, wantLen)
	opt := xgb.PredictOptions{OutputMargin: *raw, Workers: *workers}
	if data.IsCSR {
		err = m.PredictCSR(data.Indptr, data.CSRCols, data.CSRVals, data.Rows, m.NumFeatures(), out, opt)
	} else {
		err = m.Predict(data.Dense, data.Rows, data.Cols, out, opt)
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
		data.Rows, data.Cols, groups, *raw, maxAbs, mismatches)
	if mismatches > 0 {
		fmt.Fprintf(os.Stderr, "first mismatch at index %d: got=%v want=%v (tolerance %g)\n",
			firstMismatch, out[firstMismatch], ref[firstMismatch], *tol)
		os.Exit(1)
	}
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

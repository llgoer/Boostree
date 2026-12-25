// Command xgb-convert converts a supported XGBoost/ONNX tree ensemble between
// formats and optionally verifies prediction parity on a sample dataset.
//
// Examples:
//
//	xgb-convert -in model.onnx -out model.xgb.json -verify -data golden.tsv
//	xgb-convert -in model.json -out model.onnx -verify -data golden.tsv
package main

import (
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/llgoer/boostree/internal/predinput"
	"github.com/llgoer/boostree/xgb"
)

type convertOptions struct {
	in         string
	out        string
	to         string
	verify     bool
	data       string
	tol        float64
	raw        bool
	workers    int
	libsvmZero bool
}

func main() {
	opts := convertOptions{}
	flag.StringVar(&opts.in, "in", "", "input model path (.json, .ubj, .onnx)")
	flag.StringVar(&opts.out, "out", "", "output model path")
	flag.StringVar(&opts.to, "to", "", "output format: xgbjson|onnx (default: inferred from -out, otherwise xgbjson)")
	flag.BoolVar(&opts.verify, "verify", false, "verify prediction parity between input and converted model on -data")
	flag.StringVar(&opts.data, "data", "", "verification data path (.tsv/.csv/.txt or .libsvm)")
	flag.Float64Var(&opts.tol, "tol", 1e-5, "maximum allowed absolute difference for -verify")
	flag.BoolVar(&opts.raw, "raw", false, "compare raw margins during -verify")
	flag.IntVar(&opts.workers, "workers", 0, "prediction workers (0 = auto)")
	flag.BoolVar(&opts.libsvmZero, "libsvm-zero-based", false, "libsvm feature indices are 0-based")
	flag.Usage = func() {
		fmt.Fprintf(flag.CommandLine.Output(), "usage: %s -in MODEL -out PATH [options]\n", os.Args[0])
		flag.PrintDefaults()
	}
	flag.Parse()
	if err := run(opts); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(opts convertOptions) error {
	if strings.TrimSpace(opts.in) == "" || strings.TrimSpace(opts.out) == "" {
		return fmt.Errorf("both -in and -out are required")
	}
	src, err := xgb.Load(opts.in)
	if err != nil {
		return fmt.Errorf("load input model: %w", err)
	}
	to := strings.ToLower(strings.TrimSpace(opts.to))
	if to == "" {
		if strings.EqualFold(filepath.Ext(opts.out), ".onnx") {
			to = "onnx"
		} else {
			to = "xgbjson"
		}
	}
	outFormat := ""
	switch to {
	case "xgbjson", "json", "xgb":
		outFormat = "xgbjson"
		if err := src.ExportXGBoostJSONFile(opts.out); err != nil {
			return fmt.Errorf("export xgboost JSON: %w", err)
		}
	case "onnx":
		outFormat = "onnx"
		if err := src.ExportONNXFile(opts.out); err != nil {
			return fmt.Errorf("export ONNX: %w", err)
		}
	default:
		return fmt.Errorf("unsupported -to %q (supported: xgbjson, onnx)", opts.to)
	}
	fmt.Printf("converted %s (%s) -> %s (%s)\n", opts.in, xgb.FormatName(src.Format()), opts.out, outFormat)

	if !opts.verify {
		return nil
	}
	if strings.TrimSpace(opts.data) == "" {
		return fmt.Errorf("-verify requires -data")
	}
	return verifyParity(opts, src, outFormat)
}

func verifyParity(opts convertOptions, src *xgb.Model, outFormat string) error {
	conv, err := xgb.Load(opts.out)
	if err != nil {
		return fmt.Errorf("load converted model: %w", err)
	}
	if conv.NumFeatures() != src.NumFeatures() {
		return fmt.Errorf("converted model feature count %d != input %d", conv.NumFeatures(), src.NumFeatures())
	}
	data, err := predinput.Parse(opts.data, src.NumFeatures(), 0, opts.libsvmZero)
	if err != nil {
		return fmt.Errorf("load data: %w", err)
	}
	groups := src.TransformedOutputGroups()
	convGroups := conv.TransformedOutputGroups()
	if opts.raw {
		groups = src.OutputGroups()
		convGroups = conv.OutputGroups()
	}
	if groups != convGroups {
		return fmt.Errorf("converted model output width %d != input %d (raw=%v)", convGroups, groups, opts.raw)
	}
	rows := data.Rows
	a := make([]float32, rows*groups)
	b := make([]float32, rows*groups)
	opt := xgb.PredictOptions{OutputMargin: opts.raw, Workers: opts.workers, AllIterations: true}
	predict := func(m *xgb.Model, out []float32) error {
		if data.IsCSR {
			return m.PredictCSR(data.Indptr, data.CSRCols, data.CSRVals, rows, m.NumFeatures(), out, opt)
		}
		return m.Predict(data.Dense, rows, data.Cols, out, opt)
	}
	if err := predict(src, a); err != nil {
		return fmt.Errorf("predict input model: %w", err)
	}
	if err := predict(conv, b); err != nil {
		return fmt.Errorf("predict converted model: %w", err)
	}
	maxAbs := 0.0
	mismatches := 0
	firstMismatch := -1
	for i := range a {
		ai, bi := float64(a[i]), float64(b[i])
		if math.IsNaN(ai) && math.IsNaN(bi) {
			continue
		}
		diff := math.Abs(ai - bi)
		if diff > maxAbs {
			maxAbs = diff
		}
		if math.IsNaN(diff) || diff > opts.tol {
			mismatches++
			if firstMismatch < 0 {
				firstMismatch = i
			}
		}
	}
	fmt.Printf("verify rows=%d cols=%d groups=%d raw=%v max_abs_diff=%.9g mismatches=%d tol=%g\n",
		rows, data.Cols, groups, opts.raw, maxAbs, mismatches, opts.tol)
	if mismatches > 0 {
		return fmt.Errorf("verification failed: %d/%d values exceed tolerance %g (first at %d: input=%v converted=%v)",
			mismatches, len(a), opts.tol, firstMismatch, a[firstMismatch], b[firstMismatch])
	}
	return nil
}

// Command xgb-inspect prints metadata and support status for an XGBoost or
// ONNX tree ensemble model without running a prediction.
package main

import (
	"flag"
	"fmt"
	"os"
	"sort"
	"strings"

	"github.com/llgoer/boostree/xgb"
)

func main() {
	keepStats := flag.Bool("keep-stats", false, "load training statistics (sum_hessian/loss_changes)")
	ignoreBest := flag.Bool("ignore-best-iteration", false, "use all iterations by default even if best_iteration exists")
	flag.Usage = func() {
		fmt.Fprintf(flag.CommandLine.Output(), "usage: %s [options] <model.json|model.ubj|model.onnx>\n", os.Args[0])
		flag.PrintDefaults()
	}
	flag.Parse()
	if flag.NArg() != 1 {
		flag.Usage()
		os.Exit(2)
	}
	path := flag.Arg(0)
	data, err := os.ReadFile(path)
	if err != nil {
		fmt.Printf("Supported: no\nError: %v\n", err)
		os.Exit(1)
	}
	format, err := xgb.DetectFormat(data)
	if err != nil {
		fmt.Printf("Supported: no\nFormat: unknown\nError: %v\n", err)
		os.Exit(1)
	}
	m, err := xgb.LoadBytesWithOptions(data, xgb.LoadOptions{
		KeepStats:           *keepStats,
		IgnoreBestIteration: *ignoreBest,
	})
	if err != nil {
		fmt.Printf("Supported: no\nFormat: %s\nError: %v\n", formatName(format), err)
		os.Exit(1)
	}
	fmt.Println("Supported: yes")
	fmt.Printf("Format: %s\n", formatName(format))
	fmt.Printf("Booster: %s\n", m.BoosterName)
	fmt.Printf("Objective: %s\n", m.ObjectiveName())
	fmt.Printf("NumFeatures: %d\n", m.NumFeatures())
	fmt.Printf("NumClasses: %d\n", m.NumClasses())
	fmt.Printf("NumTargets: %d\n", m.NumTargets())
	fmt.Printf("NumTrees: %d\n", m.NumTrees())
	fmt.Printf("NumIterations: %d\n", m.NumIterations())
	if best, ok := m.BestIteration(); ok {
		fmt.Printf("BestIteration: %d\n", best)
	} else {
		fmt.Println("BestIteration: none")
	}
	fmt.Printf("DefaultIterationEnd: %d\n", m.DefaultIterationEnd())
	fmt.Printf("OutputGroups: %d\n", m.OutputGroups())
	fmt.Printf("TransformedOutputGroups: %d\n", m.TransformedOutputGroups())
	fmt.Printf("HasStats: %v\n", m.HasStats())
	fmt.Printf("HasVectorLeaf: %v\n", m.HasVectorLeaf())
	if names := m.FeatureNames(); len(names) > 0 {
		fmt.Printf("FeatureNames: %s\n", strings.Join(names, ","))
	}
	if types := m.FeatureTypes(); len(types) > 0 {
		fmt.Printf("FeatureTypes: %s\n", strings.Join(types, ","))
	}
	if len(m.Attributes) > 0 {
		keys := make([]string, 0, len(m.Attributes))
		for k := range m.Attributes {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		fmt.Println("Attributes:")
		for _, k := range keys {
			fmt.Printf("  %s=%s\n", k, m.Attributes[k])
		}
	}
}

func formatName(f xgb.Format) string {
	switch f {
	case xgb.FormatJSON:
		return "xgboost-json"
	case xgb.FormatUBJ:
		return "xgboost-ubjson"
	case xgb.FormatONNX:
		return "onnx"
	default:
		return "unknown"
	}
}

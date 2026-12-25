// Command xgb-inspect prints metadata, structure statistics and support status
// for an XGBoost or ONNX tree ensemble model without running a prediction.
//
// Support/format/output-contract fields come from xgb.ProbeBytesWithOptions so
// the CLI and library agree; tree statistics and feature importance are
// computed from the loaded model when supported.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"sort"
	"strings"

	"github.com/llgoer/boostree/xgb"
)

type treeStatsJSON struct {
	NumTrees    int             `json:"num_trees"`
	TotalNodes  int             `json:"total_nodes"`
	TotalLeaves int             `json:"total_leaves"`
	MaxDepth    int             `json:"max_depth"`
	MinLeaves   int             `json:"min_leaves"`
	MaxLeaves   int             `json:"max_leaves"`
	PerTree     []xgb.TreeStats `json:"per_tree,omitempty"`
}

type outputSpecJSON struct {
	Kind           string  `json:"kind"`
	Groups         int     `json:"groups"`
	RawGroups      int     `json:"raw_groups"`
	RawTransformer string  `json:"raw_transformer,omitempty"`
	Note           string  `json:"note,omitempty"`
	ClassLabels    []int64 `json:"class_labels,omitempty"`
}

type featureSpecJSON struct {
	NumFeatures   int      `json:"num_features"`
	Names         []string `json:"names,omitempty"`
	Types         []string `json:"types,omitempty"`
	MissingPolicy string   `json:"missing_policy"`
}

type inspectOutput struct {
	Supported bool   `json:"supported"`
	Format    string `json:"format,omitempty"`

	Booster                 string `json:"booster,omitempty"`
	Objective               string `json:"objective,omitempty"`
	NumFeatures             int    `json:"num_features,omitempty"`
	NumClasses              int    `json:"num_classes,omitempty"`
	NumTargets              int    `json:"num_targets,omitempty"`
	NumTrees                int    `json:"num_trees"`
	NumIterations           int    `json:"num_iterations"`
	BestIteration           *int   `json:"best_iteration,omitempty"`
	DefaultIterationEnd     int    `json:"default_iteration_end"`
	OutputGroups            int    `json:"output_groups"`
	TransformedOutputGroups int    `json:"transformed_output_groups"`

	Output   *outputSpecJSON  `json:"output,omitempty"`
	Features *featureSpecJSON `json:"features,omitempty"`

	NumParallelTree int       `json:"num_parallel_tree,omitempty"`
	WeightDropCount int       `json:"weight_drop_count,omitempty"`
	BaseScore       []float32 `json:"base_score,omitempty"`

	HasStats       bool `json:"has_stats"`
	HasLossChanges bool `json:"has_loss_changes"`
	HasVectorLeaf  bool `json:"has_vector_leaf"`
	Quantized      bool `json:"quantized,omitempty"`

	FeatureNames   []string           `json:"feature_names,omitempty"`
	FeatureTypes   []string           `json:"feature_types,omitempty"`
	Attributes     map[string]string  `json:"attributes,omitempty"`
	TreeStats      *treeStatsJSON     `json:"tree_stats,omitempty"`
	ImportanceType string             `json:"importance_type,omitempty"`
	Importance     map[string]float64 `json:"importance,omitempty"`

	Warnings     []string `json:"warnings,omitempty"`
	SupportLevel string   `json:"support_level,omitempty"`
	Error        string   `json:"error,omitempty"`
	Hint         string   `json:"hint,omitempty"`
}

func main() {
	keepStats := flag.Bool("keep-stats", false, "load training statistics (sum_hessian/loss_changes)")
	ignoreBest := flag.Bool("ignore-best-iteration", false, "use all iterations by default even if best_iteration exists")
	jsonOut := flag.Bool("json", false, "emit JSON output")
	perTree := flag.Bool("per-tree", false, "include per-tree statistics in JSON output")
	importance := flag.String("importance", "", "compute feature importance: weight|total_gain|gain|total_cover|cover (requires -keep-stats for gain/cover)")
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

	kind, err := parseImportanceKind(*importance)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}

	out, code := inspectFile(path, xgb.LoadOptions{
		KeepStats:           *keepStats,
		IgnoreBestIteration: *ignoreBest,
	}, *perTree, kind)
	emit(out, *jsonOut)
	os.Exit(code)
}

func inspectFile(path string, opts xgb.LoadOptions, perTree bool, kind *xgb.ImportanceType) (inspectOutput, int) {
	out := inspectOutput{Supported: false, Format: "unknown", SupportLevel: xgb.SupportUnsupported.String()}
	data, err := os.ReadFile(path)
	if err != nil {
		out.Error = err.Error()
		out.Hint = "check that the model path exists and is readable"
		return out, 1
	}

	report := xgb.ProbeBytesWithOptions(data, opts)
	out.Supported = report.Supported
	out.Format = formatName(report.Format)
	out.SupportLevel = report.SupportLevel.String()
	if !report.Supported {
		if report.Err != nil {
			out.Error = report.Err.Error()
		} else {
			out.Error = report.Reason
		}
		out.Hint = report.Hint
		var le *xgb.LoadError
		if errors.As(report.Err, &le) {
			out.SupportLevel = le.Level.String()
			if le.Format != xgb.FormatAuto {
				out.Format = formatName(le.Format)
			}
		}
		return out, 1
	}

	out.Booster = report.Booster
	out.Objective = report.Objective
	out.NumFeatures = report.NumFeatures
	out.NumClasses = report.NumClasses
	out.NumTargets = report.NumTargets
	out.NumTrees = report.NumTrees
	out.NumIterations = report.NumIterations
	out.BestIteration = report.BestIteration
	out.DefaultIterationEnd = report.DefaultIterationEnd
	// output_groups keeps its historical meaning (raw width); the transformed
	// width is reported separately, matching the pre-Probe JSON schema.
	out.OutputGroups = report.RawOutputGroups
	out.TransformedOutputGroups = report.OutputGroups
	out.NumParallelTree = report.NumParallelTree
	out.WeightDropCount = report.WeightDropCount
	out.HasStats = report.HasStats
	out.HasLossChanges = report.HasLossChanges
	out.HasVectorLeaf = report.HasVectorLeaf
	out.Quantized = report.Quantized
	out.FeatureNames = report.Features.Names
	out.FeatureTypes = report.Features.Types
	out.Attributes = report.Attributes
	out.Warnings = report.Warnings
	out.Output = &outputSpecJSON{
		Kind:           string(report.Output.Kind),
		Groups:         report.Output.Groups,
		RawGroups:      report.Output.RawGroups,
		RawTransformer: report.Output.RawTransformer,
		Note:           report.Output.Note,
		ClassLabels:    report.Output.ClassLabels,
	}
	out.Features = &featureSpecJSON{
		NumFeatures:   report.Features.NumFeatures,
		Names:         report.Features.Names,
		Types:         report.Features.Types,
		MissingPolicy: string(report.Features.MissingPolicy),
	}

	// Load the model for structural statistics, base score and importance.
	// Probe already validated it; a failure here would indicate a bug and is
	// surfaced as an inspect error.
	m, err := xgb.LoadBytesWithOptions(data, opts)
	if err != nil {
		out.Supported = false
		out.Error = err.Error()
		out.Hint = report.Hint
		return out, 1
	}
	out.BaseScore = append([]float32(nil), m.BaseScore...)
	if st := m.TreeStats(); st.NumTrees > 0 {
		ts := &treeStatsJSON{
			NumTrees:    st.NumTrees,
			TotalNodes:  st.TotalNodes,
			TotalLeaves: st.TotalLeaves,
			MaxDepth:    st.MaxDepth,
			MinLeaves:   st.MinLeaves,
			MaxLeaves:   st.MaxLeaves,
		}
		if perTree {
			ts.PerTree = st.Trees
		}
		out.TreeStats = ts
	}
	if kind != nil {
		scores, ierr := m.FeatureImportance(*kind)
		if ierr != nil {
			out.Error = ierr.Error()
			out.Hint = "load with -keep-stats for gain/cover importance"
			return out, 1
		}
		out.ImportanceType = importanceTypeName(*kind)
		out.Importance = importanceMap(m, scores)
	}
	return out, 0
}

func parseImportanceKind(s string) (*xgb.ImportanceType, error) {
	if strings.TrimSpace(s) == "" {
		return nil, nil
	}
	var k xgb.ImportanceType
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "weight":
		k = xgb.ImportanceWeight
	case "total_gain", "totalgain", "gain":
		if strings.EqualFold(strings.TrimSpace(s), "gain") {
			k = xgb.ImportanceGain
		} else {
			k = xgb.ImportanceTotalGain
		}
	case "total_cover", "totalcover", "cover":
		if strings.EqualFold(strings.TrimSpace(s), "cover") {
			k = xgb.ImportanceCover
		} else {
			k = xgb.ImportanceTotalCover
		}
	default:
		return nil, fmt.Errorf("unsupported -importance %q (weight|total_gain|gain|total_cover|cover)", s)
	}
	return &k, nil
}

func importanceTypeName(k xgb.ImportanceType) string {
	switch k {
	case xgb.ImportanceWeight:
		return "weight"
	case xgb.ImportanceTotalGain:
		return "total_gain"
	case xgb.ImportanceGain:
		return "gain"
	case xgb.ImportanceTotalCover:
		return "total_cover"
	case xgb.ImportanceCover:
		return "cover"
	default:
		return "unknown"
	}
}

func importanceMap(m *xgb.Model, scores []float64) map[string]float64 {
	out := make(map[string]float64, len(scores))
	names := m.FeatureNames()
	for i, v := range scores {
		name := fmt.Sprintf("f%d", i)
		if i < len(names) && names[i] != "" {
			name = names[i]
		}
		out[name] = v
	}
	return out
}

func emit(out inspectOutput, asJSON bool) {
	if asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(out)
		return
	}
	if !out.Supported {
		fmt.Printf("Supported: no\nFormat: %s\nError: %s\n", out.Format, out.Error)
		if out.Hint != "" {
			fmt.Printf("Hint: %s\n", out.Hint)
		}
		return
	}
	fmt.Println("Supported: yes")
	fmt.Printf("Format: %s\n", out.Format)
	fmt.Printf("Booster: %s\n", out.Booster)
	fmt.Printf("Objective: %s\n", out.Objective)
	fmt.Printf("NumFeatures: %d\n", out.NumFeatures)
	fmt.Printf("NumClasses: %d\n", out.NumClasses)
	fmt.Printf("NumTargets: %d\n", out.NumTargets)
	fmt.Printf("NumTrees: %d\n", out.NumTrees)
	fmt.Printf("NumIterations: %d\n", out.NumIterations)
	if out.BestIteration != nil {
		fmt.Printf("BestIteration: %d\n", *out.BestIteration)
	} else {
		fmt.Println("BestIteration: none")
	}
	fmt.Printf("DefaultIterationEnd: %d\n", out.DefaultIterationEnd)
	fmt.Printf("OutputGroups: %d\n", out.OutputGroups)
	fmt.Printf("TransformedOutputGroups: %d\n", out.TransformedOutputGroups)
	if out.Output != nil {
		fmt.Printf("OutputKind: %s (groups=%d raw_groups=%d)\n", out.Output.Kind, out.Output.Groups, out.Output.RawGroups)
	}
	fmt.Printf("HasStats: %v\n", out.HasStats)
	fmt.Printf("HasVectorLeaf: %v\n", out.HasVectorLeaf)
	if out.Features != nil {
		fmt.Printf("MissingPolicy: %s\n", out.Features.MissingPolicy)
	}
	if len(out.BaseScore) > 0 {
		fmt.Printf("BaseScore: %v\n", out.BaseScore)
	}
	if out.NumParallelTree > 0 {
		fmt.Printf("NumParallelTree: %d\n", out.NumParallelTree)
	}
	if out.WeightDropCount > 0 {
		fmt.Printf("WeightDrop: %d trees\n", out.WeightDropCount)
	}
	if out.Quantized {
		fmt.Println("Quantized: yes")
	}
	if out.TreeStats != nil {
		fmt.Printf("TreeStats: trees=%d nodes=%d leaves=%d max_depth=%d min_leaves=%d max_leaves=%d\n",
			out.TreeStats.NumTrees, out.TreeStats.TotalNodes, out.TreeStats.TotalLeaves,
			out.TreeStats.MaxDepth, out.TreeStats.MinLeaves, out.TreeStats.MaxLeaves)
	}
	if len(out.FeatureNames) > 0 {
		fmt.Printf("FeatureNames: %s\n", strings.Join(out.FeatureNames, ","))
	}
	if len(out.FeatureTypes) > 0 {
		fmt.Printf("FeatureTypes: %s\n", strings.Join(out.FeatureTypes, ","))
	}
	if len(out.Attributes) > 0 {
		keys := make([]string, 0, len(out.Attributes))
		for k := range out.Attributes {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		fmt.Println("Attributes:")
		for _, k := range keys {
			fmt.Printf("  %s=%s\n", k, out.Attributes[k])
		}
	}
	if len(out.Warnings) > 0 {
		fmt.Println("Warnings:")
		for _, w := range out.Warnings {
			fmt.Printf("  - %s\n", w)
		}
	}
	if len(out.Importance) > 0 {
		names := make([]string, 0, len(out.Importance))
		for k := range out.Importance {
			names = append(names, k)
		}
		sort.Strings(names)
		fmt.Printf("Importance (%s):\n", out.ImportanceType)
		for _, n := range names {
			fmt.Printf("  %s=%g\n", n, out.Importance[n])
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

// Command xgb-inspect prints metadata, structure statistics and support status
// for an XGBoost or ONNX tree ensemble model without running a prediction.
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

	SupportLevel string `json:"support_level,omitempty"`
	Error        string `json:"error,omitempty"`
	Hint         string `json:"hint,omitempty"`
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

	out := inspectOutput{Supported: false, Format: "unknown", SupportLevel: xgb.SupportUnsupported.String()}
	data, err := os.ReadFile(path)
	if err != nil {
		out.Error = err.Error()
		out.Hint = "check that the model path exists and is readable"
		emit(out, *jsonOut)
		os.Exit(1)
	}
	format, err := xgb.DetectFormat(data)
	if err != nil {
		recordError(&out, err)
		emit(out, *jsonOut)
		os.Exit(1)
	}
	out.Format = formatName(format)
	out.SupportLevel = xgb.SupportOf(format).Level.String()

	m, err := xgb.LoadBytesWithOptions(data, xgb.LoadOptions{
		KeepStats:           *keepStats,
		IgnoreBestIteration: *ignoreBest,
	})
	if err != nil {
		out.Format = formatName(format)
		recordError(&out, err)
		emit(out, *jsonOut)
		os.Exit(1)
	}
	out.Supported = true
	out.Booster = m.BoosterName
	out.Objective = m.ObjectiveName()
	out.NumFeatures = m.NumFeatures()
	out.NumClasses = m.NumClasses()
	out.NumTargets = m.NumTargets()
	out.NumTrees = m.NumTrees()
	out.NumIterations = m.NumIterations()
	if best, ok := m.BestIteration(); ok {
		b := best
		out.BestIteration = &b
	}
	out.DefaultIterationEnd = m.DefaultIterationEnd()
	out.OutputGroups = m.OutputGroups()
	out.TransformedOutputGroups = m.TransformedOutputGroups()
	out.HasStats = m.HasStats()
	out.HasLossChanges = m.HasLossChanges()
	out.HasVectorLeaf = m.HasVectorLeaf()
	out.NumParallelTree = m.NumParallelTree
	out.WeightDropCount = len(m.WeightDrop)
	out.BaseScore = append([]float32(nil), m.BaseScore...)
	out.FeatureNames = m.FeatureNames()
	out.FeatureTypes = m.FeatureTypes()
	if len(m.Attributes) > 0 {
		out.Attributes = m.Attributes
	}
	if qi := m.QuantizationInfo(); qi != nil {
		out.Quantized = true
	}
	if st := m.TreeStats(); st.NumTrees > 0 {
		ts := &treeStatsJSON{
			NumTrees:    st.NumTrees,
			TotalNodes:  st.TotalNodes,
			TotalLeaves: st.TotalLeaves,
			MaxDepth:    st.MaxDepth,
			MinLeaves:   st.MinLeaves,
			MaxLeaves:   st.MaxLeaves,
		}
		if *perTree {
			ts.PerTree = st.Trees
		}
		out.TreeStats = ts
	}
	if kind != nil {
		scores, ierr := m.FeatureImportance(*kind)
		if ierr != nil {
			out.Error = ierr.Error()
			out.Hint = "load with -keep-stats for gain/cover importance"
			emit(out, *jsonOut)
			os.Exit(1)
		}
		out.ImportanceType = importanceTypeName(*kind)
		out.Importance = importanceMap(m, scores)
	}
	emit(out, *jsonOut)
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

func recordError(out *inspectOutput, err error) {
	out.Error = err.Error()
	var le *xgb.LoadError
	if errors.As(err, &le) {
		// Keep the full actionable message in Error for humans, and expose the
		// structured hint/level alongside it.
		out.Hint = le.Hint
		out.SupportLevel = le.Level.String()
		if le.Format != xgb.FormatAuto {
			out.Format = formatName(le.Format)
		}
	}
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
	fmt.Printf("HasStats: %v\n", out.HasStats)
	fmt.Printf("HasVectorLeaf: %v\n", out.HasVectorLeaf)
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

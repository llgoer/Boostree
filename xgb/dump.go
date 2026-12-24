package xgb

import (
	"fmt"
	"strconv"
	"strings"
)

// ImportanceResult pairs per-feature importance scores with feature names.
type ImportanceResult struct {
	Scores []float64
	Names  []string
}

// FeatureImportanceNamed is FeatureImportance plus feature names. The names
// come from the model's feature_names (or f<index> when absent).
func (m *Model) FeatureImportanceNamed(kind ImportanceType) (ImportanceResult, error) {
	scores, err := m.FeatureImportance(kind)
	if err != nil {
		return ImportanceResult{}, err
	}
	names := m.featureDisplayNames()
	return ImportanceResult{Scores: scores, Names: names}, nil
}

func (m *Model) featureDisplayNames() []string {
	out := make([]string, m.NumFeatures())
	for i := range out {
		out[i] = fmt.Sprintf("f%d", i)
	}
	for i, n := range m.featureNames {
		if i < len(out) && n != "" {
			out[i] = n
		}
	}
	return out
}

// ExpectedValue returns the tree-path-dependent expected margin per output
// group (the bias column produced by PredictContribs) using the default
// iteration range. It requires per-node sum_hessian statistics
// (LoadOptions{KeepStats: true}).
func (m *Model) ExpectedValue() ([]float64, error) {
	return m.ExpectedValueWithOptions(PredictOptions{})
}

// ExpectedValueWithOptions returns the tree-path-dependent expected margin per
// output group for the iteration range selected by opt.
func (m *Model) ExpectedValueWithOptions(opt PredictOptions) ([]float64, error) {
	if m == nil {
		return nil, fmt.Errorf("xgb: nil model")
	}
	if m.BoosterName == "gblinear" {
		return nil, fmt.Errorf("expected value is not supported for gblinear models")
	}
	treeBegin, treeEnd, err := m.resolveTreeRange(opt)
	if err != nil {
		return nil, err
	}
	md, err := m.buildQuadratureModelData(treeBegin, treeEnd)
	if err != nil {
		return nil, err
	}
	groups := m.OutputGroups()
	out := make([]float64, groups)
	for g := 0; g < groups; g++ {
		out[g] = float64(m.initialMarginAt(nil, 1, 0, g, groups, false)) + float64(md.rootMeanSums[g])
	}
	return out, nil
}

// DumpText renders the tree forest in an XGBoost-like textual format for
// debugging. Feature names from the model are used when available.
func (m *Model) DumpText() string {
	return m.DumpTextWithNames(nil)
}

// DumpTextWithNames is DumpText with optional feature name overrides.
func (m *Model) DumpTextWithNames(names []string) string {
	if m == nil {
		return ""
	}
	display := m.featureDisplayNames()
	for i, n := range names {
		if i < len(display) && n != "" {
			display[i] = n
		}
	}
	var b strings.Builder
	if m.BoosterName == "gblinear" {
		if len(m.Weights) == 0 {
			return ""
		}
		groups := m.OutputGroups()
		if groups < 1 {
			groups = 1
		}
		for g := 0; g < groups; g++ {
			fmt.Fprintf(&b, "linear[%d]: bias=%g\n", g, m.Weights[m.NumFeatures()*groups+g])
			for f := 0; f < m.NumFeatures(); f++ {
				idx := f*groups + g
				if idx < len(m.Weights) && m.Weights[idx] != 0 {
					fmt.Fprintf(&b, "  %s=%g\n", display[f], m.Weights[idx])
				}
			}
		}
		return b.String()
	}
	for ti, t := range m.Trees {
		fmt.Fprintf(&b, "booster[%d]:\n", ti)
		if t == nil || len(t.Left) == 0 {
			continue
		}
		dumpTreeText(&b, t, display, 0, 0, make([]bool, len(t.Left)))
	}
	return b.String()
}

func nodeConditionText(t *Tree, node int, names []string) string {
	feat := int(t.SplitIndex[node])
	name := fmt.Sprintf("f%d", feat)
	if feat >= 0 && feat < len(names) && names[feat] != "" {
		name = names[feat]
	}
	if len(t.SplitType) > 0 {
		switch t.SplitType[node] {
		case 1:
			vals := t.Categories[t.CatStart[node]:t.CatEnd[node]]
			parts := make([]string, len(vals))
			for i, v := range vals {
				parts[i] = strconv.Itoa(int(v))
			}
			return fmt.Sprintf("%s not in {%s}", name, strings.Join(parts, ","))
		case 2:
			vals := t.MemberValues[t.MemberStart[node]:t.MemberEnd[node]]
			parts := make([]string, len(vals))
			for i, v := range vals {
				parts[i] = strconv.FormatFloat(float64(v), 'g', -1, 32)
			}
			return fmt.Sprintf("%s not in {%s}", name, strings.Join(parts, ","))
		}
	}
	op := "<"
	if len(t.SplitOp) > 0 {
		switch t.SplitOp[node] {
		case splitOpLE:
			op = "<="
		case splitOpGT:
			op = ">"
		case splitOpGE:
			op = ">="
		case splitOpEQ:
			op = "=="
		case splitOpNE:
			op = "!="
		}
	}
	return fmt.Sprintf("%s %s %s", name, op, strconv.FormatFloat(float64(t.Value[node]), 'g', -1, 32))
}

func dumpTreeText(b *strings.Builder, t *Tree, names []string, node int32, depth int, seen []bool) {
	if node < 0 || int(node) >= len(t.Left) {
		return
	}
	if seen[node] || t.isDeleted(int(node)) {
		return
	}
	seen[node] = true
	indent := strings.Repeat("\t", depth)
	left := t.Left[node]
	if left == -1 {
		if t.isVectorLeaf() {
			start := int(node) * t.LeafVectorSize
			vals := make([]string, 0, t.LeafVectorSize)
			for i := 0; i < t.LeafVectorSize && start+i < len(t.LeafValues); i++ {
				vals = append(vals, strconv.FormatFloat(float64(t.LeafValues[start+i]), 'g', -1, 32))
			}
			fmt.Fprintf(b, "%s%d:leaf=[%s]\n", indent, node, strings.Join(vals, ","))
		} else {
			fmt.Fprintf(b, "%s%d:leaf=%g\n", indent, node, t.Value[node])
		}
		return
	}
	right := t.Right[node]
	missing := right
	if t.DefaultLeft[node] {
		missing = left
	}
	cond := nodeConditionText(t, int(node), names)
	sp := ""
	if len(t.SplitType) > 0 && t.SplitType[node] != 0 {
		sp = " split_type=cat"
	}
	fmt.Fprintf(b, "%s%d:[%s]%s yes=%d,no=%d,missing=%d\n", indent, node, cond, sp, left, right, missing)
	dumpTreeText(b, t, names, left, depth+1, seen)
	dumpTreeText(b, t, names, right, depth+1, seen)
}

// DumpDOT renders the tree forest in Graphviz DOT format.
func (m *Model) DumpDOT() string {
	return m.DumpDOTWithNames(nil)
}

// DumpDOTWithNames is DumpDOT with optional feature name overrides.
func (m *Model) DumpDOTWithNames(names []string) string {
	if m == nil {
		return ""
	}
	display := m.featureDisplayNames()
	for i, n := range names {
		if i < len(display) && n != "" {
			display[i] = n
		}
	}
	var b strings.Builder
	b.WriteString("digraph boostree {\n")
	b.WriteString("  rankdir=TB;\n")
	b.WriteString("  node [shape=box, fontname=\"Helvetica\"];\n")
	for ti, t := range m.Trees {
		if t == nil || len(t.Left) == 0 {
			continue
		}
		sub := fmt.Sprintf("cluster_%d", ti)
		fmt.Fprintf(&b, "  subgraph %s {\n    label=\"booster[%d]\";\n", sub, ti)
		dumpTreeDOT(&b, t, display, ti, 0, make([]bool, len(t.Left)))
		b.WriteString("  }\n")
	}
	b.WriteString("}\n")
	return b.String()
}

func dotEscape(s string) string {
	return strings.NewReplacer("\\", "\\\\", "\"", "\\\"").Replace(s)
}

func dumpTreeDOT(b *strings.Builder, t *Tree, names []string, ti int, node int32, seen []bool) {
	if node < 0 || int(node) >= len(t.Left) || seen[node] || t.isDeleted(int(node)) {
		return
	}
	seen[node] = true
	id := fmt.Sprintf("t%d_n%d", ti, node)
	left := t.Left[node]
	if left == -1 {
		label := ""
		if t.isVectorLeaf() {
			start := int(node) * t.LeafVectorSize
			vals := make([]string, 0, t.LeafVectorSize)
			for i := 0; i < t.LeafVectorSize && start+i < len(t.LeafValues); i++ {
				vals = append(vals, strconv.FormatFloat(float64(t.LeafValues[start+i]), 'g', -1, 32))
			}
			label = "[" + strings.Join(vals, ",") + "]"
		} else {
			label = strconv.FormatFloat(float64(t.Value[node]), 'g', -1, 32)
		}
		fmt.Fprintf(b, "    %s [label=\"%s\", shape=ellipse];\n", id, dotEscape(label))
		return
	}
	cond := nodeConditionText(t, int(node), names)
	fmt.Fprintf(b, "    %s [label=\"%s\"];\n", id, dotEscape(cond+"\nmissing→"+missingChildName(t, int(node))))
	right := t.Right[node]
	fmt.Fprintf(b, "    %s -> t%d_n%d [label=\"yes\"];\n", id, ti, left)
	fmt.Fprintf(b, "    %s -> t%d_n%d [label=\"no\"];\n", id, ti, right)
	dumpTreeDOT(b, t, names, ti, left, seen)
	dumpTreeDOT(b, t, names, ti, right, seen)
}

func missingChildName(t *Tree, node int) string {
	if t.DefaultLeft[node] {
		return "yes"
	}
	return "no"
}

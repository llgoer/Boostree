package boostree

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"strings"

	"github.com/llgoer/boostree/internal/pickle"
	"github.com/llgoer/boostree/transformation"
)

const sklearnFloat64Eps = 2.220446049250313e-16 // np.finfo(np.float64).eps

// SKLoadOptions configures scikit-learn model loading.
type SKLoadOptions struct {
	LoadTransformation bool
	Strict             bool
	MaxNodes           int
	MaxTrees           int
	MaxDepth           int
}

type skLinkKind int

const (
	skLinkIdentity skLinkKind = iota
	skLinkLogit
	skLinkMultinomial
	skLinkHalfLogit
	skLinkLog
)

// SKEnsembleFromReader reads a scikit-learn tree ensemble model from `reader`.
// It supports legacy protocol-0 models as well as modern scikit-learn 1.10
// models (GradientBoosting, DecisionTree, RandomForest, ExtraTrees and
// HistGradientBoosting), using either protocol 0, 4 or 5 pickle streams.
func SKEnsembleFromReader(reader *bufio.Reader, loadTransformation bool) (*Ensemble, error) {
	return SKEnsembleFromReaderWithOptions(reader, SKLoadOptions{LoadTransformation: loadTransformation})
}

// SKEnsembleFromReaderWithOptions reads a scikit-learn model with explicit
// loading options.
func SKEnsembleFromReaderWithOptions(reader *bufio.Reader, opts SKLoadOptions) (*Ensemble, error) {
	decoded, err := pickle.NewDecoder(reader).Decode()
	if err != nil {
		return nil, fmt.Errorf("error while decoding pickle: %w", err)
	}
	name, err := resolveRootClass(decoded)
	if err != nil {
		return nil, fmt.Errorf("error while identifying sklearn model: %w", err)
	}
	switch {
	case strings.Contains(name, "HistGradientBoosting"):
		model, err := pickle.ParseHistGradientBoostingModel(decoded)
		if err != nil {
			return nil, fmt.Errorf("error while parsing %s: %w", name, err)
		}
		return buildHGBEnsemble(model, opts)
	case strings.Contains(name, "GradientBoosting"):
		model, err := pickle.ParseGradientBoostingModel(decoded)
		if err != nil {
			return nil, fmt.Errorf("error while parsing %s: %w", name, err)
		}
		return buildGBDTEnsemble(model, opts)
	case strings.Contains(name, "RandomForest") || strings.Contains(name, "ExtraTrees"):
		model, err := pickle.ParseForestModel(decoded)
		if err != nil {
			return nil, fmt.Errorf("error while parsing %s: %w", name, err)
		}
		return buildForestEnsemble(model, opts)
	case strings.Contains(name, "DecisionTree") || strings.Contains(name, "ExtraTree"):
		model, err := pickle.ParseDecisionTreeModel(decoded)
		if err != nil {
			return nil, fmt.Errorf("error while parsing %s: %w", name, err)
		}
		return buildDecisionTreeEnsemble(model, opts)
	default:
		return nil, fmt.Errorf("unsupported sklearn model class %q", name)
	}
}

// SKEnsembleFromFile reads sklearn tree ensemble model from pickle file.
func SKEnsembleFromFile(filename string, loadTransformation bool) (*Ensemble, error) {
	return SKEnsembleFromFileWithOptions(filename, SKLoadOptions{LoadTransformation: loadTransformation})
}

// SKEnsembleFromFileWithOptions reads a sklearn tree ensemble model from a
// pickle file with explicit loading options.
func SKEnsembleFromFileWithOptions(filename string, opts SKLoadOptions) (*Ensemble, error) {
	reader, err := os.Open(filename)
	if err != nil {
		return nil, err
	}
	defer reader.Close()
	bufReader := bufio.NewReader(reader)
	return SKEnsembleFromReaderWithOptions(bufReader, opts)
}

func detectClassName(obj interface{}) (string, error) {
	switch x := obj.(type) {
	case pickle.Build:
		return detectClassName(x.Object)
	case pickle.Reduce:
		return detectClassName(x.Callable)
	case pickle.Global:
		if (x.Module == "copy_reg" || x.Module == "copyreg") &&
			(x.Name == "_reconstructor" || x.Name == "__newobj__") {
			return "", fmt.Errorf("reconstructor without class argument")
		}
		return x.Name, nil
	default:
		return "", fmt.Errorf("unexpected root pickle object %T", obj)
	}
}

// resolveRootClass extracts the model class name, including the legacy
// copy_reg._reconstructor wrapper.
func resolveRootClass(obj interface{}) (string, error) {
	switch x := obj.(type) {
	case pickle.Build:
		return resolveRootClass(x.Object)
	case pickle.Reduce:
		if g, ok := x.Callable.(pickle.Global); ok {
			if (g.Module == "copy_reg" || g.Module == "copyreg") && g.Name == "_reconstructor" {
				if len(x.Args) > 0 {
					return resolveRootClass(x.Args[0])
				}
			}
			return g.Name, nil
		}
		return detectClassName(x.Callable)
	case pickle.Global:
		// Old copy_reg._reconstructor handling above checks the class in args;
		// here a direct Global is already the model class.
		return x.Name, nil
	default:
		return "", fmt.Errorf("unexpected root pickle object %T", obj)
	}
}

func buildGBDTEnsemble(model *pickle.SklearnGradientBoosting, opts SKLoadOptions) (*Ensemble, error) {
	if model.NEstimators <= 0 || len(model.Estimators) == 0 {
		return nil, fmt.Errorf("no trees in model")
	}
	if model.NTreesPerIteration <= 0 {
		return nil, fmt.Errorf("invalid n_trees_per_iteration_ %d", model.NTreesPerIteration)
	}
	nGroups := model.NTreesPerIteration
	if len(model.Estimators)%nGroups != 0 {
		return nil, fmt.Errorf("unexpected number of trees (%d) for %d output groups", len(model.Estimators), nGroups)
	}
	nEstimators := len(model.Estimators) / nGroups
	if opts.MaxTrees > 0 && nEstimators > opts.MaxTrees {
		return nil, fmt.Errorf("model has %d estimators, exceeding MaxTrees=%d", nEstimators, opts.MaxTrees)
	}
	if model.LearningRate <= 0 {
		return nil, fmt.Errorf("invalid learning_rate %v", model.LearningRate)
	}
	e := newSkEnsemble(skKindGBDT)
	e.float32Input = true
	e.name = "sklearn.ensemble." + model.ClassName
	e.nEstimators = nEstimators
	e.nGroups = nGroups
	e.nFeatures = model.NFeatures
	if e.nFeatures == 0 && len(model.Estimators) > 0 {
		e.nFeatures = model.Estimators[0].Tree.NFeatures
	}
	e.nOutputs = nGroups
	e.trees = make([]skTree, 0, len(model.Estimators))
	for i := range model.Estimators {
		t, err := compileSkTree(&model.Estimators[i].Tree, model.LearningRate, true)
		if err != nil {
			return nil, fmt.Errorf("tree %d: %w", i, err)
		}
		if opts.MaxNodes > 0 && len(t.nodes) > opts.MaxNodes {
			return nil, fmt.Errorf("tree %d has %d nodes, exceeding MaxNodes=%d", i, len(t.nodes), opts.MaxNodes)
		}
		if opts.MaxDepth > 0 && model.Estimators[i].Tree.MaxDepth > opts.MaxDepth {
			return nil, fmt.Errorf("tree %d depth %d exceeds MaxDepth=%d", i, model.Estimators[i].Tree.MaxDepth, opts.MaxDepth)
		}
		e.trees = append(e.trees, t)
	}
	link, err := linkKindFromModel(model.LossClass, model.LinkClass, model.LossName, model.IsClassifier, model.NClasses, nGroups)
	if err != nil {
		return nil, err
	}
	base, err := computeGBDTBaseMargin(model, link, nGroups, model.IsClassifier)
	if err != nil {
		return nil, err
	}
	e.baseMargin = base
	transform := makeSKTransform(link, model.IsClassifier, nGroups, opts.LoadTransformation)
	return &Ensemble{e, transform}, nil
}

func linkKindFromModel(lossClass, linkClass, lossName string, isClassifier bool, nClasses, nGroups int) (skLinkKind, error) {
	switch linkClass {
	case "LogitLink":
		return skLinkLogit, nil
	case "MultinomialLogit":
		return skLinkMultinomial, nil
	case "HalfLogitLink":
		return skLinkHalfLogit, nil
	case "LogLink":
		return skLinkLog, nil
	case "IdentityLink":
		return skLinkIdentity, nil
	}
	switch lossClass {
	case "HalfBinomialLoss":
		return skLinkLogit, nil
	case "HalfMultinomialLoss":
		return skLinkMultinomial, nil
	case "ExponentialLoss":
		return skLinkHalfLogit, nil
	case "HalfPoissonLoss", "HalfGammaLoss", "HalfTweedieLoss":
		return skLinkLog, nil
	case "HalfSquaredError", "AbsoluteError", "HuberLoss", "PinballLoss", "HalfTweedieLossIdentity":
		return skLinkIdentity, nil
	}
	name := strings.ToLower(lossName)
	switch name {
	case "log_loss", "deviance", "logloss":
		if isClassifier && nGroups > 1 {
			return skLinkMultinomial, nil
		}
		if isClassifier {
			return skLinkLogit, nil
		}
		return skLinkIdentity, nil
	case "exponential":
		return skLinkHalfLogit, nil
	case "poisson", "gamma", "tweedie", "poisson_loss", "gamma_loss", "tweedie_loss":
		return skLinkLog, nil
	case "squared_error", "absolute_error", "huber", "quantile", "squared_error_loss", "huber_loss", "quantile_loss", "regression", "":
		if isClassifier {
			if nGroups > 1 || nClasses > 2 {
				return skLinkMultinomial, nil
			}
			return skLinkLogit, nil
		}
		return skLinkIdentity, nil
	default:
		return skLinkIdentity, fmt.Errorf("unsupported sklearn loss %q", lossName)
	}
}

func makeSKTransform(link skLinkKind, isClassifier bool, nGroups int, loadTransformation bool) transformation.Transform {
	if !loadTransformation {
		return &transformation.TransformRaw{NumOutputGroups: nGroups}
	}
	switch link {
	case skLinkLogit:
		return &transformation.TransformLogistic{}
	case skLinkHalfLogit:
		return &transformation.TransformLogistic{Sigmoid: 2}
	case skLinkMultinomial:
		return &transformation.TransformSoftmax{NClasses: nGroups}
	case skLinkLog:
		if nGroups == 1 {
			return &transformation.TransformExponential{}
		}
		return &transformation.TransformRaw{NumOutputGroups: nGroups}
	default:
		return &transformation.TransformRaw{NumOutputGroups: nGroups}
	}
}

func computeGBDTBaseMargin(model *pickle.SklearnGradientBoosting, link skLinkKind, nGroups int, isClassifier bool) ([]float64, error) {
	base := make([]float64, nGroups)
	init := model.InitEstimator
	switch init.Name {
	case "", "zero", "none":
		return base, nil
	case "LogOddsEstimator":
		if len(init.Prior) > 0 {
			base[0] = init.Prior[0]
		}
		return base, nil
	case "PriorProbabilityEstimator":
		if len(init.Prior) != nGroups {
			// Legacy binary/multiclass models store priors per group already.
			if len(init.Prior) == 1 && nGroups == 1 {
				base[0] = init.Prior[0]
				return base, nil
			}
			return nil, fmt.Errorf("len(init_.prior) %d != %d", len(init.Prior), nGroups)
		}
		copy(base, init.Prior)
		return base, nil
	case "DummyClassifier":
		probs, err := dummyClassifierProbs(init, model.NClasses, nGroups, isClassifier)
		if err != nil {
			return nil, err
		}
		if nGroups == 1 {
			p := 0.0
			if len(probs) >= 2 {
				p = probs[1]
			} else if len(probs) == 1 {
				p = probs[0]
			} else {
				return nil, fmt.Errorf("DummyClassifier has no class prior")
			}
			p = clipProb(p)
			base[0] = applyBinaryLink(link, p)
			return base, nil
		}
		if len(probs) < nGroups {
			return nil, fmt.Errorf("DummyClassifier prior length %d < output groups %d", len(probs), nGroups)
		}
		clipped := make([]float64, nGroups)
		for i := 0; i < nGroups; i++ {
			clipped[i] = clipProb(probs[i])
		}
		if link == skLinkMultinomial {
			base = applyMultinomialLink(clipped)
			return base, nil
		}
		for i := 0; i < nGroups; i++ {
			base[i] = applyScalarLink(link, clipped[i])
		}
		return base, nil
	case "DummyRegressor":
		if len(init.Constant) == 0 {
			return nil, fmt.Errorf("DummyRegressor has no constant_")
		}
		for k := 0; k < nGroups; k++ {
			v := init.Constant[0]
			if k < len(init.Constant) {
				v = init.Constant[k]
			}
			base[k] = v
		}
		return base, nil
	default:
		return nil, fmt.Errorf("unsupported sklearn init estimator %q", init.Name)
	}
}

func dummyClassifierProbs(init pickle.SKlearnInitEstimator, nClasses, nGroups int, isClassifier bool) ([]float64, error) {
	strategy := strings.ToLower(init.Strategy)
	if strategy == "" {
		strategy = "prior"
	}
	priors := append([]float64(nil), init.Prior...)
	switch strategy {
	case "prior":
		if len(priors) == 0 {
			return nil, fmt.Errorf("DummyClassifier prior is empty")
		}
		return priors, nil
	case "most_frequent":
		if len(priors) == 0 {
			return nil, fmt.Errorf("DummyClassifier prior is empty")
		}
		out := make([]float64, len(priors))
		best := 0
		for i := range priors {
			if priors[i] > priors[best] {
				best = i
			}
		}
		out[best] = 1
		return out, nil
	case "uniform":
		n := len(priors)
		if n == 0 {
			n = nClasses
		}
		if n == 0 {
			n = nGroups
		}
		if n == 0 {
			return nil, fmt.Errorf("DummyClassifier uniform has unknown n_classes")
		}
		out := make([]float64, n)
		for i := range out {
			out[i] = 1.0 / float64(n)
		}
		return out, nil
	case "constant":
		if len(init.Classes) == 0 || len(init.Constant) == 0 {
			return nil, fmt.Errorf("DummyClassifier constant strategy requires classes_ and constant")
		}
		target := init.Constant[0]
		out := make([]float64, len(init.Classes))
		found := false
		for i, c := range init.Classes {
			if c == target {
				out[i] = 1
				found = true
				break
			}
		}
		if !found {
			return nil, fmt.Errorf("DummyClassifier constant %v not found in classes_", target)
		}
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported DummyClassifier strategy %q", strategy)
	}
}

func clipProb(p float64) float64 {
	if p < sklearnFloat64Eps {
		return sklearnFloat64Eps
	}
	if p > 1-sklearnFloat64Eps {
		return 1 - sklearnFloat64Eps
	}
	return p
}

func applyScalarLink(link skLinkKind, p float64) float64 {
	switch link {
	case skLinkLogit, skLinkHalfLogit:
		raw := math.Log(p / (1 - p))
		if link == skLinkHalfLogit {
			return 0.5 * raw
		}
		return raw
	case skLinkLog:
		return math.Log(p)
	default:
		return p
	}
}

func applyBinaryLink(link skLinkKind, p float64) float64 {
	if link == skLinkIdentity {
		return p
	}
	return applyScalarLink(link, p)
}

func applyMultinomialLink(probs []float64) []float64 {
	logs := make([]float64, len(probs))
	mean := 0.0
	for i, p := range probs {
		logs[i] = math.Log(p)
		mean += logs[i]
	}
	if len(logs) > 0 {
		mean /= float64(len(logs))
	}
	for i := range logs {
		logs[i] -= mean
	}
	return logs
}

func buildDecisionTreeEnsemble(model *pickle.SklearnDecisionTreeRegressor, opts SKLoadOptions) (*Ensemble, error) {
	e := newSkEnsemble(skKindDecisionTreeRegressor)
	e.float32Input = true
	if model.IsClassifier {
		e.kind = skKindDecisionTreeClassifier
	}
	e.name = "sklearn.tree." + model.ClassName
	e.nEstimators = 1
	e.nFeatures = model.NFeatures
	if e.nFeatures == 0 {
		e.nFeatures = model.Tree.NFeatures
	}
	if err := compileSkEnsembleTrees(e, []pickle.SklearnDecisionTreeRegressor{*model}, model, opts); err != nil {
		return nil, err
	}
	return &Ensemble{e, &transformation.TransformRaw{NumOutputGroups: e.nGroups}}, nil
}

func buildForestEnsemble(model *pickle.SklearnForest, opts SKLoadOptions) (*Ensemble, error) {
	if len(model.Estimators) == 0 {
		return nil, fmt.Errorf("forest has no estimators")
	}
	e := newSkEnsemble(skKindForestRegressor)
	e.float32Input = true
	if model.IsClassifier {
		e.kind = skKindForestClassifier
	}
	e.name = "sklearn.ensemble." + model.ClassName
	e.nEstimators = len(model.Estimators)
	e.nFeatures = model.NFeatures
	if e.nFeatures == 0 {
		e.nFeatures = model.Estimators[0].NFeatures
	}
	// Build a pseudo model wrapper for shared tree compilation.
	tmp := pickle.SklearnDecisionTreeRegressor{
		NFeatures:   model.NFeatures,
		Categories:  model.Categories,
		CatFeatures: model.CatFeatures,
	}
	if model.IsClassifier {
		tmp.IsClassifier = true
	}
	// Compile preprocessor from forest metadata.
	if err := compileSkEnsembleTrees(e, model.Estimators, &tmp, opts); err != nil {
		return nil, err
	}
	if model.IsClassifier {
		// Prefer explicit n_classes_ when available.
		nOut := e.nOutputs
		if len(model.NClasses) > 0 {
			if len(model.NClasses) != nOut {
				return nil, fmt.Errorf("forest n_classes_ length %d != n_outputs_ %d", len(model.NClasses), nOut)
			}
			e.nClasses = append([]int(nil), model.NClasses...)
		}
		e.nGroups = 0
		e.classOffsets = make([]int, 0, len(e.nClasses))
		for _, c := range e.nClasses {
			e.classOffsets = append(e.classOffsets, e.nGroups)
			e.nGroups += c
		}
	} else {
		e.nGroups = e.nOutputs
	}
	return &Ensemble{e, &transformation.TransformRaw{NumOutputGroups: e.nGroups}}, nil
}

func compileSkEnsembleTrees(e *skEnsemble, estimators []pickle.SklearnDecisionTreeRegressor, meta *pickle.SklearnDecisionTreeRegressor, opts SKLoadOptions) error {
	if opts.MaxTrees > 0 && len(estimators) > opts.MaxTrees {
		return fmt.Errorf("model has %d trees, exceeding MaxTrees=%d", len(estimators), opts.MaxTrees)
	}
	e.trees = make([]skTree, 0, len(estimators))
	for i := range estimators {
		t, err := compileSkTree(&estimators[i].Tree, 1.0, true)
		if err != nil {
			return fmt.Errorf("tree %d: %w", i, err)
		}
		if opts.MaxNodes > 0 && len(t.nodes) > opts.MaxNodes {
			return fmt.Errorf("tree %d has %d nodes, exceeding MaxNodes=%d", i, len(t.nodes), opts.MaxNodes)
		}
		if opts.MaxDepth > 0 && estimators[i].Tree.MaxDepth > opts.MaxDepth {
			return fmt.Errorf("tree %d depth %d exceeds MaxDepth=%d", i, estimators[i].Tree.MaxDepth, opts.MaxDepth)
		}
		e.trees = append(e.trees, t)
	}
	if len(estimators) == 0 {
		return fmt.Errorf("no trees")
	}
	first := &estimators[0].Tree
	e.nOutputs = first.NOutputs
	if e.nOutputs <= 0 {
		e.nOutputs = 1
	}
	e.nClasses = append([]int(nil), first.Classes...)
	if len(e.nClasses) == 0 {
		e.nClasses = make([]int, e.nOutputs)
		for i := range e.nClasses {
			e.nClasses[i] = 1
		}
	}
	for len(e.nClasses) < e.nOutputs {
		e.nClasses = append(e.nClasses, 1)
	}
	for i := range estimators {
		treeCls := estimators[i].Tree.Classes
		if len(treeCls) == 0 {
			continue
		}
		switch e.kind {
		case skKindForestClassifier, skKindDecisionTreeClassifier:
			if len(e.nClasses) < len(treeCls) {
				e.nClasses = append(e.nClasses, treeCls[len(e.nClasses):]...)
			}
		}
	}
	if e.kind == skKindForestClassifier || e.kind == skKindDecisionTreeClassifier {
		e.classOffsets = make([]int, 0, len(e.nClasses))
		e.nGroups = 0
		for _, c := range e.nClasses {
			e.classOffsets = append(e.classOffsets, e.nGroups)
			e.nGroups += c
		}
	} else {
		e.nGroups = e.nOutputs
	}
	if meta != nil {
		if len(meta.CatFeatures) > 0 {
			if len(meta.Categories) == 0 {
				return fmt.Errorf("categorical features require OrdinalEncoder categories metadata")
			}
			e.preprocessor = &skPreprocessor{
				features:   append([]int(nil), meta.CatFeatures...),
				categories: meta.Categories,
			}
		}
	}
	return nil
}

func buildHGBEnsemble(model *pickle.SklearnHistGradientBoosting, opts SKLoadOptions) (*Ensemble, error) {
	if len(model.Trees) == 0 {
		return nil, fmt.Errorf("HGB model has no predictors")
	}
	nGroups := model.NTreesPerIteration
	if nGroups <= 0 {
		nGroups = 1
	}
	if len(model.Trees)%nGroups != 0 {
		return nil, fmt.Errorf("HGB predictor count %d not divisible by n_trees_per_iteration %d", len(model.Trees), nGroups)
	}
	nEstimators := len(model.Trees) / nGroups
	if opts.MaxTrees > 0 && nEstimators > opts.MaxTrees {
		return nil, fmt.Errorf("model has %d iterations, exceeding MaxTrees=%d", nEstimators, opts.MaxTrees)
	}
	e := newSkEnsemble(skKindHGB)
	e.name = "sklearn.ensemble." + model.ClassName
	e.nEstimators = nEstimators
	e.nGroups = nGroups
	e.nFeatures = model.NFeatures
	e.nOutputs = nGroups
	e.hgbTrees = make([]hgbTree, 0, len(model.Trees))
	for i := range model.Trees {
		t, err := compileHGBTree(&model.Trees[i])
		if err != nil {
			return nil, fmt.Errorf("HGB predictor %d: %w", i, err)
		}
		if opts.MaxNodes > 0 && len(t.nodes) > opts.MaxNodes {
			return nil, fmt.Errorf("HGB predictor %d has %d nodes, exceeding MaxNodes=%d", i, len(t.nodes), opts.MaxNodes)
		}
		if opts.MaxDepth > 0 {
			for _, n := range model.Trees[i].Nodes {
				if n.Depth > opts.MaxDepth {
					return nil, fmt.Errorf("HGB predictor %d depth %d exceeds MaxDepth=%d", i, n.Depth, opts.MaxDepth)
				}
			}
		}
		e.hgbTrees = append(e.hgbTrees, t)
	}
	if len(model.Baseline) >= nGroups {
		e.baseline = append([]float64(nil), model.Baseline[:nGroups]...)
	} else if len(model.Baseline) == 1 {
		e.baseline = make([]float64, nGroups)
		for k := range e.baseline {
			e.baseline[k] = model.Baseline[0]
		}
	} else if len(model.Baseline) == 0 {
		e.baseline = make([]float64, nGroups)
	} else {
		return nil, fmt.Errorf("HGB baseline length %d < output groups %d", len(model.Baseline), nGroups)
	}
	if model.BinMapper != nil {
		e.hgbKnownCatBits = model.BinMapper.KnownBitsets
	}
	if model.Preprocessor != nil && len(model.Preprocessor.OutputSource) > 0 {
		e.preprocessor = &skPreprocessor{
			pipeline: &skPipelinePreprocessor{
				categories:     model.Preprocessor.Categories,
				outputSource:   model.Preprocessor.OutputSource,
				outputIsCat:    model.Preprocessor.OutputIsCategorical,
				outputCatIndex: model.Preprocessor.OutputCategoryIndex,
			},
		}
	}
	link, err := linkKindFromModel(model.LossClass, model.LinkClass, model.LossName, model.IsClassifier, model.NClasses, nGroups)
	if err != nil {
		return nil, err
	}
	transform := makeSKTransform(link, model.IsClassifier, nGroups, opts.LoadTransformation)
	return &Ensemble{e, transform}, nil
}

func compileHGBTree(src *pickle.HGBTree) (hgbTree, error) {
	t := hgbTree{nodes: make([]skHGBNode, len(src.Nodes)), rawCatBitsets: append([][8]uint32(nil), src.RawCatBitsets...)}
	for i, n := range src.Nodes {
		if n.IsLeaf {
			t.nodes[i] = skHGBNode{value: n.Value, isLeaf: true}
			t.nLeaves++
			continue
		}
		if n.Left < 0 || n.Left >= len(src.Nodes) || n.Right < 0 || n.Right >= len(src.Nodes) {
			return t, fmt.Errorf("node %d has invalid children (%d,%d)", i, n.Left, n.Right)
		}
		t.nodes[i] = skHGBNode{
			value:         n.Value,
			feature:       int32(n.Feature),
			threshold:     n.Threshold,
			missingLeft:   n.MissingLeft,
			left:          int32(n.Left),
			right:         int32(n.Right),
			isLeaf:        false,
			isCategorical: n.IsCategorical,
			bitsetIdx:     int32(n.BitsetIdx),
		}
	}
	// Cycle check on HGB node graph.
	state := make([]uint8, len(t.nodes))
	var stack []int32
	var idx []int32
	if len(t.nodes) > 0 {
		stack = append(stack, 0)
		idx = append(idx, 0)
		state[0] = 1
		for len(stack) > 0 {
			top := len(stack) - 1
			ni := stack[top]
			step := idx[top]
			n := t.nodes[ni]
			if n.isLeaf {
				state[ni] = 2
				stack = stack[:top]
				idx = idx[:top]
				continue
			}
			if step == 0 {
				idx[top] = 1
				if state[n.left] == 1 {
					return t, fmt.Errorf("HGB tree contains a cycle")
				}
				if state[n.left] == 0 {
					state[n.left] = 1
					stack = append(stack, n.left)
					idx = append(idx, 0)
				}
				continue
			}
			if step == 1 {
				idx[top] = 2
				if state[n.right] == 1 {
					return t, fmt.Errorf("HGB tree contains a cycle")
				}
				if state[n.right] == 0 {
					state[n.right] = 1
					stack = append(stack, n.right)
					idx = append(idx, 0)
				}
				continue
			}
			state[ni] = 2
			stack = stack[:top]
			idx = idx[:top]
		}
	}
	return t, nil
}

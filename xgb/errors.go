package xgb

import (
	"errors"
	"fmt"
)

// SupportLevel describes how strongly a model format is supported. It mirrors
// the support-level vocabulary used by the compatibility matrix so callers and
// CLI tools can report actionable loading errors.
type SupportLevel int

const (
	// SupportStable means the format is covered by regression tests.
	SupportStable SupportLevel = iota
	// SupportExperimental means the format is usable with documented limits.
	SupportExperimental
	// SupportPlaceholder means the API exists but loading is not implemented.
	SupportPlaceholder
	// SupportUnsupported means the format is not recognized or not supported.
	SupportUnsupported
)

// String returns the stable lowercase support-level name.
func (l SupportLevel) String() string {
	switch l {
	case SupportStable:
		return "stable"
	case SupportExperimental:
		return "experimental"
	case SupportPlaceholder:
		return "placeholder"
	case SupportUnsupported:
		return "unsupported"
	default:
		return fmt.Sprintf("level_%d", int(l))
	}
}

// FormatName returns a human-readable format name.
func FormatName(f Format) string {
	switch f {
	case FormatJSON:
		return "XGBoost JSON"
	case FormatUBJ:
		return "XGBoost UBJSON"
	case FormatONNX:
		return "ONNX tree ensemble"
	case FormatAuto:
		return "unknown"
	default:
		return fmt.Sprintf("unknown(%d)", int(f))
	}
}

// FormatSupport describes support metadata for one model format.
type FormatSupport struct {
	Format  Format
	Level   SupportLevel
	Name    string
	Summary string
	Hint    string
}

// SupportOf returns support metadata for a format.
func SupportOf(f Format) FormatSupport {
	switch f {
	case FormatJSON:
		return FormatSupport{
			Format:  f,
			Level:   SupportStable,
			Name:    "XGBoost JSON",
			Summary: "XGBoost 1.6+/2.x/3.x JSON (gbtree, dart, gblinear, categorical, vector-leaf)",
			Hint:    "verify the file is an XGBoost JSON model (xgboost.save_model('m.json')); legacy binary models use boostree.XGEnsembleFromFile",
		}
	case FormatUBJ:
		return FormatSupport{
			Format:  f,
			Level:   SupportStable,
			Name:    "XGBoost UBJSON",
			Summary: "XGBoost UBJSON model; prediction semantics match the JSON path",
			Hint:    "verify the file is an XGBoost UBJSON model; JSON is recommended for debugging",
		}
	case FormatONNX:
		return FormatSupport{
			Format:  f,
			Level:   SupportStable,
			Name:    "ONNX tree ensemble",
			Summary: "TreeEnsemble / TreeEnsembleClassifier / TreeEnsembleRegressor plus stateless wrapper nodes",
			Hint:    "supported graph: one TreeEnsemble/TreeEnsembleClassifier/TreeEnsembleRegressor plus Identity/Cast/ZipMap/Reshape/Flatten or single-input Concat; see docs/compatibility-matrix.md",
		}
	default:
		return FormatSupport{
			Format:  FormatAuto,
			Level:   SupportUnsupported,
			Name:    "unknown",
			Summary: "unrecognized model format",
			Hint:    "supported: XGBoost JSON/UBJSON and ONNX tree ensembles; legacy XGBoost binary is loaded via boostree.XGEnsembleFromFile",
		}
	}
}

// SupportTable returns support metadata for every known format in a stable order.
func SupportTable() []FormatSupport {
	return []FormatSupport{
		SupportOf(FormatJSON),
		SupportOf(FormatUBJ),
		SupportOf(FormatONNX),
	}
}

// LoadError is an actionable model loading or format-detection failure. It
// carries the detected format, support level, and a suggested next step.
type LoadError struct {
	Path   string
	Format Format
	Level  SupportLevel
	Op     string // detect | read | load
	Msg    string
	Hint   string
	Err    error
}

// Error implements error.
func (e *LoadError) Error() string {
	if e == nil {
		return ""
	}
	path := e.Path
	if path == "" {
		path = "<bytes>"
	}
	op := e.Op
	if op == "" {
		op = "load"
	}
	msg := e.Msg
	if msg == "" && e.Err != nil {
		msg = e.Err.Error()
	}
	if msg == "" {
		msg = "load failed"
	}
	s := fmt.Sprintf("xgb: %s %s [%s/%s]: %s", op, path, FormatName(e.Format), e.Level, msg)
	if e.Hint != "" {
		s += "\nhint: " + e.Hint
	}
	return s
}

// Unwrap returns the underlying error.
func (e *LoadError) Unwrap() error { return e.Err }

func wrapLoadError(path string, format Format, op string, err error) error {
	if err == nil {
		return nil
	}
	var le *LoadError
	if errors.As(err, &le) {
		if le.Path == "" && path != "" {
			return withLoadErrorPath(path, err)
		}
		return err
	}
	if format == FormatAuto {
		return &LoadError{
			Path:   path,
			Format: FormatAuto,
			Level:  SupportUnsupported,
			Op:     op,
			Msg:    err.Error(),
			Hint:   SupportOf(FormatAuto).Hint,
			Err:    err,
		}
	}
	sup := SupportOf(format)
	return &LoadError{
		Path:   path,
		Format: format,
		Level:  sup.Level,
		Op:     op,
		Msg:    err.Error(),
		Hint:   sup.Hint,
		Err:    err,
	}
}

func wrapReadError(path string, err error) error {
	if err == nil {
		return nil
	}
	return &LoadError{
		Path:   path,
		Format: FormatAuto,
		Level:  SupportUnsupported,
		Op:     "read",
		Msg:    err.Error(),
		Hint:   "check that the model path exists and is readable",
		Err:    err,
	}
}

func withLoadErrorPath(path string, err error) error {
	if err == nil {
		return nil
	}
	var le *LoadError
	if errors.As(err, &le) {
		if path == "" || le.Path != "" {
			return err
		}
		copyLe := *le
		copyLe.Path = path
		return &copyLe
	}
	return wrapLoadError(path, FormatAuto, "load", err)
}

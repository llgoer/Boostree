package boostree

import (
	"bufio"
	"bytes"
	"fmt"
	"io"
	"os"

	"github.com/llgoer/boostree/internal/xgbin"
	"github.com/llgoer/boostree/transformation"
	"github.com/llgoer/boostree/xgb"
)

// XGBLinearFromReader reads XGBoost's 'gblinear' model from `reader`. Both
// legacy binary and modern JSON/UBJSON models are accepted.
func XGBLinearFromReader(reader *bufio.Reader, loadTransformation bool) (*Ensemble, error) {
	peek, err := reader.Peek(1)
	if err != nil {
		return nil, err
	}
	first := peek[0]
	if first == '{' || first == 0x08 || first == ' ' || first == '\t' || first == '\r' || first == '\n' {
		data, err := io.ReadAll(reader)
		if err != nil {
			return nil, err
		}
		if looksLikeModernXGB(data) {
			model, err := xgb.LoadBytes(data)
			if err != nil {
				return nil, err
			}
			if model.BoosterName != "gblinear" {
				return nil, fmt.Errorf("only gblinear is supported (got %s). Use XGEnsembleFrom.. for gbtree", model.BoosterName)
			}
			return newNativeEnsemble(model, loadTransformation)
		}
		return xgbLinearFromReaderBinary(bufio.NewReader(bytes.NewReader(data)), loadTransformation)
	}
	return xgbLinearFromReaderBinary(reader, loadTransformation)
}

func xgbLinearFromReaderBinary(reader *bufio.Reader, loadTransformation bool) (*Ensemble, error) {
	e := &xgLinear{}

	// reading header info
	header, err := xgbin.ReadModelHeader(reader)
	if err != nil {
		return nil, err
	}
	if header.NameGbm != "gblinear" {
		return nil, fmt.Errorf("only gblinear is supported (got %s). Use XGEnsembleFrom.. for gbtree", header.NameGbm)
	}
	if header.Param.NumFeatures == 0 {
		return nil, fmt.Errorf("zero number of features")
	}
	e.BaseScore = float64(header.Param.BaseScore)

	gbLinearModel, err := xgbin.ReadGBLinearModel(reader)
	if err != nil {
		return nil, err
	}

	e.nRawOutputGroups = int(gbLinearModel.Param.NumOutputGroup)
	if e.nRawOutputGroups <= 0 {
		return nil, fmt.Errorf("invalid number of output groups for gblinear (%d)", e.nRawOutputGroups)
	}
	e.NumFeature = int(gbLinearModel.Param.NumFeature)
	if e.NumFeature <= 0 {
		return nil, fmt.Errorf("invalid number of features for gblinear (%d)", e.NumFeature)
	}
	wantWeights := (e.NumFeature + 1) * e.nRawOutputGroups
	if len(gbLinearModel.Weights) != wantWeights {
		return nil, fmt.Errorf("unexpected gblinear weights length (got %d, expected %d)", len(gbLinearModel.Weights), wantWeights)
	}
	e.Weights = gbLinearModel.Weights

	var transform transformation.Transform
	transform = &transformation.TransformRaw{NumOutputGroups: e.nRawOutputGroups}
	if loadTransformation {
		if header.NameObj == "binary:logistic" {
			transform = &transformation.TransformLogistic{}
		} else {
			return nil, fmt.Errorf("unknown transformation function '%s'", header.NameObj)
		}
	}
	return &Ensemble{e, transform}, nil
}

// XGBLinearFromFile reads XGBoost's 'gblinear' model from binary file
func XGBLinearFromFile(filename string, loadTransformation bool) (*Ensemble, error) {
	reader, err := os.Open(filename)
	if err != nil {
		return nil, err
	}
	defer reader.Close()
	bufReader := bufio.NewReader(reader)
	return XGBLinearFromReader(bufReader, loadTransformation)
}

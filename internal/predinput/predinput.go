// Package predinput parses dense tabular and libsvm prediction inputs used by
// the command-line tools (verify, xgb-convert).
package predinput

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// Data holds parsed prediction inputs. Dense inputs populate Dense/Rows/Cols;
// libsvm inputs populate the CSR fields and set IsCSR.
type Data struct {
	Dense   []float32
	Rows    int
	Cols    int
	IsCSR   bool
	Indptr  []int
	CSRCols []int
	CSRVals []float32
}

// Parse reads path. Dense inputs are tab/comma/whitespace separated numeric
// rows; .libsvm files contain a label followed by feature:value pairs. ncols is
// the expected model feature count (validated when > 0). limit > 0 caps the
// number of rows. libsvmZeroBased selects 0-based feature indices (default is
// 1-based libsvm indices).
func Parse(path string, ncols, limit int, libsvmZeroBased bool) (*Data, error) {
	ext := strings.ToLower(filepath.Ext(path))
	if ext == ".libsvm" {
		return parseLibsvm(path, ncols, libsvmZeroBased, limit)
	}
	return parseDense(path, ncols, limit)
}

func parseDense(path string, ncols, limit int) (*Data, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	d := &Data{}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 16*1024*1024)
	lineNo := 0
	for sc.Scan() {
		if limit > 0 && d.Rows >= limit {
			break
		}
		line := strings.TrimSpace(sc.Text())
		lineNo++
		if line == "" {
			continue
		}
		var fields []string
		if strings.Contains(line, ",") {
			fields = strings.Split(line, ",")
		} else {
			fields = strings.Split(line, "\t")
			if len(fields) == 1 {
				fields = strings.Fields(line)
			}
		}
		if d.Cols == 0 {
			d.Cols = len(fields)
			if ncols > 0 && d.Cols != ncols {
				return nil, fmt.Errorf("line %d: feature count mismatch: model has %d features, got %d", lineNo, ncols, d.Cols)
			}
		} else if len(fields) != d.Cols {
			return nil, fmt.Errorf("line %d: got %d columns, expected %d", lineNo, len(fields), d.Cols)
		}
		for i, field := range fields {
			v, err := parseFloatToken(strings.TrimSpace(field))
			if err != nil {
				return nil, fmt.Errorf("line %d column %d: %w", lineNo, i, err)
			}
			d.Dense = append(d.Dense, v)
		}
		d.Rows++
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if d.Rows == 0 {
		return nil, fmt.Errorf("empty data file")
	}
	return d, nil
}

func parseLibsvm(path string, ncols int, zeroBased bool, limit int) (*Data, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	d := &Data{IsCSR: true, Cols: ncols}
	d.Indptr = append(d.Indptr, 0)
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 16*1024*1024)
	lineNo := 0
	for sc.Scan() {
		if limit > 0 && d.Rows >= limit {
			break
		}
		line := strings.TrimSpace(sc.Text())
		lineNo++
		if line == "" {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			return nil, fmt.Errorf("line %d: too few columns", lineNo)
		}
		// fields[0] is the libsvm label and is ignored by verification.
		for _, tok := range fields[1:] {
			colStr, valStr, ok := strings.Cut(tok, ":")
			if !ok {
				return nil, fmt.Errorf("line %d: invalid feature token %q", lineNo, tok)
			}
			col, err := strconv.Atoi(colStr)
			if err != nil {
				return nil, fmt.Errorf("line %d: invalid column %q", lineNo, colStr)
			}
			if !zeroBased {
				col--
			}
			if col < 0 || (ncols > 0 && col >= ncols) {
				return nil, fmt.Errorf("line %d: feature column %d out of range [0,%d)", lineNo, col, ncols)
			}
			v, err := parseFloatToken(valStr)
			if err != nil {
				return nil, fmt.Errorf("line %d column %d: %w", lineNo, col, err)
			}
			d.CSRCols = append(d.CSRCols, col)
			d.CSRVals = append(d.CSRVals, v)
		}
		d.Indptr = append(d.Indptr, len(d.CSRVals))
		d.Rows++
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if d.Rows == 0 {
		return nil, fmt.Errorf("empty data file")
	}
	return d, nil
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

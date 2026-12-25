package xgb

import (
	"fmt"
	"math"
	"runtime"
	"sync"
)

const (
	predictBlockRows = 256
	maxDensifyCols   = 4096
)

type predictScratch struct {
	keys    []uint32
	rowKeys []uint32
	raw     []float32
}

var predictScratchPool = sync.Pool{
	New: func() any { return &predictScratch{} },
}

// maxPooledRawLen bounds the temporary raw-margin buffers kept in the pool.
// Small single-row/batch multi-class paths (for example multi:softmax, where
// the transformed width differs from the raw width) reuse these buffers so
// PredictOne stays allocation-free after warmup.
const maxPooledRawLen = 4096

var rawScratchPool = sync.Pool{
	New: func() any { return new([]float32) },
}

func getRawScratch(n int) ([]float32, *[]float32) {
	p := rawScratchPool.Get().(*[]float32)
	if cap(*p) < n {
		*p = make([]float32, n)
	} else {
		*p = (*p)[:n]
	}
	return *p, p
}

func putRawScratch(p *[]float32) {
	if p != nil {
		rawScratchPool.Put(p)
	}
}

// resolveTreeRange resolves a layer range to the half-open tree index range.
func (m *Model) resolveTreeRange(opt PredictOptions) (int, int, error) {
	if m.BoosterName == "gblinear" {
		// gblinear has no tree layers; range options are accepted only as
		// the default/one-layer range.
		if opt.IterationBegin < 0 || opt.IterationBegin > 1 {
			return 0, 0, fmt.Errorf("invalid iteration range [%d, ...)", opt.IterationBegin)
		}
		if opt.IterationEnd != 0 && (opt.IterationEnd < opt.IterationBegin || opt.IterationEnd > 1) {
			return 0, 0, fmt.Errorf("invalid iteration range [%d, %d)", opt.IterationBegin, opt.IterationEnd)
		}
		return 0, 0, nil
	}
	if len(m.IterationIndptr) < 2 {
		return 0, 0, fmt.Errorf("invalid model: empty iteration_indptr")
	}
	layers := len(m.IterationIndptr) - 1
	begin := opt.IterationBegin
	if begin < 0 || begin > layers {
		return 0, 0, fmt.Errorf("iteration begin %d out of range [0,%d]", begin, layers)
	}
	end := opt.IterationEnd
	if end == 0 {
		if opt.AllIterations {
			end = layers
		} else {
			end = m.DefaultIterationEnd()
		}
	}
	if end < 0 || end > layers {
		return 0, 0, fmt.Errorf("iteration end %d out of range [0,%d]", end, layers)
	}
	if end < begin {
		return 0, 0, fmt.Errorf("iteration range end %d < begin %d", end, begin)
	}
	treeBegin := int(m.IterationIndptr[begin])
	treeEnd := int(m.IterationIndptr[end])
	if treeBegin < 0 || treeEnd > len(m.Trees) || treeBegin > treeEnd {
		return 0, 0, fmt.Errorf("invalid iteration_indptr tree range [%d,%d) for %d trees", treeBegin, treeEnd, len(m.Trees))
	}
	return treeBegin, treeEnd, nil
}

func (m *Model) compactForest() *compactForest {
	m.compactOnce.Do(func() {
		m.compact = buildCompactForest(m.Trees)
	})
	return m.compact
}

func resolveWorkers(requested, rows int) (int, error) {
	if requested < 0 {
		return 0, fmt.Errorf("workers must be >= 0 (got %d)", requested)
	}
	blocks := (rows + predictBlockRows - 1) / predictBlockRows
	if blocks < 1 {
		blocks = 1
	}
	if requested == 1 {
		return 1, nil
	}
	if requested > 1 {
		if requested > blocks {
			return blocks, nil
		}
		return requested, nil
	}
	// Automatic policy: only parallelize when there is at least one full
	// block, keeping small online batches free of thread overhead.
	if rows < predictBlockRows {
		return 1, nil
	}
	w := runtime.GOMAXPROCS(0)
	if w < 1 {
		w = 1
	}
	if w > blocks {
		w = blocks
	}
	return w, nil
}

// initMargins fills out with the initial margin for every row and output
// group: opt.BaseMargin when provided (overriding base_score, matching
// XGBoost), otherwise base_score. gblinear uses base_score[0] for every group
// unless a per-row base margin is supplied.
func (m *Model) initMargins(out []float32, rows int, bm []float32, groups int, scalarBase bool) error {
	if len(bm) != 0 && len(bm) != rows && len(bm) != rows*groups {
		return fmt.Errorf("base_margin length %d must be %d (rows) or %d (rows*output_groups)", len(bm), rows, rows*groups)
	}
	hasBM := len(bm) > 0
	perRow := len(bm) == rows
	for row := 0; row < rows; row++ {
		outBase := row * groups
		for g := 0; g < groups; g++ {
			var v float32
			if hasBM {
				if perRow {
					v = bm[row]
				} else {
					v = bm[outBase+g]
				}
			} else if scalarBase {
				v = m.BaseScore[0]
			} else {
				v = m.BaseScore[g]
			}
			out[outBase+g] = v
		}
	}
	return nil
}

func validateDenseInput(rows, cols, numFeatures, inputLen int) error {
	if rows < 0 {
		return fmt.Errorf("rows must be >= 0 (got %d)", rows)
	}
	if cols != numFeatures {
		return fmt.Errorf("feature count mismatch: model has %d features, got %d", numFeatures, cols)
	}
	if inputLen != rows*cols {
		return fmt.Errorf("input size mismatch: expected %d, got %d", rows*cols, inputLen)
	}
	return nil
}

func validateCSR(indptr, cols []int, vals []float32, rows, ncols, numFeatures int) error {
	if rows < 0 {
		return fmt.Errorf("rows must be >= 0 (got %d)", rows)
	}
	if ncols != numFeatures {
		return fmt.Errorf("feature count mismatch: model has %d features, got %d", numFeatures, ncols)
	}
	if len(indptr) != rows+1 {
		return fmt.Errorf("indptr length %d != rows+1 (%d)", len(indptr), rows+1)
	}
	if len(cols) != len(vals) {
		return fmt.Errorf("csr column index count %d != value count %d", len(cols), len(vals))
	}
	if rows == 0 {
		if indptr[0] != 0 {
			return fmt.Errorf("indptr[0] must be 0 (got %d)", indptr[0])
		}
		return nil
	}
	if indptr[0] != 0 {
		return fmt.Errorf("indptr[0] must be 0 (got %d)", indptr[0])
	}
	for r := 0; r < rows; r++ {
		start, end := indptr[r], indptr[r+1]
		if end < start {
			return fmt.Errorf("indptr is not monotonic at row %d: %d < %d", r, end, start)
		}
		if start < 0 || end > len(vals) {
			return fmt.Errorf("row %d csr range [%d,%d) out of bounds for %d values", r, start, end, len(vals))
		}
	}
	if indptr[rows] != len(vals) {
		return fmt.Errorf("indptr[%d]=%d != len(vals)=%d", rows, indptr[rows], len(vals))
	}
	for _, c := range cols {
		if c < 0 || c >= numFeatures {
			return fmt.Errorf("csr column index %d out of range [0,%d)", c, numFeatures)
		}
	}
	return nil
}

// PredictRaw returns row-major raw margins (before the objective transform).
// The output slice must have room for rows*OutputGroups() float32 values.
func (m *Model) PredictRaw(input []float32, rows, cols int, out []float32, opt PredictOptions) error {
	if err := validateDenseInput(rows, cols, m.numFeatures, len(input)); err != nil {
		return err
	}
	need := rows * m.outputGroups
	if len(out) < need {
		return fmt.Errorf("output slice too short: need %d, got %d", need, len(out))
	}
	if rows == 0 {
		return nil
	}
	if opt.Workers < 0 {
		return fmt.Errorf("workers must be >= 0 (got %d)", opt.Workers)
	}

	if m.BoosterName == "gblinear" {
		if _, _, err := m.resolveTreeRange(opt); err != nil {
			return err
		}
		if err := m.initMargins(out, rows, opt.BaseMargin, m.outputGroups, true); err != nil {
			return err
		}
		workers, err := resolveWorkers(opt.Workers, rows)
		if err != nil {
			return err
		}
		if workers > 1 {
			return m.predictGBLinearParallel(input, rows, cols, out, workers)
		}
		m.accumulateGBLinear(input, rows, cols, out)
		return nil
	}

	treeBegin, treeEnd, err := m.resolveTreeRange(opt)
	if err != nil {
		return err
	}
	if err := m.initMargins(out, rows, opt.BaseMargin, m.outputGroups, false); err != nil {
		return err
	}
	m.accumulateDense(input, rows, cols, treeBegin, treeEnd, out, opt.Workers)
	return nil
}

func (m *Model) accumulateGBLinear(input []float32, rows, cols int, out []float32) {
	groups := m.outputGroups
	nf := m.numFeatures
	for row := 0; row < rows; row++ {
		base := row * cols
		outBase := row * groups
		for g := 0; g < groups; g++ {
			val := out[outBase+g] + m.Weights[nf*groups+g]
			for f := 0; f < nf; f++ {
				v := input[base+f]
				if v != v { // missing contributes 0
					continue
				}
				val += v * m.Weights[f*groups+g]
			}
			out[outBase+g] = val
		}
	}
}

func (m *Model) predictGBLinearParallel(input []float32, rows, cols int, out []float32, workers int) error {
	if workers > rows {
		workers = rows
	}
	if workers < 1 {
		workers = 1
	}
	const chunkRows = 64
	nChunks := (rows + chunkRows - 1) / chunkRows
	if nChunks < workers {
		nChunks = workers
	}
	parallelFor(nChunks, workers, func(ci int) {
		start := ci * rows / nChunks
		end := (ci + 1) * rows / nChunks
		if start < end {
			m.accumulateGBLinear(input[start*cols:end*cols], end-start, cols, out[start*m.outputGroups:end*m.outputGroups])
		}
	})
	return nil
}

func (m *Model) treeWeight(ti int, hasWeightDrop bool) float32 {
	if hasWeightDrop && ti < len(m.WeightDrop) {
		return m.WeightDrop[ti]
	}
	return 1
}

// accumulateRowTrees predicts one dense row through trees treeBegin..treeEnd
// and accumulates into outRow (length OutputGroups).
func (m *Model) accumulateRowTrees(forest *compactForest, row []float32, treeBegin, treeEnd int, outRow []float32, hasWeightDrop bool) {
	groups := m.outputGroups
	for ti := treeBegin; ti < treeEnd; ti++ {
		weight := m.treeWeight(ti, hasWeightDrop)
		t := m.Trees[ti]
		if t.isVectorLeaf() {
			n := t.LeafVectorSize
			if n > len(outRow) {
				n = len(outRow)
			}
			if forest.trees[ti].compact {
				leaf := forest.leafCompact(ti, row)
				off := int(forest.nodes[leaf].aux)
				for k := 0; k < n; k++ {
					outRow[k] += weight * forest.vectorValues[off+k]
				}
			} else {
				leaf := t.predictLeafNode(row)
				base := int(leaf) * t.LeafVectorSize
				for k := 0; k < n; k++ {
					outRow[k] += weight * t.LeafValues[base+k]
				}
			}
			continue
		}
		gid := 0
		if groups > 1 {
			gid = int(m.TreeInfo[ti])
		}
		var leafValue float32
		meta := forest.trees[ti]
		if meta.compact {
			leaf := forest.leafCompact(ti, row)
			leafValue = forest.leafValue(leaf)
		} else {
			leafValue = t.predictValue(row)
		}
		outRow[gid] += weight * leafValue
	}
}

// accumulateSingleRowLockstep walks one dense row through up to 16 compact
// trees at a time using a pre-encoded key table. Trees with categorical,
// vector-leaf or non-compact layouts fall back to the scalar walker.
func (m *Model) accumulateSingleRowLockstep(forest *compactForest, row []float32, rowKeys []uint32, treeBegin, treeEnd int, outRow []float32, hasWeightDrop bool) {
	nodes := forest.nodes
	groups := m.outputGroups
	for ti := treeBegin; ti < treeEnd; ti += compactLanes {
		end := ti + compactLanes
		if end > treeEnd {
			end = treeEnd
		}
		n := end - ti
		var nid [compactLanes]uint32
		var isCompact [compactLanes]bool
		var maxDepth uint32
		for j := 0; j < n; j++ {
			meta := forest.trees[ti+j]
			if meta.compact {
				isCompact[j] = true
				nid[j] = meta.root
				if meta.depth > maxDepth {
					maxDepth = meta.depth
				}
			}
		}
		for d := uint32(0); d < maxDepth; d++ {
			for j := 0; j < n; j++ {
				if !isCompact[j] {
					continue
				}
				node := &nodes[nid[j]]
				if node.left == nid[j] {
					continue
				}
				k := rowKeys[int(node.slot)]
				next := node.left
				if k > node.key {
					next++
				}
				nid[j] = next
			}
		}
		for j := 0; j < n; j++ {
			ti2 := ti + j
			weight := m.treeWeight(ti2, hasWeightDrop)
			if isCompact[j] {
				meta := forest.trees[ti2]
				if meta.vectorLeaf {
					off := int(nodes[nid[j]].aux)
					nv := int(meta.leafVectorSize)
					if nv > len(outRow) {
						nv = len(outRow)
					}
					for k := 0; k < nv; k++ {
						outRow[k] += weight * forest.vectorValues[off+k]
					}
					continue
				}
				gid := 0
				if groups > 1 {
					gid = int(m.TreeInfo[ti2])
				}
				outRow[gid] += weight * math.Float32frombits(nodes[nid[j]].aux)
				continue
			}
			t := m.Trees[ti2]
			if t.isVectorLeaf() {
				leaf := t.predictLeafNode(row)
				base := int(leaf) * t.LeafVectorSize
				nv := t.LeafVectorSize
				if nv > len(outRow) {
					nv = len(outRow)
				}
				for k := 0; k < nv; k++ {
					outRow[k] += weight * t.LeafValues[base+k]
				}
				continue
			}
			gid := 0
			if groups > 1 {
				gid = int(m.TreeInfo[ti2])
			}
			outRow[gid] += weight * t.predictValue(row)
		}
	}
}

func fillDenseKeys(buf []uint32, raw []float32, cols, groups int) []uint32 {
	need := groups * featureLanes * cols
	if cap(buf) < need {
		buf = make([]uint32, need)
	} else {
		buf = buf[:need]
	}
	for g := 0; g < groups; g++ {
		dst := buf[g*featureLanes*cols : (g+1)*featureLanes*cols]
		for j := 0; j < compactLanes; j++ {
			row := raw[(g*compactLanes+j)*cols : (g*compactLanes+j+1)*cols]
			for f, v := range row {
				dst[f*featureLanes+j] = floatKey(v)
				dst[f*featureLanes+compactLanes+j] = floatKey(-v)
			}
		}
	}
	return buf
}

func (m *Model) accumulateDense(input []float32, rows, cols, treeBegin, treeEnd int, out []float32, requestedWorkers int) {
	forest := m.compactForest()
	groups := m.outputGroups
	hasWeightDrop := len(m.WeightDrop) > 0
	if rows < compactLanes {
		sc := predictScratchPool.Get().(*predictScratch)
		defer predictScratchPool.Put(sc)
		for r := 0; r < rows; r++ {
			row := input[r*cols : (r+1)*cols]
			sc.rowKeys = fillRowKeys(sc.rowKeys, row, cols)
			m.accumulateSingleRowLockstep(forest, row, sc.rowKeys, treeBegin, treeEnd,
				out[r*groups:(r+1)*groups], hasWeightDrop)
		}
		return
	}
	workers, _ := resolveWorkers(requestedWorkers, rows)
	if workers <= 1 {
		sc := predictScratchPool.Get().(*predictScratch)
		defer predictScratchPool.Put(sc)
		for start := 0; start < rows; start += predictBlockRows {
			n := rows - start
			if n > predictBlockRows {
				n = predictBlockRows
			}
			m.processRawBlock(forest, input[start*cols:(start+n)*cols], start, n, cols, treeBegin, treeEnd, out, sc, hasWeightDrop)
		}
		return
	}
	nBlocks := (rows + predictBlockRows - 1) / predictBlockRows
	parallelFor(nBlocks, workers, func(bi int) {
		sc := predictScratchPool.Get().(*predictScratch)
		defer predictScratchPool.Put(sc)
		start := bi * predictBlockRows
		n := rows - start
		if n > predictBlockRows {
			n = predictBlockRows
		}
		m.processRawBlock(forest, input[start*cols:(start+n)*cols], start, n, cols, treeBegin, treeEnd, out, sc, hasWeightDrop)
	})
}

// processRawBlock predicts n rows (raw is row-major n*cols, NaN = missing)
// starting at global blockStart.
func (m *Model) processRawBlock(forest *compactForest, raw []float32, blockStart, n, cols, treeBegin, treeEnd int, out []float32, sc *predictScratch, hasWeightDrop bool) {
	groups := n / compactLanes
	sc.keys = fillDenseKeys(sc.keys, raw, cols, groups)
	keys := sc.keys
	tail := raw[groups*compactLanes*cols:]
	outGroups := m.outputGroups
	for ti := treeBegin; ti < treeEnd; ti++ {
		weight := m.treeWeight(ti, hasWeightDrop)
		tree := m.Trees[ti]
		meta := forest.trees[ti]
		if tree.isVectorLeaf() {
			nv := tree.LeafVectorSize
			if nv > outGroups {
				nv = outGroups
			}
			baseOut := blockStart * outGroups
			if meta.compact {
				if meta.lockstep && groups > 0 {
					forest.accumulateLockstepVector(ti, keys, tail, cols, n, groups, out, baseOut, outGroups, nv, weight)
				} else {
					for r := 0; r < n; r++ {
						leaf := forest.leafCompact(ti, raw[r*cols:(r+1)*cols])
						off := int(forest.nodes[leaf].aux)
						dst := baseOut + r*outGroups
						for k := 0; k < nv; k++ {
							out[dst+k] += weight * forest.vectorValues[off+k]
						}
					}
				}
			} else {
				for r := 0; r < n; r++ {
					leaf := tree.predictLeafNode(raw[r*cols : (r+1)*cols])
					src := int(leaf) * tree.LeafVectorSize
					dst := baseOut + r*outGroups
					for k := 0; k < nv; k++ {
						out[dst+k] += weight * tree.LeafValues[src+k]
					}
				}
			}
			continue
		}
		gid := 0
		if outGroups > 1 {
			gid = int(m.TreeInfo[ti])
		}
		outStart := blockStart*outGroups + gid
		switch {
		case meta.lockstep && groups > 0:
			forest.accumulateLockstep(ti, keys, tail, cols, n, groups, out, outStart, outGroups, weight)
		case meta.compact:
			for r := 0; r < n; r++ {
				row := raw[r*cols : (r+1)*cols]
				leaf := forest.leafCompact(ti, row)
				out[outStart+r*outGroups] += weight * forest.leafValue(leaf)
			}
		default:
			for r := 0; r < n; r++ {
				row := raw[r*cols : (r+1)*cols]
				out[outStart+r*outGroups] += weight * tree.predictValue(row)
			}
		}
	}
}

// PredictRawCSR returns row-major raw margins for CSR input. `indptr` has
// rows+1 entries, `cols` and `vals` are the column indices and values, and
// absent entries are treated as missing (NaN), matching XGBoost's sparse
// predictor. The output slice must have room for rows*OutputGroups() values.
func (m *Model) PredictRawCSR(indptr, cols []int, vals []float32, rows, ncols int, out []float32, opt PredictOptions) error {
	if err := validateCSR(indptr, cols, vals, rows, ncols, m.numFeatures); err != nil {
		return err
	}
	need := rows * m.outputGroups
	if len(out) < need {
		return fmt.Errorf("output slice too short: need %d, got %d", need, len(out))
	}
	if rows == 0 {
		return nil
	}
	if opt.Workers < 0 {
		return fmt.Errorf("workers must be >= 0 (got %d)", opt.Workers)
	}

	if m.BoosterName == "gblinear" {
		if _, _, err := m.resolveTreeRange(opt); err != nil {
			return err
		}
		if err := m.initMargins(out, rows, opt.BaseMargin, m.outputGroups, true); err != nil {
			return err
		}
		// Densify one row at a time for the linear predictor.
		workers, err := resolveWorkers(opt.Workers, rows)
		if err != nil {
			return err
		}
		processRows := func(start, end int, sc *predictScratch) {
			row := sc.raw
			if cap(row) < m.numFeatures {
				row = make([]float32, m.numFeatures)
			} else {
				row = row[:m.numFeatures]
			}
			for r := start; r < end; r++ {
				for i := range row {
					row[i] = 0
				}
				for p := indptr[r+1] - 1; p >= indptr[r]; p-- {
					row[cols[p]] = vals[p]
				}
				outBase := r * m.outputGroups
				for g := 0; g < m.outputGroups; g++ {
					val := out[outBase+g] + m.Weights[m.numFeatures*m.outputGroups+g]
					for f := 0; f < m.numFeatures; f++ {
						v := row[f]
						if v != v {
							continue
						}
						val += v * m.Weights[f*m.outputGroups+g]
					}
					out[outBase+g] = val
				}
			}
			sc.raw = row
		}
		if workers <= 1 {
			sc := predictScratchPool.Get().(*predictScratch)
			defer predictScratchPool.Put(sc)
			processRows(0, rows, sc)
			return nil
		}
		parallelFor(workers, workers, func(ci int) {
			start := ci * rows / workers
			end := (ci + 1) * rows / workers
			if start >= end {
				return
			}
			sc := predictScratchPool.Get().(*predictScratch)
			defer predictScratchPool.Put(sc)
			processRows(start, end, sc)
		})
		return nil
	}

	treeBegin, treeEnd, err := m.resolveTreeRange(opt)
	if err != nil {
		return err
	}
	if err := m.initMargins(out, rows, opt.BaseMargin, m.outputGroups, false); err != nil {
		return err
	}
	m.accumulateCSR(indptr, cols, vals, rows, ncols, treeBegin, treeEnd, out, opt.Workers)
	return nil
}

func (m *Model) accumulateCSR(indptr, cols []int, vals []float32, rows, ncols, treeBegin, treeEnd int, out []float32, requestedWorkers int) {
	forest := m.compactForest()
	outGroups := m.outputGroups
	hasWeightDrop := len(m.WeightDrop) > 0
	workers, _ := resolveWorkers(requestedWorkers, rows)

	processBlock := func(start, n int, sc *predictScratch) {
		if ncols > maxDensifyCols {
			// Wide sparse rows: reuse one dense row buffer across the block and
			// reset only the touched columns after each row.
			row := sc.raw
			if cap(row) < ncols {
				row = make([]float32, ncols)
			} else {
				row = row[:ncols]
			}
			for i := range row {
				row[i] = float32(math.NaN())
			}
			for r := 0; r < n; r++ {
				grow := start + r
				// Reverse order so the first duplicate column wins,
				// matching the densified block path.
				for p := indptr[grow+1] - 1; p >= indptr[grow]; p-- {
					row[cols[p]] = vals[p]
				}
				m.accumulateRowTrees(forest, row, treeBegin, treeEnd,
					out[grow*outGroups:(grow+1)*outGroups], hasWeightDrop)
				for p := indptr[grow]; p < indptr[grow+1]; p++ {
					row[cols[p]] = float32(math.NaN())
				}
			}
			sc.raw = row
			return
		}
		need := n * ncols
		if cap(sc.raw) < need {
			sc.raw = make([]float32, need)
		} else {
			sc.raw = sc.raw[:need]
		}
		raw := sc.raw
		for i := range raw {
			raw[i] = float32(math.NaN())
		}
		for r := 0; r < n; r++ {
			grow := start + r
			// Reverse order so the first duplicate column wins.
			for p := indptr[grow+1] - 1; p >= indptr[grow]; p-- {
				raw[r*ncols+cols[p]] = vals[p]
			}
		}
		m.processRawBlock(forest, raw, start, n, ncols, treeBegin, treeEnd, out, sc, hasWeightDrop)
	}

	if workers <= 1 {
		sc := predictScratchPool.Get().(*predictScratch)
		defer predictScratchPool.Put(sc)
		for start := 0; start < rows; start += predictBlockRows {
			n := rows - start
			if n > predictBlockRows {
				n = predictBlockRows
			}
			processBlock(start, n, sc)
		}
		return
	}
	nBlocks := (rows + predictBlockRows - 1) / predictBlockRows
	parallelFor(nBlocks, workers, func(bi int) {
		sc := predictScratchPool.Get().(*predictScratch)
		defer predictScratchPool.Put(sc)
		start := bi * predictBlockRows
		n := rows - start
		if n > predictBlockRows {
			n = predictBlockRows
		}
		processBlock(start, n, sc)
	})
}

// Predict applies the objective transform (or returns raw margins when
// opt.OutputMargin is true). Output shape per row is
// TransformedOutputGroups() values (or OutputGroups() with OutputMargin):
//   - binary:logistic / reg:logistic: 1 positive-class probability
//   - multi:softprob: num_class probabilities per row
//   - multi:softmax: 1 class id per row when transformed (num_class raw values)
//   - vector-leaf multi-target / reg:normal: num_targets values per row
//
// out must have room for rows*TransformedOutputGroups() (or rows*OutputGroups()
// when OutputMargin is true).
func (m *Model) Predict(input []float32, rows, cols int, out []float32, opt PredictOptions) error {
	if err := validateDenseInput(rows, cols, m.numFeatures, len(input)); err != nil {
		return err
	}
	if opt.OutputMargin {
		return m.PredictRaw(input, rows, cols, out, opt)
	}
	transformedGroups := m.TransformedOutputGroups()
	need := rows * transformedGroups
	if len(out) < need {
		return fmt.Errorf("output slice too short: need %d, got %d", need, len(out))
	}
	if rows == 0 {
		return nil
	}
	if transformedGroups == m.outputGroups {
		// Common case (single output, logistic, softmax probabilities):
		// transform in place and avoid a temporary allocation.
		res := out[:need]
		if err := m.PredictRaw(input, rows, cols, res, opt); err != nil {
			return err
		}
		workers, err := resolveWorkers(opt.Workers, rows)
		if err != nil {
			return err
		}
		return m.Objective.transform(res, rows, res, workers)
	}
	needRaw := rows * m.outputGroups
	var raw []float32
	if needRaw <= maxPooledRawLen {
		var pooled *[]float32
		raw, pooled = getRawScratch(needRaw)
		defer putRawScratch(pooled)
	} else {
		raw = make([]float32, needRaw)
	}
	if err := m.PredictRaw(input, rows, cols, raw, opt); err != nil {
		return err
	}
	workers, err := resolveWorkers(opt.Workers, rows)
	if err != nil {
		return err
	}
	return m.Objective.transform(raw, rows, out[:need], workers)
}

// PredictOne predicts a single dense row into caller-provided out. It is the
// recommended zero-allocation entry point for online rows=1 inference: once
// the process-wide scratch pools are warm, no internal slices are allocated
// for the common single-output binary/regression path. len(input) must equal
// NumFeatures(); out must have room for TransformedOutputGroups() values (or
// OutputGroups() when opt.OutputMargin is true).
func (m *Model) PredictOne(input, out []float32, opt PredictOptions) error {
	return m.Predict(input, 1, m.numFeatures, out, opt)
}

// PredictCSR applies the objective transform to CSR input (or returns raw
// margins with opt.OutputMargin). Absent entries are treated as missing.
func (m *Model) PredictCSR(indptr, cols []int, vals []float32, rows, ncols int, out []float32, opt PredictOptions) error {
	if err := validateCSR(indptr, cols, vals, rows, ncols, m.numFeatures); err != nil {
		return err
	}
	if opt.OutputMargin {
		return m.PredictRawCSR(indptr, cols, vals, rows, ncols, out, opt)
	}
	transformedGroups := m.TransformedOutputGroups()
	need := rows * transformedGroups
	if len(out) < need {
		return fmt.Errorf("output slice too short: need %d, got %d", need, len(out))
	}
	if rows == 0 {
		return nil
	}
	if transformedGroups == m.outputGroups {
		res := out[:need]
		if err := m.PredictRawCSR(indptr, cols, vals, rows, ncols, res, opt); err != nil {
			return err
		}
		workers, err := resolveWorkers(opt.Workers, rows)
		if err != nil {
			return err
		}
		return m.Objective.transform(res, rows, res, workers)
	}
	needRaw := rows * m.outputGroups
	var raw []float32
	if needRaw <= maxPooledRawLen {
		var pooled *[]float32
		raw, pooled = getRawScratch(needRaw)
		defer putRawScratch(pooled)
	} else {
		raw = make([]float32, needRaw)
	}
	if err := m.PredictRawCSR(indptr, cols, vals, rows, ncols, raw, opt); err != nil {
		return err
	}
	workers, err := resolveWorkers(opt.Workers, rows)
	if err != nil {
		return err
	}
	return m.Objective.transform(raw, rows, out[:need], workers)
}

// PredictSingleOutput is a convenience method for single-output models
// (binary classification or regression). It returns one value per row.
func (m *Model) PredictSingleOutput(input []float32, rows, cols int) ([]float32, error) {
	if m.outputGroups != 1 || m.TransformedOutputGroups() != 1 {
		return nil, fmt.Errorf("model is not single-output (output_groups=%d transformed=%d)",
			m.outputGroups, m.TransformedOutputGroups())
	}
	if rows < 0 {
		return nil, fmt.Errorf("rows must be >= 0 (got %d)", rows)
	}
	out := make([]float32, rows)
	if err := m.Predict(input, rows, cols, out, PredictOptions{}); err != nil {
		return nil, err
	}
	return out, nil
}

// PredictLeafIndices writes the leaf node id for each row and tree, in
// row-major order [row][tree]. The output must hold rows*len(Trees) values.
// Like Predict it applies the model's default iteration range (best_iteration
// when present); use PredictLeafIndicesWithOptions with AllIterations to force
// all trees.
func (m *Model) PredictLeafIndices(input []float32, rows, cols int, out []float32) error {
	return m.PredictLeafIndicesWithOptions(input, rows, cols, out, PredictOptions{})
}

// PredictLeafIndicesWithOptions is PredictLeafIndices with iteration-range
// control. The output is row-major [row][tree] for trees in the selected
// iteration range.
func (m *Model) PredictLeafIndicesWithOptions(input []float32, rows, cols int, out []float32, opt PredictOptions) error {
	if m.BoosterName == "gblinear" {
		return fmt.Errorf("gblinear does not support leaf prediction")
	}
	if err := validateDenseInput(rows, cols, m.numFeatures, len(input)); err != nil {
		return err
	}
	if opt.Workers < 0 {
		return fmt.Errorf("workers must be >= 0 (got %d)", opt.Workers)
	}
	treeBegin, treeEnd, err := m.resolveTreeRange(opt)
	if err != nil {
		return err
	}
	nTrees := treeEnd - treeBegin
	need := rows * nTrees
	if len(out) < need {
		return fmt.Errorf("output slice too short: need %d, got %d", need, len(out))
	}
	if rows == 0 {
		return nil
	}
	forest := m.compactForest()
	forest.ensureOrigIDs(m.Trees)
	if rows < compactLanes {
		for r := 0; r < rows; r++ {
			row := input[r*cols : (r+1)*cols]
			base := r * nTrees
			for ti := treeBegin; ti < treeEnd; ti++ {
				meta := forest.trees[ti]
				if meta.compact {
					leaf := forest.leafCompact(ti, row)
					out[base+(ti-treeBegin)] = float32(forest.origID[leaf])
				} else {
					_, leaf := m.Trees[ti].predict(row)
					out[base+(ti-treeBegin)] = float32(leaf)
				}
			}
		}
		return nil
	}

	processBlock := func(start, n int, sc *predictScratch) {
		raw := input[start*cols : (start+n)*cols]
		groups := n / compactLanes
		sc.keys = fillDenseKeys(sc.keys, raw, cols, groups)
		keys := sc.keys
		tail := raw[groups*compactLanes*cols:]
		for ti := treeBegin; ti < treeEnd; ti++ {
			local := ti - treeBegin
			meta := forest.trees[ti]
			if meta.compact {
				forest.compactLeafIDs(ti, keys, tail, cols, n, groups, out, start*nTrees+local, nTrees)
				continue
			}
			tree := m.Trees[ti]
			for r := 0; r < n; r++ {
				row := raw[r*cols : (r+1)*cols]
				_, leaf := tree.predict(row)
				out[(start+r)*nTrees+local] = float32(leaf)
			}
		}
	}

	workers, _ := resolveWorkers(opt.Workers, rows)
	if workers <= 1 {
		sc := predictScratchPool.Get().(*predictScratch)
		defer predictScratchPool.Put(sc)
		for start := 0; start < rows; start += predictBlockRows {
			n := rows - start
			if n > predictBlockRows {
				n = predictBlockRows
			}
			processBlock(start, n, sc)
		}
		return nil
	}
	nBlocks := (rows + predictBlockRows - 1) / predictBlockRows
	parallelFor(nBlocks, workers, func(bi int) {
		sc := predictScratchPool.Get().(*predictScratch)
		defer predictScratchPool.Put(sc)
		start := bi * predictBlockRows
		n := rows - start
		if n > predictBlockRows {
			n = predictBlockRows
		}
		processBlock(start, n, sc)
	})
	return nil
}

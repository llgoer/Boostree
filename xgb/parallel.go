package xgb

import (
	"runtime"
	"sync"
)

// Lightweight process-wide worker pool used by prediction, SHAP and objective
// transforms. Reusing goroutines removes per-call goroutine and closure
// churn on high-QPS serving paths while keeping the public API unchanged.
type poolJob struct {
	run        func(start, end int)
	start, end int
	wg         *sync.WaitGroup
}

var (
	poolOnce sync.Once
	poolJobs chan poolJob
)

func initWorkerPool() {
	n := runtime.GOMAXPROCS(0)
	if n < 1 {
		n = 1
	}
	poolJobs = make(chan poolJob, n*4)
	for i := 0; i < n; i++ {
		go func() {
			for job := range poolJobs {
				job.run(job.start, job.end)
				job.wg.Done()
			}
		}()
	}
}

// parallelFor invokes fn(i) for i in [0, n), splitting work across at most
// workers concurrent jobs. When workers <= 1 or n <= 1 it runs inline.
func parallelFor(n, workers int, fn func(int)) {
	if n <= 0 {
		return
	}
	if workers > n {
		workers = n
	}
	if workers <= 1 || n == 1 {
		for i := 0; i < n; i++ {
			fn(i)
		}
		return
	}
	poolOnce.Do(initWorkerPool)
	run := func(start, end int) {
		for i := start; i < end; i++ {
			fn(i)
		}
	}
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		start := w * n / workers
		end := (w + 1) * n / workers
		if start >= end {
			continue
		}
		wg.Add(1)
		poolJobs <- poolJob{run: run, start: start, end: end, wg: &wg}
	}
	wg.Wait()
}

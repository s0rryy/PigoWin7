package compat

import (
	"errors"
	"flag"
	"runtime"
	"sync"
)

// AsType is errors.AsType from Go 1.25.
func AsType[T error](err error) (T, bool) {
	var target T
	if errors.As(err, &target) {
		return target, true
	}
	return target, false
}

// Testing is testing.Testing from Go 1.21.
func Testing() bool {
	return flag.Lookup("test.v") != nil
}

// SetDefaultGOMAXPROCS is runtime.SetDefaultGOMAXPROCS from Go 1.25. Go 1.20
// has no separate default, so an empty call restores the CPU count.
func SetDefaultGOMAXPROCS(procs ...int) int {
	n := runtime.NumCPU()
	if len(procs) > 0 {
		n = procs[0]
	}
	return runtime.GOMAXPROCS(n)
}

// Go is sync.WaitGroup.Go from Go 1.25.
func Go(wg *sync.WaitGroup, f func()) {
	wg.Add(1)
	go func() {
		defer wg.Done()
		f()
	}()
}

// GoFunc returns the method value that Go 1.25's sync.WaitGroup.Go would give.
func GoFunc(wg *sync.WaitGroup) func(func()) {
	return func(f func()) { Go(wg, f) }
}

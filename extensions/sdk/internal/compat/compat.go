// Package compat backports the Go 1.21+ standard library helpers used by the
// extension SDK so it builds with Go 1.20. It is a copy of the helpers in the
// root internal/compat package; the SDK module cannot import that package
// because it must remain usable outside the PiG module.
package compat

import (
	"context"
	"reflect"
	"sync"
)

// OnceFunc is sync.OnceFunc from Go 1.21.
func OnceFunc(f func()) func() {
	var once sync.Once
	return func() { once.Do(f) }
}

// OnceValue is sync.OnceValue from Go 1.21.
func OnceValue[T any](f func() T) func() T {
	var once sync.Once
	var value T
	return func() T {
		once.Do(func() { value = f() })
		return value
	}
}

// OnceValues is sync.OnceValues from Go 1.21.
func OnceValues[T1, T2 any](f func() (T1, T2)) func() (T1, T2) {
	var once sync.Once
	var v1 T1
	var v2 T2
	return func() (T1, T2) {
		once.Do(func() { v1, v2 = f() })
		return v1, v2
	}
}

// AfterFunc is context.AfterFunc from Go 1.21.
func AfterFunc(ctx context.Context, f func()) (stop func() bool) {
	var mu sync.Mutex
	done := make(chan struct{})
	stopped := false
	started := false
	go func() {
		select {
		case <-ctx.Done():
			mu.Lock()
			if stopped {
				mu.Unlock()
				return
			}
			started = true
			mu.Unlock()
			f()
		case <-done:
		}
	}()
	return func() bool {
		mu.Lock()
		defer mu.Unlock()
		if stopped || started {
			return false
		}
		stopped = true
		close(done)
		return true
	}
}

// Ordered is cmp.Ordered without a dependency on the cmp shim.
type Ordered interface {
	~int | ~int8 | ~int16 | ~int32 | ~int64 |
		~uint | ~uint8 | ~uint16 | ~uint32 | ~uint64 | ~uintptr |
		~float32 | ~float64 | ~string
}

// Min is the Go 1.21 min builtin for one or more operands of one ordered type.
func Min[T Ordered](first T, rest ...T) T {
	value := first
	for _, v := range rest {
		if v < value {
			value = v
		}
	}
	return value
}

// Max is the Go 1.21 max builtin for one or more operands of one ordered type.
func Max[T Ordered](first T, rest ...T) T {
	value := first
	for _, v := range rest {
		if v > value {
			value = v
		}
	}
	return value
}

// Clear is the Go 1.21 clear builtin for maps and slices.
func Clear[T any](value T) {
	rv := reflect.ValueOf(value)
	switch rv.Kind() {
	case reflect.Map:
		for _, key := range rv.MapKeys() {
			rv.SetMapIndex(key, reflect.Value{})
		}
	case reflect.Slice:
		zero := reflect.Zero(rv.Type().Elem())
		for i := 0; i < rv.Len(); i++ {
			rv.Index(i).Set(zero)
		}
	}
}

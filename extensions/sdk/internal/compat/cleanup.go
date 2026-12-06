package compat

import (
	"reflect"
	"runtime"
	"sync"
)

// Cleanup mirrors runtime.Cleanup from Go 1.24.
type Cleanup struct {
	stop func() bool
}

// Stop reports whether it prevented the cleanup from running.
func (c Cleanup) Stop() bool {
	if c.stop == nil {
		return false
	}
	return c.stop()
}

type cleanupItem struct {
	fn      func()
	stopped bool
}

type cleanupEntry struct {
	items []*cleanupItem
}

var (
	cleanupMu    sync.Mutex
	cleanupTable = map[uintptr]*cleanupEntry{}
)

// AddCleanup is runtime.AddCleanup from Go 1.24 for pointer objects.
func AddCleanup[T, S any](ptr *T, cleanup func(S), arg S) Cleanup {
	if ptr == nil {
		panic("compat.AddCleanup: nil pointer")
	}
	item := &cleanupItem{fn: func() { cleanup(arg) }}
	key := reflect.ValueOf(ptr).Pointer()
	cleanupMu.Lock()
	entry := cleanupTable[key]
	if entry == nil {
		entry = &cleanupEntry{}
		cleanupTable[key] = entry
		runtime.SetFinalizer(ptr, func(*T) { runCleanups(key) })
	}
	entry.items = append(entry.items, item)
	cleanupMu.Unlock()
	return Cleanup{stop: func() bool {
		cleanupMu.Lock()
		defer cleanupMu.Unlock()
		if item.stopped {
			return false
		}
		item.stopped = true
		return true
	}}
}

func runCleanups(key uintptr) {
	cleanupMu.Lock()
	entry := cleanupTable[key]
	delete(cleanupTable, key)
	cleanupMu.Unlock()
	if entry == nil {
		return
	}
	for _, item := range entry.items {
		if !item.stopped {
			item.fn()
		}
	}
}

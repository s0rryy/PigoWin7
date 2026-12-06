// Copyright 2024 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package weak

import (
	"reflect"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"
)

// Before Go 1.24 the garbage collector has no notion of a weak pointer, so
// this package attaches one finalizer to every allocation that a weak pointer
// or a cleanup refers to. Every caller, weak.Make and the AddCleanup and
// RegisterCleanup entry points alike, goes through register, so an object
// never receives a second finalizer from this package.
//
// A finalizer makes the object survive one extra collection and runs after
// the collector decided the object is unreachable. That is later than a real
// weak pointer clears, which the standard library does while marking.

// object is the state shared by every weak pointer and cleanup that refers to
// one allocation. registry keys it by the allocation's base address.
type object struct {
	mu       sync.RWMutex
	dead     bool
	entries  map[uintptr]*entry
	cleanups []*cleanup
}

var registry = struct {
	sync.Mutex
	objects map[uintptr]*object
}{objects: make(map[uintptr]*object)}

// entry is the identity of a weak pointer. Two Make calls on the same address
// return the same entry, so their Pointer values compare equal. An entry stays
// valid after its object dies, when it reports nil.
type entry struct {
	object *object
	addr   uintptr
}

// cleanup is one registered cleanup function.
type cleanup struct {
	fn    func()
	state int32 // 0 pending, 1 running or run, 2 stopped
}

func (c *cleanup) run() {
	if atomic.CompareAndSwapInt32(&c.state, 0, 1) {
		fn := c.fn
		c.fn = nil
		fn()
	}
}

func (c *cleanup) stop() bool {
	if atomic.CompareAndSwapInt32(&c.state, 0, 2) {
		c.fn = nil
		return true
	}
	return false
}

// register attaches addr to the registry and returns the entry that gives it
// its identity. A non-nil c is queued to run when the allocation dies.
func register(addr uintptr, c *cleanup) *entry {
	base, _, _ := runtimeFindObject(addr, 0, 0)
	key := base
	if key == 0 {
		// Not a heap object: a global, a stack slot, or memory the runtime
		// does not manage. It cannot be collected, so it gets no finalizer
		// and its weak pointers stay valid forever.
		key = addr
	}

	registry.Lock()
	defer registry.Unlock()
	obj := registry.objects[key]
	if obj == nil {
		obj = &object{entries: make(map[uintptr]*entry)}
		registry.objects[key] = obj
		if base != 0 {
			// SetFinalizer insists on the base of the allocation, but weak
			// pointers may name any offset in it. Passing a *byte at the base
			// gives the finalizer a type that is always legal to name.
			runtime.SetFinalizer((*byte)(unsafe.Pointer(base)), finalizeObject)
		}
	}
	if c != nil {
		obj.cleanups = append(obj.cleanups, c)
	}
	e := obj.entries[addr]
	if e == nil {
		e = &entry{object: obj, addr: addr}
		obj.entries[addr] = e
	}
	return e
}

// finalizeObject runs when the collector finds the base of an allocation
// unreachable. It clears every weak pointer to the allocation and queues its
// cleanups.
func finalizeObject(b *byte) {
	base := uintptr(unsafe.Pointer(b))

	// The registry lock covers entries and cleanups, the same lock register
	// takes for them. A load that races with this finalizer sees a consistent
	// list and then either finds the object gone or sees it dead below.
	registry.Lock()
	obj := registry.objects[base]
	delete(registry.objects, base)
	var cleanups []*cleanup
	if obj != nil {
		obj.entries = nil
		cleanups = obj.cleanups
		obj.cleanups = nil
	}
	registry.Unlock()
	if obj == nil {
		return
	}

	obj.mu.Lock()
	obj.dead = true
	obj.mu.Unlock()

	// runtime.AddCleanup runs independent cleanups concurrently and warns
	// that a slow one should start its own goroutine. Match that so one slow
	// cleanup cannot stall every finalizer in the program.
	for _, c := range cleanups {
		go c.run()
	}
}

// Cleanup is a registered cleanup function, like runtime.Cleanup.
type Cleanup struct {
	c *cleanup
}

// Stop reports whether it prevented the cleanup from running. It returns false
// if the cleanup already ran or was already stopped.
func (c Cleanup) Stop() bool {
	if c.c == nil {
		return false
	}
	return c.c.stop()
}

// AddCleanup attaches a cleanup function to ptr, like runtime.AddCleanup. Some
// time after ptr is no longer reachable, cleanup(arg) runs in a new goroutine.
// Multiple cleanups may be attached to the same pointer or to different
// pointers within the same allocation, and all of them share the one finalizer
// that weak.Make also uses for that allocation.
//
// The shutdown ordering differs from runtime.AddCleanup when the object also
// has a finalizer set through runtime.SetFinalizer: this package owns the
// object's single finalizer slot, so a finalizer that was already set is
// replaced. An object whose finalizer was set before it entered this registry
// therefore loses it.
func AddCleanup[T, S any](ptr *T, fn func(S), arg S) Cleanup {
	ptr = escape(ptr)
	if ptr == nil {
		panic("runtime.AddCleanup: ptr is nil")
	}
	if sameObject(unsafe.Pointer(ptr), any(arg)) {
		panic("runtime.AddCleanup: ptr is equal to arg, cleanup will never run")
	}
	c := &cleanup{fn: func() { fn(arg) }}
	register(uintptr(unsafe.Pointer(ptr)), c)
	runtime.KeepAlive(ptr)
	return Cleanup{c}
}

// RegisterCleanup is AddCleanup for code that cannot name the pointer's type,
// such as the root module's compat.AddCleanup before Go 1.24. ptr must be a
// non-nil pointer. The returned stop function reports whether it prevented f
// from running.
func RegisterCleanup(ptr any, f func()) (stop func() bool) {
	if ptr == nil {
		panic("weak.RegisterCleanup: nil pointer")
	}
	v := reflect.ValueOf(ptr)
	if v.Kind() != reflect.Pointer || v.IsNil() {
		panic("weak.RegisterCleanup: not a non-nil pointer")
	}
	if f == nil {
		panic("weak.RegisterCleanup: nil function")
	}
	c := &cleanup{fn: f}
	register(v.Pointer(), c)
	runtime.KeepAlive(ptr)
	return c.stop
}

// sameObject reports whether arg is a pointer whose address is exactly p, the
// case runtime.AddCleanup rejects because the argument would keep the object
// alive.
func sameObject(p unsafe.Pointer, arg any) bool {
	v := reflect.ValueOf(arg)
	switch v.Kind() {
	case reflect.Pointer, reflect.UnsafePointer:
		return unsafe.Pointer(v.Pointer()) == p
	}
	return false
}

// runtimeFindObject returns the base of the allocation containing p, or 0
// when p is not in a heap allocation. The standard library uses it the same
// way in runtime.SetFinalizer and runtime.AddCleanup. The *mspan result is
// unused and only typed as unsafe.Pointer to avoid depending on runtime
// internals.
//
//go:linkname runtimeFindObject runtime.findObject
func runtimeFindObject(p, refBase, refOff uintptr) (base uintptr, span unsafe.Pointer, objIndex uintptr)

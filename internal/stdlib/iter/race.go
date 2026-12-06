// Copyright 2023 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package iter

import "unsafe"

// The standard library implementation annotates the handoff between an
// iterator and its consumer using internal/race, which is not importable
// outside the standard library. These no-ops match non-race standard
// library builds; the goroutine handoff in iter.go is synchronized by
// channels.
func raceAcquire(addr unsafe.Pointer) {}

func raceRelease(addr unsafe.Pointer) {}

func raceWrite(addr unsafe.Pointer) {}

// Copyright 2024 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

/*
Package weak provides ways to safely reference memory weakly,
that is, without preventing its reclamation.

This is a Go 1.20 backport of the standard library package. The runtime has no
weak pointers before Go 1.24, so every allocation that something refers to
weakly gets one runtime finalizer. That finalizer marks the weak pointers nil
and runs the cleanups registered for the allocation. Because a finalizer runs
in its own goroutine after a collection, a weak pointer may stay non-nil for one
scheduler delay after its referent became unreachable; the standard library
clears it during the collection itself.
*/
package weak

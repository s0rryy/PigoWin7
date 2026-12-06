// Copyright 2024 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Package fips140 provides information about the FIPS 140-3 Go Cryptographic
// Module and FIPS 140-3 mode.
//
// This is a compile-compatibility shim for Go 1.20, which has no FIPS 140-3
// module. It reports the behavior of a Go 1.20 program: FIPS 140-3 mode is
// never on and no approved-operations accounting exists. It does not provide
// FIPS 140-3 certification.
//
// For more details, see the [FIPS 140-3 documentation].
//
// [FIPS 140-3 documentation]: https://go.dev/doc/security/fips140
package fips140

// Enabled reports whether the cryptography libraries are operating in FIPS
// 140-3 mode.
//
// A Go 1.20 program never is, so this always returns false.
func Enabled() bool {
	return false
}

// Version returns the FIPS 140-3 Go Cryptographic Module version (such as
// "v1.0.0"), as referenced in the Security Policy for the module, if building
// against a frozen module with GOFIPS140. Otherwise, it returns "latest".
//
// Go 1.20 has no frozen module, so this always returns "latest".
func Version() string {
	return "latest"
}

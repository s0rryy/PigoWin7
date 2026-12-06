// Go 1.20 compatibility helpers for jsontext.
//
// This file is not part of the upstream Go source. It provides equivalents
// for standard library APIs that were added after Go 1.20.
// Licensed under the BSD-style license in the LICENSE file.

package jsontext

import "bytes"

// available reports how many bytes can be written to b without growing it.
// It matches bytes.Buffer.Available, which was added in Go 1.21.
func available(b *bytes.Buffer) int {
	buf := b.Bytes()
	return cap(buf) - len(buf)
}

// availableBuffer returns an empty buffer with available(b) capacity that
// aliases the unused tail of b's internal buffer. It matches
// bytes.Buffer.AvailableBuffer, which was added in Go 1.21.
func availableBuffer(b *bytes.Buffer) []byte {
	buf := b.Bytes()
	return buf[len(buf):]
}

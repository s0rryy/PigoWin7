package compat

import "bytes"

// AvailableBuffer is bytes.Buffer.AvailableBuffer from Go 1.21. Go 1.20's
// buffer exposes no spare capacity, so callers append into a fresh slice.
func AvailableBuffer(*bytes.Buffer) []byte { return nil }

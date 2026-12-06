package json

import (
	"bytes"
	"encoding/base64"
	"reflect"
)

// typeAssert is reflect.TypeAssert from Go 1.25.
func typeAssert[T any](v reflect.Value) (T, bool) {
	var zero T
	if !v.IsValid() || !v.CanInterface() {
		return zero, false
	}
	typed, ok := v.Interface().(T)
	if !ok {
		return zero, false
	}
	return typed, true
}

// overflowInt is reflect.Type.OverflowInt from Go 1.25.
func overflowInt(t reflect.Type, n int64) bool {
	return reflect.New(t).Elem().OverflowInt(n)
}

// overflowUint is reflect.Type.OverflowUint from Go 1.25.
func overflowUint(t reflect.Type, n uint64) bool {
	return reflect.New(t).Elem().OverflowUint(n)
}

// appendBase64 is base64.Encoding.AppendEncode from Go 1.22.
func appendBase64(dst, src []byte) []byte {
	n := base64.StdEncoding.EncodedLen(len(src))
	dst = append(dst, make([]byte, n)...)
	base64.StdEncoding.Encode(dst[len(dst)-n:], src)
	return dst
}

// availableBuffer is bytes.Buffer.AvailableBuffer from Go 1.21. The Go 1.20
// buffer exposes no spare capacity, so callers append into a fresh slice.
func availableBuffer(*bytes.Buffer) []byte { return nil }

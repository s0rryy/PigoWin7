// Go 1.20 compatibility helpers for encoding/json/v2.
//
// This file is not part of the upstream Go source. It provides equivalents
// for standard library APIs that were added after Go 1.20.
// Licensed under the BSD-style license in the LICENSE file.

package json

import (
	"encoding/base32"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
	"reflect"
	"sync"
)

// typeFor is a local equivalent of reflect.TypeFor, which was added in Go 1.22.
func typeFor[T any]() reflect.Type {
	return reflect.TypeOf((*T)(nil)).Elem()
}

// typeAssert is a local equivalent of reflect.TypeAssert, which was added in
// Go 1.25, for the cases where T is a type parameter and a direct type
// assertion is not permitted. It reports whether v is assignable to T.
func typeAssert[T any](v reflect.Value) (T, bool) {
	var zero T
	out := reflect.ValueOf(&zero).Elem()
	if !v.IsValid() || !v.Type().AssignableTo(out.Type()) {
		return zero, false
	}
	out.Set(v)
	return zero, true
}

// textAppender mirrors encoding.TextAppender, which was added in Go 1.24.
type textAppender interface {
	AppendText(b []byte) ([]byte, error)
}

// errUnsupported mirrors errors.ErrUnsupported, which was added in Go 1.21.
var errUnsupported = errors.New("unsupported operation")

// onceValue is a local equivalent of sync.OnceValue, which was added in Go 1.21.
func onceValue[T any](f func() T) func() T {
	var once sync.Once
	var v T
	return func() T {
		once.Do(func() { v = f() })
		return v
	}
}

// hexAppendEncode is a local equivalent of hex.AppendEncode (Go 1.22).
func hexAppendEncode(dst, src []byte) []byte {
	n := hex.EncodedLen(len(src))
	dst = slices.Grow(dst, n)
	hex.Encode(dst[len(dst):][:n], src)
	return dst[:len(dst)+n]
}

// hexAppendDecode is a local equivalent of hex.AppendDecode (Go 1.22).
func hexAppendDecode(dst, src []byte) ([]byte, error) {
	n := hex.DecodedLen(len(src))
	dst = slices.Grow(dst, n)
	n, err := hex.Decode(dst[len(dst):][:n], src)
	return dst[:len(dst)+n], err
}

// base32.Encoding.AppendEncode and AppendDecode were added in Go 1.22.
func appendBase32Encode(enc *base32.Encoding, dst, src []byte) []byte {
	n := enc.EncodedLen(len(src))
	dst = slices.Grow(dst, n)
	enc.Encode(dst[len(dst):][:n], src)
	return dst[:len(dst)+n]
}

func appendBase32Decode(enc *base32.Encoding, dst, src []byte) ([]byte, error) {
	n := enc.DecodedLen(len(src))
	dst = slices.Grow(dst, n)
	n, err := enc.Decode(dst[len(dst):][:n], src)
	return dst[:len(dst)+n], err
}

// base64.Encoding.AppendEncode and AppendDecode were added in Go 1.22.
func appendBase64Encode(enc *base64.Encoding, dst, src []byte) []byte {
	n := enc.EncodedLen(len(src))
	dst = slices.Grow(dst, n)
	enc.Encode(dst[len(dst):][:n], src)
	return dst[:len(dst)+n]
}

func appendBase64Decode(enc *base64.Encoding, dst, src []byte) ([]byte, error) {
	n := enc.DecodedLen(len(src))
	dst = slices.Grow(dst, n)
	n, err := enc.Decode(dst[len(dst):][:n], src)
	return dst[:len(dst)+n], err
}

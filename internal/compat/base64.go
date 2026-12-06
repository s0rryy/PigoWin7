package compat

import "encoding/base64"

// AppendBase64 is (*base64.Encoding).AppendEncode from Go 1.22 for the
// standard alphabet.
func AppendBase64(dst, src []byte) []byte {
	n := base64.StdEncoding.EncodedLen(len(src))
	dst = append(dst, make([]byte, n)...)
	base64.StdEncoding.Encode(dst[len(dst)-n:], src)
	return dst
}

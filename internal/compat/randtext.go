package compat

import (
	"crypto/rand"
	"encoding/base32"
)

// RandText is crypto/rand.Text from Go 1.24: 128 random bits as unpadded
// base32.
func RandText() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		panic(err)
	}
	return base32.StdEncoding.WithPadding(base32.NoPadding).EncodeToString(b[:])
}

package sdk

import (
	"crypto/rand"
	"encoding/base32"
	"sync"
)

// wgGo is sync.WaitGroup.Go from Go 1.25.
func wgGo(wg *sync.WaitGroup, f func()) {
	wg.Add(1)
	go func() {
		defer wg.Done()
		f()
	}()
}

// utf16RuneLen is unicode/utf16.RuneLen from Go 1.21.
func utf16RuneLen(r rune) int {
	if r < 0x10000 {
		return 1
	}
	return 2
}

// randText is crypto/rand.Text from Go 1.24: 128 random bits as unpadded
// base32.
func randText() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		panic(err)
	}
	return base32.StdEncoding.WithPadding(base32.NoPadding).EncodeToString(b[:])
}

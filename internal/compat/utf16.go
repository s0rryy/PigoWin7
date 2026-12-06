package compat

// UTF16RuneLen is unicode/utf16.RuneLen from Go 1.21: the number of UTF-16
// code units needed by r.
func UTF16RuneLen(r rune) int {
	if r < 0x10000 {
		return 1
	}
	return 2
}

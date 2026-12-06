package compat

import "bytes"

// Lines is bytes.Lines from Go 1.24: it splits s after each newline and
// yields each line including its newline, when present.
func Lines(s []byte) [][]byte {
	var out [][]byte
	for len(s) > 0 {
		var line []byte
		if i := bytes.IndexByte(s, '\n'); i >= 0 {
			line, s = s[:i+1], s[i+1:]
		} else {
			line, s = s, nil
		}
		out = append(out, line[:len(line):len(line)])
	}
	return out
}

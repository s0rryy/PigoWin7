package compat

import "strings"

// StringLines is strings.Lines from Go 1.24: it splits s after each newline
// and yields each line including its newline, when present.
func StringLines(s string) []string {
	var out []string
	for len(s) > 0 {
		var line string
		if i := strings.IndexByte(s, '\n'); i >= 0 {
			line, s = s[:i+1], s[i+1:]
		} else {
			line, s = s, ""
		}
		out = append(out, line)
	}
	return out
}

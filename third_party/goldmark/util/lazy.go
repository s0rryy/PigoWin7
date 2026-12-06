package util

import (
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"regexp"
)

// lazyRegexp returns a function that compiles expr on its first call.
func lazyRegexp(expr string) func() *regexp.Regexp {
	return compat.OnceValue(func() *regexp.Regexp { return regexp.MustCompile(expr) })
}

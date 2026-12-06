package compat

import "os"

// CrashOptions mirrors runtime/debug.CrashOptions from Go 1.25.
type CrashOptions struct{}

// SetCrashOutput is runtime/debug.SetCrashOutput from Go 1.25. Go 1.20 has
// no crash-output descriptor, so this leaves crashes on stderr.
func SetCrashOutput(*os.File, CrashOptions) error { return nil }

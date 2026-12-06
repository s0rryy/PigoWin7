package ai

// firstNonEmptyString returns the first value that is not blank after trimming.
func firstNonEmptyString(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}

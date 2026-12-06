package kitwire

// ptr backs the Go 1.26 new(expr) form with an ordinary generic helper.
func ptr[T any](value T) *T {
	return &value
}

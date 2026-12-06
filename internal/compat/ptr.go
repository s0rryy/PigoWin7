package compat

// Ptr returns a pointer to value, backing the Go 1.26 new(expr) form.
func Ptr[T any](value T) *T {
	return &value
}

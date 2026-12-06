package sdk

import "errors"

// asType is errors.AsType from Go 1.25.
func asType[T error](err error) (T, bool) {
	var target T
	if errors.As(err, &target) {
		return target, true
	}
	return target, false
}

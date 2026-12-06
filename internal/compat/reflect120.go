package compat

import "reflect"

// TypeFields is reflect.Type.Fields from Go 1.26.
func TypeFields(t reflect.Type) []reflect.StructField {
	fields := make([]reflect.StructField, t.NumField())
	for i := range fields {
		fields[i] = t.Field(i)
	}
	return fields
}

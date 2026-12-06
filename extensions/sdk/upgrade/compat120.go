package upgrade

import (
	"errors"
	"go/ast"
	"go/types"
)

// unparen is ast.Unparen from Go 1.22.
func unparen(expr ast.Expr) ast.Expr {
	for {
		paren, ok := expr.(*ast.ParenExpr)
		if !ok {
			return expr
		}
		expr = paren.X
	}
}

// signatureOf is (*types.Func).Signature from Go 1.23.
func signatureOf(fn *types.Func) *types.Signature {
	return fn.Type().(*types.Signature)
}

// unalias is types.Unalias from Go 1.22. Go 1.20 resolves aliases in the type
// checker, so the type already is its target.
func unalias(t types.Type) types.Type {
	return t
}

// asType is errors.AsType from Go 1.25.
func asType[T error](err error) (T, bool) {
	var target T
	if errors.As(err, &target) {
		return target, true
	}
	return target, false
}

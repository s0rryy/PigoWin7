//go:build windows

// Package wintoken reads the current process token safely on Windows 7.
package wintoken

import "golang.org/x/sys/windows"

// CurrentUser returns the current process token's user. Windows 7 rejects the
// GetCurrentProcessToken pseudo-handle with "The handle is invalid", so open
// the process token directly when the pseudo-handle fails.
func CurrentUser() (*windows.Tokenuser, error) {
	user, err := windows.GetCurrentProcessToken().GetTokenUser()
	if err == nil {
		return user, nil
	}
	var token windows.Token
	if openErr := windows.OpenProcessToken(windows.CurrentProcess(), windows.TOKEN_QUERY, &token); openErr != nil {
		return nil, err
	}
	defer func() { _ = token.Close() }()
	return token.GetTokenUser()
}

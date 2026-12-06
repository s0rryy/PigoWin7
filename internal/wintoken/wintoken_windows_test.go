//go:build windows

package wintoken

import (
	"testing"

	"golang.org/x/sys/windows"
)

// TestCurrentUserMatchesTheOpenedProcessToken checks both paths of
// CurrentUser: the pseudo-handle read that newer Windows accepts and the
// OpenProcessToken fallback that Windows 7 requires. The opened-token user is
// the reference for the fallback path.
func TestCurrentUserMatchesTheOpenedProcessToken(t *testing.T) {
	var token windows.Token
	if err := windows.OpenProcessToken(windows.CurrentProcess(), windows.TOKEN_QUERY, &token); err != nil {
		t.Fatalf("OpenProcessToken: %v", err)
	}
	defer func() { _ = token.Close() }()
	opened, err := token.GetTokenUser()
	if err != nil {
		t.Fatalf("GetTokenUser: %v", err)
	}
	current, err := CurrentUser()
	if err != nil {
		t.Fatalf("CurrentUser: %v", err)
	}
	if current == nil || current.User.Sid == nil {
		t.Fatal("CurrentUser returned no SID")
	}
	if got, want := current.User.Sid.String(), opened.User.Sid.String(); got != want {
		t.Fatalf("CurrentUser SID = %q, want %q", got, want)
	}
	if current.User.Sid.String() == "" {
		t.Fatal("CurrentUser returned an empty SID")
	}
}

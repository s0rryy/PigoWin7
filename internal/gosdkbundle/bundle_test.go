package gosdkbundle

import (
	"go/parser"
	"go/token"
	"strconv"
	"strings"
	"testing"

	"github.com/MichaelKinsy/PiG/internal/sdkpack"
	"github.com/MichaelKinsy/PiG/internal/zstdblob"
)

// TestBundleIsSelfContained decodes the embedded Go SDK bundle and checks that
// the staged module carries every package its sources import, that its go.mod
// has no replace of a missing directory, and that the recorded staging hash is
// the one the packed files produce.
func TestBundleIsSelfContained(t *testing.T) {
	frame, err := Source.ReadFile(sdkpack.ArchiveName)
	if err != nil {
		t.Fatalf("read bundle: %v", err)
	}
	raw, err := zstdblob.Decode(frame)
	if err != nil {
		t.Fatalf("decode bundle: %v", err)
	}
	if got, want := sdkpack.Hash(raw), stagedHash; got != want {
		t.Fatalf("staging hash = %s, want %s", got, want)
	}

	files := map[string][]byte{}
	var order []string
	if err := sdkpack.Walk(raw, func(name string, data []byte) error {
		files[name] = data
		order = append(order, name)
		return nil
	}); err != nil {
		t.Fatalf("walk bundle: %v", err)
	}
	if got, want := BundledFiles(), order; strings.Join(got, "\n") != strings.Join(want, "\n") {
		t.Fatalf("BundledFiles() does not match the packed order")
	}

	for _, required := range []string{
		"go.mod",
		"internal/stdlib/slices/slices.go",
		"internal/stdlib/maps/maps.go",
		"internal/stdlib/cmp/cmp.go",
		"internal/stdlib/iter/iter.go",
		"internal/stdlib/weak/pointer.go",
	} {
		if _, ok := files[required]; !ok {
			t.Fatalf("bundle misses %s", required)
		}
	}

	module := string(files["go.mod"])
	if strings.Contains(module, "replace") {
		t.Fatalf("staged go.mod has a replace directive:\n%s", module)
	}
	for _, shim := range []string{"\n\tcmp ", "\n\titer ", "\n\tmaps ", "\n\tmath/rand/v2 ", "\n\tslices ", "\n\tweak "} {
		if strings.Contains(module, shim) {
			t.Fatalf("staged go.mod requires a standard-library shim module %q:\n%s", strings.TrimSpace(shim), module)
		}
	}

	const prefix = "github.com/MichaelKinsy/PiG/extensions/sdk/"
	for name, data := range files {
		if !strings.HasSuffix(name, ".go") {
			continue
		}
		file, err := parser.ParseFile(token.NewFileSet(), name, data, parser.ImportsOnly)
		if err != nil {
			t.Fatalf("parse %s: %v", name, err)
		}
		for _, spec := range file.Imports {
			path, err := strconv.Unquote(spec.Path.Value)
			if err != nil || !strings.HasPrefix(path, prefix) {
				continue
			}
			dir := strings.TrimPrefix(path, prefix)
			if !strings.Contains(dir, "/") {
				continue
			}
			dir = dir[:strings.LastIndex(dir, "/")]
			found := false
			for packed := range files {
				if strings.HasPrefix(packed, dir+"/") && strings.HasSuffix(packed, ".go") {
					found = true
					break
				}
			}
			if !found {
				t.Fatalf("%s imports %s but no file of %s is packed", name, path, dir)
			}
		}
	}
}

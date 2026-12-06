package compat

import (
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// Root is os.Root from Go 1.24. Go 1.20 has no openat-style directory handle,
// so this keeps the absolute base path and refuses absolute names, ".."
// escapes, and symlinks whose target leaves the root. The check is lexical
// plus a resolved-prefix check; it is not the race-free handle semantics of
// the Go 1.24 type, but it preserves the path rules the callers rely on.
type Root struct {
	base string
}

// OpenRoot is os.OpenRoot from Go 1.24.
func OpenRoot(name string) (*Root, error) {
	abs, err := filepath.Abs(name)
	if err != nil {
		return nil, err
	}
	info, err := os.Lstat(abs)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return nil, &os.PathError{Op: "openroot", Path: name, Err: os.ErrInvalid}
	}
	base, err := filepath.EvalSymlinks(abs)
	if err != nil {
		base = abs
	}
	return &Root{base: base}, nil
}

// Name returns the root's base path.
func (r *Root) Name() string { return r.base }

// Close releases the root. It keeps no handle on Go 1.20.
func (r *Root) Close() error { return nil }

func (r *Root) resolve(name string) (string, error) {
	if r == nil {
		return "", &os.PathError{Op: "root", Path: name, Err: os.ErrInvalid}
	}
	if name == "" {
		name = "."
	}
	if filepath.IsAbs(name) {
		return "", &os.PathError{Op: "root", Path: name, Err: os.ErrInvalid}
	}
	clean := filepath.Clean(name)
	if clean == ".." || strings.HasPrefix(clean, ".."+string(filepath.Separator)) {
		return "", &os.PathError{Op: "root", Path: name, Err: os.ErrInvalid}
	}
	full := filepath.Join(r.base, clean)
	if !within(r.base, full) {
		return "", &os.PathError{Op: "root", Path: name, Err: os.ErrInvalid}
	}
	probe := full
	for {
		resolved, err := filepath.EvalSymlinks(probe)
		if err == nil {
			if !within(r.base, resolved) {
				return "", &os.PathError{Op: "root", Path: name, Err: os.ErrInvalid}
			}
			break
		}
		if !os.IsNotExist(err) {
			return "", err
		}
		parent := filepath.Dir(probe)
		if parent == probe {
			break
		}
		probe = parent
	}
	return full, nil
}

func within(base, target string) bool {
	rel, err := filepath.Rel(base, target)
	if err != nil {
		return false
	}
	return rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

// Open is (*os.Root).Open from Go 1.24.
func (r *Root) Open(name string) (*os.File, error) {
	full, err := r.resolve(name)
	if err != nil {
		return nil, err
	}
	return os.Open(full)
}

// OpenFile is (*os.Root).OpenFile from Go 1.24.
func (r *Root) OpenFile(name string, flag int, perm os.FileMode) (*os.File, error) {
	full, err := r.resolve(name)
	if err != nil {
		return nil, err
	}
	return os.OpenFile(full, flag, perm)
}

// Lstat is (*os.Root).Lstat from Go 1.24.
func (r *Root) Lstat(name string) (os.FileInfo, error) {
	full, err := r.resolve(name)
	if err != nil {
		return nil, err
	}
	return os.Lstat(full)
}

// Stat is (*os.Root).Stat from Go 1.24.
func (r *Root) Stat(name string) (os.FileInfo, error) {
	full, err := r.resolve(name)
	if err != nil {
		return nil, err
	}
	return os.Stat(full)
}

// Mkdir is (*os.Root).Mkdir from Go 1.24.
func (r *Root) Mkdir(name string, perm os.FileMode) error {
	full, err := r.resolve(name)
	if err != nil {
		return err
	}
	return os.Mkdir(full, perm)
}

// Remove is (*os.Root).Remove from Go 1.24.
func (r *Root) Remove(name string) error {
	full, err := r.resolve(name)
	if err != nil {
		return err
	}
	return os.Remove(full)
}

// MkdirAll is (*os.Root).MkdirAll from Go 1.24.
func (r *Root) MkdirAll(name string, perm os.FileMode) error {
	full, err := r.resolve(name)
	if err != nil {
		return err
	}
	return os.MkdirAll(full, perm)
}

// Rename is (*os.Root).Rename from Go 1.24.
func (r *Root) Rename(oldname, newname string) error {
	oldFull, err := r.resolve(oldname)
	if err != nil {
		return err
	}
	newFull, err := r.resolve(newname)
	if err != nil {
		return err
	}
	return os.Rename(oldFull, newFull)
}

// Link is (*os.Root).Link from Go 1.24.
func (r *Root) Link(oldname, newname string) error {
	oldFull, err := r.resolve(oldname)
	if err != nil {
		return err
	}
	newFull, err := r.resolve(newname)
	if err != nil {
		return err
	}
	return os.Link(oldFull, newFull)
}

// Symlink is (*os.Root).Symlink from Go 1.24. The target must stay within the
// root.
func (r *Root) Symlink(oldname, newname string) error {
	if filepath.IsAbs(oldname) {
		return &os.PathError{Op: "symlink", Path: oldname, Err: os.ErrInvalid}
	}
	clean := filepath.Clean(oldname)
	if clean == ".." || strings.HasPrefix(clean, ".."+string(filepath.Separator)) {
		return &os.PathError{Op: "symlink", Path: oldname, Err: os.ErrInvalid}
	}
	newFull, err := r.resolve(newname)
	if err != nil {
		return err
	}
	return os.Symlink(oldname, newFull)
}

// FS is (*os.Root).FS from Go 1.24.
func (r *Root) FS() fs.FS {
	return rootFS{root: r}
}

type rootFS struct {
	root *Root
}

func (f rootFS) Open(name string) (fs.File, error) {
	if !fs.ValidPath(name) {
		return nil, &fs.PathError{Op: "open", Path: name, Err: fs.ErrInvalid}
	}
	return f.root.Open(name)
}

// OpenRoot is (*os.Root).OpenRoot from Go 1.24. Like the standard type it
// refuses a symlink component: the entry must be a real directory.
func (r *Root) OpenRoot(name string) (*Root, error) {
	full, err := r.resolve(name)
	if err != nil {
		return nil, err
	}
	info, err := os.Lstat(full)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return nil, &os.PathError{Op: "openroot", Path: name, Err: os.ErrInvalid}
	}
	resolved, err := filepath.EvalSymlinks(full)
	if err != nil {
		return nil, err
	}
	return &Root{base: resolved}, nil
}

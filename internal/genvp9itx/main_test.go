package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The checked-in files must be exactly what the generator writes.
func TestGeneratedFilesUpToDate(t *testing.T) {
	for name, want := range files() {
		got, err := os.ReadFile(filepath.Join("..", "..", name))
		if err != nil {
			t.Fatal(err)
		}
		if string(got) != want {
			t.Errorf("%s is stale: run go run ./internal/genvp9itx", name)
		}
	}
}

// Every kernel of specs() has its assembly, declaration and dispatch case.
func TestKernelsPresent(t *testing.T) {
	asm, decl, ref := generate()
	for _, s := range specs() {
		if !strings.Contains(asm, "TEXT ·"+s.name()+"(SB)") || !strings.Contains(decl, "func "+s.name()+"(") {
			t.Errorf("%s is missing", s.name())
		}
	}
	for _, f := range refs {
		if !strings.Contains(ref, "func "+f.g+"(") {
			t.Errorf("%s is missing", f.g)
		}
	}
}

func TestWriteAndExit(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "itx"), 0o755); err != nil {
		t.Fatal(err)
	}
	saved := os.Args
	defer func() { os.Args = saved }()

	os.Args = []string{"genvp9itx", root}
	main()
	for name := range files() {
		if _, err := os.Stat(filepath.Join(root, name)); err != nil {
			t.Error(err)
		}
	}

	// The default root "." (this package's directory) has no itx directory:
	// the write fails and the program exits 1.
	code := 0
	savedExit := osExit
	defer func() { osExit = savedExit }()
	osExit = func(c int) { code = c }
	os.Args = []string{"genvp9itx"}
	main()
	if code != 1 {
		t.Errorf("exit code %d, want 1", code)
	}
}

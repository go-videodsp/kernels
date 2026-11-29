package main

import (
	"os"
	"path/filepath"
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
			t.Errorf("%s is stale: run go generate ./...", name)
		}
	}
}

// The row operands on both sides of the edge: p7 is the base of the rows above
// (R8), p0 is seven strides below it, q0 is the pointer itself.
func TestRowOperands(t *testing.T) {
	g := &gen{}
	for k, want := range map[int]string{-8: "(R8)", -1: "(R8)(R11*1)", 0: "(DI)", 1: "(DI)(DX*1)", 7: "(DI)(R11*1)"} {
		if got := g.row(k); got != want {
			t.Errorf("row(%d) = %q, want %q", k, got, want)
		}
	}
}

func TestWriteAndExit(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "lf"), 0o755); err != nil {
		t.Fatal(err)
	}
	saved := os.Args
	defer func() { os.Args = saved }()

	os.Args = []string{"genvp9lf", root}
	main()
	for name := range files() {
		if _, err := os.Stat(filepath.Join(root, name)); err != nil {
			t.Error(err)
		}
	}

	// The default root, "." (this package's directory), has no lf directory:
	// the write fails and the program exits 1.
	code := 0
	savedExit := osExit
	defer func() { osExit = savedExit }()
	osExit = func(c int) { code = c }
	os.Args = []string{"genvp9lf"}
	main()
	if code != 1 {
		t.Errorf("exit code %d, want 1", code)
	}
}

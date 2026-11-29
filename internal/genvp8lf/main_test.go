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

// The row operands of a horizontal edge: the rows before the edge hang off R8
// (row kmin), the others off DI, and the second plane of a chroma kernel off
// R10 and SI.
func TestRowOperands(t *testing.T) {
	g := &gen{kmin: -4}
	for _, c := range []struct {
		k    int
		v    bool
		want string
	}{{-4, false, "(R8)"}, {-1, false, "(R8)(R9*1)"}, {0, false, "(DI)"}, {1, false, "(DI)(DX*1)"}, {3, false, "(DI)(R9*1)"}, {-3, true, "(R10)(DX*1)"}, {2, true, "(SI)(DX*2)"}} {
		if got := g.addr(c.k, c.v); got != c.want {
			t.Errorf("addr(%d, %v) = %q, want %q", c.k, c.v, got, c.want)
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

	os.Args = []string{"genvp8lf", root}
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
	os.Args = []string{"genvp8lf"}
	main()
	if code != 1 {
		t.Errorf("exit code %d, want 1", code)
	}
}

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
			t.Errorf("%s is stale: run go generate ./...", name)
		}
	}
}

// The operands of the taps of a horizontal row and of the rows of a vertical
// one.
func TestOperands(t *testing.T) {
	g := &gen{}
	h := pass{src: "SI"}
	if got := g.addr(h, 0); got != "(SI)" {
		t.Errorf("addr(0) = %q", got)
	}
	if got := g.addr(h, 5); got != "5(SI)" {
		t.Errorf("addr(5) = %q", got)
	}
	v := pass{vertical: true, src: "SI", sstr: "DX", trip: "R9", q: "BX"}
	for k, want := range map[int]string{0: "(SI)", 1: "(SI)(DX*1)", 2: "(SI)(DX*2)", 3: "(SI)(R9*1)", 4: "(BX)", 5: "(BX)(DX*1)"} {
		if got := g.addr(v, k); got != want {
			t.Errorf("vertical addr(%d) = %q, want %q", k, got, want)
		}
	}
}

// Every kernel is generated, once per family, mode and width, only the HV ones
// have a frame, and every kernel loops over its rows.
func TestKernelsPresent(t *testing.T) {
	asm, decl := generate()
	for _, f := range filters {
		for _, mode := range modes {
			for _, c := range classes {
				name := kernelName(f, mode, c.n)
				if !strings.Contains(asm, "TEXT ·"+name+"(SB)") || !strings.Contains(decl, "func "+name+"(") {
					t.Errorf("%s is missing", name)
				}
				frameText := "$0-56"
				if mode == "HV" {
					frameText = "$336-56"
				}
				if !strings.Contains(asm, "TEXT ·"+name+"(SB), NOSPLIT, "+frameText) {
					t.Errorf("%s has not the frame %s", name, frameText)
				}
			}
		}
	}
	if n := strings.Count(asm, "TEXT "); n != 18 {
		t.Errorf("%d kernels, want 18", n)
	}
	if n := strings.Count(asm, "JNZ hrow"); n != 6 {
		t.Errorf("%d first passes of HV kernels, want 6", n)
	}
}

func TestWriteAndExit(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "mc"), 0o755); err != nil {
		t.Fatal(err)
	}
	saved := os.Args
	defer func() { os.Args = saved }()

	os.Args = []string{"genvp8mc", root}
	main()
	for name := range files() {
		if _, err := os.Stat(filepath.Join(root, name)); err != nil {
			t.Error(err)
		}
	}

	// The default root, "." (this package's directory), has no mc directory:
	// the write fails and the program exits 1.
	code := 0
	savedExit := osExit
	defer func() { osExit = savedExit }()
	osExit = func(c int) { code = c }
	os.Args = []string{"genvp8mc"}
	main()
	if code != 1 {
		t.Errorf("exit code %d, want 1", code)
	}
}

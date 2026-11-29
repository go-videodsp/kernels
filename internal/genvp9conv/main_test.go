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

// The operands of the rows of a vertical chunk and of the bytes of a
// horizontal one.
func TestOperands(t *testing.T) {
	g := &gen{c: classes[3]}
	for k, want := range map[int]string{0: "(AX)", 3: "(AX)(R9*1)", 4: "(BX)", 7: "(BX)(R9*1)"} {
		if got := g.vAddr(k); got != want {
			t.Errorf("vAddr(%d) = %q, want %q", k, got, want)
		}
	}
	if got := g.hAddr(5); got != "5(SI)(R11*1)" {
		t.Errorf("hAddr(5) = %q", got)
	}
	if got := g.hAddr(0); got != "(SI)(R11*1)" {
		t.Errorf("hAddr(0) = %q", got)
	}
	g.c = classes[0]
	if got := g.hAddr(2); got != "2(SI)" {
		t.Errorf("hAddr(2) of a single chunk = %q", got)
	}
	if got := g.dstAddr(); got != "(DI)" {
		t.Errorf("dstAddr = %q", got)
	}
}

// Every kernel is generated, once per direction, class and average flag, and
// the 32-wide one loops.
func TestKernelsPresent(t *testing.T) {
	asm, decl := generate()
	for _, avg := range []bool{false, true} {
		for _, vertical := range []bool{false, true} {
			for _, c := range classes {
				name := kernelName(vertical, avg, c.n)
				if !strings.Contains(asm, "TEXT ·"+name+"(SB)") || !strings.Contains(decl, "func "+name+"(") {
					t.Errorf("%s is missing", name)
				}
			}
		}
	}
	if !strings.Contains(asm, "JB chunk") || strings.Count(asm, "JB chunk") != 4 {
		t.Error("only the four 32-wide kernels loop over chunks")
	}
}

func TestWriteAndExit(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "mc"), 0o755); err != nil {
		t.Fatal(err)
	}
	saved := os.Args
	defer func() { os.Args = saved }()

	os.Args = []string{"genvp9conv", root}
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
	os.Args = []string{"genvp9conv"}
	main()
	if code != 1 {
		t.Errorf("exit code %d, want 1", code)
	}
}

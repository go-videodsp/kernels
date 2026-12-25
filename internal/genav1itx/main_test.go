package main

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/go-videodsp/kernels/internal/av1itx"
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

// Every kind and size is emitted for each architecture and lane count.
func TestKernelsAreEmitted(t *testing.T) {
	f := files()
	for _, kind := range []string{"DCT", "ADST", "Ident"} {
		for _, n := range []string{"4", "8", "16"} {
			for _, c := range []struct{ file, lanes string }{
				{"itx/av1_arm64.s", "L4"},
				{"itx/av1_amd64.s", "L4"},
				{"itx/av1_amd64.s", "L8"},
			} {
				want := "TEXT ·av1pass" + kind + n + c.lanes + "(SB)"
				if !strings.Contains(f[c.file], want) {
					t.Errorf("%s: %s is not emitted", c.file, want)
				}
			}
		}
	}
}

func TestWriteAndExit(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "itx"), 0o755); err != nil {
		t.Fatal(err)
	}
	if code := run(root); code != 0 {
		t.Fatalf("run: exit %d", code)
	}
	for name := range files() {
		if _, err := os.Stat(filepath.Join(root, name)); err != nil {
			t.Error(err)
		}
	}

	// The default root, "." (this package's directory), has no itx
	// directory: the write fails and the program exits 1.
	code := 0
	saved := osExit
	defer func() { osExit = saved }()
	osExit = func(c int) { code = c }
	args := os.Args
	defer func() { os.Args = args }()
	os.Args = []string{"genav1itx"}
	main()
	if code != 1 {
		t.Errorf("exit code %d, want 1", code)
	}

	// The argument names the root.
	os.Args = []string{"genav1itx", root}
	main()
	if code != 0 {
		t.Errorf("exit code %d with a root argument, want 0", code)
	}
}

func mustPanic(t *testing.T, what string, f func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Errorf("%s: no panic", what)
		}
	}()
	f()
}

// A kernel the builder cannot produce, or source gofmt rejects, stops the
// generator instead of writing a partial file.
func TestGeneratorRefusals(t *testing.T) {
	oldBuild, oldFormat := build, formatSource
	defer func() { build, formatSource = oldBuild, oldFormat }()

	build = func(av1itx.Kind, int) (av1itx.Prog, bool) { return av1itx.Prog{}, false }
	mustPanic(t, "build refuses", func() { variants([]int{4}) })
	build = oldBuild

	formatSource = func([]byte) ([]byte, error) { return nil, errors.New("bad source") }
	mustPanic(t, "format refuses", func() { genDispatch("arm64", []int{4}) })
}

func TestHasH(t *testing.T) {
	if hasH(av1itx.Prog{}) {
		t.Error("an empty program has no Hadamard step")
	}
	if !hasH(av1itx.Prog{Ops: []av1itx.Op{{K: av1itx.OpH}}}) {
		t.Error("a Hadamard step is not seen")
	}
}

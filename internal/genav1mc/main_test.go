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

// Every kernel is generated, with the frame size of its argument list (eight
// words for the first pass, seven for the second).
func TestKernelsPresent(t *testing.T) {
	f := files()
	for file, names := range map[string][]string{
		"mc/av1inter_amd64.s": {"X4", "X8", "Y16"},
		"mc/av1inter_arm64.s": {"N4", "N8"},
	} {
		asm := f[file]
		for _, c := range names {
			if !strings.Contains(asm, "TEXT ·av1H"+c+"(SB), NOSPLIT, $0-64") {
				t.Errorf("%s: av1H%s missing or mis-sized", file, c)
			}
			if !strings.Contains(asm, "TEXT ·av1V"+c+"(SB), NOSPLIT, $0-56") {
				t.Errorf("%s: av1V%s missing or mis-sized", file, c)
			}
		}
	}
}

func TestWriteAndExit(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "mc"), 0o755); err != nil {
		t.Fatal(err)
	}
	saved := os.Args
	defer func() { os.Args = saved }()

	os.Args = []string{"genav1mc", root}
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
	os.Args = []string{"genav1mc"}
	main()
	if code != 1 {
		t.Errorf("exit code %d, want 1", code)
	}
}

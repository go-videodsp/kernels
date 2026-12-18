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

// Each kernel is generated with the frame size of its sixteen arguments.
func TestKernelsPresent(t *testing.T) {
	f := files()
	for file, name := range map[string]string{
		"mc/av1warp_amd64.s": "av1WarpAVX2",
		"mc/av1warp_arm64.s": "av1WarpNEON",
	} {
		if !strings.Contains(f[file], "TEXT ·"+name+"(SB), NOSPLIT, $0-128") {
			t.Errorf("%s: %s missing or mis-sized", file, name)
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

	os.Args = []string{"genav1warp", root}
	main()
	for name := range files() {
		if _, err := os.Stat(filepath.Join(root, name)); err != nil {
			t.Error(err)
		}
	}

	code := 0
	savedExit := osExit
	defer func() { osExit = savedExit }()
	osExit = func(c int) { code = c }
	os.Args = []string{"genav1warp"}
	main()
	if code != 1 {
		t.Errorf("exit code %d, want 1", code)
	}
}

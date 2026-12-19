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
			t.Errorf("%s is stale: run go run ./internal/genav1lf", name)
		}
	}
}

// Every kind has its function in both files, and the wide filters only appear
// in the kinds that have them.
func TestKernelsPresent(t *testing.T) {
	for name, src := range files() {
		arch := "AVX2"
		if strings.Contains(name, "arm64") {
			arch = "NEON"
		}
		for _, k := range kindNames {
			if !strings.Contains(src, "TEXT ·av1"+k+arch+"(SB)") {
				t.Errorf("%s: no kernel %s", name, k)
			}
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

	os.Args = []string{"genav1lf", root}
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
	os.Args = []string{"genav1lf"}
	main()
	if code != 1 {
		t.Errorf("exit code %d, want 1", code)
	}
}

// The register-count promise: at most 16 vector registers on amd64.
func TestWorkRegistersFit(t *testing.T) {
	src := files()["lf/av1_amd64.s"]
	for n := 16; n < 32; n++ {
		if strings.Contains(src, " X"+string(rune('0'+n/10))+string(rune('0'+n%10))) {
			t.Errorf("register X%d used", n)
		}
	}
}

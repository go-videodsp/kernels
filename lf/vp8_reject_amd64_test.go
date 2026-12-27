//go:build unix && !purego

package lf

import (
	"bytes"
	"fmt"
	"runtime/debug"
	"syscall"
	"testing"
)

// A block with nothing to filter is not written: the three-edge kernels run on
// read-only memory, where a store faults. The control is the same block with
// one edge that does pass the mask, which has to fault.
func TestVP8InnerEdgesRejectedAreNotWritten(t *testing.T) {
	if !vp8AVX2 {
		t.Skip("no AVX2: the reference runs instead of the kernels")
	}

	const ys = 16
	run := func(t *testing.T, kernel func(pix *byte, stride, bl, li, th int), pass int, vertical bool) (faulted bool) {
		// The setting is the calling goroutine's own, and a subtest has its own.
		defer debug.SetPanicOnFault(debug.SetPanicOnFault(true))
		m, err := syscall.Mmap(-1, 0, syscall.Getpagesize(), syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
		if err != nil {
			t.Fatalf("mmap: %v", err)
		}
		defer func() { _ = syscall.Munmap(m) }()
		// Flat four-sample bands with a step of 100 or more at every edge, but
		// of 4 at the edge pass (1 .. 3).
		level := [4]byte{20, 120, 20, 120}
		if pass > 0 {
			for i := pass; i < 4; i++ {
				level[i] = level[i-1] + 4
				if i > pass {
					level[i] = level[i-1] ^ 0x80
				}
			}
		}
		for i := 0; i < 16*ys; i++ {
			k := i / ys
			if vertical {
				k = i % ys
			}
			m[i] = level[k/4]
		}
		before := append([]byte(nil), m...)
		if err := syscall.Mprotect(m, syscall.PROT_READ); err != nil {
			t.Fatalf("mprotect: %v", err)
		}
		defer func() {
			faulted = recover() != nil
			if !bytes.Equal(m, before) {
				t.Error("the read-only block changed")
			}
		}()
		kernel(&m[0], ys, 40, 10, 1)
		return false
	}
	for _, k := range []struct {
		name     string
		kernel   func(pix *byte, stride, bl, li, th int)
		vertical bool
	}{{"vp8LfH3", vp8LfH3, false}, {"vp8LfV3", vp8LfV3, true}} {
		for pass := 0; pass < 4; pass++ {
			t.Run(fmt.Sprintf("%s/pass=%d", k.name, pass), func(t *testing.T) {
				if got, want := run(t, k.kernel, pass, k.vertical), pass > 0; got != want {
					t.Errorf("faulted = %v, want %v", got, want)
				}
			})
		}
	}
}

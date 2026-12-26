package lf

import (
	"testing"
	"unsafe"
)

// The amd64 kernels broadcast blimit, limit and thresh from bytes 0, 1 and 2 of
// a VP9Thr: a field moved, added or widened must fail here.
func TestVP9ThrLayout(t *testing.T) {
	var v VP9Thr
	if s := unsafe.Sizeof(v); s != 3 {
		t.Errorf("VP9Thr is %d bytes, the kernels read 3", s)
	}
	for _, f := range []struct {
		name      string
		got, want uintptr
	}{
		{"Mblim", unsafe.Offsetof(v.Mblim), 0},
		{"Lim", unsafe.Offsetof(v.Lim), 1},
		{"HevThr", unsafe.Offsetof(v.HevThr), 2},
	} {
		if f.got != f.want {
			t.Errorf("%s is at byte %d, the kernels read it at %d", f.name, f.got, f.want)
		}
	}
}

// The entries hand the kernels pointers to thresholds they build themselves;
// those must stay on the stack.
func TestVP9EdgeNoAllocs(t *testing.T) {
	const stride = 32
	pix := make([]byte, 32*stride)
	off := 8*stride + 8
	n := testing.AllocsPerRun(20, func() {
		VP9LpfH4Dual(pix, off, stride, 20, 10, 1, 30, 12, 2)
		VP9LpfV8Dual(pix, off, stride, 20, 10, 1, 30, 12, 2)
		VP9LpfH16Dual(pix, off, stride, 20, 10, 1)
		VP9LpfV16(pix, off, stride, 20, 10, 1)
		VP9LpfH8(pix, off, stride, 255, 10, 1) // the reference path
	})
	if n != 0 {
		t.Errorf("%v allocations per run, want 0", n)
	}
}

//go:build unix

package looprestoration

import (
	"syscall"
	"testing"
	"unsafe"
)

// guarded maps n bytes followed by an inaccessible page (atEnd) or preceded by
// one (!atEnd), and returns the n accessible bytes.
func guarded(t *testing.T, n int, atEnd bool) []byte {
	t.Helper()
	pg := syscall.Getpagesize()
	body := (n + pg - 1) / pg * pg
	m, err := syscall.Mmap(-1, 0, body+2*pg, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		t.Skip("mmap:", err)
	}
	t.Cleanup(func() { _ = syscall.Munmap(m) })
	if err := syscall.Mprotect(m[:pg], syscall.PROT_NONE); err != nil {
		t.Skip("mprotect:", err)
	}
	if err := syscall.Mprotect(m[pg+body:], syscall.PROT_NONE); err != nil {
		t.Skip("mprotect:", err)
	}
	if atEnd {
		return m[pg+body-n : pg+body]
	}
	return m[pg : pg+n]
}

// Buffers of exactly the documented size at either end of a mapped region: a
// read or write outside them faults.
func TestWienerGuardPages(t *testing.T) {
	p := &WienerParams{VFilter: specFilter([3]int{1, -2, 3}), HFilter: specFilter([3]int{-3, 4, 5}), BitDepth: 10}
	for _, w := range []int{1, 7, 8, 9, 15, 16, 17, 31, 33, 100, 384} {
		for _, h := range []int{1, 3, 64} {
			ss := w + 6
			for _, atEnd := range []bool{false, true} {
				sb := guarded(t, (h+6)*ss*2, atEnd)
				db := guarded(t, w*h*2, atEnd)
				tb := guarded(t, (h+6)*w*2, atEnd)
				src := unsafe.Slice((*uint16)(unsafe.Pointer(&sb[0])), (h+6)*ss)
				dst := unsafe.Slice((*uint16)(unsafe.Pointer(&db[0])), w*h)
				tmp := unsafe.Slice((*int16)(unsafe.Pointer(&tb[0])), (h+6)*w)
				for i := range src {
					src[i] = uint16(i * 37 % 1024)
				}
				Wiener(dst, w, src, ss, w, h, p, tmp)
				want := make([]uint16, w*h)
				wienerSpec(want, w, src, ss, w, h, p)
				for i := range want {
					if dst[i] != want[i] {
						t.Fatalf("%dx%d: sample %d = %d, spec %d", w, h, i, dst[i], want[i])
					}
				}
			}
		}
	}
}

//go:build unix

package looprestoration

import (
	"math/rand"
	"syscall"
	"testing"
	"unsafe"
)

// guarded returns n bytes ending exactly at an inaccessible page, so that one
// access past the end faults.
func guarded(t *testing.T, n int) []byte {
	t.Helper()
	ps := syscall.Getpagesize()
	size := (n+ps-1)/ps*ps + ps
	m, err := syscall.Mmap(-1, 0, size, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		t.Skip(err)
	}
	t.Cleanup(func() { syscall.Munmap(m) })
	if err := syscall.Mprotect(m[size-ps:], syscall.PROT_NONE); err != nil {
		t.Skip(err)
	}
	return m[size-ps-n : size-ps]
}

// TestGuardPage runs the filter on buffers that end at a guard page: any
// out-of-bounds access of a kernel (the overlapping last vector, the row
// windows) faults instead of reading stale memory.
func TestGuardPage(t *testing.T) {
	rng := rand.New(rand.NewSource(4))
	for _, w := range []int{1, 7, 8, 9, 15, 16, 17, 31, 33, 64, 100, 384} {
		for _, h := range []int{1, 2, 3, 8} {
			for _, set := range []int{0, 10, 14} {
				bd := 8 + 2*(w%2)
				stride := w + 6
				ref, _ := makeSrc(rng, w, h, bd, 0)
				sb := guarded(t, stride*(h+6)*2)
				src := unsafe.Slice((*uint16)(unsafe.Pointer(&sb[0])), stride*(h+6))
				for i := range src {
					src[i] = ref[i%len(ref)]
				}
				db := guarded(t, w*h*2)
				dst := unsafe.Slice((*uint16)(unsafe.Pointer(&db[0])), w*h)
				cb := guarded(t, SelfGuidedScratch(w, h)*4)
				sc := unsafe.Slice((*int32)(unsafe.Pointer(&cb[0])), SelfGuidedScratch(w, h))
				p := setParams(set, bd, -20, 40)
				SelfGuided(dst, w, src, stride, w, h, p, sc)
				want := oracle(src, stride, w, h, p)
				for i := range want {
					if dst[i] != want[i] {
						t.Fatalf("%dx%d set %d: [%d] got %d want %d", w, h, set, i, dst[i], want[i])
					}
				}
			}
		}
	}
}

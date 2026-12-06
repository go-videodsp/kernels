//go:build unix

package cdef

import (
	"fmt"
	"math/rand"
	"runtime/debug"
	"syscall"
	"testing"
	"unsafe"
)

// guarded returns n samples placed so that they end (atEnd) or start exactly
// at a PROT_NONE page: one sample read or written outside faults.
func guarded(t *testing.T, n int, atEnd bool) []uint16 {
	t.Helper()
	pg := syscall.Getpagesize()
	nb := n * 2
	body := (nb + pg - 1) / pg * pg
	m, err := syscall.Mmap(-1, 0, body+2*pg, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		t.Fatalf("mmap: %v", err) // a gate that cannot be set up must not pass
	}
	t.Cleanup(func() { _ = syscall.Munmap(m) })
	for _, g := range [][]byte{m[:pg], m[pg+body:]} {
		if err := syscall.Mprotect(g, syscall.PROT_NONE); err != nil {
			t.Fatalf("mprotect: %v", err)
		}
	}
	start := pg
	if atEnd {
		start = pg + body - nb
	}
	return unsafe.Slice((*uint16)(unsafe.Pointer(&m[start])), n)
}

var guardSink uint16

func TestGuardFaults(t *testing.T) {
	old := debug.SetPanicOnFault(true)
	defer debug.SetPanicOnFault(old)
	for _, atEnd := range []bool{true, false} {
		b := guarded(t, 100, atEnd)
		p := unsafe.Add(unsafe.Pointer(&b[0]), -2)
		if atEnd {
			p = unsafe.Add(unsafe.Pointer(&b[99]), 2)
		}
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("atEnd=%v: no fault past the slice", atEnd)
				}
			}()
			guardSink = *(*uint16)(p)
		}()
	}
}

// Filter reads exactly the tile and writes exactly the block, at both ends of
// a guarded page.
func TestFilterGuardPages(t *testing.T) {
	old := debug.SetPanicOnFault(true)
	defer debug.SetPanicOnFault(old)
	rng := rand.New(rand.NewSource(5))
	for _, atEnd := range []bool{true, false} {
		for _, w := range []int{4, 8} {
			for _, h := range []int{4, 8} {
				t.Run(fmt.Sprintf("end=%v/%dx%d", atEnd, w, h), func(t *testing.T) {
					for _, extra := range []int{0, 3} {
						stride := w + extra
						n := (h-1)*stride + w
						for _, bd := range []int{8, 10, 12} {
							tile := guarded(t, (h+2*Margin)*TileStride, atEnd)
							randomTile(rng, tile, bd, 7)
							for y := 0; y < h; y++ {
								for x := 0; x < w; x++ {
									tile[(y+Margin)*TileStride+x+Margin] = uint16(rng.Intn(1 << uint(bd)))
								}
							}
							dst := guarded(t, n, atEnd)
							want := make([]uint16, n)
							p := randomParams(rng, bd)
							filterSpec(want, 0, stride, tile, w, h, p)
							Filter(dst, 0, stride, tile, w, h, p)
							for y := 0; y < h; y++ {
								for x := 0; x < w; x++ {
									if dst[y*stride+x] != want[y*stride+x] {
										t.Fatalf("bd %d %+v (%d,%d): %d, spec %d", bd, *p, x, y, dst[y*stride+x], want[y*stride+x])
									}
								}
							}
						}
					}
				})
			}
		}
	}
}

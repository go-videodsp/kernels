//go:build unix && (amd64 || arm64) && !purego

package mc

import (
	"math/rand"
	"runtime/debug"
	"testing"
	"unsafe"
)

func guardedU16(t *testing.T, n int, atEnd bool) []uint16 {
	b := guarded(t, 2*n, atEnd)
	return unsafe.Slice((*uint16)(unsafe.Pointer(&b[0])), n)
}

func guardedI16(t *testing.T, n int, atEnd bool) []int16 {
	b := guarded(t, 2*n, atEnd)
	return unsafe.Slice((*int16)(unsafe.Pointer(&b[0])), n)
}

func guardedI32(t *testing.T, n int, atEnd bool) []int32 {
	b := guarded(t, 4*n, atEnd)
	return unsafe.Slice((*int32)(unsafe.Pointer(&b[0])), n)
}

// The kernels touch exactly the footprint: the source slice is cut to the last
// sample a tap names, the destination and the scratch to their exact sizes,
// each placed against an inaccessible page at its start or its end.
func TestAV1InterGuarded(t *testing.T) {
	if !av1KernelsActive() {
		t.Skip("no kernels on this CPU")
	}
	old := debug.SetPanicOnFault(true)
	defer debug.SetPanicOnFault(old)
	r := rand.New(rand.NewSource(2))
	for _, w := range []int{4, 8, 16, 32, 64, 128} {
		for _, h := range []int{1, 3, 8, 17} {
			for _, atEnd := range []bool{true, false} {
				ss := w + 7 + r.Intn(5)
				n := (h+6)*ss + w + 7
				src := guardedU16(t, n, atEnd)
				pl := &av1Plane{make([]uint16, n+3*ss+3), ss}
				for i := range src {
					src[i] = uint16(r.Intn(1024))
					pl.pix[i+3*ss+3] = src[i]
				}
				fh, fv := av1Taps(r, r.Intn(2) == 0), av1Taps(r, r.Intn(2) == 0)
				dst := guardedI32(t, w*h, atEnd)
				scr := guardedI16(t, AV1InterScratchLen(w, h), atEnd)
				AV1Inter(dst, w, h, src, ss, fh, fv, 3, 11, 10, scr)
				// The oracle reads the plane at (x, y) = (3, 3) of a plane
				// holding the same samples.
				want := av1Oracle(pl, 3+3, 3+3, w, h, fh, fv, 3, 11)
				for i := range want {
					if dst[i] != want[i] {
						t.Fatalf("%dx%d atEnd=%v: out[%d]=%d, oracle %d", w, h, atEnd, i, dst[i], want[i])
					}
				}
			}
		}
	}
}

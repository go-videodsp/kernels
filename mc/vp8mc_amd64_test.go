//go:build amd64 && !purego

package mc

import (
	"bytes"
	"math/rand"
	"testing"
)

// Without AVX2 (or without the proof) the dispatch runs the reference: same
// bytes. The flag is restored on exit; on a machine without AVX2 this is the
// only path anyway.
func TestVP8MCWithoutAVX2(t *testing.T) {
	saved := vp8MCAVX2
	defer func() { vp8MCAVX2 = saved }()
	r := rand.New(rand.NewSource(6))
	for _, avx2 := range []bool{true, false} {
		vp8MCAVX2 = avx2 && saved
		for _, f := range []mcFam{famSix, famBil} {
			w, h, ss := 16, 9, 30
			src, o := mcPlane(r, ss, w, h, 0)
			dst := make([]byte, w*h)
			f.run(dst, w, src, o, ss, 3, 6, w, h)
			if want := f.libvpx(src, o, ss, 3, 6, w, h); !bytes.Equal(dst, want) {
				t.Errorf("%v avx2=%v: differs from libvpx", f, avx2)
			}
		}
	}
}

// The macroblock call without AVX2 runs the reference: same bytes.
func TestVP8SixTapMBWithoutAVX2(t *testing.T) {
	saved := vp8MCAVX2
	defer func() { vp8MCAVX2 = saved }()
	vp8MCAVX2 = false
	checkMB(t)
}

// Every kernel of the table is the one its name says: the dispatch picks the
// class of the width and the mode of the positions, so the nine kernels of a
// family are reached by nine different calls, with a height that is not a
// power of two (a mutation of the table or of the switches changes a result or
// a panic here), on every position pair.
func TestVP8MCDispatch(t *testing.T) {
	if !vp8MCAVX2 {
		t.Skip("no AVX2")
	}
	r := rand.New(rand.NewSource(7))
	for _, f := range []mcFam{famSix, famBil} {
		for _, w := range []int{4, 8, 16} {
			for _, pos := range [][2]int{{1, 0}, {0, 7}, {5, 3}, {7, 7}, {2, 2}, {0, 3}, {6, 0}} {
				for _, h := range []int{1, 5, 16} {
					ss := w + 6
					src, o := mcPlane(r, ss, w, h, 0)
					dst := make([]byte, w*h)
					f.run(dst, w, src, o, ss, pos[0], pos[1], w, h)
					if want := f.libvpx(src, o, ss, pos[0], pos[1], w, h); !bytes.Equal(dst, want) {
						t.Errorf("%v %dx%d positions %v: differs from libvpx", f, w, h, pos)
					}
				}
			}
		}
	}
}

// The kernels are generated for a height of up to 16: 17 rows run the
// reference, and the vector path stops exactly at the largest block.
func TestVP8MCHeightLimit(t *testing.T) {
	r := rand.New(rand.NewSource(8))
	for _, f := range []mcFam{famSix, famBil} {
		for _, h := range []int{15, 16, 17} {
			w, ss := 16, 24
			src, o := mcPlane(r, ss, w, h, 1)
			dst := make([]byte, w*h)
			f.run(dst, w, src, o, ss, 4, 4, w, h)
			if want := f.libvpx(src, o, ss, 4, 4, w, h); !bytes.Equal(dst, want) {
				t.Errorf("%v height %d: differs from libvpx", f, h)
			}
		}
	}
}

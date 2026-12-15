//go:build amd64 && !purego

package mc

import (
	"bytes"
	"math/rand"
	"testing"
)

// Without AVX2 the dispatch runs the reference: same bytes. The flag is
// restored on exit; on a machine without AVX2 this is the only path anyway.
func TestVP9ConvWithoutAVX2(t *testing.T) {
	saved := vp9ConvAVX2
	defer func() { vp9ConvAVX2 = saved }()
	r := rand.New(rand.NewSource(6))
	for _, avx2 := range []bool{true, false} {
		vp9ConvAVX2 = avx2 && saved
		for _, c := range convCalls {
			w, h := 16, 9
			cols, rows := c.footprint(w, h)
			src := convPlane(r, rows*cols, 0)
			dst := convPlane(r, w*h, 0)
			want := append([]byte(nil), dst...)
			c.ref(want, w, src, 0, cols, &vp9Sharp[7], &vp9Smooth[3], w, h)
			c.run(dst, w, src, 0, cols, &vp9Sharp[7], &vp9Smooth[3], w, h)
			if !bytes.Equal(dst, want) {
				t.Errorf("%v avx2=%v: differs from the reference", c, avx2)
			}
		}
	}
}

// The Into entry without AVX2 runs the reference: same bytes as with it.
func TestVP9ConvolveIntoWithoutAVX2(t *testing.T) {
	saved := vp9ConvAVX2
	defer func() { vp9ConvAVX2 = saved }()
	r := rand.New(rand.NewSource(8))
	var scratch [VP9ConvScratch]byte
	for _, avx2 := range []bool{true, false} {
		vp9ConvAVX2 = avx2 && saved
		for _, w := range []int{4, 16, 32} {
			const h, ss = 9, 48
			off := 3*ss + 3
			src := convPlane(r, off+(h+4)*ss+w+4, 0)
			dst := convPlane(r, h*w, 0)
			want := append([]byte(nil), dst...)
			intoWant(want, w, src, off, ss, 2, 5, 9, w, h, true)
			VP9Convolve8Into(dst, w, src, off, ss, &scratch, 2, 5, 9, w, h, true)
			if !bytes.Equal(dst, want) {
				t.Errorf("w=%d avx2=%v: differs from the reference", w, avx2)
			}
		}
	}
}

// Every kernel of the table is the one its name says: the dispatch picks the
// class of the width, so the four widths of a direction reach four different
// functions (a mutation of the table or of the class switch changes a result
// or a panic here).
func TestVP9ConvDispatchWidths(t *testing.T) {
	if !vp9ConvAVX2 {
		t.Skip("no AVX2")
	}
	r := rand.New(rand.NewSource(7))
	for _, c := range convCalls[:2] {
		for _, w := range []int{4, 8, 16, 32, 64} {
			h := 5
			cols, rows := c.footprint(w, h)
			src := convPlane(r, rows*cols, 0)
			dst := make([]byte, w*h)
			want := make([]byte, w*h)
			c.ref(want, w, src, 0, cols, &vp9Regular[5], &vp9Regular[5], w, h)
			c.run(dst, w, src, 0, cols, &vp9Regular[5], &vp9Regular[5], w, h)
			if !bytes.Equal(dst, want) {
				t.Errorf("%v w=%d: differs from the reference", c, w)
			}
		}
	}
}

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

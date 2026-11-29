package lf

import (
	"bytes"
	"math/rand"
	"testing"
)

// FuzzVP9 fuzzes the position, stride and thresholds of every kernel: a call
// panics exactly when the footprint or the stride is out of range, and
// otherwise equals the reference and writes nothing outside the footprint.
func FuzzVP9(f *testing.F) {
	r := rand.New(rand.NewSource(4))
	pl := vp9Plane(r, 32, false, 16*32+16)
	f.Add(pl, uint16(16*32+16), uint16(32), uint8(66), uint8(20), uint8(2), uint8(70), uint8(10), uint8(1), uint8(2), false)
	f.Add(pl, uint16(16*32+16), uint16(32), uint8(193), uint8(63), uint8(0), uint8(0), uint8(0), uint8(0), uint8(1), true)
	f.Add(pl, uint16(8*32+3), uint16(32), uint8(255), uint8(255), uint8(255), uint8(255), uint8(255), uint8(255), uint8(0), false)
	f.Add(pl[:300], uint16(100), uint16(16), uint8(1), uint8(1), uint8(1), uint8(1), uint8(1), uint8(1), uint8(2), true)

	f.Fuzz(func(t *testing.T, plane []byte, offIn, strideIn uint16, b0, l0, h0, b1, l1, h1, lv uint8, vertical bool) {
		off, stride := int(offIn), int(strideIn)
		level := vp9Levels[int(lv)%len(vp9Levels)]
		t0, t1 := vp9Thr{b0, l0, h0}, vp9Thr{b1, l1, h1}
		if level == vp9L16 {
			t1 = t0
		}
		before, after := 4, 3
		if level == vp9L16 {
			before, after = 8, 7
		}
		var first, last int
		if vertical {
			first, last = off-before, off+15*stride+after
		} else {
			first, last = off-before*stride, off+after*stride+15
		}
		ok := stride >= 16 && first >= 0 && last < len(plane)

		got := append([]byte(nil), plane...)
		var panicked bool
		func() {
			defer func() { panicked = recover() != nil }()
			vp9Public(got, off, stride, vertical, level, t0, t1)
		}()
		if panicked == ok {
			t.Fatalf("panicked=%v but footprint ok=%v", panicked, ok)
		}
		if panicked {
			if !bytes.Equal(got, plane) {
				t.Fatal("a refused call wrote to the plane")
			}
			return
		}
		want := append([]byte(nil), plane...)
		vp9RefEdge(want, off, stride, vertical, level, 16, t0, t1)
		if !bytes.Equal(got, want) {
			t.Fatal("differs from the reference")
		}
	})
}

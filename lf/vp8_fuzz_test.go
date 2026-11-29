package lf

import (
	"bytes"
	"math/rand"
	"testing"
)

// FuzzVP8 fuzzes the position, stride and thresholds of every kernel: a call
// panics exactly when the footprint or the stride is out of range, and
// otherwise equals the reference and writes nothing outside the footprint.
func FuzzVP8(f *testing.F) {
	r := rand.New(rand.NewSource(5))
	pl := vp9Plane(r, 32, false, 16*32+16)
	f.Add(pl, pl, uint16(16*32+16), uint16(16*32+17), uint16(32), uint8(66), uint8(20), uint8(2), uint8(0))
	f.Add(pl, pl, uint16(16*32+16), uint16(16*32+17), uint16(32), uint8(193), uint8(63), uint8(0), uint8(7))
	f.Add(pl, pl, uint16(8*32+3), uint16(8*32+3), uint16(32), uint8(255), uint8(255), uint8(255), uint8(9))
	f.Add(pl[:300], pl[:300], uint16(100), uint16(100), uint16(8), uint8(1), uint8(1), uint8(1), uint8(5))

	f.Fuzz(func(t *testing.T, u, v []byte, uoffIn, voffIn, strideIn uint16, bl, li, th, ki uint8) {
		k := vp8Kernels[int(ki)%len(vp8Kernels)]
		uoff, voff, stride := int(uoffIn), int(voffIn), int(strideIn)
		thr := vp8Thr{bl, li, th}
		before, after := k.taps()
		first, last := func(off int) (int, int) {
			if k.vertical {
				return off - before, off + (k.lines()-1)*stride + after
			}
			return off - before*stride, off + after*stride + k.lines() - 1
		}(uoff)
		ok := stride >= k.lines() && first >= 0 && last < len(u)
		if k.uv {
			f2, l2 := func(off int) (int, int) {
				if k.vertical {
					return off - before, off + (k.lines()-1)*stride + after
				}
				return off - before*stride, off + after*stride + k.lines() - 1
			}(voff)
			ok = ok && f2 >= 0 && l2 < len(v)
		}

		gu, gv := append([]byte(nil), u...), append([]byte(nil), v...)
		var panicked bool
		func() {
			defer func() { panicked = recover() != nil }()
			vp8Public(k, gu, gv, uoff, voff, stride, thr)
		}()
		if panicked == ok {
			t.Fatalf("%s: panicked=%v but footprint ok=%v", k, panicked, ok)
		}
		if panicked {
			if !bytes.Equal(gu, u) || !bytes.Equal(gv, v) {
				t.Fatal("a refused call wrote to a plane")
			}
			return
		}
		wu, wv := append([]byte(nil), u...), append([]byte(nil), v...)
		vp8Reference(k, wu, wv, uoff, voff, stride, thr)
		if !bytes.Equal(gu, wu) || k.uv && !bytes.Equal(gv, wv) {
			t.Fatalf("%s: differs from the reference", k)
		}
	})
}

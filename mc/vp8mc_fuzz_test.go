package mc

import (
	"bytes"
	"math/rand"
	"testing"
)

// FuzzVP8Predict: any bytes, positions, size, origin and strides. A call whose
// footprint does not fit, or whose positions are out of range, panics and
// writes nothing; any other equals the scalar reference (or the copy).
func FuzzVP8Predict(f *testing.F) {
	r := rand.New(rand.NewSource(8))
	pl := convPlane(r, 80*80, 0)
	f.Add(pl, uint16(2*80+2), uint16(80), uint16(16), uint16(16), uint8(4), uint8(4), false)
	f.Add(pl, uint16(2*80+2), uint16(80), uint16(8), uint16(4), uint8(3), uint8(0), false)
	f.Add(pl, uint16(2*80+2), uint16(80), uint16(4), uint16(4), uint8(0), uint8(7), true)
	f.Add(pl, uint16(0), uint16(70), uint16(12), uint16(9), uint8(5), uint8(2), true)
	f.Add(pl, uint16(5), uint16(64), uint16(32), uint16(3), uint8(0), uint8(0), false)
	f.Add(pl, uint16(3), uint16(80), uint16(16), uint16(17), uint8(9), uint8(1), false)
	f.Add(pl[:200], uint16(100), uint16(16), uint16(8), uint16(8), uint8(1), uint8(1), true)

	f.Fuzz(func(t *testing.T, src []byte, offIn, ssIn, wIn, hIn uint16, xoIn, yoIn uint8, bil bool) {
		fam := famSix
		if bil {
			fam = famBil
		}
		xo, yo := int(xoIn)%10, int(yoIn)%10 // 8 and 9 are out of range
		w, h := int(wIn)%65, int(hIn)%40
		off, ss := int(offIn), int(ssIn)%200
		ds := w + int(offIn)%7
		rb, cb, rows, cols := fam.footprint(xo%8, yo%8, w, h)
		ok := xo < 8 && yo < 8 && (w == 0 || h == 0 || (off >= rb*ss+cb && off+(rows-rb-1)*ss+(cols-cb) <= len(src)))
		dst := make([]byte, 3)
		if h > 0 && w > 0 {
			dst = make([]byte, (h-1)*ds+w+3)
		}
		for i := range dst {
			dst[i] = byte(i * 7)
		}
		before := append([]byte(nil), dst...)
		var panicked bool
		func() {
			defer func() { panicked = recover() != nil }()
			fam.run(dst, ds, src, off, ss, xo, yo, w, h)
		}()
		if panicked == ok {
			t.Fatalf("panicked=%v but footprint ok=%v", panicked, ok)
		}
		if panicked {
			if !bytes.Equal(dst, before) {
				t.Fatal("a refused call wrote to the destination")
			}
			return
		}
		want := append([]byte(nil), before...)
		switch {
		case w == 0 || h == 0:
		case xo|yo == 0:
			for y := 0; y < h; y++ {
				copy(want[y*ds:y*ds+w], src[off+y*ss:])
			}
		default:
			fam.ref(want, ds, src, off, ss, xo, yo, w, h)
		}
		if !bytes.Equal(dst, want) {
			t.Fatal("differs from the reference")
		}
	})
}

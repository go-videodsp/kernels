package mc

import (
	"bytes"
	"math/rand"
	"testing"
)

// FuzzVP9Convolve: any bytes, taps, size, offset and strides. A call whose
// footprint does not fit panics and writes nothing; any other equals the
// scalar reference (so, for taps the exactness proof rejects, the fallback).
func FuzzVP9Convolve(f *testing.F) {
	r := rand.New(rand.NewSource(8))
	pl := convPlane(r, 80*80, 0)
	rows := func(t [8]int16) []byte {
		b := make([]byte, 0, 16)
		for _, v := range t {
			b = append(b, byte(v), byte(v>>8))
		}
		return b
	}
	f.Add(pl, rows(vp9Regular[5]), rows(vp9Sharp[9]), uint16(0), uint16(80), uint16(16), uint16(16), uint8(2), false)
	f.Add(pl, rows(vp9Smooth[3]), rows(vp9Regular[8]), uint16(7), uint16(70), uint16(4), uint16(9), uint8(0), true)
	f.Add(pl, rows([8]int16{-128, 127, 127, -128, 127, -128, 0, 0}), rows(vp9Sharp[1]), uint16(1), uint16(64), uint16(32), uint16(3), uint8(1), true)
	f.Add(pl[:200], rows(vp9Sharp[4]), rows(vp9Sharp[4]), uint16(100), uint16(16), uint16(8), uint16(8), uint8(2), false)

	f.Fuzz(func(t *testing.T, src, tapsH, tapsV []byte, offIn, ssIn, wIn, hIn uint16, kind uint8, avg bool) {
		var th, tv [8]int16
		for i := 0; i < 8; i++ {
			if len(tapsH) >= 2*i+2 {
				th[i] = int16(uint16(tapsH[2*i]) | uint16(tapsH[2*i+1])<<8)
			}
			if len(tapsV) >= 2*i+2 {
				tv[i] = int16(uint16(tapsV[2*i]) | uint16(tapsV[2*i+1])<<8)
			}
		}
		c := convCall{int(kind) % 3, avg}
		w, h := int(wIn)%129, int(hIn)%80
		off, ss := int(offIn), int(ssIn)%200
		ds := w + int(offIn)%7
		cols, nrows := c.footprint(w, h)
		ok := w == 0 || h == 0 || (off+(nrows-1)*ss+cols <= len(src))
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
			c.run(dst, ds, src, off, ss, &th, &tv, w, h)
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
		if w != 0 && h != 0 {
			c.ref(want, ds, src, off, ss, &th, &tv, w, h)
		}
		if !bytes.Equal(dst, want) {
			t.Fatal("differs from the reference")
		}
	})
}

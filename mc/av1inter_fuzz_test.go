package mc

import "testing"

// FuzzAV1Inter: any samples, taps, size, rounding and bit depth. A footprint
// that does not fit panics and writes nothing; any other call equals the
// scalar reference of the specification's loops.
func FuzzAV1Inter(f *testing.F) {
	tp := func(t [8]int16) []byte {
		b := make([]byte, 0, 16)
		for _, v := range t {
			b = append(b, byte(v), byte(v>>8))
		}
		return b
	}
	reg := tp([8]int16{0, 2, -6, 126, 8, -2, 0, 0})
	sharp := tp([8]int16{-4, 12, -24, 40, 100, -30, 10, -4})
	// w, h, bit depth, round0, round1, extra stride, short source.
	f.Add([]byte{1, 2, 3, 250, 99, 0, 255, 17}, reg, sharp, uint8(16), uint8(8), uint8(8), uint8(3), uint8(11), uint8(0), false)
	f.Add([]byte{255, 3, 255, 3, 0, 0, 1, 2}, sharp, reg, uint8(4), uint8(4), uint8(10), uint8(3), uint8(7), uint8(3), false)
	f.Add([]byte{9, 8, 7, 6}, tp([8]int16{-128, 127, 127, -128, 127, -128, 0, 0}), reg, uint8(8), uint8(9), uint8(12), uint8(5), uint8(9), uint8(1), false)
	f.Add([]byte{5, 5, 5}, reg, reg, uint8(32), uint8(2), uint8(8), uint8(3), uint8(11), uint8(0), true)
	f.Add([]byte{1}, tp([8]int16{3000, -2000, 3000, -2000, 3000, -2000, 3000, -2000}), reg, uint8(8), uint8(5), uint8(12), uint8(3), uint8(11), uint8(0), false)

	f.Fuzz(func(t *testing.T, samples, tapsH, tapsV []byte, wIn, hIn, bdIn, r0In, r1In, extra uint8, short bool) {
		var th, tv [8]int16
		for i := 0; i < 8; i++ {
			if len(tapsH) >= 2*i+2 {
				th[i] = int16(uint16(tapsH[2*i]) | uint16(tapsH[2*i+1])<<8)
			}
			if len(tapsV) >= 2*i+2 {
				tv[i] = int16(uint16(tapsV[2*i]) | uint16(tapsV[2*i+1])<<8)
			}
		}
		w, h := 1+int(wIn)%av1MaxBlock, 1+int(hIn)%40
		bd := 8 + 2*(int(bdIn)%3)
		r0, r1 := uint(r0In)%31, uint(r1In)%31 // the whole contract, 0..30
		ss := w + 7 + int(extra)%9
		n := (h+6)*ss + w + 7
		src := make([]uint16, n)
		for i := range src {
			if len(samples) > 0 {
				v := uint16(samples[i%len(samples)]) | uint16(samples[(i*7+1)%len(samples)])<<8
				src[i] = v & (1<<bd - 1)
			}
		}
		if short {
			src = src[:n-1]
		}
		dst := make([]int32, w*h)
		for i := range dst {
			dst[i] = -3
		}
		var panicked bool
		func() {
			defer func() { panicked = recover() != nil }()
			AV1Inter(dst, w, h, src, ss, &th, &tv, r0, r1, bd, make([]int16, AV1InterScratchLen(w, h)))
		}()
		if panicked != short {
			t.Fatalf("panicked=%v with short=%v", panicked, short)
		}
		if panicked {
			for i, v := range dst {
				if v != -3 {
					t.Fatalf("a refused call wrote dst[%d]", i)
				}
			}
			return
		}
		want := make([]int32, w*h)
		av1InterRef(want, w, h, src, ss, &th, &tv, r0, r1)
		for i := range want {
			if dst[i] != want[i] {
				t.Fatalf("%dx%d bd=%d: out[%d]=%d, reference %d", w, h, bd, i, dst[i], want[i])
			}
		}
	})
}

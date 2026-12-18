package mc

import (
	"bytes"
	"math/rand"
	"testing"
)

// VP9Convolve8Trusted equals the checked VP9Convolve8Into on every target
// (the guard-page test is unix only, this one covers the code everywhere).
func TestVP9ConvTrustedMatchesChecked(t *testing.T) {
	r := rand.New(rand.NewSource(5))
	var scratch [VP9ConvScratch]byte
	for _, wh := range [][2]int{{4, 4}, {8, 5}, {16, 3}, {32, 9}, {64, 7}, {96, 2}, {12, 4}, {1, 1}, {64, 64}} {
		w, h := wh[0], wh[1]
		for _, sub := range [][2]int{{0, 0}, {5, 0}, {0, 9}, {3, 11}} {
			for _, avg := range []bool{false, true} {
				ss, ds := w+16, w+1
				src := make([]byte, (h+8)*ss)
				for i := range src {
					src[i] = byte(r.Intn(256))
				}
				d0 := make([]byte, (h-1)*ds+w)
				for i := range d0 {
					d0[i] = byte(r.Intn(256))
				}
				off := 4*ss + 4
				want := append([]byte(nil), d0...)
				VP9Convolve8Into(want, ds, src, off, ss, &scratch, 1, sub[0], sub[1], w, h, avg)
				got := append([]byte(nil), d0...)
				VP9Convolve8Trusted(&got[0], ds, &src[off], ss, &scratch, 1, sub[0], sub[1], w, h, avg)
				if !bytes.Equal(got, want) {
					t.Fatalf("%dx%d sub %v avg %v: differs", w, h, sub, avg)
				}
			}
		}
	}
}

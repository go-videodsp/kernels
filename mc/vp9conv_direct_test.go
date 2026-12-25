package mc

import (
	"bytes"
	"math/rand"
	"testing"
)

// directAgrees runs VP9Convolve8Direct and the checked VP9Convolve8Into on the
// same block and reports whether the destinations are the same bytes.
func directAgrees(r *rand.Rand, w, h, subX, subY int, avg bool) bool {
	var want, got [VP9ConvScratch]byte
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
	a := append([]byte(nil), d0...)
	VP9Convolve8Into(a, ds, src, off, ss, &want, 1, subX, subY, w, h, avg)
	b := append([]byte(nil), d0...)
	VP9Convolve8Direct(&b[0], ds, &src[off], ss, &got, 1, subX, subY, w, h, avg)
	return bytes.Equal(a, b)
}

// Every width class, every position form, with and without averaging, and the
// 2-D blocks larger than the scratch.
func TestVP9ConvDirectMatchesChecked(t *testing.T) {
	r := rand.New(rand.NewSource(7))
	for _, wh := range [][2]int{{4, 4}, {4, 8}, {8, 5}, {16, 3}, {32, 9}, {64, 7}, {96, 2}, {12, 4}, {1, 1}, {64, 64}, {128, 4}, {16, 80}} {
		for _, sub := range [][2]int{{0, 0}, {5, 0}, {0, 9}, {3, 11}} {
			for _, avg := range []bool{false, true} {
				if !directAgrees(r, wh[0], wh[1], sub[0], sub[1], avg) {
					t.Fatalf("%v sub %v avg %v: differs", wh, sub, avg)
				}
			}
		}
	}
}

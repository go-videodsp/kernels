package mc

import (
	"bytes"
	"math/rand"
	"testing"
)

// TestVP9ConvolveIntoAllPhases runs the small blocks (the widths 4 and 8, odd
// and even heights) through VP9Convolve8Into for every filter, every one of the
// 16x16 position pairs and both averaging forms, on planes of every content
// flavour of convPlane, and compares each with the scalar reference.
func TestVP9ConvolveIntoAllPhases(t *testing.T) {
	r := rand.New(rand.NewSource(97))
	var scratch [VP9ConvScratch]byte
	for _, w := range []int{4, 8} {
		for _, h := range []int{1, 2, 3, 4, 5, 8, 9, 16, 17, 64} {
			for filter := 0; filter < 4; filter++ {
				for subX := 0; subX < 16; subX++ {
					for subY := 0; subY < 16; subY++ {
						for _, avg := range []bool{false, true} {
							ss := w + 7 + r.Intn(9)
							ds := w + r.Intn(5)
							off := 3*ss + 3 + r.Intn(3)
							flavour := r.Intn(4)
							src := convPlane(r, off+(h+4)*ss+w+4, flavour)
							dst := convPlane(r, (h-1)*ds+w+r.Intn(4), r.Intn(4))
							want := append([]byte(nil), dst...)
							intoWant(want, ds, src, off, ss, filter, subX, subY, w, h, avg)
							r.Read(scratch[:])
							VP9Convolve8Into(dst, ds, src, off, ss, &scratch, filter, subX, subY, w, h, avg)
							if !bytes.Equal(dst, want) {
								t.Fatalf("w=%d h=%d filter=%d pos=%d,%d avg=%v flavour=%d differs from the reference", w, h, filter, subX, subY, avg, flavour)
							}
						}
					}
				}
			}
		}
	}
}

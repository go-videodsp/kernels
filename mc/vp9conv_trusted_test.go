//go:build unix

package mc

import (
	"bytes"
	"fmt"
	"math/rand"
	"runtime/debug"
	"testing"
)

// VP9Convolve8Trusted on buffers that are exactly the footprint, end-aligned
// and start-aligned against an inaccessible page (any access outside the
// contract faults), gives the bytes of the checked VP9Convolve8Into and of the
// scalar reference, for every form, filter, width and average flag.
func TestVP9ConvTrustedGuardPages(t *testing.T) {
	old := debug.SetPanicOnFault(true)
	defer debug.SetPanicOnFault(old)
	r := rand.New(rand.NewSource(77))
	var scratch [VP9ConvScratch]byte
	for _, atEnd := range []bool{true, false} {
		for _, wh := range [][2]int{{4, 4}, {8, 5}, {16, 3}, {32, 9}, {64, 7}, {96, 2}, {12, 4}, {1, 1}, {64, 64}, {2, 3}} {
			w, h := wh[0], wh[1]
			for _, sub := range [][2]int{{0, 0}, {5, 0}, {0, 9}, {3, 11}, {15, 1}} {
				subX, subY := sub[0], sub[1]
				for _, avg := range []bool{false, true} {
					for filter := 0; filter < 4; filter++ {
						t.Run(fmt.Sprintf("end=%v/%dx%d/%d,%d/avg=%v/f%d", atEnd, w, h, subX, subY, avg, filter), func(t *testing.T) {
							var rb, ra, cb, ca int
							if subY != 0 {
								rb, ra = 3, 4
							}
							if subX != 0 {
								cb, ca = 3, 4
							}
							ss, ds := cb+w+ca+r.Intn(3), w+r.Intn(3)
							ns := (rb+h+ra-1)*ss + cb + w + ca
							nd := (h-1)*ds + w
							src := guarded(t, ns, atEnd)
							dst := guarded(t, nd, atEnd)
							for i := range src {
								src[i] = byte(r.Intn(256))
							}
							for i := range dst {
								dst[i] = byte(r.Intn(256))
							}
							off := rb*ss + cb
							want := append([]byte(nil), dst...)
							VP9Convolve8Into(want, ds, src, off, ss, &scratch, filter, subX, subY, w, h, avg)
							ref := append([]byte(nil), dst...)
							intoWant(ref, ds, src, off, ss, filter, subX, subY, w, h, avg)
							if !bytes.Equal(want, ref) {
								t.Fatal("checked entry differs from the reference")
							}
							VP9Convolve8Trusted(&dst[0], ds, &src[off], ss, &scratch, filter, subX, subY, w, h, avg)
							if !bytes.Equal(dst, want) {
								t.Fatal("trusted entry differs from the checked one")
							}
						})
					}
				}
			}
		}
	}
}

func BenchmarkVP9ConvTrustedVsChecked(b *testing.B) {
	var scratch [VP9ConvScratch]byte
	src := make([]byte, 80*80)
	dst := make([]byte, 64*64)
	for _, n := range []int{4, 8, 16} {
		off := 3*80 + 3
		b.Run(fmt.Sprintf("checked/%d", n), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				VP9Convolve8Into(dst, 64, src, off, 80, &scratch, 0, 5, 9, n, n, false)
			}
		})
		b.Run(fmt.Sprintf("trusted/%d", n), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				VP9Convolve8Trusted(&dst[0], 64, &src[off], 80, &scratch, 0, 5, 9, n, n, false)
			}
		})
	}
}

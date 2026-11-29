//go:build unix

package mc

import (
	"bytes"
	"fmt"
	"math/rand"
	"runtime/debug"
	"testing"
)

// Every kernel on a source and a destination that are exactly their footprint,
// end-aligned and start-aligned against an inaccessible page: any access
// outside the taps of the block (not one sample a zero tap would multiply), or
// any write outside the rows, faults.
func TestVP8MCGuardPages(t *testing.T) {
	old := debug.SetPanicOnFault(true)
	defer debug.SetPanicOnFault(old)
	r := rand.New(rand.NewSource(12))
	for _, atEnd := range []bool{true, false} {
		for _, f := range []mcFam{famSix, famBil} {
			for _, wh := range [][2]int{{4, 4}, {8, 4}, {8, 8}, {16, 16}, {16, 3}, {12, 4}, {32, 2}} {
				w, h := wh[0], wh[1]
				t.Run(fmt.Sprintf("end=%v/%v/%dx%d", atEnd, f, w, h), func(t *testing.T) {
					for xo := 0; xo < 8; xo += 1 + r.Intn(3) {
						for yo := 0; yo < 8; yo += 1 + r.Intn(3) {
							rb, cb, rows, cols := f.footprint(xo, yo, w, h)
							for _, pad := range []int{0, 5} {
								ss, ds := cols+pad, w+pad
								ns, nd := (rows-1)*ss+cols, (h-1)*ds+w
								for round := 0; round < 4; round++ {
									src := guarded(t, ns, atEnd)
									dst := guarded(t, nd, atEnd)
									for i := range src {
										src[i] = byte(r.Intn(256))
									}
									for i := range dst {
										dst[i] = byte(r.Intn(256))
									}
									want := append([]byte(nil), dst...)
									o := rb*ss + cb
									if xo|yo == 0 {
										f.run(dst, ds, src, o, ss, xo, yo, w, h)
										for y := 0; y < h; y++ {
											if !bytes.Equal(dst[y*ds:y*ds+w], src[o+y*ss:o+y*ss+w]) {
												t.Fatalf("copy: row %d differs", y)
											}
										}
										continue
									}
									f.ref(want, ds, src, o, ss, xo, yo, w, h)
									f.run(dst, ds, src, o, ss, xo, yo, w, h)
									if !bytes.Equal(dst, want) {
										t.Fatalf("positions %d,%d pad %d round %d: differs from the reference", xo, yo, pad, round)
									}
								}
							}
						}
					}
				})
			}
		}
	}
}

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
// outside the taps of the block, or any write outside the rows, faults.
func TestVP9ConvGuardPages(t *testing.T) {
	old := debug.SetPanicOnFault(true)
	defer debug.SetPanicOnFault(old)
	r := rand.New(rand.NewSource(12))
	for _, atEnd := range []bool{true, false} {
		for _, c := range convCalls {
			for _, wh := range [][2]int{{4, 4}, {8, 5}, {16, 3}, {32, 9}, {64, 7}, {96, 2}, {12, 4}} {
				w, h := wh[0], wh[1]
				t.Run(fmt.Sprintf("end=%v/%v/%dx%d", atEnd, c, w, h), func(t *testing.T) {
					cols, rows := c.footprint(w, h)
					for _, pad := range []int{0, 5} {
						ss, ds := cols+pad, w+pad
						ns, nd := (rows-1)*ss+cols, (h-1)*ds+w
						for round := 0; round < 12; round++ {
							src := guarded(t, ns, atEnd)
							dst := guarded(t, nd, atEnd)
							for i := range src {
								src[i] = byte(r.Intn(256))
							}
							for i := range dst {
								dst[i] = byte(r.Intn(256))
							}
							want := append([]byte(nil), dst...)
							th, tv := &vp9Regular[1+r.Intn(15)], &vp9Sharp[1+r.Intn(15)]
							c.ref(want, ds, src, 0, ss, th, tv, w, h)
							c.run(dst, ds, src, 0, ss, th, tv, w, h)
							if !bytes.Equal(dst, want) {
								t.Fatalf("pad %d round %d: differs from the reference", pad, round)
							}
						}
					}
				})
			}
		}
	}
}

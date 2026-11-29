//go:build unix

package lf

import (
	"bytes"
	"fmt"
	"math/rand"
	"runtime/debug"
	"testing"
)

// vp9Footprint is the offset of q0 of line 0 and the length of a plane that is
// exactly the footprint of a kernel.
func vp9Footprint(level vp9Level, vertical bool, stride int) (off, n int) {
	before, after := 4, 3
	if level == vp9L16 {
		before, after = 8, 7
	}
	if vertical {
		return before, 15*stride + before + after + 1
	}
	return before * stride, (before+after)*stride + 16
}

// Every kernel on a plane that is exactly its footprint, end-aligned and
// start-aligned against an inaccessible page: any access outside the taps of
// the sixteen lines faults.
func TestVP9GuardPages(t *testing.T) {
	old := debug.SetPanicOnFault(true)
	defer debug.SetPanicOnFault(old)
	r := rand.New(rand.NewSource(11))
	for _, atEnd := range []bool{true, false} {
		for _, level := range vp9Levels {
			for _, vertical := range []bool{false, true} {
				for _, stride := range []int{16, 23, 64} {
					name := fmt.Sprintf("end=%v/%s/stride=%d", atEnd, vp9Name(level, vertical), stride)
					t.Run(name, func(t *testing.T) {
						off, n := vp9Footprint(level, vertical, stride)
						for round := 0; round < 60; round++ {
							pl := guarded(t, n, atEnd)
							base := r.Intn(256)
							for i := range pl {
								pl[i] = byte(clip3(0, 255, base+r.Intn(5)-2+(i%stride)/8*r.Intn(3)))
							}
							want := append([]byte(nil), pl...)
							t0, t1 := vp9Thresholds(r), vp9Thresholds(r)
							if level == vp9L16 {
								t1 = t0
							}
							vp9RefEdge(want, off, stride, vertical, level, 16, t0, t1)
							vp9Public(pl, off, stride, vertical, level, t0, t1)
							if !bytes.Equal(pl, want) {
								t.Fatalf("round %d: differs from the reference", round)
							}
						}
					})
				}
			}
		}
	}
}

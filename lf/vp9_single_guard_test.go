//go:build unix

package lf

import (
	"bytes"
	"fmt"
	"math/rand"
	"runtime/debug"
	"testing"
)

// vp9Footprint8 is vp9Footprint for eight lines.
func vp9Footprint8(level vp9Level, vertical bool, stride int) (off, n int) {
	before, after := 4, 3
	if level == vp9L16 {
		before, after = 8, 7
	}
	if vertical {
		return before, 7*stride + before + after + 1
	}
	return before * stride, (before+after)*stride + 8
}

// Every eight-line kernel on a plane that is exactly its footprint, end-aligned
// and start-aligned against an inaccessible page: any access outside the taps
// of the eight lines faults.
func TestVP9SingleGuardPages(t *testing.T) {
	old := debug.SetPanicOnFault(true)
	defer debug.SetPanicOnFault(old)
	r := rand.New(rand.NewSource(12))
	for _, atEnd := range []bool{true, false} {
		for _, level := range vp9Levels {
			for _, vertical := range []bool{false, true} {
				for _, stride := range []int{16, 23, 64} {
					name := fmt.Sprintf("end=%v/%s/stride=%d", atEnd, vp9Name(level, vertical), stride)
					t.Run(name, func(t *testing.T) {
						off, n := vp9Footprint8(level, vertical, stride)
						for round := 0; round < 60; round++ {
							pl := guarded(t, n, atEnd)
							base := r.Intn(256)
							for i := range pl {
								pl[i] = byte(clip3(0, 255, base+r.Intn(5)-2+(i%stride)/8*r.Intn(3)))
							}
							want := append([]byte(nil), pl...)
							th := vp9Thresholds(r)
							vp9RefEdge(want, off, stride, vertical, level, 8, th, th)
							vp9Public8(pl, off, stride, vertical, level, th)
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

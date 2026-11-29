//go:build unix

package lf

import (
	"bytes"
	"fmt"
	"math/rand"
	"runtime/debug"
	"testing"
)

// Every kernel on planes that are exactly its footprint, end-aligned and
// start-aligned against an inaccessible page: any access outside the taps of
// the filtered lines faults.
func TestVP8GuardPages(t *testing.T) {
	old := debug.SetPanicOnFault(true)
	defer debug.SetPanicOnFault(old)
	r := rand.New(rand.NewSource(12))
	for _, atEnd := range []bool{true, false} {
		for _, k := range vp8Kernels {
			strides := []int{16, 23, 64}
			if k.uv {
				strides = []int{8, 23, 64}
			}
			for _, stride := range strides {
				name := fmt.Sprintf("end=%v/%s/stride=%d", atEnd, k, stride)
				t.Run(name, func(t *testing.T) {
					off, n := k.footprint(stride)
					for round := 0; round < 60; round++ {
						a := guarded(t, n, atEnd)
						var b []byte
						if k.uv {
							b = guarded(t, n, atEnd)
						}
						base := r.Intn(256)
						for _, pl := range [][]byte{a, b} {
							for i := range pl {
								pl[i] = byte(clip3(0, 255, base+r.Intn(5)-2+(i%stride)/8*r.Intn(3)))
							}
						}
						wantA, wantB := append([]byte(nil), a...), append([]byte(nil), b...)
						th := vp8Thresholds(r)
						vp8Reference(k, wantA, wantB, off, off, stride, th)
						vp8Public(k, a, b, off, off, stride, th)
						if !bytes.Equal(a, wantA) || !bytes.Equal(b, wantB) {
							t.Fatalf("round %d: differs from the reference", round)
						}
					}
				})
			}
		}
	}
}

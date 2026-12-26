//go:build unix

package lf

import (
	"bytes"
	"fmt"
	"math/rand"
	"runtime/debug"
	"testing"
)

// VP8FilterRow on planes that are exactly the windows of the row, against an
// inaccessible page at either end.
func TestVP8FilterRowGuardPages(t *testing.T) {
	old := debug.SetPanicOnFault(true)
	defer debug.SetPanicOnFault(old)
	r := rand.New(rand.NewSource(13))
	for _, atEnd := range []bool{true, false} {
		for _, pad := range []int{0, 7, 48} {
			for round := 0; round < 40; round++ {
				n := 1 + r.Intn(3)
				want := vp8ExactRow(r, n, pad)
				got := want
				got.y, got.u, got.v = guarded(t, len(want.y), atEnd), guarded(t, len(want.u), atEnd), guarded(t, len(want.v), atEnd)
				copy(got.y, want.y)
				copy(got.u, want.u)
				copy(got.v, want.v)
				mbs := vp8RandomRow(r, n)
				for i := range mbs {
					mbs[i].Edges = vp8AllEdges
				}
				want.perEdge(mbs)
				got.filter(mbs)
				if !got.equal(want) {
					t.Fatalf("atEnd=%v pad %d: differs from the per-edge calls", atEnd, pad)
				}
			}
		}
	}
}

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

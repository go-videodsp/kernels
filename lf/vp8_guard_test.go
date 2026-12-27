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

// The inner edges of one macroblock against the scalar reference, on a luma
// plane that is exactly the sixteen by sixteen block and an inaccessible page at
// either end. The luma block is filtered three edges at a time, each edge
// reading what the one before it wrote, so every branch of the filter has to be
// reached at every edge.
func TestVP8InnerEdgesOfOneBlock(t *testing.T) {
	old := debug.SetPanicOnFault(true)
	defer debug.SetPanicOnFault(old)
	r := rand.New(rand.NewSource(14))
	inner := [2]vp8Kernel{{vp8Inner, true, false}, {vp8Inner, false, false}}
	var seen [2][3]vp8Branches
	for _, atEnd := range []bool{true, false} {
		for _, ys := range []int{16, 23, 64} {
			for round := 0; round < 400; round++ {
				const cs = 8
				y := guarded(t, 15*ys+16, atEnd)
				// A level per four by four cell and noise on top: steps at the
				// edges, activity between them.
				base, step, noise := r.Intn(256), 1+r.Intn(24), 1+r.Intn(1+r.Intn(12))
				var cell [4][64]int
				for i := range cell {
					for j := range cell[i] {
						cell[i][j] = r.Intn(step)
					}
				}
				for i := range y {
					y[i] = byte(clip3(0, 255, base+cell[i/ys/4][i%ys/4]+r.Intn(noise)))
				}
				u, v := smoothPlane(r, 7*cs+8), smoothPlane(r, 7*cs+8)
				want, wantU, wantV := append([]byte(nil), y...), append([]byte(nil), u...), append([]byte(nil), v...)
				th := vp8Thresholds(r)
				th.blimit = min(th.blimit, 254) // 255 takes the scalar path
				if round%2 == 0 {
					th = vp8Thr{uint8(20 + r.Intn(120)), uint8(4 + r.Intn(30)), uint8(r.Intn(4))}
				}
				for d, k := range inner {
					ts := ys
					if k.vertical {
						ts = 1
					}
					for e := range seen[d] {
						off := 4 * (e + 1) * ts
						c := vp8Count(want, off, ys, k, th)
						seen[d][e].rejected += c.rejected
						seen[d][e].hev += c.hev
						seen[d][e].calm += c.calm
						vp8RefEdge(want, off, ys, k.vertical, vp8Inner, 16, th)
					}
					uvOff := 4 * cs
					if k.vertical {
						uvOff = 4
					}
					vp8RefEdge(wantU, uvOff, cs, k.vertical, vp8Inner, 8, th)
					vp8RefEdge(wantV, uvOff, cs, k.vertical, vp8Inner, 8, th)
				}
				VP8FilterRow(y, u, v, 0, 0, 0, ys, cs, []VP8MBFilter{{BLimit: th.blimit, Limit: th.limit, Thresh: th.thresh, Edges: VP8Inner}})
				if !bytes.Equal(y, want) || !bytes.Equal(u, wantU) || !bytes.Equal(v, wantV) {
					t.Fatalf("atEnd=%v stride %d round %d %+v: differs from the reference", atEnd, ys, round, th)
				}
			}
		}
	}
	for d := range seen {
		for e, c := range seen[d] {
			if c.rejected < 500 || c.hev < 500 || c.calm < 500 {
				t.Errorf("%s edge %d: branch counts too low: %+v", inner[d], e+1, c)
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

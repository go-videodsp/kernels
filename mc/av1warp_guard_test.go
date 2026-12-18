//go:build unix && (amd64 || arm64) && !purego

package mc

import (
	"math/rand"
	"runtime/debug"
	"testing"
)

// The warp kernels touch exactly the 15x15 footprint and the 8x8 output: the
// source is cut to the last sample a tap names, the destination to its exact
// size, each against an inaccessible page at its start or its end.
func TestAV1WarpGuarded(t *testing.T) {
	if !av1KernelsActive() {
		t.Skip("no kernels on this CPU")
	}
	old := debug.SetPanicOnFault(true)
	defer debug.SetPanicOnFault(old)
	r := rand.New(rand.NewSource(3))
	tab := warpTable(r)
	f := NewAV1WarpFilters(tab)
	for _, ss := range []int{15, 16, 21, 40} {
		for _, atEnd := range []bool{true, false} {
			for it := 0; it < 50; it++ {
				src := guardedU16(t, 14*ss+15, atEnd)
				for i := range src {
					src[i] = uint16(r.Intn(1024))
				}
				ds := 8 + r.Intn(4)
				dst := guardedI32(t, 7*ds+8, atEnd)
				sx4, alpha, beta := shear(r)
				sy4, gamma, delta := shear(r)
				AV1WarpBlock(dst, ds, 8, 8, src, ss, f, sx4, sy4, alpha, beta, gamma, delta, 3, 11, 10)
				want := warpOracle(tab, func(x, y int) int { return int(src[(y+7)*ss+x+7]) }, sx4, sy4, alpha, beta, gamma, delta, 3, 11)
				for i := 0; i < 8; i++ {
					for j := 0; j < 8; j++ {
						if int(dst[i*ds+j]) != want[i][j] {
							t.Fatalf("ss=%d atEnd=%v: (%d,%d)=%d, oracle %d", ss, atEnd, i, j, dst[i*ds+j], want[i][j])
						}
					}
				}
			}
		}
	}
}

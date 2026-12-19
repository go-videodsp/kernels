//go:build amd64 && !purego

package lf

import (
	"math/rand"
	"testing"
	"time"
)

// withoutAVX2 runs f with the AVX2 kernels switched off, so the portable path
// answers on a machine that has them.
func withoutAVX2(t *testing.T, f func()) {
	t.Helper()
	was := av1AVX2
	av1AVX2 = false
	defer func() { av1AVX2 = was }()
	f()
}

func TestAV1EdgeNoAVX2(t *testing.T) {
	withoutAVX2(t, func() {
		rng := rand.New(rand.NewSource(11))
		for n := 0; n < 5000; n++ {
			c := av1Draw(rng)
			pix := av1Plane(rng, av1W, av1H, c.bitDepth)
			av1Compare(t, pix, av1W, c, av1Off(c.vertical))
		}
	})
}

// TestAV1EdgeAVX2IsTaken fails when the dispatch silently stays on the
// portable code: the AVX2 kernel must be clearly faster on an edge that
// filters.
func TestAV1EdgeAVX2IsTaken(t *testing.T) {
	if !av1AVX2 {
		t.Skip("no AVX2 on this machine")
	}
	pix := make([]uint16, av1W*av1H)
	for i := range pix {
		pix[i] = uint16(500 + i%3)
	}
	off := av1Off(false)
	round := func() time.Duration {
		start := time.Now()
		for i := 0; i < 200000; i++ {
			AV1Edge(pix, off, av1W, false, 16, false, 8, 40, 150, 1, 10)
		}
		return time.Since(start)
	}
	fast := round()
	var slow time.Duration
	withoutAVX2(t, func() { slow = round() })
	if fast*3/2 > slow {
		t.Errorf("AVX2 %v is not clearly faster than portable %v", fast, slow)
	}
}

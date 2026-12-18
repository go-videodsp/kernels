package mc

import (
	"math/rand"
	"testing"
)

// AV1InterFast reports exactly the widths the kernels of this machine take:
// the same answer as the kernel entry itself, and never for w <= 0.
func TestAV1InterFast(t *testing.T) {
	narrow := [8]int16{-4, 12, -24, 40, 100, -30, 10, -4}
	if AV1InterFast(0) || AV1InterFast(-8) {
		t.Fatal("AV1InterFast accepts a non-positive width")
	}
	for w := 1; w <= 130; w++ {
		h := 4
		src := make([]uint16, (h+7)*(w+7))
		dst := make([]int32, w*h)
		took := av1Fast(dst, w, h, src, w+7, &narrow, &narrow, 3, 11, make([]int16, AV1InterScratchLen(w, h)))
		if got := AV1InterFast(w); got != took {
			t.Fatalf("AV1InterFast(%d) = %v, kernel took = %v", w, got, took)
		}
	}
}

// runInterCase checks AV1Inter against the oracle on a plane with padding
// (stride larger than the width read) for the given taps and roundings.
func runInterCase(t *testing.T, r *rand.Rand, bd int, r0, r1 uint, pad int, taps func() *[8]int16) {
	t.Helper()
	for _, w := range []int{2, 4, 5, 8, 16, 24, 64} {
		for _, h := range []int{1, 3, 8, 17} {
			pl := av1RandPlane(r, w+30+pad, h+30, bd)
			x, y := 3+r.Intn(20), 3+r.Intn(20)
			fh, fv := taps(), taps()
			want := av1Oracle(pl, x, y, w, h, fh, fv, r0, r1)
			got := make([]int32, w*h)
			AV1Inter(got, w, h, pl.pix[(y-3)*pl.stride+x-3:], pl.stride, fh, fv, r0, r1, bd, make([]int16, AV1InterScratchLen(w, h)))
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("bd=%d r0=%d r1=%d pad=%d %dx%d: out[%d]=%d, oracle %d", bd, r0, r1, pad, w, h, i, got[i], want[i])
				}
			}
		}
	}
}

// Roundings beyond fifteen are legal for the kernels' contract; the result
// must still equal the specification's loops.
func TestAV1InterLargeRounds(t *testing.T) {
	r := rand.New(rand.NewSource(11))
	for _, bd := range []int{8, 10, 12} {
		for _, rr := range [][2]uint{{16, 16}, {17, 20}, {20, 24}, {3, 25}, {24, 3}} {
			runInterCase(t, r, bd, rr[0], rr[1], 0, func() *[8]int16 { return av1Taps1(r, r.Intn(2) == 0) })
		}
	}
}

// Twelve-bit samples under wide filters mostly fail the sixteen-bit proof and
// take the scalar path; the answer is the same.
func TestAV1InterTwelveBitFallback(t *testing.T) {
	r := rand.New(rand.NewSource(12))
	for _, rr := range [][2]uint{{3, 11}, {5, 7}, {0, 0}} {
		runInterCase(t, r, 12, rr[0], rr[1], 0, func() *[8]int16 {
			var t [8]int16
			rest := 128
			for i := 0; i < 7; i++ {
				v := r.Intn(201) - 100
				t[i] = int16(v)
				rest -= v
			}
			t[7] = int16(rest)
			return &t
		})
	}
}

// A plane wider than the block read (padding after each row) gives the same
// result, with the kernel stepping by the stride.
func TestAV1InterPaddedPlane(t *testing.T) {
	r := rand.New(rand.NewSource(13))
	for _, bd := range []int{8, 10} {
		for _, pad := range []int{1, 5, 17, 100} {
			runInterCase(t, r, bd, 3, 11, pad, func() *[8]int16 { return av1Taps(r, r.Intn(2) == 0) })
		}
	}
}

// round1 = 7 is the compound-free prediction rounding at every depth.
func TestAV1InterRound1Seven(t *testing.T) {
	r := rand.New(rand.NewSource(14))
	for _, bd := range []int{8, 10, 12} {
		r0 := uint(3)
		if bd == 12 {
			r0 = 5
		}
		runInterCase(t, r, bd, r0, 7, 0, func() *[8]int16 { return av1Taps(r, r.Intn(2) == 0) })
	}
}

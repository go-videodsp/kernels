package mc

import (
	"fmt"
	"math/rand"
	"testing"
)

// av1Plane is a reference plane for the oracle: the block at (x, y) is the
// unscaled interior case, so no sample is clamped.
type av1Plane struct {
	pix    []uint16
	stride int
}

// av1Oracle is the block inter prediction process (7.11.3.4) for the unscaled
// case with the filter taps given directly, written as the specification's
// loops over the plane (position, not a pre-offset slice).
func av1Oracle(pl *av1Plane, x, y, w, h int, fh, fv *[8]int16, round0, round1 uint) []int32 {
	ih := ((h-1)*1024+1023)>>10 + 8
	inter := make([]int32, ih*w)
	rnd0 := int32(1) << round0 >> 1
	for r := 0; r < ih; r++ {
		for c := 0; c < w; c++ {
			var s int32
			for t := 0; t < 8; t++ {
				s += int32(fh[t]) * int32(pl.pix[(y+r-3)*pl.stride+x+c+t-3])
			}
			inter[r*w+c] = (s + rnd0) >> round0
		}
	}
	rnd1 := int32(1) << round1 >> 1
	out := make([]int32, w*h)
	for r := 0; r < h; r++ {
		for c := 0; c < w; c++ {
			var s int32
			for t := 0; t < 8; t++ {
				s += int32(fv[t]) * inter[(r+t)*w+c]
			}
			out[r*w+c] = (s + rnd1) >> round1
		}
	}
	return out
}

// av1Taps draws a filter shaped like the AV1 ones: eight taps summing to 128,
// four non-zero in the middle for the narrow variants.
func av1Taps(r *rand.Rand, narrow bool) *[8]int16 {
	for {
		if t := av1Taps1(r, narrow); av1Fits16(t, 3, 10) {
			return t
		}
	}
}

func av1Taps1(r *rand.Rand, narrow bool) *[8]int16 {
	var t [8]int16
	lo, hi := 0, 8
	if narrow {
		lo, hi = 2, 6
	}
	rest := 128
	for i := lo; i < hi-1; i++ {
		v := r.Intn(61) - 20
		t[i] = int16(v)
		rest -= v
	}
	t[hi-1] = int16(rest)
	return &t
}

func av1Sizes() []int { return []int{1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128} }

func av1RandPlane(r *rand.Rand, w, h, bd int) *av1Plane {
	pl := &av1Plane{make([]uint16, w*h), w}
	for i := range pl.pix {
		switch r.Intn(8) {
		case 0:
			pl.pix[i] = 0
		case 1:
			pl.pix[i] = uint16(1<<bd - 1)
		default:
			pl.pix[i] = uint16(r.Intn(1 << bd))
		}
	}
	return pl
}

// AV1Inter equals the specification's loops for every width and height, both
// bit depths, the usual roundings, and wide and narrow filters.
func TestAV1InterMatchesOracle(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	for _, bd := range []int{8, 10, 12} {
		for _, rr := range [][2]uint{{3, 11}, {3, 7}, {5, 9}, {5, 7}, {0, 0}} {
			for _, w := range av1Sizes() {
				for _, h := range []int{1, 2, 4, 5, 8, 16, 33, 128} {
					if w*h > 128*40 && r.Intn(4) != 0 {
						continue // keep the run short, still all the big shapes
					}
					pl := av1RandPlane(r, w+30, h+30, bd)
					x, y := 3+r.Intn(20), 3+r.Intn(20)
					fh, fv := av1Taps(r, r.Intn(2) == 0), av1Taps(r, r.Intn(2) == 0)
					want := av1Oracle(pl, x, y, w, h, fh, fv, rr[0], rr[1])
					got := make([]int32, w*h)
					AV1Inter(got, w, h, pl.pix[(y-3)*pl.stride+x-3:], pl.stride, fh, fv, rr[0], rr[1], bd, make([]int16, AV1InterScratchLen(w, h)))
					for i := range want {
						if got[i] != want[i] {
							t.Fatalf("bd=%d rounds=%v %dx%d: out[%d]=%d, oracle %d", bd, rr, w, h, i, got[i], want[i])
						}
					}
				}
			}
		}
	}
}

// Worst cases of the sixteen-bit proof: every sample at the maximum under the
// taps that give the largest positive and negative first-pass sums.
func TestAV1InterExtremes(t *testing.T) {
	taps := [][8]int16{
		{-2, 6, -12, 124, 18, -8, 4, -2},
		{-4, 12, -24, 40, 100, -30, 10, -4},
		{0, 0, 0, 128, 0, 0, 0, 0},
		{-128, 127, -128, 127, -128, 127, -128, 127},
	}
	for _, bd := range []int{8, 10, 12} {
		for _, pix := range []uint16{0, 1<<bd - 1} {
			for _, a := range taps {
				for _, b := range taps {
					w, h := 16, 8
					pl := &av1Plane{make([]uint16, 32*32), 32}
					for i := range pl.pix {
						pl.pix[i] = pix
						if i%3 == 0 && a[0] < 0 {
							pl.pix[i] = uint16(1<<bd-1) - pix
						}
					}
					a, b := a, b
					want := av1Oracle(pl, 8, 8, w, h, &a, &b, 3, 11)
					got := make([]int32, w*h)
					AV1Inter(got, w, h, pl.pix[5*32+5:], 32, &a, &b, 3, 11, bd, make([]int16, AV1InterScratchLen(w, h)))
					for i := range want {
						if got[i] != want[i] {
							t.Fatalf("bd=%d pix=%d taps %v %v: out[%d]=%d, oracle %d", bd, pix, a, b, i, got[i], want[i])
						}
					}
				}
			}
		}
	}
}

// Taps whose first pass can leave sixteen bits are refused by the proof and
// run the scalar reference: the result is still the specification's.
func TestAV1InterFallbackForWideTaps(t *testing.T) {
	r := rand.New(rand.NewSource(5))
	wide := [8]int16{3000, -2000, 3000, -2000, 3000, -2000, 3000, -2000}
	if av1Fits16(&wide, 3, 12) {
		t.Fatal("the proof accepted taps it cannot cover")
	}
	for _, w := range []int{4, 8, 16, 5} {
		pl := av1RandPlane(r, w+30, 30, 12)
		got := make([]int32, w*6)
		AV1Inter(got, w, 6, pl.pix, pl.stride, &wide, &wide, 3, 11, 12, make([]int16, AV1InterScratchLen(w, 6)))
		want := av1Oracle(pl, 3, 3, w, 6, &wide, &wide, 3, 11)
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("w=%d out[%d]=%d, oracle %d", w, i, got[i], want[i])
			}
		}
	}
}

// Both sides of the proof in AV1Inter: with AV1-shaped taps the kernel runs
// (av1Fast reports it and the result is the oracle's); with the wide taps the
// kernel alone would not give the oracle's result, so only the proof keeps it
// out.
func TestAV1InterProofGuardsKernel(t *testing.T) {
	if !av1KernelsActive() {
		t.Skip("no kernels on this machine")
	}
	r := rand.New(rand.NewSource(11))
	wide := [8]int16{3000, -2000, 3000, -2000, 3000, -2000, 3000, -2000}
	narrow := [8]int16{-4, 12, -24, 40, 100, -30, 10, -4}
	w, h := 16, 6
	pl := av1RandPlane(r, w+30, 30, 10)
	src := pl.pix
	for _, tc := range []struct {
		name string
		taps *[8]int16
		fits bool
	}{{"narrow", &narrow, true}, {"wide", &wide, false}} {
		if av1Fits16(tc.taps, 3, 10) != tc.fits {
			t.Fatalf("%s: proof = %v", tc.name, !tc.fits)
		}
		viaKernel := make([]int32, w*h)
		if !av1Fast(viaKernel, w, h, src, pl.stride, tc.taps, tc.taps, 3, 11, make([]int16, AV1InterScratchLen(w, h))) {
			t.Fatalf("%s: the kernel declined w=%d", tc.name, w)
		}
		want := av1Oracle(pl, 3, 3, w, h, tc.taps, tc.taps, 3, 11)
		same := true
		for i := range want {
			same = same && viaKernel[i] == want[i]
		}
		if same != tc.fits {
			t.Fatalf("%s: kernel equals oracle = %v, want %v", tc.name, same, tc.fits)
		}
	}
}

// AV1Inter hands AV1-shaped taps to the kernels: samples outside the stated bit
// depth (a contract violation whose result is unspecified but deterministic)
// leave sixteen bits in the kernel and not in the scalar loops, so the two
// disagree exactly when the kernel ran.
func TestAV1InterDispatchesToKernel(t *testing.T) {
	if !av1KernelsActive() {
		t.Skip("no kernels on this machine")
	}
	taps := [8]int16{-4, 12, -24, 40, 100, -30, 10, -4}
	w, h := 16, 4
	src := make([]uint16, (h+7)*(w+7))
	for i := range src {
		src[i] = 65535
	}
	got := make([]int32, w*h)
	AV1Inter(got, w, h, src, w+7, &taps, &taps, 3, 11, 8, make([]int16, AV1InterScratchLen(w, h)))
	ref := make([]int32, w*h)
	av1InterRef(ref, w, h, src, w+7, &taps, &taps, 3, 11)
	same := true
	for i := range ref {
		same = same && got[i] == ref[i]
	}
	if same {
		t.Fatal("AV1Inter did not run the kernel for AV1-shaped taps")
	}
}

// The kernels take the widths 4, 8 and 16 and decline the ones between,
// writing nothing.
func TestAV1FastWidths(t *testing.T) {
	if !av1KernelsActive() {
		t.Skip("no kernels on this machine")
	}
	narrow := [8]int16{-4, 12, -24, 40, 100, -30, 10, -4}
	for _, tc := range []struct {
		w    int
		take bool
	}{{4, true}, {8, true}, {16, true}, {1, false}, {2, false}, {5, false}, {6, false}, {12, false}} {
		h := 4
		src := make([]uint16, (h+7)*(tc.w+7))
		dst := make([]int32, tc.w*h)
		for i := range dst {
			dst[i] = -7
		}
		got := av1Fast(dst, tc.w, h, src, tc.w+7, &narrow, &narrow, 3, 11, make([]int16, AV1InterScratchLen(tc.w, h)))
		if got != tc.take {
			t.Fatalf("w=%d: av1Fast = %v, want %v", tc.w, got, tc.take)
		}
		if !tc.take {
			for i, v := range dst {
				if v != -7 {
					t.Fatalf("w=%d: declined call wrote dst[%d]=%d", tc.w, i, v)
				}
			}
		}
	}
}

// The proof accepts the sharpest AV1-shaped filters (sum of magnitudes up to
// 240) at every bit depth with its InterRound0 (3, or 5 at 12 bits).
func TestAV1Fits16Shapes(t *testing.T) {
	for _, tp := range [][8]int16{
		{-4, 12, -24, 40, 100, -30, 10, -4},
		{-2, 6, -12, 124, 18, -8, 4, -2},
		{0, 0, 0, 128, 0, 0, 0, 0},
	} {
		for _, bd := range []int{8, 10, 12} {
			round0 := uint(3)
			if bd == 12 {
				round0 = 5
			}
			tp := tp
			if !av1Fits16(&tp, round0, bd) {
				t.Fatalf("taps %v rejected at %d bits", tp, bd)
			}
		}
	}
}

// A call that does not fit refuses before writing anything.
func TestAV1InterRefusals(t *testing.T) {
	fh := &[8]int16{0, 0, 0, 128, 0, 0, 0, 0}
	src := make([]uint16, 40*40)
	ok := func(dst []int32, w, h int, s []uint16, ss int, scr []int16, bd int, r0, r1 uint) func() {
		return func() { AV1Inter(dst, w, h, s, ss, fh, fh, r0, r1, bd, scr) }
	}
	scr := make([]int16, AV1InterScratchLen(16, 8))
	cases := map[string]func(){
		"zero width":   ok(make([]int32, 128), 0, 8, src, 40, scr, 8, 3, 11),
		"wide":         ok(make([]int32, 200*8), 200, 8, src, 40, make([]int16, 200*15), 8, 3, 11),
		"short dst":    ok(make([]int32, 16*8-1), 16, 8, src, 40, scr, 8, 3, 11),
		"short src":    ok(make([]int32, 128), 16, 8, src[:14*40+22], 40, scr, 8, 3, 11),
		"neg stride":   ok(make([]int32, 128), 16, 8, src, -1, scr, 8, 3, 11),
		"short scr":    ok(make([]int32, 128), 16, 8, src, 40, scr[:len(scr)-1], 8, 3, 11),
		"round":        ok(make([]int32, 128), 16, 8, src, 40, scr, 8, 31, 11),
		"bit depth":    ok(make([]int32, 128), 16, 8, src, 40, scr, 13, 3, 11),
		"bit depth 0":  ok(make([]int32, 128), 16, 8, src, 40, scr, 0, 3, 11),
		"stride > len": ok(make([]int32, 128), 16, 8, src, int(^uint(0)>>1), scr, 8, 3, 11),
	}
	for name, f := range cases {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%s: no panic", name)
				}
			}()
			f()
		}()
	}
	// The footprint exactly fitting passes.
	AV1Inter(make([]int32, 128), 16, 8, src[:14*40+23], 40, fh, fh, 3, 11, 8, scr)
}

// Nothing is written on a refusal.
func TestAV1InterRefusalWritesNothing(t *testing.T) {
	dst := make([]int32, 128)
	for i := range dst {
		dst[i] = -7
	}
	fh := &[8]int16{0, 0, 0, 128, 0, 0, 0, 0}
	func() {
		defer func() { _ = recover() }()
		AV1Inter(dst, 16, 8, make([]uint16, 10), 40, fh, fh, 3, 11, 8, make([]int16, 300))
	}()
	for i, v := range dst {
		if v != -7 {
			t.Fatalf("dst[%d] written to %d by a refused call", i, v)
		}
	}
}

func BenchmarkAV1Inter(b *testing.B) {
	r := rand.New(rand.NewSource(1))
	for _, bd := range []int{8, 10} {
		for _, sz := range [][2]int{{4, 4}, {8, 8}, {16, 16}, {32, 32}, {64, 64}, {128, 128}} {
			w, h := sz[0], sz[1]
			pl := av1RandPlane(r, w+16, h+16, bd)
			fh, fv := av1Taps(r, false), av1Taps(r, false)
			dst := make([]int32, w*h)
			scr := make([]int16, AV1InterScratchLen(w, h))
			name := fmt.Sprintf("bd=%d/size=%dx%d", bd, w, h)
			b.Run(name+"/impl=simd", func(b *testing.B) {
				b.SetBytes(int64(w * h))
				for i := 0; i < b.N; i++ {
					AV1Inter(dst, w, h, pl.pix, pl.stride, fh, fv, 3, 11, bd, scr)
				}
			})
			b.Run(name+"/impl=portable", func(b *testing.B) {
				b.SetBytes(int64(w * h))
				for i := 0; i < b.N; i++ {
					av1InterRef(dst, w, h, pl.pix, pl.stride, fh, fv, 3, 11)
				}
			})
		}
	}
}

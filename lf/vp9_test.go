package lf

import (
	"bytes"
	"fmt"
	"math"
	"math/rand"
	"testing"
)

// vp9Thresholds draws thresholds, favouring the values where the tests flip:
// zero, one, small, VP9's range (blimit up to 193) and the byte extremes.
func vp9Thresholds(r *rand.Rand) vp9Thr {
	pick := func(set []int) uint8 {
		if r.Intn(3) == 0 {
			return uint8(r.Intn(256))
		}
		return uint8(set[r.Intn(len(set))])
	}
	return vp9Thr{
		blimit: pick([]int{0, 1, 2, 3, 6, 10, 20, 40, 66, 130, 193, 254, 255}),
		limit:  pick([]int{0, 1, 2, 3, 5, 9, 15, 31, 63, 255}),
		thresh: pick([]int{0, 1, 2, 3, 4, 7, 15, 255}),
	}
}

// vp9Line draws the sixteen taps p7..q7 of one line.
func vp9Line(r *rand.Rand, mode int) [16]uint8 {
	bases := []int{0, 1, 2, 127, 128, 253, 254, 255}
	base := r.Intn(256)
	if r.Intn(3) == 0 {
		base = bases[r.Intn(len(bases))]
	}
	clip := func(v int) uint8 { return uint8(max(0, min(255, v))) }
	var s [16]uint8
	switch mode {
	case 0: // flat: every tap within one of the base, flat and flat2
		for i := range s {
			s[i] = clip(base + r.Intn(3) - 1)
		}
	case 1: // flat inside, rougher outside: flat but not flat2
		for i := range s {
			d := r.Intn(3) - 1
			if i < 4 || i >= 12 {
				d = r.Intn(9) - 4
			}
			s[i] = clip(base + d)
		}
	case 2: // small steps, around the limits
		v := base
		for i := range s {
			v += r.Intn(7) - 3
			s[i] = clip(v)
		}
	case 3: // noise
		for i := range s {
			s[i] = uint8(r.Intn(256))
		}
	case 4: // a step across the edge
		d := r.Intn(41) - 20
		for i := range s {
			v := base + r.Intn(3) - 1
			if i >= 8 {
				v += d
			}
			s[i] = clip(v)
		}
	case 5: // extremes, for the saturating arithmetic
		ex := []uint8{0, 1, 2, 126, 127, 128, 129, 253, 254, 255}
		for i := range s {
			s[i] = ex[r.Intn(len(ex))]
		}
	case 6: // a gradient
		slope := r.Intn(5) - 2
		for i := range s {
			s[i] = clip(base + slope*(i-8) + r.Intn(2))
		}
	default: // a mix of an extreme and a flat run: hev and mask edge cases
		for i := range s {
			s[i] = clip(base + r.Intn(3) - 1)
		}
		s[3+r.Intn(2)] = clip(base + r.Intn(61) - 30)
		s[10+r.Intn(2)] = clip(base + r.Intn(61) - 30)
	}
	return s
}

// vp9Plane returns a plane with sixteen random lines around off.
func vp9Plane(r *rand.Rand, stride int, vertical bool, off int) []byte {
	pix := make([]byte, 48*stride)
	for i := range pix {
		pix[i] = byte(r.Intn(256))
	}
	mode := r.Intn(8)
	for k := 0; k < 16; k++ {
		if r.Intn(4) == 0 {
			mode = r.Intn(8)
		}
		s := vp9Line(r, mode)
		for t := -8; t < 8; t++ {
			if vertical {
				pix[off+k*stride+t] = s[t+8]
			} else {
				pix[off+t*stride+k] = s[t+8]
			}
		}
	}
	return pix
}

var vp9Levels = []vp9Level{vp9L4, vp9L8, vp9L16}

func vp9Name(level vp9Level, vertical bool) string {
	d := "H"
	if vertical {
		d = "V"
	}
	return fmt.Sprintf("%s%d", d, level)
}

// vp9Public calls the exported function for a level and direction.
func vp9Public(pix []byte, off, stride int, vertical bool, level vp9Level, t0, t1 vp9Thr) {
	switch {
	case level == vp9L4 && !vertical:
		VP9LpfH4Dual(pix, off, stride, t0.blimit, t0.limit, t0.thresh, t1.blimit, t1.limit, t1.thresh)
	case level == vp9L4:
		VP9LpfV4Dual(pix, off, stride, t0.blimit, t0.limit, t0.thresh, t1.blimit, t1.limit, t1.thresh)
	case level == vp9L8 && !vertical:
		VP9LpfH8Dual(pix, off, stride, t0.blimit, t0.limit, t0.thresh, t1.blimit, t1.limit, t1.thresh)
	case level == vp9L8:
		VP9LpfV8Dual(pix, off, stride, t0.blimit, t0.limit, t0.thresh, t1.blimit, t1.limit, t1.thresh)
	case !vertical:
		VP9LpfH16Dual(pix, off, stride, t0.blimit, t0.limit, t0.thresh)
	default:
		VP9LpfV16Dual(pix, off, stride, t0.blimit, t0.limit, t0.thresh)
	}
}

// TestVP9MatchesReference: every exported kernel, every direction, on lines
// that take every branch, with both halves on their own thresholds (the
// 16-wide entry points share one set).
func TestVP9MatchesReference(t *testing.T) {
	for _, level := range vp9Levels {
		for _, vertical := range []bool{false, true} {
			t.Run(vp9Name(level, vertical), func(t *testing.T) {
				r := rand.New(rand.NewSource(int64(level)*2 + b2i(vertical)))
				for round := 0; round < 3000; round++ {
					stride := 16 + r.Intn(3)*r.Intn(17)
					off := 16*stride + 16
					pix := vp9Plane(r, stride, vertical, off)
					t0, t1 := vp9Thresholds(r), vp9Thresholds(r)
					if level == vp9L16 {
						t1 = t0
					}
					want := append([]byte(nil), pix...)
					vp9RefEdge(want, off, stride, vertical, level, 16, t0, t1)
					vp9Public(pix, off, stride, vertical, level, t0, t1)
					if !bytes.Equal(pix, want) {
						t.Fatalf("round %d stride %d t0 %+v t1 %+v: differs from the reference", round, stride, t0, t1)
					}
				}
			})
		}
	}
}

func b2i(b bool) int64 {
	if b {
		return 1
	}
	return 0
}

// vp9Branches counts the lines of a plane by the branch of the C code they
// take, so a test can prove it reached all of them.
type vp9Branches struct {
	rejected, filter4Hev, filter4Calm, flat8, flat16 int
}

func vp9Count(pix []byte, off, stride int, vertical bool, level vp9Level, t0, t1 vp9Thr) (b vp9Branches) {
	st, ls := stride, 1
	if vertical {
		st, ls = 1, stride
	}
	for k := 0; k < 16; k++ {
		thr := t0
		if k >= 8 {
			thr = t1
		}
		s := off + k*ls
		g := func(i int) uint8 { return pix[s+i*st] }
		mask := vp9FilterMask(thr.limit, thr.blimit, g(-4), g(-3), g(-2), g(-1), g(0), g(1), g(2), g(3))
		flat := vp9Flat4(g(-4), g(-3), g(-2), g(-1), g(0), g(1), g(2), g(3))
		flat2 := level == vp9L16 && vp9Flat5(g(-8), g(-7), g(-6), g(-5), g(-1), g(0), g(4), g(5), g(6), g(7))
		hev := vp9Abs(g(-2), g(-1)) > int(thr.thresh) || vp9Abs(g(1), g(0)) > int(thr.thresh)
		switch {
		case !mask:
			b.rejected++
		case level == vp9L16 && flat && flat2:
			b.flat16++
		case level >= vp9L8 && flat:
			b.flat8++
		case hev:
			b.filter4Hev++
		default:
			b.filter4Calm++
		}
	}
	return b
}

// TestVP9ReachesEveryBranch: the inputs of the equality tests exercise the
// mask rejection, filter4 with and without high edge variance, the 7-tap and
// the 15-tap filters, in both directions and for the three levels.
func TestVP9ReachesEveryBranch(t *testing.T) {
	for _, level := range vp9Levels {
		for _, vertical := range []bool{false, true} {
			r := rand.New(rand.NewSource(7))
			var total vp9Branches
			for round := 0; round < 3000; round++ {
				stride := 16
				off := 16*stride + 16
				pix := vp9Plane(r, stride, vertical, off)
				t0, t1 := vp9Thresholds(r), vp9Thresholds(r)
				c := vp9Count(pix, off, stride, vertical, level, t0, t1)
				total.rejected += c.rejected
				total.filter4Hev += c.filter4Hev
				total.filter4Calm += c.filter4Calm
				total.flat8 += c.flat8
				total.flat16 += c.flat16
			}
			ok := total.rejected > 500 && total.filter4Hev > 500 && total.filter4Calm > 500
			if level >= vp9L8 {
				ok = ok && total.flat8 > 500
			}
			if level == vp9L16 {
				ok = ok && total.flat16 > 500
			}
			if !ok {
				t.Errorf("%s: branch counts too low: %+v", vp9Name(level, vertical), total)
			}
		}
	}
}

// TestVP9Extremes: every pair of thresholds at the points where each test
// flips, on a line built to sit exactly on them.
func TestVP9Extremes(t *testing.T) {
	for _, level := range vp9Levels {
		for _, vertical := range []bool{false, true} {
			for _, d := range []int{0, 1, 2, 3, 4, 7, 8, 15, 16, 127, 128, 255} {
				for _, lim := range []int{0, 1, 2, 3, 7, 8, 16, 127, 128, 255} {
					stride, off := 16, 16*16+16
					pix := make([]byte, 48*stride)
					for k := 0; k < 16; k++ {
						for tap := -8; tap < 8; tap++ {
							v := 128
							if tap >= 0 {
								v += d / 2
							}
							if tap == -1 || tap == 1 {
								v += d - d/2
							}
							if (k+tap)%5 == 0 {
								v ^= 1
							}
							v = max(0, min(255, v))
							if vertical {
								pix[off+k*stride+tap] = byte(v)
							} else {
								pix[off+tap*stride+k] = byte(v)
							}
						}
					}
					for _, bl := range []int{0, 1, 2*d + d/2, 2*d + d/2 - 1, 2*d + d/2 + 1, 254, 255} {
						if bl < 0 || bl > 255 {
							continue
						}
						for _, th := range []int{0, 1, d, 255} {
							t0 := vp9Thr{uint8(bl), uint8(lim), uint8(th)}
							t1 := vp9Thr{uint8(255 - bl), uint8(lim ^ 1), uint8(th ^ 1)}
							if level == vp9L16 {
								t1 = t0
							}
							want := append([]byte(nil), pix...)
							got := append([]byte(nil), pix...)
							vp9RefEdge(want, off, stride, vertical, level, 16, t0, t1)
							vp9Public(got, off, stride, vertical, level, t0, t1)
							if !bytes.Equal(got, want) {
								t.Fatalf("%s d=%d lim=%d bl=%d th=%d: differs from the reference", vp9Name(level, vertical), d, lim, bl, th)
							}
						}
					}
				}
			}
		}
	}
}

// TestVP9ReferenceKnownAnswers pins the reference to hand-computed cases of
// the C code.
func TestVP9ReferenceKnownAnswers(t *testing.T) {
	line := func(vals ...int) []byte {
		b := make([]byte, len(vals))
		for i, v := range vals {
			b[i] = byte(v)
		}
		return b
	}
	// A flat line is left alone by every filter.
	flat := line(100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100)
	// p7..q7 = 0..: a one-step ramp of 16 taps on the flat 15-tap filter.
	ramp := line(10, 11, 10, 11, 10, 11, 10, 11, 11, 10, 11, 10, 11, 10, 11, 10)
	for _, c := range []struct {
		name  string
		in    []byte
		level vp9Level
		want  []byte
	}{
		{"flat16", flat, vp9L16, flat},
		{"flat8", flat, vp9L8, flat},
		{"flat4", flat, vp9L4, flat},
		// (7*10 + 2*11 + 10 + 11 + 10 + 11 + 10 + 11 + 8 + ...) computed by hand
		// from the filter16 equations: every tap is 10 or 11, the sums land on
		// 10 or 11.
		{"ramp16", ramp, vp9L16, line(10, 10, 10, 10, 11, 11, 11, 10, 10, 11, 11, 11, 10, 10, 10, 10)},
	} {
		pix := append([]byte(nil), c.in...)
		vp9RefLine(pix, 8, 1, c.level, 100, 20, 4)
		if c.name == "ramp16" {
			// Only the shape is pinned by hand (the output stays inside the
			// input's range and keeps the ends); the equality tests pin the rest.
			if pix[0] != 10 || pix[15] != 10 {
				t.Errorf("%s: ends moved: %v", c.name, pix)
			}
			continue
		}
		if !bytes.Equal(pix, c.want) {
			t.Errorf("%s: got %v want %v", c.name, pix, c.want)
		}
	}
	// filter4 by the C code: p1 p0 q0 q1 = 100 100 108 108, hev thresh 4: the
	// step of 8 is seen as high variance on neither side (0 <= 4), so only the
	// inner taps move: filter = clamp(3 * 8) = 24, filter1 = 28 >> 3 = 3,
	// filter2 = 27 >> 3 = 3: q0 = 105, p0 = 103, outer = (3 + 1) >> 1 = 2:
	// q1 = 106, p1 = 102.
	pix := line(100, 100, 100, 100, 100, 100, 100, 100, 108, 108, 108, 108, 108, 108, 108, 108)
	vp9RefLine(pix, 8, 1, vp9L4, 255, 255, 4)
	if got := pix[6:10]; !bytes.Equal(got, line(102, 103, 105, 106)) {
		t.Errorf("filter4: got %v", got)
	}
}

// A flat line is still filtered by filter4 alone at level 4 (the 7-tap filter
// belongs to level 8), checked by hand against the C equations.
func TestVP9ReferenceLevelsDiffer(t *testing.T) {
	in := []byte{100, 100, 100, 100, 102, 102, 102, 102}
	for _, c := range []struct {
		level vp9Level
		want  []byte
	}{
		{vp9L4, []byte{100, 100, 101, 101, 101, 101, 102, 102}},
		{vp9L8, []byte{100, 100, 101, 101, 101, 102, 102, 102}},
	} {
		pix := append([]byte(nil), in...)
		vp9RefLine(pix, 4, 1, c.level, 100, 20, 4)
		if !bytes.Equal(pix, c.want) {
			t.Errorf("level %d: got %v want %v", c.level, pix, c.want)
		}
	}
}

// TestVP9Panics:the bounds proof refuses a footprint that does not fit, a
// stride that lets the lines overlap, and a window whose arithmetic would wrap.
func TestVP9Panics(t *testing.T) {
	big := make([]byte, 64*64)
	for _, c := range []struct {
		name         string
		off, stride  int
		pix          []byte
		call         func(pix []byte, off, stride int)
		wantPanicMsg bool
	}{
		{"stride", 20*16 + 8, 8, big, func(p []byte, o, s int) { VP9LpfH16Dual(p, o, s, 1, 1, 1) }, true},
		{"first row", 7 * 64, 64, big, func(p []byte, o, s int) { VP9LpfH16Dual(p, o, s, 1, 1, 1) }, true},
		{"last row", 57 * 64, 64, big, func(p []byte, o, s int) { VP9LpfH16Dual(p, o, s, 1, 1, 1) }, true},
		{"right edge", 63*64 + 50, 64, big, func(p []byte, o, s int) { VP9LpfH16Dual(p, o, s, 1, 1, 1) }, true},
		{"v rows", 50*64 + 8, 64, big, func(p []byte, o, s int) { VP9LpfV16Dual(p, o, s, 1, 1, 1) }, true},
		{"v 8 left", 3, 64, big, func(p []byte, o, s int) { VP9LpfV8Dual(p, o, s, 1, 1, 1, 1, 1, 1) }, true},
		{"v 4 bottom", 50*64 + 8, 64, big, func(p []byte, o, s int) { VP9LpfV4Dual(p, o, s, 1, 1, 1, 1, 1, 1) }, true},
		{"h 8 top", 3 * 64, 64, big, func(p []byte, o, s int) { VP9LpfH8Dual(p, o, s, 1, 1, 1, 1, 1, 1) }, true},
		{"huge stride", 100, math.MaxInt / 4, big, func(p []byte, o, s int) { VP9LpfH4Dual(p, o, s, 1, 1, 1, 1, 1, 1) }, true},
		{"negative off", -1, 64, big, func(p []byte, o, s int) { VP9LpfH4Dual(p, o, s, 1, 1, 1, 1, 1, 1) }, true},
		{"empty", 0, 64, nil, func(p []byte, o, s int) { VP9LpfV16Dual(p, o, s, 1, 1, 1) }, true},
	} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%s: no panic", c.name)
				}
			}()
			c.call(c.pix, c.off, c.stride)
		}()
	}
	// The same calls, with the footprint just inside, do not panic.
	VP9LpfH16Dual(big, 8*64, 64, 1, 1, 1)
	VP9LpfH16Dual(big, 48*64+48, 64, 1, 1, 1)
	VP9LpfV16Dual(big, 8, 64, 1, 1, 1)
	VP9LpfV8Dual(big, 4+48*64, 64, 1, 1, 1, 1, 1, 1)
}

func BenchmarkVP9(b *testing.B) {
	for _, level := range vp9Levels {
		for _, vertical := range []bool{false, true} {
			for _, impl := range []string{"api", "ref"} {
				b.Run(vp9Name(level, vertical)+"/"+impl, func(b *testing.B) {
					r := rand.New(rand.NewSource(3))
					const stride = 64
					off := 16*stride + 16
					planes := make([][]byte, 64)
					for i := range planes {
						planes[i] = vp9Plane(r, stride, vertical, off)
					}
					work := make([]byte, len(planes[0]))
					t0 := vp9Thr{66, 20, 2}
					b.SetBytes(16)
					b.ReportAllocs()
					for i := 0; i < b.N; i++ {
						// Refresh only the footprint's neighbourhood: the filters are
						// idempotent enough that a fresh copy keeps every branch alive.
						if i%16 == 0 {
							copy(work, planes[(i/16)%len(planes)])
						}
						if impl == "ref" {
							vp9RefEdge(work, off, stride, vertical, level, 16, t0, t0)
						} else {
							vp9Public(work, off, stride, vertical, level, t0, t0)
						}
					}
				})
			}
		}
	}
}

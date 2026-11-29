package lf

import (
	"bytes"
	"fmt"
	"math"
	"math/rand"
	"testing"
)

// vp8Kernel is one exported entry point: the filter, the direction and the
// planes it works on (luma: sixteen lines; uv: eight lines of U and of V).
type vp8Kernel struct {
	kind     vp8Kind
	vertical bool
	uv       bool
}

var vp8Kernels = []vp8Kernel{
	{vp8Inner, false, false}, {vp8Inner, true, false},
	{vp8MB, false, false}, {vp8MB, true, false},
	{vp8Simple, false, false}, {vp8Simple, true, false},
	{vp8Inner, false, true}, {vp8Inner, true, true},
	{vp8MB, false, true}, {vp8MB, true, true},
}

func (k vp8Kernel) String() string {
	d := "H"
	if k.vertical {
		d = "V"
	}
	name := [...]string{"Inner", "MB", "Simple"}[k.kind]
	if k.uv {
		return name + "UV" + d
	}
	return name + d
}

// lines is how many lines of each plane the kernel filters.
func (k vp8Kernel) lines() int {
	if k.uv {
		return 8
	}
	return 16
}

// taps is how many samples before and after the edge the kernel reads.
func (k vp8Kernel) taps() (before, after int) {
	if k.kind == vp8Simple {
		return 2, 1
	}
	return 4, 3
}

// footprint is the offset of q0 of line 0 and the length of a plane that is
// exactly the footprint of the kernel.
func (k vp8Kernel) footprint(stride int) (off, n int) {
	before, after := k.taps()
	w := k.lines()
	if k.vertical {
		return before, (w-1)*stride + before + after + 1
	}
	return before * stride, (before+after)*stride + w
}

// vp8Public calls the exported function: a is the luma plane or U, b is V.
func vp8Public(k vp8Kernel, a, b []byte, aoff, boff, stride int, t vp8Thr) {
	bl, li, th := t.blimit, t.limit, t.thresh
	switch k {
	case vp8Kernel{vp8Inner, false, false}:
		VP8LoopFilterH(a, aoff, stride, bl, li, th)
	case vp8Kernel{vp8Inner, true, false}:
		VP8LoopFilterV(a, aoff, stride, bl, li, th)
	case vp8Kernel{vp8MB, false, false}:
		VP8MBLoopFilterH(a, aoff, stride, bl, li, th)
	case vp8Kernel{vp8MB, true, false}:
		VP8MBLoopFilterV(a, aoff, stride, bl, li, th)
	case vp8Kernel{vp8Simple, false, false}:
		VP8SimpleFilterH(a, aoff, stride, bl)
	case vp8Kernel{vp8Simple, true, false}:
		VP8SimpleFilterV(a, aoff, stride, bl)
	case vp8Kernel{vp8Inner, false, true}:
		VP8LoopFilterUVH(a, b, aoff, boff, stride, bl, li, th)
	case vp8Kernel{vp8Inner, true, true}:
		VP8LoopFilterUVV(a, b, aoff, boff, stride, bl, li, th)
	case vp8Kernel{vp8MB, false, true}:
		VP8MBLoopFilterUVH(a, b, aoff, boff, stride, bl, li, th)
	case vp8Kernel{vp8MB, true, true}:
		VP8MBLoopFilterUVV(a, b, aoff, boff, stride, bl, li, th)
	default:
		panic("no such kernel")
	}
}

// vp8Reference is the same call on the scalar reference.
func vp8Reference(k vp8Kernel, a, b []byte, aoff, boff, stride int, t vp8Thr) {
	vp8RefEdge(a, aoff, stride, k.vertical, k.kind, k.lines(), t)
	if k.uv {
		vp8RefEdge(b, boff, stride, k.vertical, k.kind, k.lines(), t)
	}
}

// vp8Thresholds draws thresholds, favouring the values where the tests flip:
// zero, one, small, VP8's range (blimit up to 193, limit up to 63) and the
// byte extremes.
func vp8Thresholds(r *rand.Rand) vp8Thr {
	t := vp9Thresholds(r)
	return vp8Thr{t.blimit, t.limit, t.thresh}
}

// TestVP8MatchesReference: every exported kernel on lines that take every
// branch (the line generator is the VP9 one: its flat, ramp, step, noise and
// extreme lines flip every comparison of the VP8 filters too).
func TestVP8MatchesReference(t *testing.T) {
	for _, k := range vp8Kernels {
		t.Run(k.String(), func(t *testing.T) {
			r := rand.New(rand.NewSource(int64(k.kind)*4 + b2i(k.vertical)*2 + b2i(k.uv)))
			for round := 0; round < 3000; round++ {
				stride := 16 + r.Intn(3)*r.Intn(17)
				off, voff := 16*stride+16, 16*stride+17
				a := vp9Plane(r, stride, k.vertical, off)
				b := vp9Plane(r, stride, k.vertical, voff)
				th := vp8Thresholds(r)
				wantA, wantB := append([]byte(nil), a...), append([]byte(nil), b...)
				vp8Reference(k, wantA, wantB, off, voff, stride, th)
				vp8Public(k, a, b, off, voff, stride, th)
				if !bytes.Equal(a, wantA) || !bytes.Equal(b, wantB) && k.uv {
					t.Fatalf("round %d stride %d %+v: differs from the reference", round, stride, th)
				}
			}
		})
	}
}

// vp8Branches counts the lines of a plane by the branch of the C code they
// take, so a test can prove it reached all of them.
type vp8Branches struct {
	rejected, hev, calm int
}

func vp8Count(pix []byte, off, stride int, k vp8Kernel, t vp8Thr) (b vp8Branches) {
	st, ls := stride, 1
	if k.vertical {
		st, ls = 1, stride
	}
	for l := 0; l < k.lines(); l++ {
		s := off + l*ls
		g := func(i int) uint8 { return pix[s+i*st] }
		var mask int8
		if k.kind == vp8Simple {
			mask = vp8SimpleMask(t.blimit, g(-2), g(-1), g(0), g(1))
		} else {
			mask = vp8FilterMask(t.limit, t.blimit, g(-4), g(-3), g(-2), g(-1), g(0), g(1), g(2), g(3))
		}
		switch {
		case mask == 0:
			b.rejected++
		case vp8HevMask(t.thresh, g(-2), g(-1), g(0), g(1)) != 0:
			b.hev++
		default:
			b.calm++
		}
	}
	return b
}

// TestVP8ReachesEveryBranch: the inputs of the equality tests exercise the
// mask rejection and both sides of the high-edge-variance test, in both
// directions and for the three filters.
func TestVP8ReachesEveryBranch(t *testing.T) {
	for _, k := range vp8Kernels {
		r := rand.New(rand.NewSource(7))
		var total vp8Branches
		for round := 0; round < 3000; round++ {
			stride := 16
			off := 16*stride + 16
			pix := vp9Plane(r, stride, k.vertical, off)
			c := vp8Count(pix, off, stride, k, vp8Thresholds(r))
			total.rejected += c.rejected
			total.hev += c.hev
			total.calm += c.calm
		}
		if total.rejected < 500 || total.hev < 500 || total.calm < 500 {
			t.Errorf("%s: branch counts too low: %+v", k, total)
		}
	}
}

// TestVP8Extremes: every pair of thresholds at the points where each test
// flips, on a line built to sit exactly on them.
func TestVP8Extremes(t *testing.T) {
	for _, k := range vp8Kernels {
		for _, d := range []int{0, 1, 2, 3, 4, 7, 8, 15, 16, 127, 128, 255} {
			for _, lim := range []int{0, 1, 2, 3, 7, 8, 16, 127, 128, 255} {
				stride := 16
				off, voff := 16*stride+16, 16*stride+17
				pix := make([]byte, 48*stride)
				for l := 0; l < 16; l++ {
					for tap := -4; tap < 4; tap++ {
						v := 128
						if tap >= 0 {
							v += d / 2
						}
						if tap == -1 || tap == 1 {
							v += d - d/2
						}
						if (l+tap)%5 == 0 {
							v ^= 1
						}
						v = max(0, min(255, v))
						if k.vertical {
							pix[off+l*stride+tap] = byte(v)
						} else {
							pix[off+tap*stride+l] = byte(v)
						}
					}
				}
				for _, bl := range []int{0, 1, 2*d + d/2, 2*d + d/2 - 1, 2*d + d/2 + 1, 254, 255} {
					if bl < 0 || bl > 255 {
						continue
					}
					for _, th := range []int{0, 1, d, 255} {
						thr := vp8Thr{uint8(bl), uint8(lim), uint8(th)}
						wantA, wantB := append([]byte(nil), pix...), append([]byte(nil), pix[:len(pix)-1]...)
						gotA, gotB := append([]byte(nil), pix...), append([]byte(nil), pix[:len(pix)-1]...)
						vp8Reference(k, wantA, wantB, off, voff-1, stride, thr)
						vp8Public(k, gotA, gotB, off, voff-1, stride, thr)
						if !bytes.Equal(gotA, wantA) || !bytes.Equal(gotB, wantB) {
							t.Fatalf("%s d=%d lim=%d bl=%d th=%d: differs from the reference", k, d, lim, bl, th)
						}
					}
				}
			}
		}
	}
}

// TestVP8ReferenceKnownAnswers pins the reference to cases worked by hand from
// the C code, on the line p3 .. q3 = 100 100 100 100 108 108 108 108 (the
// horizontal and the vertical walks are the same line).
func TestVP8ReferenceKnownAnswers(t *testing.T) {
	line := []byte{100, 100, 100, 100, 108, 108, 108, 108}
	for _, c := range []struct {
		name string
		kind vp8Kind
		thr  vp8Thr
		want []byte
	}{
		// ps1 - qs1 = -8, + 3 * (qs0 - ps0) = 16; no high variance (0 <= 4):
		// Filter1 = 20 >> 3 = 2 on q0, Filter2 = 19 >> 3 = 2 on p0 is for the
		// simple filter; the normal filter adds (2 + 1) >> 1 = 1 on q1/p1 only
		// when the outer taps joined the filter value, which they do not (hev
		// is 0): filter value is 3 * 8 = 24 there.
		{"simple", vp8Simple, vp8Thr{255, 255, 4}, []byte{100, 100, 100, 102, 106, 108, 108, 108}},
		{"inner", vp8Inner, vp8Thr{255, 255, 4}, []byte{100, 100, 102, 103, 105, 106, 108, 108}},
		// u = (63 + 16 * 27) >> 7 = 3, (63 + 16 * 18) >> 7 = 2, (63 + 16 * 9) >> 7 = 1.
		{"mb", vp8MB, vp8Thr{255, 255, 4}, []byte{100, 101, 102, 103, 105, 106, 107, 108}},
		// A zero limit rejects the edge (the step makes |p0 - q0| * 2 > 0 only
		// for blimit, so use blimit 0).
		{"rejected", vp8MB, vp8Thr{0, 255, 4}, line},
		{"rejected inner", vp8Inner, vp8Thr{0, 255, 4}, line},
		{"rejected simple", vp8Simple, vp8Thr{0, 255, 4}, line},
	} {
		pix := append([]byte(nil), line...)
		vp8RefLine(pix, 4, 1, c.kind, c.thr)
		if !bytes.Equal(pix, c.want) {
			t.Errorf("%s: got %v want %v", c.name, pix, c.want)
		}
	}
	// High edge variance (|p1 - p0| = 10 > 4): the macroblock filter applies
	// Filter1/Filter2 only. Signed: ps1 = -38, ps0 = -28, qs0 = qs1 = -20;
	// s = -18 + 3 * 8 = 6; F1 = (6 + 4) >> 3 = 1, F2 = (6 + 3) >> 3 = 1.
	pix := []byte{100, 100, 90, 100, 108, 108, 108, 108}
	vp8RefLine(pix, 4, 1, vp8MB, vp8Thr{255, 255, 4})
	if want := []byte{100, 100, 90, 101, 107, 108, 108, 108}; !bytes.Equal(pix, want) {
		t.Errorf("mb with hev: got %v want %v", pix, want)
	}
}

// TestVP8Panics: the bounds proof refuses a footprint that does not fit, a
// stride that lets the lines overlap, and a window whose arithmetic would wrap.
func TestVP8Panics(t *testing.T) {
	big := make([]byte, 64*64)
	uvs := func(f func(u, v []byte, uo, vo, s int)) func(p []byte, o, s int) {
		return func(p []byte, o, s int) { f(p, big, o, 20*64+20, s) }
	}
	for _, c := range []struct {
		name        string
		off, stride int
		pix         []byte
		call        func(pix []byte, off, stride int)
	}{
		{"stride", 20*16 + 8, 8, big, func(p []byte, o, s int) { VP8LoopFilterH(p, o, s, 1, 1, 1) }},
		{"stride simple", 20*16 + 8, 15, big, func(p []byte, o, s int) { VP8SimpleFilterV(p, o, s, 1) }},
		{"stride uv", 20*16 + 8, 7, big, uvs(func(u, v []byte, uo, vo, s int) { VP8MBLoopFilterUVH(u, v, uo, vo, s, 1, 1, 1) })},
		{"first row", 3 * 64, 64, big, func(p []byte, o, s int) { VP8MBLoopFilterH(p, o, s, 1, 1, 1) }},
		{"last row", 61 * 64, 64, big, func(p []byte, o, s int) { VP8LoopFilterH(p, o, s, 1, 1, 1) }},
		{"v rows", 50*64 + 8, 64, big, func(p []byte, o, s int) { VP8LoopFilterV(p, o, s, 1, 1, 1) }},
		{"v left", 3, 64, big, func(p []byte, o, s int) { VP8MBLoopFilterV(p, o, s, 1, 1, 1) }},
		{"simple h top", 64, 64, big, func(p []byte, o, s int) { VP8SimpleFilterH(p, o, s, 1) }},
		{"simple h bottom", 63 * 64, 64, big, func(p []byte, o, s int) { VP8SimpleFilterH(p, o, s, 1) }},
		{"simple v left", 1, 64, big, func(p []byte, o, s int) { VP8SimpleFilterV(p, o, s, 1) }},
		{"uv u", 3 * 64, 64, big, uvs(func(u, v []byte, uo, vo, s int) { VP8LoopFilterUVH(u, v, uo, vo, s, 1, 1, 1) })},
		{"uv v", 20*64 + 20, 64, big, func(p []byte, o, s int) { VP8LoopFilterUVV(p, big, o, 2, s, 1, 1, 1) }},
		{"huge stride", 100, math.MaxInt / 4, big, func(p []byte, o, s int) { VP8LoopFilterH(p, o, s, 1, 1, 1) }},
		{"negative off", -1, 64, big, func(p []byte, o, s int) { VP8LoopFilterH(p, o, s, 1, 1, 1) }},
		{"empty", 0, 64, nil, func(p []byte, o, s int) { VP8SimpleFilterV(p, o, s, 1) }},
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
	VP8LoopFilterH(big, 4*64, 64, 1, 1, 1)
	VP8LoopFilterH(big, 60*64+48, 64, 1, 1, 1)
	VP8LoopFilterV(big, 4, 64, 1, 1, 1)
	VP8SimpleFilterH(big, 2*64, 64, 1)
	VP8SimpleFilterV(big, 2+48*64, 64, 1)
	VP8MBLoopFilterUVV(big, big, 4+20*64, 4+40*64, 64, 1, 1, 1)
}

// TestVP8StrideBoundary: a stride equal to the number of lines is accepted,
// one less is refused, for the sixteen-line and the eight-line kernels.
func TestVP8StrideBoundary(t *testing.T) {
	panics := func(f func()) (p bool) {
		defer func() { p = recover() != nil }()
		f()
		return false
	}
	big := make([]byte, 64*64)
	for _, c := range []struct {
		name   string
		stride int
		call   func(stride int)
	}{
		{"luma", 16, func(s int) { VP8LoopFilterH(big, 20*64, s, 1, 1, 1) }},
		{"simple", 16, func(s int) { VP8SimpleFilterV(big, 20*64+4, s, 1) }},
		{"uv", 8, func(s int) { VP8LoopFilterUVV(big, big, 20*64+4, 40*64+4, s, 1, 1, 1) }},
	} {
		if panics(func() { c.call(c.stride) }) {
			t.Errorf("%s: stride %d refused", c.name, c.stride)
		}
		if !panics(func() { c.call(c.stride - 1) }) {
			t.Errorf("%s: stride %d accepted", c.name, c.stride-1)
		}
	}
}

func BenchmarkVP8(b *testing.B) {
	for _, k := range vp8Kernels {
		for _, impl := range []string{"api", "ref"} {
			b.Run(k.String()+"/"+impl, func(b *testing.B) {
				r := rand.New(rand.NewSource(3))
				const stride = 64
				off, voff := 16*stride+16, 16*stride+17
				planes := make([][]byte, 64)
				for i := range planes {
					planes[i] = vp9Plane(r, stride, k.vertical, off)
				}
				work, workV := make([]byte, len(planes[0])), make([]byte, len(planes[0]))
				t0 := vp8Thr{66, 20, 2}
				b.SetBytes(int64(k.lines()))
				if k.uv {
					b.SetBytes(16)
				}
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					// Refresh the planes now and then: a fresh copy keeps every
					// branch alive.
					if i%16 == 0 {
						copy(work, planes[(i/16)%len(planes)])
						copy(workV, planes[(i/16+1)%len(planes)])
					}
					if impl == "ref" {
						vp8Reference(k, work, workV, off, voff, stride, t0)
					} else {
						vp8Public(k, work, workV, off, voff, stride, t0)
					}
				}
			})
		}
	}
}

var _ = fmt.Sprint

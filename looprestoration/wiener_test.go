package looprestoration

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
	"unsafe"
)

// round2 and clip3 are the functions of the clause.
func round2(x, n int) int {
	if n == 0 {
		return x
	}
	return (x + 1<<uint(n-1)) >> uint(n)
}

func clip3(lo, hi, x int) int {
	if x < lo {
		return lo
	}
	if x > hi {
		return hi
	}
	return x
}

// wienerSpec is 7.17.4 as written there, sample by sample. The window src has
// w+6 columns and h+6 rows; get_source_sample(x, y) of the clause is
// src[(y+3)*srcStride + x+3] for the block-relative position (x, y). inter is
// the intermediate array (as int, unclipped by any int16 conversion).
func wienerSpec(dst []uint16, dstStride int, src []uint16, srcStride, w, h int, p *WienerParams) (inter []int) {
	const filterBits = 7
	interRound0, interRound1 := 3, 11
	if p.BitDepth == 12 {
		interRound0, interRound1 = 5, 9
	}
	get := func(x, y int) int { return int(src[(y+3)*srcStride+x+3]) }
	offset := 1 << uint(p.BitDepth+filterBits-interRound0-1)
	limit := (1 << uint(p.BitDepth+1+filterBits-interRound0)) - 1
	inter = make([]int, (h+6)*w)
	for r := 0; r < h+6; r++ {
		for c := 0; c < w; c++ {
			s := 0
			for t := 0; t < 7; t++ {
				s += int(p.HFilter[t]) * get(c+t-3, r-3)
			}
			v := round2(s, interRound0)
			inter[r*w+c] = clip3(-offset, limit-offset, v)
		}
	}
	for r := 0; r < h; r++ {
		for c := 0; c < w; c++ {
			s := 0
			for t := 0; t < 7; t++ {
				s += int(p.VFilter[t]) * inter[(r+t)*w+c]
			}
			v := round2(s, interRound1)
			dst[r*dstStride+c] = uint16(clip3(0, (1<<uint(p.BitDepth))-1, v))
		}
	}
	return inter
}

// specFilter is the filter of 7.17.5 for the coefficients c.
func specFilter(c [3]int) (f [7]int16) {
	f[3] = 128
	for i := 0; i < 3; i++ {
		f[i], f[6-i] = int16(c[i]), int16(c[i])
		f[3] -= int16(2 * c[i])
	}
	return f
}

var coefLo, coefHi = [3]int{-5, -23, -17}, [3]int{10, 8, 46}

func randomFilter(rng *rand.Rand, mode int) [7]int16 {
	var c [3]int
	for i := range c {
		switch mode {
		case 0: // zero coefficients
		case 1: // a corner of the ranges
			c[i] = [2]int{coefLo[i], coefHi[i]}[rng.Intn(2)]
		case 2: // arbitrary taps, not symmetric, within the bound of the kernels
			var f [7]int16
			for k := range f {
				f[k] = int16(rng.Intn(601) - 300)
			}
			return f
		default:
			c[i] = coefLo[i] + rng.Intn(coefHi[i]-coefLo[i]+1)
		}
	}
	return specFilter(c)
}

// randomSamples fills src with samples below 1<<bd in one of several shapes:
// uniform, extremes only, smooth, constant maximum.
func randomSamples(rng *rand.Rand, src []uint16, bd, shape int) {
	top := 1 << uint(bd)
	for i := range src {
		switch shape {
		case 0:
			src[i] = uint16(rng.Intn(top))
		case 1:
			src[i] = uint16(rng.Intn(2) * (top - 1))
		case 2:
			src[i] = uint16(min(max(top/2+rng.Intn(40)-20+i%5, 0), top-1))
		default:
			src[i] = uint16(top - 1)
		}
	}
}

type wienerImpl struct {
	name string
	f    func(dst []uint16, dstStride int, src []uint16, srcStride int, w, h int, p *WienerParams, tmp []int16)
}

var wienerImpls = []wienerImpl{{"Wiener", Wiener}, {"portable", func(dst []uint16, dstStride int, src []uint16, srcStride int, w, h int, p *WienerParams, tmp []int16) {
	wienerRef(dst, dstStride, src, srcStride, w, h, p, tmp)
}}}

// check runs the spec and every implementation on one block and fails on any
// difference; the extra stride columns of dst must be untouched.
func check(t *testing.T, rng *rand.Rand, w, h, bd, shape, fmode int) {
	t.Helper()
	sstride := w + 6 + rng.Intn(4)
	src := make([]uint16, (h+6)*sstride)
	randomSamples(rng, src, bd, shape)
	p := &WienerParams{VFilter: randomFilter(rng, fmode), HFilter: randomFilter(rng, fmode), BitDepth: bd}
	if fmode == 2 && rng.Intn(2) == 0 {
		p.HFilter = randomFilter(rng, 3)
	}
	dstride := w + rng.Intn(4)
	want := make([]uint16, dstride*h)
	for i := range want {
		want[i] = uint16(rng.Intn(1 << 12))
	}
	orig := append([]uint16(nil), want...)
	wienerSpec(want, dstride, src, sstride, w, h, p)
	for _, im := range wienerImpls {
		got := append([]uint16(nil), orig...)
		im.f(got, dstride, src, sstride, w, h, p, make([]int16, (h+6)*w))
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s bd %d %dx%d shape %d %+v: sample (%d,%d) = %d, spec %d", im.name, bd, w, h, shape, *p, i%dstride, i/dstride, got[i], want[i])
			}
		}
	}
}

func TestWienerMatchesSpec(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for _, bd := range []int{8, 10, 12} {
		for w := 1; w <= 40; w++ {
			for h := 1; h <= 40; h++ {
				check(t, rng, w, h, bd, rng.Intn(4), rng.Intn(4))
			}
		}
		for n := 0; n < 6; n++ {
			check(t, rng, 384, 64, bd, n%4, n%4)
		}
	}
}

// Every width around the vector sizes (8 and 16 samples) and the largest, with
// every shape of samples and of filters.
func TestWienerShapes(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	for _, bd := range []int{8, 10, 12} {
		for _, w := range []int{7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 47, 63, 64, 65, 100, 255, 256, 257, 383, 384} {
			for _, h := range []int{1, 2, 7, 64} {
				for shape := 0; shape < 4; shape++ {
					for fmode := 0; fmode < 4; fmode++ {
						check(t, rng, w, h, bd, shape, fmode)
					}
				}
			}
		}
	}
}

// Samples above the bit depth's maximum but not above 32767 give the clause's
// result in the kernels and the portable code (see Wiener).
func TestWienerSamplesAboveBitDepth(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	for _, bd := range []int{8, 10, 12} {
		for _, w := range []int{5, 16, 37, 384} {
			h := 9
			src := make([]uint16, (h+6)*(w+6))
			for i := range src {
				src[i] = uint16(rng.Intn(32768))
				if i%3 == 0 {
					src[i] = 32767
				}
			}
			p := &WienerParams{VFilter: randomFilter(rng, 1), HFilter: randomFilter(rng, 1), BitDepth: bd}
			want := make([]uint16, w*h)
			wienerSpec(want, w, src, w+6, w, h, p)
			for _, im := range wienerImpls {
				got := make([]uint16, w*h)
				im.f(got, w, src, w+6, w, h, p, make([]int16, (h+6)*w))
				for i := range want {
					if got[i] != want[i] {
						t.Fatalf("%s bd %d w %d: sample %d = %d, spec %d", im.name, bd, w, i, got[i], want[i])
					}
				}
			}
		}
	}
}

// The intermediate array fits int16: the bounds of the clause are inside the
// int16 range (-2048..6143 at 8 bits, -8192..24575 at 10 and 12), the clip
// holds at the extreme samples and filters (the intermediate reaches the clip
// bounds), and the portable and kernel tmp equal the clause's.
func TestIntermediateFitsInt16(t *testing.T) {
	want := map[int][2]int32{8: {-2048, 6143}, 10: {-8192, 24575}, 12: {-8192, 24575}}
	for bd, b := range want {
		lo, hi := wienerClamp(bd)
		if lo != b[0] || hi != b[1] {
			t.Errorf("bd %d: clamp %d..%d, want %d..%d", bd, lo, hi, b[0], b[1])
		}
		if lo < math.MinInt16 || hi > math.MaxInt16 {
			t.Errorf("bd %d: clamp %d..%d does not fit int16", bd, lo, hi)
		}
	}
	rng := rand.New(rand.NewSource(4))
	for _, bd := range []int{8, 10, 12} {
		lo, hi := wienerClamp(bd)
		reachedLo, reachedHi := false, false
		for _, w := range []int{16, 20} {
			h := 4
			for _, fmode := range []int{1, 1, 1, 1, 3} {
				// A filter with the extreme taps and samples that are the
				// maximum where the tap is positive and 0 where it is negative
				// give the largest sums, so the clip is exercised on both sides.
				p := &WienerParams{VFilter: randomFilter(rng, 1), HFilter: randomFilter(rng, fmode), BitDepth: bd}
				for pol := 0; pol < 2; pol++ {
					src := make([]uint16, (h+6)*(w+6))
					for i := range src {
						pos := p.HFilter[i%(w+6)%7] > 0
						if pos == (pol == 0) {
							src[i] = uint16(1<<uint(bd) - 1)
						}
					}
					dst := make([]uint16, w*h)
					inter := wienerSpec(dst, w, src, w+6, w, h, p)
					tmp := make([]int16, (h+6)*w)
					wienerRef(make([]uint16, w*h), w, src, w+6, w, h, p, tmp)
					for i, v := range inter {
						if int32(v) < lo || int32(v) > hi {
							t.Fatalf("bd %d: intermediate %d outside the clip %d..%d", bd, v, lo, hi)
						}
						if int(tmp[i]) != v {
							t.Fatalf("bd %d: tmp[%d] = %d, clause %d", bd, i, tmp[i], v)
						}
						reachedLo = reachedLo || int32(v) == lo
						reachedHi = reachedHi || int32(v) == hi
					}
				}
			}
		}
		// Without the clip the sums would not fit int16 (the bound is the
		// clause's): at 10 bits the largest spec filter reaches 1023*376/8.
		if !reachedLo && !reachedHi {
			t.Errorf("bd %d: the extreme samples never reached a clip bound; the test does not exercise it", bd)
		}
	}
}

func TestArgsLayout(t *testing.T) {
	var a wienerArgs
	for _, c := range []struct {
		name      string
		got, want uintptr
	}{
		{"dst", unsafe.Offsetof(a.dst), 0}, {"dstStride", unsafe.Offsetof(a.dstStride), 8},
		{"src", unsafe.Offsetof(a.src), 16}, {"srcStride", unsafe.Offsetof(a.srcStride), 24},
		{"tmp", unsafe.Offsetof(a.tmp), 32}, {"w", unsafe.Offsetof(a.w), 40}, {"h", unsafe.Offsetof(a.h), 48},
		{"hPair", unsafe.Offsetof(a.hPair), 56}, {"vPair", unsafe.Offsetof(a.vPair), 88},
		{"shift0", unsafe.Offsetof(a.shift0), 120}, {"shift1", unsafe.Offsetof(a.shift1), 128},
		{"rnd0", unsafe.Offsetof(a.rnd0), 136}, {"rnd1", unsafe.Offsetof(a.rnd1), 144},
		{"lo", unsafe.Offsetof(a.lo), 152}, {"hi", unsafe.Offsetof(a.hi), 160}, {"maxV", unsafe.Offsetof(a.maxV), 168},
		{"hTap", unsafe.Offsetof(a.hTap), 176}, {"vTap", unsafe.Offsetof(a.vTap), 232},
	} {
		if c.got != c.want {
			t.Errorf("%s at %d, the assembly reads %d", c.name, c.got, c.want)
		}
	}
}

// The int16 pairs the AVX2 kernel multiplies: tap 2k in the low half, 2k+1 in
// the high half, the last pair's high half 0.
func TestWienerPairs(t *testing.T) {
	f := [7]int16{-1, 2, -3, 4, -5, 6, -7}
	got := wienerPairs(&f)
	for k, p := range got {
		lo, hi := int16(p), int16(p>>16)
		if lo != f[2*k] {
			t.Errorf("pair %d low %d, want %d", k, lo, f[2*k])
		}
		wantHi := int16(0)
		if 2*k+1 < 7 {
			wantHi = f[2*k+1]
		}
		if hi != wantHi || p>>32 != 0 {
			t.Errorf("pair %d high %d (%#x), want %d", k, hi, p, wantHi)
		}
	}
}

func TestPanics(t *testing.T) {
	ok := &WienerParams{VFilter: specFilter([3]int{1, -2, 3}), HFilter: specFilter([3]int{-3, 4, 5}), BitDepth: 8}
	const w, h = 20, 10
	const ss = w + 6
	dst := make([]uint16, w*h)
	src := make([]uint16, (h+6)*ss)
	tmp := make([]int16, (h+6)*w)
	with := func(f func(q *WienerParams)) *WienerParams { q := *ok; f(&q); return &q }
	cases := map[string]func(){
		"width0":     func() { Wiener(dst, w, src, ss, 0, h, ok, tmp) },
		"width385":   func() { Wiener(dst, w, src, ss, 385, h, ok, tmp) },
		"height0":    func() { Wiener(dst, w, src, ss, w, 0, ok, tmp) },
		"height65":   func() { Wiener(dst, w, src, ss, w, 65, ok, tmp) },
		"bitdepth":   func() { Wiener(dst, w, src, ss, w, h, with(func(q *WienerParams) { q.BitDepth = 9 }), tmp) },
		"vfilter":    func() { Wiener(dst, w, src, ss, w, h, with(func(q *WienerParams) { q.VFilter[3] = 2049 }), tmp) },
		"hfilter":    func() { Wiener(dst, w, src, ss, w, h, with(func(q *WienerParams) { q.HFilter[0] = -2049 }), tmp) },
		"shorttmp":   func() { Wiener(dst, w, src, ss, w, h, ok, tmp[:len(tmp)-1]) },
		"dststride":  func() { Wiener(dst, w-1, src, ss, w, h, ok, tmp) },
		"srcstride":  func() { Wiener(dst, w, src, ss-1, w, h, ok, tmp) },
		"shortdst":   func() { Wiener(dst[:len(dst)-1], w, src, ss, w, h, ok, tmp) },
		"emptydst":   func() { Wiener(nil, w, src, ss, w, h, ok, tmp) },
		"shortsrc":   func() { Wiener(dst, w, src[:len(src)-1], ss, w, h, ok, tmp) },
		"emptysrc":   func() { Wiener(dst, w, nil, ss, w, h, ok, tmp) },
		"bigdststr":  func() { Wiener(dst, math.MaxInt, src, ss, w, h, ok, tmp) },
		"bigsrcstr":  func() { Wiener(dst, w, src, math.MaxInt, w, h, ok, tmp) },
		"samebuffer": func() { Wiener(src, w, src, ss, w, h, ok, tmp) },
		"dstinsrc":   func() { Wiener(src[ss*5+3:], w, src, ss, w, h, ok, tmp) },
		"srcindst": func() {
			both := make([]uint16, (h+6)*ss+w*h)
			Wiener(both[(h+6)*ss-w:], w, both[:(h+6)*ss], ss, w, h, ok, tmp)
		},
		"tmpinsrc": func() {
			both := make([]uint16, (h+6)*ss)
			Wiener(dst, w, both, ss, w, h, ok, unsafe.Slice((*int16)(unsafe.Pointer(&both[ss])), (h+6)*w))
		},
		"tmpindst": func() {
			both := make([]uint16, w*h+(h+6)*w)
			Wiener(both, w, src, ss, w, h, ok, unsafe.Slice((*int16)(unsafe.Pointer(&both[w*(h-1)])), (h+6)*w))
		},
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
	// Control: the unmodified call is accepted, and a panic leaves dst alone.
	Wiener(dst, w, src, ss, w, h, ok, tmp)
	for i := range dst {
		dst[i] = 0xABCD
	}
	func() {
		defer func() { _ = recover() }()
		Wiener(dst, w, src, ss, w, 65, ok, tmp)
	}()
	for i := range dst {
		if dst[i] != 0xABCD {
			t.Fatal("a refused call wrote to dst")
		}
	}
}

// A destination, a window and a scratch that sit next to each other without
// sharing a sample are accepted.
func TestAdjacentBuffersAreAccepted(t *testing.T) {
	ok := &WienerParams{VFilter: specFilter([3]int{1, -2, 3}), HFilter: specFilter([3]int{-3, 4, 5}), BitDepth: 8}
	const w, h, ss = 20, 10, 26
	buf := make([]uint16, w*h+(h+6)*ss+(h+6)*w)
	dst := buf[:w*h]
	src := buf[w*h : w*h+(h+6)*ss]
	tmp := unsafe.Slice((*int16)(unsafe.Pointer(&buf[w*h+(h+6)*ss])), (h+6)*w)
	Wiener(dst, w, src, ss, w, h, ok, tmp)
}

func TestWienerNoAllocation(t *testing.T) {
	p := &WienerParams{VFilter: specFilter([3]int{1, -2, 3}), HFilter: specFilter([3]int{-3, 4, 5}), BitDepth: 10}
	for _, w := range []int{5, 64} {
		dst := make([]uint16, w*8)
		src := make([]uint16, 14*(w+6))
		tmp := make([]int16, 14*w)
		if n := testing.AllocsPerRun(100, func() { Wiener(dst, w, src, w+6, w, 8, p, tmp) }); n != 0 {
			t.Errorf("w %d: Wiener allocates %v times per call", w, n)
		}
	}
}

func FuzzWiener(f *testing.F) {
	f.Add([]byte{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20})
	f.Add([]byte{0, 15, 0, 63, 255, 0, 255, 1, 128, 3, 9, 200, 17, 5, 5, 5, 99, 7, 7, 7})
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) < 16 {
			return
		}
		bd := []int{8, 10, 12}[int(data[0])%3]
		w := 1 + (int(data[1])|int(data[2])<<8)%WienerMaxWidth
		h := 1 + int(data[3])%WienerMaxHeight
		var c [2][3]int
		for k := range c {
			for i := 0; i < 3; i++ {
				c[k][i] = coefLo[i] + int(data[4+3*k+i])%(coefHi[i]-coefLo[i]+1)
			}
		}
		p := &WienerParams{VFilter: specFilter(c[0]), HFilter: specFilter(c[1]), BitDepth: bd}
		ss := w + 6 + int(data[10])%3
		src := make([]uint16, (h+6)*ss)
		pay := data[11:]
		for i := range src {
			b := int(pay[i%len(pay)])
			v := (b*257 + i*int(data[11])) % (1 << uint(bd))
			if b&0x80 != 0 {
				v = (1 << uint(bd)) - 1
			} else if b&0x40 != 0 {
				v = 0
			}
			src[i] = uint16(v)
		}
		want := make([]uint16, w*h)
		got := make([]uint16, w*h)
		wienerSpec(want, w, src, ss, w, h, p)
		Wiener(got, w, src, ss, w, h, p, make([]int16, (h+6)*w))
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("bd %d %dx%d %+v sample %d: %d, spec %d", bd, w, h, *p, i, got[i], want[i])
			}
		}
	})
}

// sampleCheck is the scan Wiener does not do: every sample of the window is
// below 1<<bitDepth.
func sampleCheck(src []uint16, srcStride, w, h, bitDepth int) bool {
	lim := uint16(1) << uint(bitDepth)
	for r := 0; r < h+6; r++ {
		for _, v := range src[r*srcStride : r*srcStride+w+6] {
			if v >= lim {
				return false
			}
		}
	}
	return true
}

var sink bool

// BenchmarkSampleCheck measures the check Wiener leaves to its caller, next to
// the kernel it would guard (BenchmarkWiener/kernel).
func BenchmarkSampleCheck(b *testing.B) {
	rng := rand.New(rand.NewSource(3))
	for _, sz := range [][2]int{{64, 64}, {384, 64}} {
		w, h := sz[0], sz[1]
		b.Run(fmt.Sprintf("%dx%d", w, h), func(b *testing.B) {
			src := make([]uint16, (h+6)*(w+6))
			randomSamples(rng, src, 8, 0)
			for i := 0; i < b.N; i++ {
				sink = sampleCheck(src, w+6, w, h, 8)
			}
		})
	}
}

// BenchmarkWiener: "kernel" is Wiener, "portable" the Go form, "portable2" the
// same again (the A/A control of the comparison).
func BenchmarkWiener(b *testing.B) {
	rng := rand.New(rand.NewSource(3))
	for _, bd := range []int{8, 10, 12} {
		for _, sz := range [][2]int{{64, 64}, {384, 64}} {
			w, h := sz[0], sz[1]
			for _, impl := range []string{"kernel", "portable", "portable2"} {
				f := Wiener
				if impl != "kernel" {
					f = wienerRef
				}
				b.Run(fmt.Sprintf("%s/%dbit/%dx%d", impl, bd, w, h), func(b *testing.B) {
					src := make([]uint16, (h+6)*(w+6))
					randomSamples(rng, src, bd, 0)
					dst := make([]uint16, w*h)
					tmp := make([]int16, (h+6)*w)
					p := &WienerParams{VFilter: specFilter([3]int{1, -2, 3}), HFilter: specFilter([3]int{-3, 4, 5}), BitDepth: bd}
					b.ReportAllocs()
					for i := 0; i < b.N; i++ {
						f(dst, w, src, w+6, w, h, p, tmp)
					}
				})
			}
		}
	}
}

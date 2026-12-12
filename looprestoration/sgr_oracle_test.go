package looprestoration

import (
	"math/rand"
	"testing"
)

var sgrParams = [16][4]int{
	{2, 12, 1, 4}, {2, 15, 1, 6}, {2, 18, 1, 8}, {2, 21, 1, 9}, {2, 24, 1, 10},
	{2, 29, 1, 11}, {2, 36, 1, 12}, {2, 45, 1, 13}, {2, 56, 1, 14}, {2, 68, 1, 15},
	{0, 0, 1, 5}, {0, 0, 1, 8}, {0, 0, 1, 11}, {0, 0, 1, 14},
	{2, 30, 0, 0}, {2, 75, 0, 0},
}

func setParams(set, bd, w0, w1 int) *SelfGuidedParams {
	s := sgrParams[set]
	return &SelfGuidedParams{Radius: [2]int{s[0], s[2]}, Eps: [2]int{s[1], s[3]}, W0: w0, W1: w1, BitDepth: bd}
}

func sgrRound2(x int64, n uint) int64 {
	if n == 0 {
		return x
	}
	return (x + 1<<(n-1)) >> n
}

// oracle transcribes 7.17.2 and 7.17.3 without running sums, in int64.
func oracle(src []uint16, stride, w, h int, p *SelfGuidedParams) []uint16 {
	bd := uint(p.BitDepth - 8)
	u := func(i, j int) int64 { return int64(src[(3+i)*stride+3+j]) }
	box := func(k, i, j int) (int64, int64) {
		r := p.Radius[k]
		n := int64((2*r + 1) * (2*r + 1))
		n2e := n * n * int64(p.Eps[k])
		s := ((1 << 20) + n2e/2) / n2e
		oneOverN := ((1 << 12) + n/2) / n
		var a, sum int64
		for dy := -r; dy <= r; dy++ {
			for dx := -r; dx <= r; dx++ {
				c := u(i+dy, j+dx)
				a += c * c
				sum += c
			}
		}
		a = sgrRound2(a, 2*bd)
		d := sgrRound2(sum, bd)
		pp := max(0, a*n-d*d)
		z := sgrRound2(pp*s, 20)
		var a2 int64
		switch {
		case z >= 255:
			a2 = 256
		case z == 0:
			a2 = 1
		default:
			a2 = ((z << 8) + z/2) / (z + 1)
		}
		b2 := (256 - a2) * sum * oneOverN
		return a2, sgrRound2(b2, 12)
	}
	F := func(k, i, j int) int64 {
		var sa, sb, sh int64
		get := func(ii, jj int, wgt int64) {
			a, b := box(k, ii, jj)
			sa += wgt * a
			sb += wgt * b
		}
		if k == 0 {
			rows := []int{i}
			sh = 4
			if i&1 == 0 {
				rows = []int{i - 1, i + 1}
				sh = 5
			}
			for _, ii := range rows {
				for dx := -1; dx <= 1; dx++ {
					wgt := int64(5)
					if dx == 0 {
						wgt = 6
					}
					get(ii, j+dx, wgt)
				}
			}
		} else {
			for dy := -1; dy <= 1; dy++ {
				for dx := -1; dx <= 1; dx++ {
					wgt := int64(3)
					if dx == 0 || dy == 0 {
						wgt = 4
					}
					get(i+dy, j+dx, wgt)
				}
			}
			sh = 5
		}
		return sgrRound2(sa*u(i, j)+sb, uint(8+sh-4))
	}
	out := make([]uint16, w*h)
	w1, w2 := int64(p.W1), int64(128-p.W0-p.W1)
	for i := 0; i < h; i++ {
		for j := 0; j < w; j++ {
			uu := u(i, j) << 4
			v := w1 * uu
			if p.Radius[0] != 0 {
				v += int64(p.W0) * F(0, i, j)
			} else {
				v += int64(p.W0) * uu
			}
			if p.Radius[1] != 0 {
				v += w2 * F(1, i, j)
			} else {
				v += w2 * uu
			}
			s := sgrRound2(v, 11)
			out[i*w+j] = uint16(min(max(s, 0), 1<<(bd+8)-1))
		}
	}
	return out
}

func makeSrc(rng *rand.Rand, w, h, bd int, kind int) ([]uint16, int) {
	stride := w + 6 + rng.Intn(5)
	src := make([]uint16, stride*(h+6))
	mx := 1<<bd - 1
	for i := range src {
		switch kind {
		case 0:
			src[i] = uint16(rng.Intn(mx + 1))
		case 1:
			src[i] = 0
		case 2:
			src[i] = uint16(mx)
		case 3:
			src[i] = uint16(mx * ((i%stride + i/stride) & 1))
		case 4:
			src[i] = uint16(mx * rng.Intn(2))
		}
	}
	return src, stride
}

func run(src []uint16, stride, w, h int, p *SelfGuidedParams) []uint16 {
	dst := make([]uint16, w*h)
	SelfGuided(dst, w, src, stride, w, h, p, make([]int32, SelfGuidedScratch(w, h)))
	return dst
}

func sgrCheck(t *testing.T, src []uint16, stride, w, h int, p *SelfGuidedParams) {
	t.Helper()
	got, want := run(src, stride, w, h, p), oracle(src, stride, w, h, p)
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%dx%d bd %d %+v: [%d,%d] got %d want %d", w, h, p.BitDepth, *p, i/w, i%w, got[i], want[i])
		}
	}
}

// TestBothPassesOff: with Radius {0, 0} the weights sum to 128 whatever W0
// and W1 are, so the output is the centre of the input (7.17.2).
func TestBothPassesOff(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	for _, bd := range []int{8, 10, 12} {
		for _, wh := range [][2]int{{1, 1}, {7, 3}, {33, 5}, {64, 4}} {
			w, h := wh[0], wh[1]
			for kind := 0; kind < 5; kind++ {
				src, stride := makeSrc(rng, w, h, bd, kind)
				p := &SelfGuidedParams{BitDepth: bd, W0: rng.Intn(128) - 96, W1: rng.Intn(128) - 32}
				got := run(src, stride, w, h, p)
				for i := 0; i < h; i++ {
					for j := 0; j < w; j++ {
						if want := src[(3+i)*stride+3+j]; got[i*w+j] != want {
							t.Fatalf("%dx%d bd %d %+v: [%d,%d] got %d want the input %d", w, h, bd, *p, i, j, got[i*w+j], want)
						}
					}
				}
				sgrCheck(t, src, stride, w, h, p)
			}
		}
	}
}

func TestOracleAllSizes(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for h := 1; h <= 40; h++ {
		for w := 1; w <= 40; w++ {
			bd := []int{8, 10, 12}[(w+h)%3]
			src, st := makeSrc(rng, w, h, bd, (w*h)%5)
			sgrCheck(t, src, st, w, h, setParams((w*7+h)%16, bd, rng.Intn(128)-96, rng.Intn(128)-32))
		}
	}
	for set := 0; set < 16; set++ {
		for _, bd := range []int{8, 10, 12} {
			for kind := 0; kind < 5; kind++ {
				for _, wh := range [][2]int{{384, 64}, {17, 9}} {
					src, st := makeSrc(rng, wh[0], wh[1], bd, kind)
					sgrCheck(t, src, st, wh[0], wh[1], setParams(set, bd, rng.Intn(128)-96, rng.Intn(128)-32))
				}
			}
		}
	}
}

func TestExtremeWeights(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	for _, w0 := range []int{-96, 31} {
		for _, w1 := range []int{-32, 95} {
			for set := 0; set < 16; set++ {
				for _, bd := range []int{8, 12} {
					for kind := 0; kind < 5; kind++ {
						src, st := makeSrc(rng, 33, 12, bd, kind)
						sgrCheck(t, src, st, 33, 12, setParams(set, bd, w0, w1))
					}
				}
			}
		}
	}
}

// TestA2Table: the table 256-a2 for every z equals the formula of 7.17.3.
func TestA2Table(t *testing.T) {
	for z := 0; z < 256; z++ {
		var a2 int
		switch {
		case z >= 255:
			a2 = 256
		case z == 0:
			a2 = 1
		default:
			a2 = ((z << 8) + z/2) / (z + 1)
		}
		if int(ctab[z]) != 256-a2 {
			t.Fatalf("z=%d: table %d, formula %d", z, ctab[z], 256-a2)
		}
	}
}

// TestRangeBounds: the uint32 products stay exact for the worst boxes.
func TestRangeBounds(t *testing.T) {
	for _, bd := range []int{8, 10, 12} {
		for _, r := range []int{1, 2} {
			n := (2*r + 1) * (2*r + 1)
			for _, eps := range []int{1, 2, 3, 4, 5, 12, 100} {
				n2e := n * n * eps
				s := ((1 << 20) + n2e/2) / n2e
				fits := pBound(n)*uint64(s)+1<<19 <= sgrBound
				if eps >= 4 && !fits {
					t.Fatalf("bd %d r %d eps %d should fit", bd, r, eps)
				}
				for half := 0; half <= n; half++ {
					mx := int64(1<<bd - 1)
					sum, sq := int64(half)*mx, int64(half)*mx*mx
					b := uint(bd - 8)
					a := sgrRound2(sq, 2*b)
					d := sgrRound2(sum, b)
					p := max(0, a*int64(n)-d*d)
					if uint64(p) > pBound(n) {
						t.Fatalf("bd %d n %d half %d: p %d exceeds bound %d", bd, n, half, p, pBound(n))
					}
					if fits {
						if uint64(p)*uint64(s)+1<<19 > sgrBound {
							t.Fatalf("p*s overflows")
						}
						oon := ((1 << 12) + n/2) / n
						if uint64(255)*uint64(sum)*uint64(oon)+1<<11 > sgrBound {
							t.Fatalf("b2 overflows: bd %d n %d", bd, n)
						}
					}
				}
			}
		}
	}
}

func TestPreconditions(t *testing.T) {
	good := setParams(0, 8, 0, 0)
	src := make([]uint16, 20*20)
	dst := make([]uint16, 20*20)
	sc := make([]int32, SelfGuidedScratch(8, 8))
	mut := func(f func(p *SelfGuidedParams)) *SelfGuidedParams { p := *good; f(&p); return &p }
	cases := map[string]func(){
		"w0":       func() { SelfGuided(dst, 8, src, 20, 0, 8, good, sc) },
		"w385":     func() { SelfGuided(dst, 8, src, 20, 385, 8, good, sc) },
		"h65":      func() { SelfGuided(dst, 8, src, 20, 8, 65, good, sc) },
		"bd":       func() { SelfGuided(dst, 8, src, 20, 8, 8, mut(func(p *SelfGuidedParams) { p.BitDepth = 9 }), sc) },
		"radius":   func() { SelfGuided(dst, 8, src, 20, 8, 8, mut(func(p *SelfGuidedParams) { p.Radius[0] = 3 }), sc) },
		"eps":      func() { SelfGuided(dst, 8, src, 20, 8, 8, mut(func(p *SelfGuidedParams) { p.Eps[1] = 1 }), sc) },
		"w0range":  func() { SelfGuided(dst, 8, src, 20, 8, 8, mut(func(p *SelfGuidedParams) { p.W0 = 32 }), sc) },
		"stride":   func() { SelfGuided(dst, 8, src, 13, 8, 8, good, sc) },
		"dstride":  func() { SelfGuided(dst, 7, src, 20, 8, 8, good, sc) },
		"srcshort": func() { SelfGuided(dst, 8, src[:100], 20, 8, 8, good, sc) },
		"dstshort": func() { SelfGuided(dst[:50], 8, src, 20, 8, 8, good, sc) },
		"scratch":  func() { SelfGuided(dst, 8, src, 20, 8, 8, good, sc[:len(sc)-1]) },
		"overlap":  func() { SelfGuided(src[3*20+3:], 20, src, 20, 8, 8, good, sc) },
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
}

func TestZeroAllocs(t *testing.T) {
	src := make([]uint16, 70*70)
	dst := make([]uint16, 64*64)
	sc := make([]int32, SelfGuidedScratch(64, 64))
	p := setParams(3, 10, -20, 40)
	if n := testing.AllocsPerRun(20, func() { SelfGuided(dst, 64, src, 70, 64, 64, p, sc) }); n != 0 {
		t.Fatalf("%v allocations", n)
	}
}

func FuzzSelfGuided(f *testing.F) {
	f.Add([]byte{1, 2, 3, 4, 5, 6, 7, 8, 9}, uint8(3), uint8(5), uint8(1), uint8(0), int8(0), int8(0))
	f.Add([]byte{255, 0, 255, 0}, uint8(40), uint8(9), uint8(2), uint8(15), int8(-96), int8(95))
	f.Fuzz(func(t *testing.T, data []byte, w, h, bdi, set uint8, w0, w1 int8) {
		ww, hh := int(w)%48+1, int(h)%24+1
		bd := []int{8, 10, 12}[int(bdi)%3]
		stride := ww + 6
		src := make([]uint16, stride*(hh+6))
		for i := range src {
			if len(data) > 0 {
				v := uint16(data[i%len(data)]) | uint16(data[(i/len(data))%len(data)])<<8
				src[i] = v & (1<<bd - 1)
			}
		}
		p := setParams(int(set)%16, bd, min(max(int(w0), -96), 31), min(max(int(w1), -32), 95))
		sgrCheck(t, src, stride, ww, hh, p)
	})
}

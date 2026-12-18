package mc

import (
	"math/rand"
	"strings"
	"testing"
)

// warpTable builds a table shaped like the specification's: rows of eight
// taps that sum to 128, with small negative lobes.
func warpTable(r *rand.Rand) *[193][8]int16 {
	var t [193][8]int16
	for i := range t {
		sum := 0
		for j := range t[i] {
			if j == 3 || j == 4 {
				continue
			}
			v := r.Intn(21) - 10
			t[i][j] = int16(v)
			sum += v
		}
		w := r.Intn(129)
		t[i][3] = int16(w)
		t[i][4] = int16(128 - sum - w)
	}
	return &t
}

// warpOracle is 7.11.3.5 for one 8x8 section, written from the text with
// big-enough integers and no shortcuts: ref(x, y) of the footprint.
func warpOracle(tab *[193][8]int16, ref func(x, y int) int, sx4, sy4, alpha, beta, gamma, delta int, r0, r1 uint) [8][8]int {
	var inter [15][8]int
	for i1 := -7; i1 <= 7; i1++ {
		for i2 := -4; i2 <= 3; i2++ {
			sx := sx4 + alpha*i2 + beta*i1
			offs := (sx+(1<<9))>>10 + 64
			s := 0
			for i3 := 0; i3 < 8; i3++ {
				s += int(tab[offs][i3]) * ref(i2-3+i3, i1)
			}
			inter[i1+7][i2+4] = (s + (1<<r0)>>1) >> r0
		}
	}
	var out [8][8]int
	for i1 := -4; i1 <= 3; i1++ {
		for i2 := -4; i2 <= 3; i2++ {
			sy := sy4 + gamma*i2 + delta*i1
			offs := (sy+(1<<9))>>10 + 64
			s := 0
			for i3 := 0; i3 < 8; i3++ {
				s += int(tab[offs][i3]) * inter[i1+i3+4][i2+4]
			}
			out[i1+4][i2+4] = (s + (1<<r1)>>1) >> r1
		}
	}
	return out
}

// shear draws parameters whose filter indices stay in the table.
func shear(r *rand.Rand) (s4, a, b int) {
	for {
		s4 = r.Intn(1<<16) - 1<<15
		a = r.Intn(2*3000) - 3000
		b = r.Intn(2*3000) - 3000
		if av1WarpOffsOK(s4, a, b, -7, 7) {
			return
		}
	}
}

func warpCase(t *testing.T, r *rand.Rand, tab *[193][8]int16, f *AV1WarpFilters, bd int, r0, r1 uint, ss, ds, nc, nr int) {
	t.Helper()
	src := make([]uint16, 14*ss+15)
	for i := range src {
		src[i] = uint16(r.Intn(1 << bd))
	}
	if r.Intn(4) == 0 {
		for i := range src {
			src[i] = uint16(1<<bd - 1)
		}
	}
	sx4, alpha, beta := shear(r)
	sy4, gamma, delta := shear(r)
	dst := make([]int32, (nr-1)*ds+nc+r.Intn(3))
	for i := range dst {
		dst[i] = -12345
	}
	AV1WarpBlock(dst, ds, nc, nr, src, ss, f, sx4, sy4, alpha, beta, gamma, delta, r0, r1, bd)
	want := warpOracle(tab, func(x, y int) int { return int(src[(y+7)*ss+x+7]) }, sx4, sy4, alpha, beta, gamma, delta, r0, r1)
	for i := 0; i < nr; i++ {
		for j := 0; j < nc; j++ {
			if got := int(dst[i*ds+j]); got != want[i][j] {
				t.Fatalf("bd=%d r0=%d r1=%d nc=%d nr=%d (%d,%d): got %d want %d", bd, r0, r1, nc, nr, i, j, got, want[i][j])
			}
		}
	}
	// Outside the block nothing is written.
	for i := range dst {
		if i/ds < nr && i%ds < nc {
			continue
		}
		if dst[i] != -12345 {
			t.Fatalf("wrote outside the block at %d", i)
		}
	}
}

func TestAV1WarpMatchesOracle(t *testing.T) {
	r := rand.New(rand.NewSource(7))
	tab := warpTable(r)
	f := NewAV1WarpFilters(tab)
	for it := 0; it < 3000; it++ {
		bd := [...]int{8, 10, 12, 8, 10}[r.Intn(5)]
		r0 := [...]uint{3, 5, 3, 7}[r.Intn(4)]
		r1 := [...]uint{11, 7, 13, 15}[r.Intn(4)]
		nc, nr := 8, 8
		if r.Intn(3) == 0 {
			nc, nr = 1+r.Intn(8), 1+r.Intn(8)
		}
		warpCase(t, r, tab, f, bd, r0, r1, 15+r.Intn(20), nc+r.Intn(5), nc, nr)
	}
}

// The whole range the specification allows a decoder to hand over, 4|alpha| +
// 7|beta| < 1<<16 and 4|gamma| + 4|delta| < 1<<16 with the low parts of the
// positions anywhere in 0..65535, is accepted (the second pass is bounded by
// four rows, not seven) and equals the oracle, extremes included.
func TestAV1WarpSpecRange(t *testing.T) {
	r := rand.New(rand.NewSource(10))
	tab := warpTable(r)
	f := NewAV1WarpFilters(tab)
	type sh struct{ s4, a, b, g, d int }
	cases := []sh{
		{0, 0, 0, 0, 16379}, {65535, 0, 0, 0, 16379}, {0, 0, 0, 0, -16379}, {65535, 0, 0, 0, -16379},
		{0, 0, 0, 16379, 0}, {65535, 16379, 0, 0, 0}, {0, 0, 9363, 0, 0}, {65535, 0, -9363, 0, 0},
		{0, 0, 0, 8189, 8189}, {65535, 0, 0, -8189, -8189}, {65535, 0, 0, -8189, 8189},
	}
	for len(cases) < 400 {
		c := sh{r.Intn(1 << 16), r.Intn(2*16379+1) - 16379, r.Intn(2*9363+1) - 9363, r.Intn(2*16379+1) - 16379, r.Intn(2*16379+1) - 16379}
		if 4*abs(c.a)+7*abs(c.b) < 1<<16 && 4*abs(c.g)+4*abs(c.d) < 1<<16 {
			cases = append(cases, c)
		}
	}
	for _, c := range cases {
		for _, bd := range []int{8, 12} {
			src := make([]uint16, 14*15+15)
			for i := range src {
				src[i] = uint16(r.Intn(1 << bd))
			}
			dst := make([]int32, 64)
			AV1WarpBlock(dst, 8, 8, 8, src, 15, f, c.s4, c.s4, c.a, c.b, c.g, c.d, 3, 11, bd)
			want := warpOracle(tab, func(x, y int) int { return int(src[(y+7)*15+x+7]) }, c.s4, c.s4, c.a, c.b, c.g, c.d, 3, 11)
			for i := 0; i < 8; i++ {
				for j := 0; j < 8; j++ {
					if int(dst[i*8+j]) != want[i][j] {
						t.Fatalf("%+v bd=%d (%d,%d): got %d want %d", c, bd, i, j, dst[i*8+j], want[i][j])
					}
				}
			}
		}
	}
}

func abs(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

// Large rounding shifts and a 12-bit plane with a heavy table take the scalar
// fallback; they must agree as well.
func TestAV1WarpFallback(t *testing.T) {
	r := rand.New(rand.NewSource(8))
	tab := warpTable(r)
	for i := range tab {
		tab[i][3] += 200 // a heavy row: the first pass overflows sixteen bits
		tab[i][4] -= 200
	}
	f := NewAV1WarpFilters(tab)
	for it := 0; it < 200; it++ {
		warpCase(t, r, tab, f, 12, 3, uint(r.Intn(31)), 15, 8, 8, 8)
	}
	tab2 := warpTable(r)
	f2 := NewAV1WarpFilters(tab2)
	for it := 0; it < 200; it++ {
		warpCase(t, r, tab2, f2, 12, uint(r.Intn(31)), uint(r.Intn(31)), 16, 8, 8, 8)
	}
}

// The routing: the shapes of a real stream reach the kernels (a test that
// only compared outputs would pass on the scalar path alone).
func TestAV1WarpRouting(t *testing.T) {
	r := rand.New(rand.NewSource(12))
	f := NewAV1WarpFilters(warpTable(r))
	for _, c := range []struct {
		bd int
		r0 uint
		ok bool
	}{{8, 3, true}, {10, 3, true}, {12, 5, true}, {8, 1, true}, {8, 0, false}, {12, 0, false}, {12, 3, false}} {
		if got := f.fits16(c.bd, c.r0); got != c.ok {
			t.Errorf("bd=%d r0=%d: fits16=%v, want %v", c.bd, c.r0, got, c.ok)
		}
	}
	if NewAV1WarpFilters(&[193][8]int16{{20000, 20000}}).fits16(8, 7) {
		t.Error("a heavy table fits")
	}
	// The kernel is taken exactly when the CPU has it and the table fits, and
	// writes straight into dst for whole blocks only.
	var calls, direct int
	av1WarpHook = func(d bool) {
		calls++
		if d {
			direct++
		}
	}
	defer func() { av1WarpHook = nil }()
	src := make([]uint16, 14*15+15)
	dst := make([]int32, 64)
	run := func(fl *AV1WarpFilters, nc, nr, bd int, r0 uint) {
		calls, direct = 0, 0
		AV1WarpBlock(dst, 8, nc, nr, src, 15, fl, 0, 0, 0, 0, 0, 0, r0, 11, bd)
	}
	heavy := NewAV1WarpFilters(&[193][8]int16{{20000, 20000}})
	run(f, 8, 8, 8, 3)
	if av1WarpSIMD() != (calls == 1 && direct == 1) || (!av1WarpSIMD() && calls != 0) {
		t.Errorf("whole block: calls=%d direct=%d simd=%v", calls, direct, av1WarpSIMD())
	}
	run(f, 5, 3, 8, 3)
	if av1WarpSIMD() != (calls == 1) || direct != 0 {
		t.Errorf("partial block: calls=%d direct=%d simd=%v", calls, direct, av1WarpSIMD())
	}
	run(heavy, 8, 8, 8, 3)
	if calls != 0 {
		t.Error("a heavy table reached the kernel")
	}
}

func TestAV1WarpWithoutKernels(t *testing.T) {
	defer disableAV1Kernels()()
	TestAV1WarpMatchesOracle(t)
}

func TestAV1WarpRefusals(t *testing.T) {
	r := rand.New(rand.NewSource(9))
	f := NewAV1WarpFilters(warpTable(r))
	src := make([]uint16, 14*15+15)
	dst := make([]int32, 64)
	cases := map[string]func(){
		"nc0":     func() { AV1WarpBlock(dst, 8, 0, 8, src, 15, f, 0, 0, 0, 0, 0, 0, 3, 11, 8) },
		"nr9":     func() { AV1WarpBlock(dst, 8, 8, 9, src, 15, f, 0, 0, 0, 0, 0, 0, 3, 11, 8) },
		"ds<nc":   func() { AV1WarpBlock(dst, 7, 8, 8, src, 15, f, 0, 0, 0, 0, 0, 0, 3, 11, 8) },
		"dst":     func() { AV1WarpBlock(dst[:63], 8, 8, 8, src, 15, f, 0, 0, 0, 0, 0, 0, 3, 11, 8) },
		"dstPart": func() { AV1WarpBlock(dst[:20], 8, 5, 3, src, 15, f, 0, 0, 0, 0, 0, 0, 3, 11, 8) },
		"src":     func() { AV1WarpBlock(dst, 8, 8, 8, src[:len(src)-1], 15, f, 0, 0, 0, 0, 0, 0, 3, 11, 8) },
		"ss":      func() { AV1WarpBlock(dst, 8, 8, 8, src, 14, f, 0, 0, 0, 0, 0, 0, 3, 11, 8) },
		"bd13":    func() { AV1WarpBlock(dst, 8, 8, 8, src, 15, f, 0, 0, 0, 0, 0, 0, 3, 11, 13) },
		"r031":    func() { AV1WarpBlock(dst, 8, 8, 8, src, 15, f, 0, 0, 0, 0, 0, 0, 31, 11, 8) },
		"offsHi":  func() { AV1WarpBlock(dst, 8, 8, 8, src, 15, f, 1<<20, 0, 0, 0, 0, 0, 3, 11, 8) },
		"offsLo":  func() { AV1WarpBlock(dst, 8, 8, 8, src, 15, f, 0, -(1 << 20), 0, 0, 0, 0, 3, 11, 8) },
		"alpha":   func() { AV1WarpBlock(dst, 8, 8, 8, src, 15, f, 0, 0, 1<<30, 0, 0, 0, 3, 11, 8) },
		"betaNeg": func() { AV1WarpBlock(dst, 8, 8, 8, src, 15, f, 0, 0, 0, -(1 << 30), 0, 0, 3, 11, 8) },
		"delta":   func() { AV1WarpBlock(dst, 8, 8, 8, src, 15, f, 0, 0, 0, 0, 0, 100000, 3, 11, 8) },
	}
	// Each refusal is asserted by its own message, so a guard cannot be
	// held by the one after it.
	want := map[string]string{
		"nc0": "block outside", "nr9": "block outside", "ds<nc": "stride", "dst": "dst too short",
		"dstPart": "dst too short", "src": "src too short", "ss": "stride", "bd13": "bit depth",
		"r031": "bit depth", "offsHi": "outside the table", "offsLo": "outside the table",
		"alpha": "shear parameter", "betaNeg": "shear parameter", "delta": "outside the table",
	}
	for name, fn := range cases {
		func() {
			defer func() {
				msg, _ := recover().(string)
				if !strings.Contains(msg, want[name]) {
					t.Errorf("%s: panic %q, want one about %q", name, msg, want[name])
				}
			}()
			fn()
		}()
	}
	for i, v := range dst {
		if v != 0 {
			t.Fatalf("a refused call wrote dst[%d]", i)
		}
	}
}

func TestAV1WarpNoAlloc(t *testing.T) {
	r := rand.New(rand.NewSource(10))
	f := NewAV1WarpFilters(warpTable(r))
	src := make([]uint16, 14*20+15)
	dst := make([]int32, 64)
	for _, c := range [][2]int{{8, 8}, {3, 5}} {
		if n := testing.AllocsPerRun(50, func() {
			AV1WarpBlock(dst, 8, c[0], c[1], src, 20, f, 100, 200, 10, 10, 10, 10, 3, 11, 8)
		}); n != 0 {
			t.Fatalf("%v: %v allocations", c, n)
		}
	}
	// The scalar fallback (a bit depth the first pass cannot hold) too.
	if n := testing.AllocsPerRun(50, func() {
		AV1WarpBlock(dst, 8, 8, 8, src, 20, f, 100, 200, 10, 10, 10, 10, 0, 11, 12)
	}); n != 0 {
		t.Fatalf("fallback: %v allocations", n)
	}
}

func BenchmarkAV1Warp(b *testing.B) {
	r := rand.New(rand.NewSource(11))
	f := NewAV1WarpFilters(warpTable(r))
	src := make([]uint16, 14*32+15)
	for i := range src {
		src[i] = uint16(r.Intn(256))
	}
	dst := make([]int32, 64)
	b.Run("kernel", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			AV1WarpBlock(dst, 8, 8, 8, src, 32, f, 100, 200, 30, -20, 25, 10, 3, 11, 8)
		}
	})
	b.Run("scalar", func(b *testing.B) {
		defer disableAV1Kernels()()
		for i := 0; i < b.N; i++ {
			AV1WarpBlock(dst, 8, 8, 8, src, 32, f, 100, 200, 30, -20, 25, 10, 3, 11, 8)
		}
	})
}

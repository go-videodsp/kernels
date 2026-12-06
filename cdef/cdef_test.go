package cdef

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
	"unsafe"
)

// floorLog2 and constrainSpec are the functions of 7.15.3 as written there.
func floorLog2(x int) int {
	s := 0
	for x > 1 {
		x >>= 1
		s++
	}
	return s
}

func constrainSpec(diff, threshold, damping int) int {
	if threshold == 0 {
		return 0
	}
	dampingAdj := max(0, damping-floorLog2(threshold))
	ad := diff
	if ad < 0 {
		ad = -ad
	}
	v := min(max(0, threshold-(ad>>uint(dampingAdj))), ad)
	if diff < 0 {
		return -v
	}
	return v
}

// filterSpec is the filter process of 7.15.3 sample by sample, with cdef_get_at
// reading the tile (an NA sample is "not available").
func filterSpec(dst []uint16, dstOff, dstStride int, tile []uint16, w, h int, p *Params) {
	get := func(i, j, dir, k, sign int) (int, bool) {
		y := i + sign*directions[dir][k][0] + Margin
		x := j + sign*directions[dir][k][1] + Margin
		v := int(tile[y*TileStride+x])
		return v, v != NA
	}
	t := (p.PriStrength >> uint(p.BitDepth-8)) & 1
	for i := 0; i < h; i++ {
		for j := 0; j < w; j++ {
			sum := 0
			x := int(tile[(i+Margin)*TileStride+j+Margin])
			mx, mn := x, x
			for k := 0; k < 2; k++ {
				for sign := -1; sign <= 1; sign += 2 {
					if v, ok := get(i, j, p.Dir, k, sign); ok {
						sum += priTaps[t][k] * constrainSpec(v-x, p.PriStrength, p.Damping)
						mx, mn = max(v, mx), min(v, mn)
					}
					for dirOff := -2; dirOff <= 2; dirOff += 4 {
						if v, ok := get(i, j, (p.Dir+dirOff)&7, k, sign); ok {
							sum += secTaps[t][k] * constrainSpec(v-x, p.SecStrength, p.Damping)
							mx, mn = max(v, mx), min(v, mn)
						}
					}
				}
			}
			neg := 0
			if sum < 0 {
				neg = 1
			}
			dst[dstOff+i*dstStride+j] = uint16(min(max(x+((8+sum-neg)>>4), mn), mx))
		}
	}
}

func randomTile(rng *rand.Rand, tile []uint16, bd int, naRate int) {
	top := 1 << uint(bd)
	smooth := rng.Intn(2) == 0
	for i := range tile {
		v := rng.Intn(top)
		if smooth {
			v = min(max(top/2+rng.Intn(40)-20+i%5, 0), top-1)
		}
		tile[i] = uint16(v)
		if naRate > 0 && rng.Intn(naRate) == 0 {
			tile[i] = NA
		}
	}
	// The filtered samples themselves are always available.
}

func randomParams(rng *rand.Rand, bd int) *Params {
	shift := uint(bd - 8)
	p := &Params{BitDepth: bd, Dir: rng.Intn(8), Damping: 3 + int(shift) + rng.Intn(4)}
	p.PriStrength = rng.Intn(16) << shift
	p.SecStrength = []int{0, 1, 2, 4}[rng.Intn(4)] << shift
	if rng.Intn(5) == 0 {
		p.PriStrength = 0
	}
	return p
}

func TestFilterMatchesSpec(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for _, bd := range []int{8, 10, 12} {
		for _, w := range []int{4, 8} {
			for _, h := range []int{4, 8} {
				for n := 0; n < 3000; n++ {
					tile := make([]uint16, (h+2*Margin)*TileStride)
					randomTile(rng, tile, bd, []int{0, 3, 11}[n%3])
					for y := 0; y < h; y++ {
						for x := 0; x < w; x++ {
							if tile[(y+Margin)*TileStride+x+Margin] == NA {
								tile[(y+Margin)*TileStride+x+Margin] = uint16(rng.Intn(1 << uint(bd)))
							}
						}
					}
					p := randomParams(rng, bd)
					stride := w + rng.Intn(5)
					want := make([]uint16, stride*h)
					got := make([]uint16, stride*h)
					ref := make([]uint16, stride*h)
					for i := range want {
						want[i] = uint16(rng.Intn(1 << 12))
					}
					copy(got, want)
					copy(ref, want)
					filterSpec(want, 0, stride, tile, w, h, p)
					Filter(got, 0, stride, tile, w, h, p)
					filterRef(ref, 0, stride, tile, w, h, p)
					for i := range want {
						if got[i] != want[i] || ref[i] != want[i] {
							t.Fatalf("bd %d %dx%d %+v sample %d: kernel %d, portable %d, spec %d", bd, w, h, *p, i, got[i], ref[i], want[i])
						}
					}
				}
			}
		}
	}
}

// Extreme strengths and every damping: the largest sums and shifts.
func TestFilterExtremes(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	for _, bd := range []int{8, 10, 12} {
		shift := uint(bd - 8)
		for dir := 0; dir < 8; dir++ {
			for damping := 1; damping <= 15; damping += 2 {
				for _, pri := range []int{0, 1 << shift, 15 << shift, 7 << shift} {
					for _, sec := range []int{0, 1 << shift, 4 << shift} {
						tile := make([]uint16, 12*TileStride)
						for i := range tile {
							tile[i] = uint16(rng.Intn(2) * (1<<uint(bd) - 1))
						}
						p := &Params{pri, sec, damping, dir, bd}
						want := make([]uint16, 64)
						got := make([]uint16, 64)
						filterSpec(want, 0, 8, tile, 8, 8, p)
						Filter(got, 0, 8, tile, 8, 8, p)
						for i := range want {
							if got[i] != want[i] {
								t.Fatalf("%+v sample %d: %d, spec %d", *p, i, got[i], want[i])
							}
						}
					}
				}
			}
		}
	}
}

func TestArgsLayout(t *testing.T) {
	var a args
	for _, c := range []struct {
		name      string
		got, want uintptr
	}{
		{"dst", unsafe.Offsetof(a.dst), 0}, {"dstStride", unsafe.Offsetof(a.dstStride), 8},
		{"tile", unsafe.Offsetof(a.tile), 16}, {"h", unsafe.Offsetof(a.h), 24}, {"w", unsafe.Offsetof(a.w), 32},
		{"off", unsafe.Offsetof(a.off), 40}, {"priStr", unsafe.Offsetof(a.priStr), 136},
		{"secStr", unsafe.Offsetof(a.secStr), 144}, {"priShift", unsafe.Offsetof(a.priShift), 152},
		{"secShift", unsafe.Offsetof(a.secShift), 160}, {"wt", unsafe.Offsetof(a.wt), 168},
		{"vNA", unsafe.Offsetof(a.vNA), 200}, {"vPri", unsafe.Offsetof(a.vPri), 216},
		{"vSec", unsafe.Offsetof(a.vSec), 232}, {"vW", unsafe.Offsetof(a.vW), 248},
		{"cnt", unsafe.Offsetof(a.cnt), 312},
	} {
		if c.got != c.want {
			t.Errorf("%s at %d, the assembly reads %d", c.name, c.got, c.want)
		}
	}
}

func TestPanics(t *testing.T) {
	ok := &Params{PriStrength: 4, SecStrength: 2, Damping: 5, Dir: 3, BitDepth: 8}
	tile := make([]uint16, 12*TileStride)
	dst := make([]uint16, 64)
	cases := map[string]func(){
		"width":     func() { Filter(dst, 0, 8, tile, 6, 8, ok) },
		"height":    func() { Filter(dst, 0, 8, tile, 8, 2, ok) },
		"dir":       func() { q := *ok; q.Dir = 8; Filter(dst, 0, 8, tile, 8, 8, &q) },
		"bitdepth":  func() { q := *ok; q.BitDepth = 9; Filter(dst, 0, 8, tile, 8, 8, &q) },
		"pri":       func() { q := *ok; q.PriStrength = 16; Filter(dst, 0, 8, tile, 8, 8, &q) },
		"sec":       func() { q := *ok; q.SecStrength = 5; Filter(dst, 0, 8, tile, 8, 8, &q) },
		"damping":   func() { q := *ok; q.Damping = 0; Filter(dst, 0, 8, tile, 8, 8, &q) },
		"shorttile": func() { Filter(dst, 0, 8, tile[:11*TileStride], 8, 8, ok) },
		"stride":    func() { Filter(dst, 0, 7, tile, 8, 8, ok) },
		"dst":       func() { Filter(dst[:63], 0, 8, tile, 8, 8, ok) },
		"offset":    func() { Filter(dst, 1, 8, tile, 8, 8, ok) },
		"bigstride": func() { Filter(dst, 0, math.MaxInt, tile, 8, 8, ok) },
		"overlap": func() {
			both := make([]uint16, 12*TileStride+64)
			Filter(both[12*TileStride-8:], 0, 8, both[:12*TileStride], 8, 8, ok)
		},
		"samepointer": func() { Filter(tile, 0, 8, tile, 8, 8, ok) },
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

// shiftFor is the damping adjustment of the clause: damping - floorLog2(t), not
// below 0; a zero strength never reaches constrain's shift, and the kernels
// are given the damping itself.
func TestShiftFor(t *testing.T) {
	for damping := 1; damping <= 15; damping++ {
		if got := shiftFor(0, damping); got != damping {
			t.Errorf("shiftFor(0, %d) = %d, want %d", damping, got, damping)
		}
		for thr := 1; thr <= 60; thr++ {
			if got, want := shiftFor(thr, damping), max(0, damping-floorLog2(thr)); got != want {
				t.Errorf("shiftFor(%d, %d) = %d, want %d", thr, damping, got, want)
			}
		}
	}
}

func TestFilterNoAllocation(t *testing.T) {
	tile := make([]uint16, 12*TileStride)
	dst := make([]uint16, 64)
	p := &Params{PriStrength: 8, SecStrength: 2, Damping: 5, Dir: 3, BitDepth: 8}
	if n := testing.AllocsPerRun(100, func() { Filter(dst, 0, 8, tile, 8, 8, p) }); n != 0 {
		t.Errorf("Filter allocates %v times per call", n)
	}
}

func FuzzFilter(f *testing.F) {
	f.Add([]byte{1, 2, 3, 4, 5, 6, 7, 8, 9}, uint8(0))
	f.Fuzz(func(t *testing.T, data []byte, sel uint8) {
		if len(data) < 9 {
			return
		}
		bd := []int{8, 10, 12}[int(sel)%3]
		w, h := 4<<(sel>>2&1), 4<<(sel>>3&1)
		shift := uint(bd - 8)
		p := &Params{BitDepth: bd, Dir: int(data[0]) & 7, Damping: 1 + int(data[1])%15,
			PriStrength: (int(data[2]) % 16) << shift, SecStrength: []int{0, 1, 2, 4}[data[3]&3] << shift}
		tile := make([]uint16, (h+2*Margin)*TileStride)
		for i := range tile {
			b := data[4+i%(len(data)-4)]
			v := (int(b)*37 + i*int(data[4])) % (1 << uint(bd))
			if b&0x80 != 0 && data[5]&1 == 1 {
				v = NA
			}
			tile[i] = uint16(v)
		}
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				i := (y+Margin)*TileStride + x + Margin
				if tile[i] == NA {
					tile[i] = 0
				}
			}
		}
		want := make([]uint16, w*h)
		got := make([]uint16, w*h)
		filterSpec(want, 0, w, tile, w, h, p)
		Filter(got, 0, w, tile, w, h, p)
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%+v %dx%d sample %d: %d, spec %d", *p, w, h, i, got[i], want[i])
			}
		}
	})
}

func TestAdjacentTileAndDestinationAreAccepted(t *testing.T) {
	ok := &Params{PriStrength: 4, SecStrength: 2, Damping: 5, Dir: 3, BitDepth: 8}
	both := make([]uint16, 12*TileStride+64)
	Filter(both[12*TileStride:], 0, 8, both[:12*TileStride], 8, 8, ok)
}

// sampleCheck is the scan Filter does not do: every sample of the tile is
// below 1<<bitDepth or NA.
func sampleCheck(tile []uint16, h, bitDepth int) bool {
	lim := uint16(1) << uint(bitDepth)
	for _, v := range tile[:(h+2*Margin)*TileStride] {
		if v >= lim && v != NA {
			return false
		}
	}
	return true
}

var sink bool

// BenchmarkSampleCheck measures the check Filter leaves to its caller, next to
// the kernel it would guard (BenchmarkFilter/kernel).
func BenchmarkSampleCheck(b *testing.B) {
	rng := rand.New(rand.NewSource(3))
	for _, size := range []int{4, 8} {
		b.Run(fmt.Sprintf("%dx%d", size, size), func(b *testing.B) {
			tile := make([]uint16, (size+2*Margin)*TileStride)
			randomTile(rng, tile, 8, 0)
			for i := 0; i < b.N; i++ {
				sink = sampleCheck(tile, size, 8)
			}
		})
	}
}

func BenchmarkFilter(b *testing.B) {
	rng := rand.New(rand.NewSource(3))
	for _, size := range []int{4, 8} {
		for _, impl := range []string{"kernel", "portable"} {
			f := Filter
			if impl == "portable" {
				f = filterRef
			}
			b.Run(fmt.Sprintf("%s/%dx%d", impl, size, size), func(b *testing.B) {
				tile := make([]uint16, (size+2*Margin)*TileStride)
				randomTile(rng, tile, 8, 0)
				dst := make([]uint16, size*size)
				p := &Params{PriStrength: 8, SecStrength: 2, Damping: 5, Dir: 3, BitDepth: 8}
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					f(dst, 0, size, tile, size, size, p)
				}
			})
		}
	}
}

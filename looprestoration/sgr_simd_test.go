//go:build (amd64 || arm64) && !purego

package looprestoration

import (
	"math/rand"
	"testing"
	"time"
	"unsafe"
)

func setPortable(on bool) { forcePortable = on }

// The assembly reads these structs at fixed offsets (sgr_amd64.s, sgr_arm64.s).
func TestSGRArgsLayout(t *testing.T) {
	type off struct {
		name      string
		got, want uintptr
	}
	var v vertArgs
	var a abArgs
	var f fArgs
	var m mixArgs
	for _, o := range []off{
		{"vert.vs", unsafe.Offsetof(v.vs), 0}, {"vert.vq", unsafe.Offsetof(v.vq), 8},
		{"vert.src", unsafe.Offsetof(v.src), 16}, {"vert.stride", unsafe.Offsetof(v.stride), 24},
		{"vert.n", unsafe.Offsetof(v.n), 32}, {"vert.span", unsafe.Offsetof(v.span), 40},
		{"ab.a", unsafe.Offsetof(a.a), 0}, {"ab.b", unsafe.Offsetof(a.b), 8},
		{"ab.vs", unsafe.Offsetof(a.vs), 16}, {"ab.vq", unsafe.Offsetof(a.vq), 24},
		{"ab.n", unsafe.Offsetof(a.n), 32}, {"ab.span", unsafe.Offsetof(a.span), 40},
		{"ab.bd", unsafe.Offsetof(a.bd), 48}, {"ab.bd2", unsafe.Offsetof(a.bd2), 56},
		{"ab.rnd1", unsafe.Offsetof(a.rnd1), 64}, {"ab.rnd2", unsafe.Offsetof(a.rnd2), 72},
		{"ab.nn", unsafe.Offsetof(a.nn), 80}, {"ab.s", unsafe.Offsetof(a.s), 88},
		{"ab.oneOverN", unsafe.Offsetof(a.oneOverN), 96},
		{"f.f", unsafe.Offsetof(f.f), 0}, {"f.src", unsafe.Offsetof(f.src), 8},
		{"f.a", unsafe.Offsetof(f.a), 16}, {"f.b", unsafe.Offsetof(f.b), 40},
		{"f.n", unsafe.Offsetof(f.n), 64}, {"f.sh", unsafe.Offsetof(f.sh), 72},
		{"f.rnd", unsafe.Offsetof(f.rnd), 80}, {"f.w", unsafe.Offsetof(f.w), 88},
		{"mix.dst", unsafe.Offsetof(m.dst), 0}, {"mix.src", unsafe.Offsetof(m.src), 8},
		{"mix.fa", unsafe.Offsetof(m.fa), 16}, {"mix.fb", unsafe.Offsetof(m.fb), 24},
		{"mix.n", unsafe.Offsetof(m.n), 32}, {"mix.wu", unsafe.Offsetof(m.wu), 40},
		{"mix.wa", unsafe.Offsetof(m.wa), 48}, {"mix.wb", unsafe.Offsetof(m.wb), 56},
		{"mix.max", unsafe.Offsetof(m.max), 64}, {"mix.rnd", unsafe.Offsetof(m.rnd), 72},
	} {
		if o.got != o.want {
			t.Errorf("%s at %d, the assembly reads %d", o.name, o.got, o.want)
		}
	}
}

func timeRuns(w, h int, p *SelfGuidedParams, src []uint16, stride int, portable bool, reps int) time.Duration {
	forcePortable = portable
	defer func() { forcePortable = false }()
	dst := make([]uint16, w*h)
	sc := make([]int32, SelfGuidedScratch(w, h))
	best := time.Duration(1 << 62)
	for r := 0; r < 7; r++ {
		t0 := time.Now()
		for i := 0; i < reps; i++ {
			SelfGuided(dst, w, src, stride, w, h, p, sc)
		}
		best = min(best, time.Since(t0))
	}
	return best
}

// skipOrFailNoSIMD skips on a CPU without the vector kernels' instructions, and
// fails when -require-simd is given (CI does, so a runner that lost AVX2
// cannot turn these tests into portable-code tests).
func skipOrFailNoSIMD(t *testing.T) {
	t.Helper()
	if simdOK() {
		return
	}
	if *requireSIMD {
		t.Fatal("-require-simd: the CPU lacks the instructions of the vector kernels")
	}
	t.Skip("the CPU lacks the instructions of the vector kernels")
}

// TestSGRWhichKernel checks that the vector kernels are the ones dispatched to.
func TestSGRWhichKernel(t *testing.T) {
	skipOrFailNoSIMD(t)
	if forcePortable {
		t.Fatal("forcePortable is set")
	}
}

// TestSGRSIMDTaken fails when the vector kernels are not the ones running: the
// portable code is slower by a wide margin, and a portable-against-portable
// control shows the timing is stable enough to say so.
func TestSGRSIMDTaken(t *testing.T) {
	skipOrFailNoSIMD(t)
	if testing.Short() {
		t.Skip("timing")
	}
	rng := rand.New(rand.NewSource(2))
	const w, h = 128, 32
	src, stride := makeSrc(rng, w, h, 10, 0)
	p := setParams(0, 10, -20, 40)
	timeRuns(w, h, p, src, stride, false, 3)
	for try := 0; ; try++ {
		a := timeRuns(w, h, p, src, stride, true, 20)
		b := timeRuns(w, h, p, src, stride, true, 20)
		ctl := float64(a) / float64(b)
		v := timeRuns(w, h, p, src, stride, false, 20)
		ratio := float64(a) / float64(v)
		t.Logf("portable %v, portable again %v (control %.2f), vector %v: x%.2f", a, b, ctl, v, ratio)
		if ctl < 0.8 || ctl > 1.25 {
			if try < 4 {
				continue // the machine is too noisy to say
			}
			t.Skipf("control %.2f: timing unstable", ctl)
		}
		if ratio < 1.5 {
			if try < 4 {
				continue // a slow vector run may be the machine's noise: measure again
			}
			t.Fatalf("vector kernels only x%.2f faster than the portable code: not taken?", ratio)
		}
		return
	}
}

// TestSIMDMatchesPortable compares the two implementations to each other on
// shapes the oracle test does not reach (all widths up to 384, strides with
// padding), with the portable one forced.
func TestSIMDMatchesPortable(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	for w := 1; w <= 384; w += 1 + w/37 {
		h := 1 + rng.Intn(9)
		bd := []int{8, 10, 12}[rng.Intn(3)]
		src, stride := makeSrc(rng, w, h, bd, rng.Intn(5))
		p := setParams(rng.Intn(16), bd, -96+rng.Intn(128), -32+rng.Intn(128))
		got := run(src, stride, w, h, p)
		forcePortable = true
		want := run(src, stride, w, h, p)
		forcePortable = false
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%dx%d bd %d %+v: [%d,%d] got %d want %d", w, h, bd, *p, i/w, i%w, got[i], want[i])
			}
		}
	}
}

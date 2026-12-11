//go:build amd64 && !purego

package looprestoration

import (
	"flag"
	"math/rand"
	"testing"

	"github.com/go-videodsp/kernels/cpu"
)

var kernelExpected = cpu.HasAVX2

// requireSIMD makes TestSIMDTaken fail, instead of skip, on a CPU without
// AVX2: CI passes it so that a runner that lost AVX2 cannot silently turn the
// AVX2 tests into portable-code tests.
var requireSIMD = flag.Bool("require-simd", false, "fail when the AVX2 kernel cannot be taken")

func TestWhichKernel(t *testing.T) {
	t.Logf("AVX2 kernel expected: %v", kernelExpected)
}

// TestSIMDTaken runs the AVX2 kernel itself (not through the dispatch, which
// would fall back) on blocks of 16 and more samples and compares it with the
// clause.
func TestSIMDTaken(t *testing.T) {
	if !cpu.HasAVX2 {
		if *requireSIMD {
			t.Fatal("-require-simd: this CPU has no AVX2, so the AVX2 kernel is not taken")
		}
		t.Skip("no AVX2")
	}
	rng := rand.New(rand.NewSource(7))
	for _, bd := range []int{8, 10, 12} {
		for _, w := range []int{16, 17, 31, 32, 33, 384} {
			h := 5
			ss := w + 6
			src := make([]uint16, (h+6)*ss)
			randomSamples(rng, src, bd, 0)
			p := &WienerParams{VFilter: randomFilter(rng, 3), HFilter: randomFilter(rng, 3), BitDepth: bd}
			want := make([]uint16, w*h)
			wienerSpec(want, w, src, ss, w, h, p)
			got := make([]uint16, w*h)
			a := makeWienerArgs(got, w, src, ss, w, h, p, make([]int16, (h+6)*w))
			wienerAVX2(&a)
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("bd %d w %d: sample %d = %d, spec %d", bd, w, i, got[i], want[i])
				}
			}
		}
	}
}

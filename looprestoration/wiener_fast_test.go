//go:build (amd64 || arm64) && !purego

package looprestoration

import (
	"math/rand"
	"testing"
	"time"
)

// bestOf returns the least time per call of f over several rounds.
func bestOf(f func()) time.Duration {
	best := time.Duration(1 << 62)
	for r := 0; r < 7; r++ {
		start := time.Now()
		for i := 0; i < 20; i++ {
			f()
		}
		if d := time.Since(start) / 20; d < best {
			best = d
		}
	}
	return best
}

// isFast reports whether a is at least 3 times faster than b.
func isFast(a, b func()) (bool, float64) {
	ta, tb := bestOf(a), bestOf(b)
	return tb >= 3*ta, float64(tb) / float64(ta)
}

func fastSetup() (func(), func()) {
	const w, h = 384, 64
	src := make([]uint16, (h+6)*(w+6))
	randomSamples(rand.New(rand.NewSource(5)), src, 8, 0)
	dst := make([]uint16, w*h)
	tmp := make([]int16, (h+6)*w)
	p := &WienerParams{VFilter: specFilter([3]int{1, -2, 3}), HFilter: specFilter([3]int{-3, 4, 5}), BitDepth: 8}
	kernel := func() { Wiener(dst, w, src, w+6, w, h, p, tmp) }
	portable := func() { wienerRef(dst, w, src, w+6, w, h, p, tmp) }
	return kernel, portable
}

// The kernel is the vector code and it is at least 3 times faster than the
// portable form. The control compares the portable form with itself and must
// report "not fast", so the test cannot pass on a noisy equal pair.
func TestKernelIsFast(t *testing.T) {
	if !kernelExpected {
		t.Skip("no vector kernel on this CPU")
	}
	kernel, portable := fastSetup()
	if fast, r := isFast(portable, portable); fast {
		t.Fatalf("control: portable vs portable reported fast (%.2fx)", r)
	}
	var r float64
	var fast bool
	for try := 0; try < 3 && !fast; try++ {
		fast, r = isFast(kernel, portable)
	}
	if !fast {
		t.Fatalf("kernel only %.2fx faster than portable", r)
	}
	t.Logf("kernel %.1fx faster than portable", r)
}

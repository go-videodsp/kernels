//go:build amd64 && !purego

package cdef

import (
	"math/rand"
	"testing"

	"github.com/go-videodsp/kernels/cpu"
)

// With the AVX2 flag cleared, Direction runs the portable form and gives the
// same answers: the no-AVX2 path of a CPU without the extension.
func TestDirectionWithoutAVX2(t *testing.T) {
	old := cpu.HasAVX2
	cpu.HasAVX2 = false
	defer func() { cpu.HasAVX2 = old }()
	r := rand.New(rand.NewSource(4))
	src := make([]uint16, 8*12)
	for n := 0; n < 2000; n++ {
		bd := []int{8, 10, 12}[n%3]
		fillBlock(r, src, 0, 12, bd, n%6)
		wd, wv := oracleDirection(src, 0, 12, bd)
		if gd, gv := Direction(src, 0, 12, bd); gd != wd || gv != wv {
			t.Fatalf("got (%d, %d), oracle (%d, %d)", gd, gv, wd, wv)
		}
	}
	if n := testing.AllocsPerRun(50, func() { Direction(src, 0, 12, 8) }); n != 0 {
		t.Fatalf("portable Direction allocates %v times", n)
	}
}

func TestDirectionAVX2IsTaken(t *testing.T) {
	if !cpu.HasAVX2 {
		t.Skip("no AVX2 on this CPU")
	}
	src := make([]uint16, 8*8)
	fillBlock(rand.New(rand.NewSource(5)), src, 0, 8, 8, 0)
	var cost [8]int32
	fast := func() { Direction(src, 0, 8, 8) }
	portable := func() { directionCostsRef(src, 0, 8, 0, &cost) }
	// Rounds of a million calls last tens of milliseconds, well above the
	// coarsest clock tick of the CI platforms (Windows).
	if !(bestOf(3, 1000000, fast)*2 < bestOf(3, 1000000, portable)) {
		t.Fatal("cpu.HasAVX2 is true but Direction is not at least 2x faster than the portable code")
	}
}

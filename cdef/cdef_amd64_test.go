//go:build amd64 && !purego

package cdef

import (
	"math/rand"
	"testing"
	"time"

	"github.com/go-videodsp/kernels/cpu"
)

// The AVX2 kernel is the one under test only when the CPU has it: say which.
func TestWhichKernel(t *testing.T) {
	t.Logf("AVX2 kernel in use: %v", cpu.HasAVX2)
}

// bestOf is the shortest time of rounds rounds of n calls of f.
func bestOf(rounds, n int, f func()) time.Duration {
	best := time.Duration(1<<63 - 1)
	for r := 0; r < rounds; r++ {
		t0 := time.Now()
		for i := 0; i < n; i++ {
			f()
		}
		if d := time.Since(t0); d < best {
			best = d
		}
	}
	return best
}

// takesTheFastPath reports whether f runs at least 3 times faster than
// portable (the AVX2 kernel measures 7 to 18 times), comparing the best of
// several rounds so that load does not decide.
func takesTheFastPath(f, portable func()) bool {
	return bestOf(15, 2000, f)*3 < bestOf(15, 2000, portable)
}

// On a CPU with AVX2, Filter must run the assembly: its output equals the
// portable one, so only its speed tells them apart. A dispatch that fell back
// to Go would pass every other test.
func TestAVX2KernelIsTakenWhenTheCPUHasIt(t *testing.T) {
	if !cpu.HasAVX2 {
		t.Skip("no AVX2 on this CPU")
	}
	tile := make([]uint16, 12*TileStride)
	randomTile(rand.New(rand.NewSource(5)), tile, 8, 0)
	dst := make([]uint16, 64)
	p := &Params{PriStrength: 8, SecStrength: 2, Damping: 5, Dir: 3, BitDepth: 8}
	filter := func() { Filter(dst, 0, 8, tile, 8, 8, p) }
	portable := func() { filterRef(dst, 0, 8, tile, 8, 8, p) }
	if !takesTheFastPath(filter, portable) {
		t.Fatal("cpu.HasAVX2 is true but Filter is not at least 3x faster than the portable code: the AVX2 kernel is not taken")
	}
	// Control: the detector must say "not taken" for a function that is the
	// portable code.
	if takesTheFastPath(portable, portable) {
		t.Fatal("the speed detector calls the portable code fast")
	}
}

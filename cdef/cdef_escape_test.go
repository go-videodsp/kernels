package cdef

import "testing"

// TestFilterKeepsCallerArraysOnTheStack: a caller that builds its tile in a
// local array and passes tile[:] must not pay a heap allocation for it. A
// kernel that stored the slices' pointers through a pointer argument would
// make the array escape (this happened with the first fillArgs).
func TestFilterKeepsCallerArraysOnTheStack(t *testing.T) {
	var dst [64]uint16
	p := &Params{PriStrength: 4, SecStrength: 2, Damping: 4, Dir: 3, BitDepth: 8}
	n := testing.AllocsPerRun(20, func() {
		var tile [TileStride * TileStride]uint16
		for i := range tile {
			tile[i] = uint16(i)
		}
		Filter(dst[:], 0, 8, tile[:], 4, 4, p)
	})
	if n != 0 {
		t.Fatalf("%v allocations per call: the tile array escaped", n)
	}
}

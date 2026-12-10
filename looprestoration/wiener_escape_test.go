package looprestoration

import "testing"

// Arrays local to the caller stay on its stack: Wiener lets none of its
// arguments escape.
func TestWienerLocalArraysDoNotEscape(t *testing.T) {
	n := testing.AllocsPerRun(50, func() {
		var dst [16 * 8]uint16
		var src [22 * 14]uint16
		var tmp [14 * 16]int16
		p := WienerParams{VFilter: specFilter([3]int{1, -2, 3}), HFilter: specFilter([3]int{-3, 4, 5}), BitDepth: 8}
		Wiener(dst[:], 16, src[:], 22, 16, 8, &p, tmp[:])
	})
	if n != 0 {
		t.Fatalf("%v allocations per call", n)
	}
}

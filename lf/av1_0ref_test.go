package lf

import "testing"

// This file sorts first so that its assertions run before a test that
// crashes on a broken helper: a guard is then held by an assertion, not by a
// panic further on.

func TestAV1Clip3(t *testing.T) {
	for _, c := range []struct{ lo, hi, v, want int }{
		{-8, 7, -9, -8}, {-8, 7, -8, -8}, {-8, 7, 0, 0}, {-8, 7, 7, 7}, {-8, 7, 8, 7},
	} {
		if got := av1Clip3(c.lo, c.hi, c.v); got != c.want {
			t.Errorf("av1Clip3(%d, %d, %d) = %d, want %d", c.lo, c.hi, c.v, got, c.want)
		}
	}
	for _, c := range [][3]int{{3, 5, 2}, {5, 3, 2}, {4, 4, 0}} {
		if got := av1AbsDiff(c[0], c[1]); got != c[2] {
			t.Errorf("av1AbsDiff(%d, %d) = %d, want %d", c[0], c[1], got, c[2])
		}
	}
}

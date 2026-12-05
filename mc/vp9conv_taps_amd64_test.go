//go:build amd64 && !purego

package mc

import "testing"

// The static table holds the independent test copy of every kernel, with the
// pairs vp9ConvPairs computes, and answers nothing for other taps.
func TestVP9ConvTable(t *testing.T) {
	if vp9TapsRegular != vp9Regular || vp9TapsSharp != vp9Sharp || vp9TapsSmooth != vp9Smooth {
		t.Fatal("the table's kernels differ from the test copy of vp9_filter.c")
	}
	for _, taps := range allTaps() {
		taps := taps
		want, ok := vp9ConvPairs(&taps)
		e := vp9ConvLookup(&taps)
		if !ok {
			if e != nil {
				t.Errorf("%v is not exact but is in the table", taps)
			}
			continue
		}
		if e == nil {
			t.Errorf("%v is missing from the table", taps)
			continue
		}
		if e.pairs != want || e.taps != taps {
			t.Errorf("%v: entry %v, want pairs %v", taps, *e, want)
		}
	}
	for _, other := range [][8]int16{{0, 0, -32, 96, 96, -32, 0, 0}, {1, 0, 0, 127, 0, 0, 0, 0}, {}} {
		other := other
		if e := vp9ConvLookup(&other); e != nil {
			t.Errorf("%v found in the table", other)
		}
	}
}

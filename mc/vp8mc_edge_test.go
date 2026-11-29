package mc

import "testing"

// noPanic fails the test, instead of crashing it, when fn panics.
func noPanic(t *testing.T, what string, fn func()) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("%s panicked: %v", what, r)
		}
	}()
	fn()
}

// The references are the 2-D predictors: both positions 0 is a copy, which the
// public functions do, so the references refuse it.
func TestVP8MCReferenceRefusesCopy(t *testing.T) {
	for _, f := range []mcFam{famSix, famBil} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%v reference accepted positions 0, 0", f)
				}
			}()
			src := make([]byte, 64)
			dst := make([]byte, 16)
			f.ref(dst, 4, src, 0, 8, 0, 0, 4, 4)
		}()
	}
}

// Both positions 0 copy the block (the source is exactly the block: a pass over
// the taps would read the neighbours and fault or panic).
func TestVP8MCCopyExactBlock(t *testing.T) {
	for _, f := range []mcFam{famSix, famBil} {
		src := make([]byte, 3*8+4)
		for i := range src {
			src[i] = byte(i*3 + 1)
		}
		dst := make([]byte, 4*4)
		noPanic(t, "copy", func() { f.run(dst, 4, src, 0, 8, 0, 0, 4, 4) })
		for y := 0; y < 4; y++ {
			for x := 0; x < 4; x++ {
				if dst[y*4+x] != src[y*8+x] {
					t.Fatalf("%v: copy differs at %d,%d", f, x, y)
				}
			}
		}
	}
}

// An empty block is a no-op even with empty slices, and with strides that
// would otherwise be refused.
func TestVP8MCEmptyBlock(t *testing.T) {
	for _, f := range []mcFam{famSix, famBil} {
		noPanic(t, "0 wide", func() { f.run(nil, 0, nil, 0, 0, 3, 3, 0, 5) })
		noPanic(t, "0 high", func() { f.run(nil, 0, nil, 0, 0, 3, 3, 5, 0) })
		noPanic(t, "empty", func() { f.run(nil, 0, nil, 0, 0, 3, 3, 0, 0) })
	}
}

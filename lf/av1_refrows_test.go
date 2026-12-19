package lf

import (
	"math/rand"
	"testing"
)

// TestAV1RefRowsAgainstOracle runs the portable lanes code av1RefRows on every
// platform, whichever kernel av1Run dispatches to, through the same gather and
// scatter as AV1Edge, and compares it with the oracle.
func TestAV1RefRowsAgainstOracle(t *testing.T) {
	rng := rand.New(rand.NewSource(23))
	for n := 0; n < 20000; n++ {
		c := av1Draw(rng)
		pix := av1Plane(rng, av1W, av1H, c.bitDepth)
		off := av1Off(c.vertical)

		kind, r := av1KindOf(c.size, c.chroma)
		bd := uint(c.bitDepth - 8)
		p := av1Params{
			kind:   kind,
			limit:  c.limit << bd,
			blimit: c.blimit << bd,
			thresh: c.thresh << bd,
			one:    1 << bd,
			off:    1 << uint(c.bitDepth-1),
		}
		tapStep, lineStep := av1W, 1
		if c.vertical {
			tapStep, lineStep = 1, av1W
		}
		got := append([]uint16(nil), pix...)
		var in, out av1Rows
		for k := 7 - r; k <= 7+r-1; k++ {
			for l := 0; l < c.lines; l++ {
				in[k][l] = got[off+(k-7)*tapStep+l*lineStep]
			}
		}
		av1RefRows(&in, &out, &p)
		wlo, whi := av1Written(kind)
		for k := wlo; k <= whi; k++ {
			for l := 0; l < c.lines; l++ {
				got[off+(k-7)*tapStep+l*lineStep] = out[k][l]
			}
		}

		want := append([]uint16(nil), pix...)
		av1Oracle(want, off, av1W, c.vertical, c.size, c.chroma, c.lines, c.limit, c.blimit, c.thresh, c.bitDepth)
		for i := range got {
			if got[i] != want[i] {
				t.Fatalf("%+v: sample %d is %d, want %d", c, i, got[i], want[i])
			}
		}
	}
}

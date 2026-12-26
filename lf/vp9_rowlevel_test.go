package lf

import (
	"bytes"
	"testing"
)

// stepPlane has an edge every four pixels, along x (across vertical edges) or
// along y: a step of 8 between cells, and a difference of 2 between the pixel on
// the edge and the next one. The blimit, limit and hev tests of the filters then
// all depend on the thresholds of levelThr.
func stepPlane(stride, rows int, alongX bool) []byte {
	p := make([]byte, stride*rows)
	for i := range p {
		c := i / stride
		if alongX {
			c = i % stride
		}
		v := 100 + 8*(c>>2&1)
		if c&3 == 0 || c&3 == 3 {
			v += 2
		}
		p[i] = byte(v)
	}
	return p
}

// levelThr is a table where level 40 differs from all others by one threshold.
func levelThr(odd VP9Thr) *[64]VP9Thr {
	var t [64]VP9Thr
	for i := range t {
		t[i] = VP9Thr{Mblim: 60, Lim: 10, HevThr: 3}
	}
	t[40] = odd
	return &t
}

// vertLevelUsed reports whether the vertical row pair reads the level of block:
// some edge of it is filtered, other than as the second half of a pair of 16-wide
// edges, which libvpx filters with the level of the first.
func vertLevelUsed(m [4]uint32, block, fwd int) bool {
	if (m[1]|m[2]|m[3])>>uint(block)&1 != 0 {
		return true
	}
	return m[0]>>uint(block)&1 != 0 && (block < fwd || m[0]>>uint(block-fwd)&1 == 0)
}

// horizLevelUsed is vertLevelUsed for a horizontal row, where a pair of 16-wide
// edges is two neighbours, taken from the left, and has no inner edge.
func horizLevelUsed(m [4]uint32, block int) bool {
	for c := 0; c < block; c++ {
		if m[0]>>uint(c)&3 == 3 {
			if c++; c == block {
				return false
			}
		}
	}
	return (m[0]|m[1]|m[2]|m[3])>>uint(block)&1 != 0
}

// Every block of a row is filtered with its own level. One block at a time takes
// a level that changes what the filters write there: a walk reading the level of
// a neighbour cannot match the per-edge sequence.
func TestVP9RowsTakeTheLevelOfEachBlock(t *testing.T) {
	forceRows(t)
	const stride, rows = 160, 32
	const off = 8*stride + 16
	odds := []struct {
		name string
		thr  VP9Thr
	}{
		{"mblim", VP9Thr{Mblim: 10, Lim: 10, HevThr: 3}},
		{"lim", VP9Thr{Mblim: 60, Lim: 1, HevThr: 3}},
		{"hev", VP9Thr{Mblim: 60, Lim: 10, HevThr: 0}},
	}
	// The last two pairs of masks are one row of blocks without the other, wide
	// and narrow.
	masks := []uint32{0, 0xffff, 0x5555, 0xaaaa, 0x3333, 0x00ff, 0xff00, 0x0f0f, 0xf0f0}
	dirs := []struct {
		name     string
		alongX   bool
		keep     uint32
		used     func(m [4]uint32, block int) bool
		row, ref func(p []byte, m [4]uint32, thr *[64]VP9Thr, lfl []uint8)
	}{
		{"vertical", true, 0xffff, func(m [4]uint32, block int) bool {
			return vertLevelUsed(m, block, 8)
		}, func(p []byte, m [4]uint32, thr *[64]VP9Thr, lfl []uint8) {
			if !VP9LpfVertRow2(p, off, stride, m[0], m[1], m[2], m[3], false, thr, lfl) {
				t.Fatal("vertical: declined a row that fits")
			}
		}, func(p []byte, m [4]uint32, thr *[64]VP9Thr, lfl []uint8) {
			refVertRow2(p, off, stride, m[0], m[1], m[2], m[3], false, thr, lfl)
		}},
		{"vertical narrow", true, 0xff, func(m [4]uint32, block int) bool {
			return vertLevelUsed(m, block, 4)
		}, func(p []byte, m [4]uint32, thr *[64]VP9Thr, lfl []uint8) {
			if !VP9LpfVertRow2(p, off, stride, m[0], m[1], m[2], m[3], true, thr, lfl) {
				t.Fatal("vertical narrow: declined a row that fits")
			}
		}, func(p []byte, m [4]uint32, thr *[64]VP9Thr, lfl []uint8) {
			refVertRow2(p, off, stride, m[0], m[1], m[2], m[3], true, thr, lfl)
		}},
		{"horizontal", false, 0x7fff, horizLevelUsed, func(p []byte, m [4]uint32, thr *[64]VP9Thr, lfl []uint8) {
			if !VP9LpfHorizRow(p, off, stride, m[0], m[1], m[2], m[3], thr, lfl) {
				t.Fatal("horizontal: declined a row that fits")
			}
		}, func(p []byte, m [4]uint32, thr *[64]VP9Thr, lfl []uint8) {
			refHorizRow(p, off, stride, m[0], m[1], m[2], m[3], thr, lfl)
		}},
	}
	for _, d := range dirs {
		plane := stepPlane(stride, rows, d.alongX)
		for _, odd := range odds {
			thr := levelThr(odd.thr)
			for outer := range 3 {
				for _, om := range masks {
					for _, im := range masks {
						var m [4]uint32
						m[outer], m[3] = om&d.keep, im&d.keep
						even := bytes.Clone(plane)
						d.ref(even, m, thr, make([]uint8, 32))
						for block := range 16 {
							lfl := make([]uint8, 32)
							lfl[block] = 40
							want, got := bytes.Clone(plane), bytes.Clone(plane)
							d.ref(want, m, thr, lfl)
							d.row(got, m, thr, lfl)
							if !bytes.Equal(got, want) {
								t.Fatalf("%s, %s, block %d, masks %x: differs from the per-edge sequence", d.name, odd.name, block, m)
							}
							// A level that is used must show, or the test proves nothing.
							if used, shows := d.used(m, block), !bytes.Equal(want, even); used != shows {
								t.Fatalf("%s, %s, block %d, masks %x: level used %v, but it shows %v", d.name, odd.name, block, m, used, shows)
							}
						}
					}
				}
			}
		}
	}
}
